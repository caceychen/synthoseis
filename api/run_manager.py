"""SQLite CRUD, subprocess management, and SSE log streaming for simulation runs.

NOTE: This module uses a module-level `_processes` dict to track live subprocesses.
Multi-worker deployments (workers > 1) would split this registry across OS processes,
breaking DELETE /api/runs/{id} and SSE log streaming for cross-worker runs.
Always run with workers=1.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sqlite3
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator

from api.run_folders import find_run_dir

# DB_PATH is module-level so tests can monkeypatch it.
DB_PATH: Path = Path(__file__).parent.parent / "runs.db"

# In-memory registry of live subprocesses (run_id → Process).
# Must remain a single-worker deployment — see module docstring.
_processes: dict[str, asyncio.subprocess.Process] = {}

# Live output of running subprocesses (run_id → _LiveLog).  The subprocess's
# stdout is *always* drained by launch_run (an undrained pipe blocks the child
# once the OS buffer fills), and SSE clients replay + follow this buffer.
_live_logs: dict[str, "_LiveLog"] = {}
# Run ids the user asked to cancel (so the exit is reported as "cancelled").
_cancelled: set[str] = set()
# Pending SIGKILL escalations of cancelled runs (run_id → timer).
_kill_timers: dict[str, threading.Timer] = {}

#: Seconds between SIGTERM and SIGKILL of a cancelled run's process group.
CANCEL_GRACE_S = 10.0

# How much of a failed run's output is stored on the run record.
ERROR_TAIL_LINES = 40
ERROR_TAIL_CHARS = 4000
LIVE_LOG_MAX_LINES = 5000


class _LiveLog:
    """Bounded in-memory log of one running subprocess, with change notification."""

    def __init__(self) -> None:
        self.lines: deque[str] = deque(maxlen=LIVE_LOG_MAX_LINES)
        self.dropped = 0  # lines evicted from the left so followers keep correct offsets
        self.done = False
        self.final_status: str | None = None
        self.cond = asyncio.Condition()

    async def append(self, line: str) -> None:
        async with self.cond:
            if len(self.lines) == self.lines.maxlen:
                self.dropped += 1
            self.lines.append(line)
            self.cond.notify_all()

    async def finish(self) -> None:
        async with self.cond:
            self.done = True
            self.cond.notify_all()

    def tail(self) -> str:
        text = "\n".join(list(self.lines)[-ERROR_TAIL_LINES:])
        return text[-ERROR_TAIL_CHARS:]

# Heartbeat interval for SSE streams (seconds)
HEARTBEAT_INTERVAL = 15

# num_runs is always 1 per submission — not user-configurable
NUM_RUNS = 1


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the runs table if it doesn't already exist."""
    conn = _connect()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id       TEXT PRIMARY KEY,
            status       TEXT NOT NULL,
            config_json  TEXT,
            started_at   TEXT,
            ended_at     TEXT,
            output_folder TEXT,
            exit_code    INTEGER,
            error_tail   TEXT,
            log_path     TEXT
        )
        """
    )
    # Databases created before these columns existed are migrated in place.
    existing = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    for col, decl in (("exit_code", "INTEGER"), ("error_tail", "TEXT"), ("log_path", "TEXT")):
        if col not in existing:
            conn.execute(f"ALTER TABLE runs ADD COLUMN {col} {decl}")
    conn.commit()
    conn.close()


def mark_orphans_failed() -> None:
    """Mark any RUNNING rows as FAILED (called on app startup to clean up orphans)."""
    conn = _connect()
    conn.execute(
        "UPDATE runs SET status='FAILED', ended_at=datetime('now'), "
        "error_tail=COALESCE(error_tail, 'API server restarted while this run was in progress; the run was abandoned.') "
        "WHERE status='RUNNING'"
    )
    conn.commit()
    conn.close()


def insert_run(run_id: str, config_json: str) -> None:
    conn = _connect()
    conn.execute(
        "INSERT INTO runs (run_id, status, config_json, started_at) VALUES (?, 'RUNNING', ?, datetime('now'))",
        (run_id, config_json),
    )
    conn.commit()
    conn.close()


def get_run(run_id: str) -> dict | None:
    conn = _connect()
    row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    conn.close()
    if row is None:
        return None
    return dict(row)


def list_runs() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM runs ORDER BY started_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _update_status(
    run_id: str,
    status: str,
    output_folder: str | None = None,
    exit_code: int | None = None,
    error_tail: str | None = None,
) -> None:
    conn = _connect()
    if status in ("COMPLETE", "FAILED"):
        sets = ["status=?", "ended_at=datetime('now')"]
        args: list = [status]
        if output_folder is not None:
            sets.append("output_folder=?")
            args.append(output_folder)
        if exit_code is not None:
            sets.append("exit_code=?")
            args.append(exit_code)
        if error_tail is not None:
            sets.append("error_tail=?")
            args.append(error_tail)
        conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE run_id=?", (*args, run_id))
    else:
        conn.execute("UPDATE runs SET status=? WHERE run_id=?", (status, run_id))
    conn.commit()
    conn.close()


def _set_log_path(run_id: str, log_path: str) -> None:
    conn = _connect()
    conn.execute("UPDATE runs SET log_path=? WHERE run_id=?", (log_path, run_id))
    conn.commit()
    conn.close()


async def launch_run(run_id: str, config_json_path: str, repo_root: Path) -> None:
    """Launch the Synthoseis simulation as an async subprocess.

    Args:
        run_id: Unique identifier for this run (also passed as --run_id).
        config_json_path: Absolute path to the written config JSON file.
        repo_root: Repository root — used as cwd so `python main.py` resolves.

    The child's combined stdout/stderr is always drained here (never left to
    fill the pipe), mirrored to ``run_<run_id>.log`` next to the config file,
    and kept in a bounded in-memory buffer that SSE clients replay.  On a
    non-zero exit the last lines are stored on the run record (``error_tail``)
    together with ``exit_code`` so the UI can show *why* a run failed.
    """
    # Derive the expected output folder from the config so we can persist it
    # to runs.db once the run completes (needed by GET /api/runs/{id}/manifest).
    _project_folder = None
    _seed = None
    try:
        _cfg = json.loads(Path(config_json_path).read_text())
        _project_folder = _cfg.get("project_folder", "")
        _seed = _cfg.get("seed")
        # Parameters.py names the subfolder seismic__{datestamp}_{runid};
        # we don't know the datestamp yet, so we store the project_folder root
        # and let generate_manifest.py discover the exact subfolder.
        _output_folder = _project_folder
    except Exception:
        _output_folder = None

    live = _LiveLog()
    _live_logs[run_id] = live
    log_path = Path(config_json_path).with_name(f"run_{run_id}.log")
    argv = [sys.executable, "main.py", "--config", str(config_json_path), "--run_id", run_id]
    if _seed is not None:
        argv += ["--seed", str(int(_seed))]

    return_code: int | None = None
    spawn_error: str | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(repo_root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            # Own process group, so cancel/shutdown can signal the whole tree (numba /
            # multiprocessing workers included) with killpg, as api/jobs.py does.
            start_new_session=True,
            env={
                **os.environ,
                # log.py falls back to /scratch when GC_LOG_DIR is unset, which is
                # read-only on macOS. Point it at the project folder instead so the
                # geocrawler.log file lands alongside the run output.
                "GC_LOG_DIR": _output_folder or str(repo_root),
            },
        )
    except Exception as exc:  # e.g. interpreter missing: never leave the run stuck in RUNNING
        spawn_error = f"Could not start the simulation process: {type(exc).__name__}: {exc}"
        await live.append(spawn_error)
    else:
        _processes[run_id] = process
        try:
            _set_log_path(run_id, str(log_path))
        except sqlite3.Error:
            pass
        assert process.stdout is not None
        await _capture_output(process.stdout, log_path, live)
        return_code = await process.wait()
        _processes.pop(run_id, None)
        timer = _kill_timers.pop(run_id, None)
        if timer is not None:
            timer.cancel()

    was_cancelled = run_id in _cancelled
    _cancelled.discard(run_id)
    final_status = "COMPLETE" if return_code == 0 else "FAILED"

    error_tail: str | None = None
    if final_status == "FAILED":
        if spawn_error:
            error_tail = spawn_error
        elif was_cancelled:
            error_tail = "Cancelled by user"
        else:
            error_tail = f"Process exited with code {return_code}\n{live.tail()}".strip()

    # Resolve the actual seismic__ subfolder created by Parameters.py.
    # Parameters.py names it  seismic__{MMDD}_{HHMM}_{run_id}  but we don't
    # know the datestamp ahead of time, so we scan now that the run is done.
    # Matched exactly (not a ``seismic__*_<id>`` glob): ``*`` also matches underscores, so
    # run ``test`` would otherwise claim ``seismic__0510_1200_my_test``.
    resolved_folder = _output_folder  # fallback to project root
    if _project_folder and run_id:
        found = find_run_dir(_project_folder, run_id)
        if found is not None:
            resolved_folder = str(found)

    _update_status(
        run_id, final_status, output_folder=resolved_folder,
        exit_code=return_code if return_code is not None else -1, error_tail=error_tail,
    )
    live.final_status = final_status
    await live.finish()
    # Keep the buffer briefly for late SSE subscribers, then rely on the log file.
    asyncio.get_running_loop().call_later(60, lambda: _live_logs.pop(run_id, None) if _live_logs.get(run_id) is live else None)


_LINE_BREAK = re.compile(rb"\r\n|\r|\n")
#: Output is read in chunks of this size (never ``readline``: its 64 KiB limit raises on
#: a long tqdm ``\r`` progress stream that has no ``\n``).
READ_CHUNK = 64 * 1024
#: A "line" longer than this (no line break at all) is emitted in pieces.
MAX_LINE_BYTES = 1024 * 1024


async def _iter_lines(stream: asyncio.StreamReader) -> AsyncGenerator[bytes, None]:
    """Yield non-empty output lines, split on ``\n``, ``\r\n`` *and* ``\r`` (progress bars)."""
    buf = b""
    while chunk := await stream.read(READ_CHUNK):
        buf += chunk
        # A trailing \r may be the first half of \r\n: keep it for the next chunk.
        hold = b"\r" if buf.endswith(b"\r") else b""
        *lines, buf = _LINE_BREAK.split(buf[: len(buf) - len(hold)])
        buf += hold
        for line in lines:
            if line:
                yield line
        while len(buf) > MAX_LINE_BYTES:
            yield buf[:MAX_LINE_BYTES]
            buf = buf[MAX_LINE_BYTES:]
    for line in _LINE_BREAK.split(buf):
        if line:
            yield line


async def _capture_output(stream: asyncio.StreamReader, log_path: Path, live: _LiveLog) -> None:
    """Drain the child's output to the log file and the live buffer until EOF.

    The pipe is always read to the end, whatever goes wrong here (an undrained pipe
    blocks the child once the OS buffer fills, leaving the run RUNNING forever).
    """
    logf = None
    try:
        logf = open(log_path, "w", errors="replace")
    except OSError as exc:  # log file not writable: keep draining, keep going
        await live.append(f"(could not write {log_path}: {exc})")
    try:
        async for raw in _iter_lines(stream):
            line = raw.decode(errors="replace").rstrip()
            if logf is not None:
                try:
                    logf.write(line + "\n")
                    logf.flush()
                except OSError as exc:
                    await live.append(f"(could not write {log_path}: {exc})")
                    logf.close()
                    logf = None
            await live.append(line)
    except Exception as exc:  # never strand the run: report it and discard the rest
        await live.append(f"(output capture failed: {type(exc).__name__}: {exc}; remaining output discarded)")
        while await stream.read(READ_CHUNK):
            pass
    finally:
        if logf is not None:
            logf.close()


def _sse(line: str) -> str:
    return f"data: {line}\n\n"


async def stream_logs(run_id: str) -> AsyncGenerator[str, None]:
    """Async generator that yields SSE-formatted strings for a run's stdout.

    Replays everything the run has printed so far, then follows it live.  Sends
    a heartbeat comment every HEARTBEAT_INTERVAL seconds while waiting for the
    next line.  For a run that is no longer live the saved ``run_<id>.log`` (if
    any) is replayed.  The stream always ends with ``event: status`` carrying
    COMPLETE or FAILED.
    """
    live = _live_logs.get(run_id)

    if live is None:
        # Not live (finished, or never started in this process): replay the log file.
        run = get_run(run_id)
        log_path = run.get("log_path") if run else None
        if log_path and Path(log_path).is_file():
            try:
                for line in Path(log_path).read_text(errors="replace").splitlines()[-LIVE_LOG_MAX_LINES:]:
                    yield _sse(line)
            except OSError:
                pass
        final_status = run["status"] if run else "FAILED"
        yield f"event: status\ndata: {final_status}\n\n"
        return

    sent = 0  # absolute index of the next line to send (lines evicted before it are skipped)
    while True:
        heartbeat = False
        async with live.cond:
            available_from = live.dropped
            if sent < available_from:
                sent = available_from
            pending = list(live.lines)[sent - available_from:]
            done = live.done
            if not pending and not done:
                try:
                    await asyncio.wait_for(live.cond.wait(), timeout=HEARTBEAT_INTERVAL)
                except asyncio.TimeoutError:
                    heartbeat = True
        # (yield only after releasing the condition so the producer is never blocked)
        if heartbeat:
            yield ": heartbeat\n\n"
            continue
        if not pending and not done:
            continue
        for line in pending:
            yield _sse(line)
        sent += len(pending)
        if done and not pending:
            break

    final_status = getattr(live, "final_status", None) or (
        (get_run(run_id) or {}).get("status", "FAILED")
    )
    yield f"event: status\ndata: {final_status}\n\n"


def is_live(run_id: str) -> bool:
    """True if this API process started the run and its process has not been reaped yet."""
    process = _processes.get(run_id)
    return process is not None and process.returncode is None


def _signal_group(process, sig: int) -> None:
    """Signal the run's process group, unless the process was already reaped.

    After the leader is reaped its pid (= the group id) may be reused, so a stale
    process is never signalled.
    """
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def cancel_run(run_id: str) -> bool:
    """Terminate a live run and mark it FAILED ("Cancelled by user").

    ``SIGTERM`` goes to the run's whole process group; whatever is still alive after
    ``CANCEL_GRACE_S`` gets ``SIGKILL``.  Returns ``False`` and changes nothing when the
    run has no live process (it already finished, failed, or was started by another API
    process): a COMPLETE or FAILED record must never be rewritten by a late cancel.
    """
    if not is_live(run_id):
        return False
    process = _processes[run_id]
    _cancelled.add(run_id)
    _signal_group(process, signal.SIGTERM)
    if run_id not in _kill_timers:
        timer = threading.Timer(CANCEL_GRACE_S, _signal_group, (process, signal.SIGKILL))
        timer.daemon = True
        _kill_timers[run_id] = timer
        timer.start()
    _update_status(run_id, "FAILED", error_tail="Cancelled by user")
    return True


def shutdown() -> None:
    """Kill every live run's process group (FastAPI lifespan shutdown).

    Runs live in their own sessions, so they no longer die with the server's
    terminal; without this they would keep running after the API exits and be
    marked FAILED as orphans on the next start.
    """
    for process in list(_processes.values()):
        _signal_group(process, signal.SIGKILL)
    for timer in _kill_timers.values():
        timer.cancel()
    _kill_timers.clear()
