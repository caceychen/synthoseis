"""Background job manager for slow, killable computations (geometry preview).

ADR 0001 requires that anything running the real pipeline from the API is a
*background job with a timeout*, never a blocking request, and that
timeout / failure / cancellation are reported explicitly (no silent fallback).

Design (see ``docs/dashboard-review-api.md`` for the user-facing contract)
-------------------------------------------------------------------------
* **Isolation:** every job is an OS subprocess started in its *own process
  group* (``start_new_session=True``).  Timeout and cancel ``SIGKILL`` the whole
  group, so a hung numba/zarr worker (or any children it spawned) dies and
  cannot wedge the API.  The API process never imports the pipeline for jobs.
* **Bounded concurrency:** at most ``max_concurrent`` jobs run at once
  (default 2, env ``SYNTHOSEIS_JOBS_MAX_CONCURRENT``); up to ``max_pending``
  more may wait in ``queued`` state (default 6).  Beyond that ``submit`` raises
  :class:`QueueFull` (HTTP 429).  The timeout clock starts when the process
  starts, not while queued.
* **States:** ``queued -> running -> complete | failed | timeout | cancelled``.
  ``failed`` carries the exception line and the log tail; ``timeout`` carries
  the limit that was exceeded.
* **Cleanup:** each job has a private temp dir (spec, log, result) that is
  deleted as soon as the job finishes; the result stays in memory.  Finished
  records are evicted after ``ttl_s`` (default 1 h) and the newest
  ``max_finished`` (default 100) are kept.  ``shutdown()`` (called from the
  FastAPI lifespan) kills anything still running.
* **State is in-memory** and lost on API restart (previews are cheap to redo).
  Like ``run_manager`` this assumes a single uvicorn worker.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

QUEUED, RUNNING, COMPLETE, FAILED, TIMEOUT, CANCELLED = (
    "queued", "running", "complete", "failed", "timeout", "cancelled",
)
TERMINAL = {COMPLETE, FAILED, TIMEOUT, CANCELLED}

_EXC_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Exit|Interrupt|Warning)\b.*")
_POLL_S = 0.05
_LOG_TAIL_LINES = 40
_LOG_TAIL_CHARS = 4000


class QueueFull(RuntimeError):
    """Too many queued + running jobs."""


@dataclass
class Job:
    job_id: str
    kind: str
    timeout_s: float
    meta: dict[str, Any] = field(default_factory=dict)
    status: str = QUEUED
    message: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    exit_code: int | None = None
    log_tail: str | None = None
    result: Any = None
    # internals
    job_dir: Path | None = None
    _proc: subprocess.Popen | None = None
    _cancel: bool = False

    def to_dict(self, include_result: bool = False) -> dict[str, Any]:
        end = self.ended_at or time.time()
        d: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "message": self.message,
            "timeout_s": self.timeout_s,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed_s": round(end - self.started_at, 3) if self.started_at else 0.0,
            "exit_code": self.exit_code,
            "log_tail": self.log_tail,
            "meta": self.meta,
        }
        if include_result:
            d["result"] = self.result
        return d


def _kill_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:  # already reaped: its pid (= group id) may be reused
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:  # pragma: no cover - SIGKILL is not catchable
        pass


def _tail(path: Path) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-_LOG_TAIL_LINES:])[-_LOG_TAIL_CHARS:]


def _last_error_line(tail: str) -> str | None:
    """The exception line of a traceback, e.g. ``IndexError: index 120 is out of bounds``.

    Falls back to the last non-empty line when no ``SomethingError: ...`` line is found.
    """
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    for line in reversed(lines):
        if _EXC_LINE.match(line):
            return line
    return lines[-1] if lines else None


class JobManager:
    def __init__(
        self,
        max_concurrent: int = 2,
        max_pending: int = 6,
        max_finished: int = 100,
        ttl_s: float = 3600.0,
        cwd: str | os.PathLike | None = None,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self.max_concurrent = max_concurrent
        self.max_pending = max_pending
        self.max_finished = max_finished
        self.ttl_s = ttl_s
        self.cwd = str(cwd) if cwd else None
        self._jobs: dict[str, Job] = {}
        self._cond = threading.Condition()
        self._running = 0
        self._closed = False

    # ------------------------------------------------------------------ API --

    def submit(
        self,
        kind: str,
        argv: list[str],
        *,
        spec: dict[str, Any] | None = None,
        timeout_s: float,
        meta: dict[str, Any] | None = None,
    ) -> Job:
        """Queue a subprocess job.

        ``argv`` may contain ``{job_dir}``; the subprocess is expected to read
        ``<job_dir>/spec.json`` (written here from ``spec``) and, on success, to
        write ``<job_dir>/result.json`` and exit 0.  A job that exits 0 without
        a result file is ``complete`` with ``result = None`` (used by tests).
        """
        with self._cond:
            if self._closed:
                raise RuntimeError("job manager is shut down")
            self._evict_locked()
            active = sum(1 for j in self._jobs.values() if j.status in (QUEUED, RUNNING))
            if active >= self.max_concurrent + self.max_pending:
                raise QueueFull(
                    f"{active} jobs already queued or running "
                    f"(limit {self.max_concurrent} running + {self.max_pending} queued); try again shortly"
                )
            job = Job(job_id=uuid.uuid4().hex[:12], kind=kind, timeout_s=float(timeout_s), meta=meta or {})
            job.job_dir = Path(tempfile.mkdtemp(prefix="synthoseis_job_"))
            (job.job_dir / "spec.json").write_text(json.dumps(spec or {}))
            self._jobs[job.job_id] = job
        argv = [a.replace("{job_dir}", str(job.job_dir)) for a in argv]
        threading.Thread(target=self._run, args=(job, argv), name=f"job-{job.job_id}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._cond:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        """Request cancellation.  Idempotent; a finished job is returned unchanged."""
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None or job.status in TERMINAL:
                return job
            job._cancel = True
            proc = job._proc
            self._cond.notify_all()
        if proc is not None:
            _kill_group(proc)
        return job

    def list_jobs(self) -> list[Job]:
        with self._cond:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def wait(self, job_id: str, timeout: float = 30.0) -> Job | None:
        """Block until the job is terminal (test helper / simple clients)."""
        deadline = time.time() + timeout
        with self._cond:
            job = self._jobs.get(job_id)
            while job is not None and job.status not in TERMINAL and time.time() < deadline:
                self._cond.wait(timeout=0.1)
            return job

    def shutdown(self) -> None:
        """Kill all live jobs and refuse new ones (FastAPI lifespan shutdown)."""
        with self._cond:
            self._closed = True
            live = [j for j in self._jobs.values() if j.status not in TERMINAL]
            for j in live:
                j._cancel = True
            procs = [j._proc for j in live if j._proc is not None]
            self._cond.notify_all()
        for p in procs:
            _kill_group(p)

    # ------------------------------------------------------------ internals --

    def _evict_locked(self) -> None:
        now = time.time()
        finished = sorted(
            (j for j in self._jobs.values() if j.status in TERMINAL),
            key=lambda j: j.ended_at or 0.0,
        )
        for j in finished:
            if now - (j.ended_at or now) > self.ttl_s:
                del self._jobs[j.job_id]
        finished = [j for j in finished if j.job_id in self._jobs]
        for j in finished[: max(0, len(finished) - self.max_finished)]:
            del self._jobs[j.job_id]

    def _finish(self, job: Job, status: str, message: str | None = None, **kw: Any) -> None:
        with self._cond:
            job.status = status
            job.message = message
            job.ended_at = time.time()
            for k, v in kw.items():
                setattr(job, k, v)
            if job.job_dir is not None:
                shutil.rmtree(job.job_dir, ignore_errors=True)
            self._cond.notify_all()

    def _run(self, job: Job, argv: list[str]) -> None:
        # Wait for a slot (or for cancel / shutdown while queued).
        with self._cond:
            while self._running >= self.max_concurrent and not job._cancel:
                self._cond.wait(timeout=0.2)
            if job._cancel:
                pass
            else:
                self._running += 1
        if job._cancel:
            self._finish(job, CANCELLED, "Cancelled before it started")
            return
        try:
            self._execute(job, argv)
        except Exception as exc:  # never leave a job non-terminal: it would hold a queue slot forever
            if job._proc is not None:
                _kill_group(job._proc)
            if job.status not in TERMINAL:
                self._finish(job, FAILED, f"Job runner error: {type(exc).__name__}: {exc}")
        finally:
            with self._cond:
                self._running -= 1
                self._cond.notify_all()

    def _execute(self, job: Job, argv: list[str]) -> None:
        assert job.job_dir is not None
        log_path = job.job_dir / "job.log"
        try:
            with open(log_path, "wb") as log:
                proc = subprocess.Popen(
                    argv,
                    cwd=self.cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},  # keep traceback/log order
                    start_new_session=True,  # own process group => killpg kills children too
                )
                with self._cond:
                    job._proc = proc
                    job.status = RUNNING
                    job.started_at = time.time()
                    cancelled_early = job._cancel
                    self._cond.notify_all()
                if cancelled_early:
                    _kill_group(proc)
                deadline = job.started_at + job.timeout_s
                rc: int | None = None
                while rc is None:
                    try:
                        rc = proc.wait(timeout=_POLL_S)
                    except subprocess.TimeoutExpired:
                        if job._cancel:
                            _kill_group(proc)
                        elif time.time() > deadline:
                            _kill_group(proc)
                            self._finish(
                                job, TIMEOUT,
                                f"Job exceeded its {job.timeout_s:g}s timeout and was killed. "
                                "Use a smaller grid or a longer timeout_s.",
                                exit_code=proc.returncode, log_tail=_tail(log_path),
                            )
                            return
        except OSError as exc:  # could not even start the process
            self._finish(job, FAILED, f"Could not start worker: {exc}")
            return

        tail = _tail(log_path)
        if job._cancel:
            self._finish(job, CANCELLED, "Cancelled by request", exit_code=rc, log_tail=tail)
        elif rc != 0:
            detail = _last_error_line(tail)
            self._finish(
                job, FAILED,
                f"Worker exited with code {rc}" + (f": {detail}" if detail else ""),
                exit_code=rc, log_tail=tail,
            )
        else:
            result = None
            result_path = job.job_dir / "result.json"
            if result_path.exists():
                try:
                    result = json.loads(result_path.read_text())
                except ValueError as exc:
                    self._finish(job, FAILED, f"Worker wrote an unreadable result: {exc}",
                                 exit_code=rc, log_tail=tail)
                    return
            self._finish(job, COMPLETE, None, exit_code=rc, result=result, log_tail=None)


# --------------------------------------------------------------------------- #
# Process-wide instance (swappable in tests)
# --------------------------------------------------------------------------- #

_manager: JobManager | None = None
_manager_lock = threading.Lock()


def get_manager() -> JobManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = JobManager(
                max_concurrent=int(os.environ.get("SYNTHOSEIS_JOBS_MAX_CONCURRENT", "2")),
                max_pending=int(os.environ.get("SYNTHOSEIS_JOBS_MAX_PENDING", "6")),
                cwd=Path(__file__).parent.parent,
            )
        return _manager


def set_manager(manager: JobManager | None) -> None:
    """Replace the global manager (tests); shuts down the previous one."""
    global _manager
    with _manager_lock:
        if _manager is not None and _manager is not manager:
            _manager.shutdown()
        _manager = manager


def shutdown_manager() -> None:
    set_manager(None)
