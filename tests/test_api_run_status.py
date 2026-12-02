"""Run status/errors (item 8): exit code, error tail, log draining, SSE replay, seed passthrough."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

import api.run_manager as rm


def _fake_python(tmp_path: Path, body: str) -> str:
    """An executable stand-in for the interpreter: ``<exe> main.py --config ... --run_id ...``."""
    exe = tmp_path / "fake_python.sh"
    exe.write_text("#!/bin/sh\n" + textwrap.dedent(body))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


def _write_config(tmp_path: Path, run_id: str, **extra) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    path = proj / f"config_{run_id}.json"
    path.write_text(json.dumps({"project_folder": str(proj), "run_id": run_id, **extra}))
    return path


def _launch(run_id: str, cfg_path: Path) -> None:
    rm.insert_run(run_id, cfg_path.read_text())
    asyncio.run(rm.launch_run(run_id, str(cfg_path), Path(__file__).parent.parent))


@pytest.fixture()
def fake_exe(dash_db, tmp_path, monkeypatch):
    def install(body: str) -> None:
        monkeypatch.setattr(rm, "sys", SimpleNamespace(executable=_fake_python(tmp_path, body)))
    return install


def test_success_records_exit_code_log_and_passes_seed(fake_exe, tmp_path):
    fake_exe('echo "args: $@"; echo "all good"; exit 0\n')
    cfg = _write_config(tmp_path, "ok1", seed=77)
    _launch("ok1", cfg)
    run = rm.get_run("ok1")
    assert run["status"] == "COMPLETE" and run["exit_code"] == 0 and run["error_tail"] is None
    log = Path(run["log_path"]).read_text()
    assert "--seed 77" in log and "--run_id ok1" in log and "all good" in log


def test_no_seed_flag_when_config_has_none(fake_exe, tmp_path):
    fake_exe('echo "args: $@"\n')
    _launch("noseed", _write_config(tmp_path, "noseed"))
    assert "--seed" not in Path(rm.get_run("noseed")["log_path"]).read_text()


def test_nonzero_exit_surfaces_exit_code_and_stderr_tail(fake_exe, tmp_path):
    fake_exe('echo "stage 1 ok"; echo "Traceback (most recent call last):" >&2; echo "ValueError: low >= high" >&2; exit 3\n')
    _launch("bad1", _write_config(tmp_path, "bad1"))
    run = rm.get_run("bad1")
    assert run["status"] == "FAILED" and run["exit_code"] == 3
    assert "Process exited with code 3" in run["error_tail"]
    assert "ValueError: low >= high" in run["error_tail"]  # stderr is captured, not lost
    assert "stage 1 ok" in run["error_tail"]


def test_error_tail_is_bounded(fake_exe, tmp_path):
    fake_exe('i=0; while [ $i -lt 500 ]; do echo "line $i"; i=$((i+1)); done; exit 1\n')
    _launch("long1", _write_config(tmp_path, "long1"))
    tail = rm.get_run("long1")["error_tail"]
    assert "line 499" in tail and "line 100" not in tail
    assert len(tail) <= rm.ERROR_TAIL_CHARS + 100


def test_spawn_failure_marks_run_failed_instead_of_hanging_in_running(dash_db, tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "sys", SimpleNamespace(executable="/no/such/python"))
    _launch("spawn1", _write_config(tmp_path, "spawn1"))
    run = rm.get_run("spawn1")
    assert run["status"] == "FAILED"
    assert "Could not start the simulation process" in run["error_tail"]


def test_unread_output_does_not_block_the_child(fake_exe, tmp_path):
    """Regression: an undrained stdout pipe fills at ~64 KB and freezes the run."""
    fake_exe('i=0; while [ $i -lt 6000 ]; do echo "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx $i"; i=$((i+1)); done\n')
    _launch("big1", _write_config(tmp_path, "big1"))
    run = rm.get_run("big1")
    assert run["status"] == "COMPLETE"
    assert len(Path(run["log_path"]).read_text().splitlines()) == 6000


def test_cancel_marks_failed_with_cancelled_message(fake_exe, tmp_path):
    fake_exe("exec sleep 30\n")
    cfg = _write_config(tmp_path, "can1")
    rm.insert_run("can1", cfg.read_text())

    async def scenario():
        task = asyncio.create_task(rm.launch_run("can1", str(cfg), Path(__file__).parent.parent))
        for _ in range(100):
            if "can1" in rm._processes:
                break
            await asyncio.sleep(0.05)
        rm.cancel_run("can1")
        await asyncio.wait_for(task, 20)

    asyncio.run(scenario())
    run = rm.get_run("can1")
    assert run["status"] == "FAILED" and run["error_tail"] == "Cancelled by user"
    assert run["exit_code"] != 0


async def _collect(run_id: str) -> list[str]:
    return [chunk async for chunk in rm.stream_logs(run_id)]


def test_sse_replays_finished_run_from_log_file_and_ends_with_status(fake_exe, tmp_path):
    fake_exe('echo "hello"; echo "world"\n')
    _launch("sse1", _write_config(tmp_path, "sse1"))
    rm._live_logs.clear()  # simulate "not live any more"
    chunks = asyncio.run(_collect("sse1"))
    assert chunks[:2] == ["data: hello\n\n", "data: world\n\n"]
    assert chunks[-1] == "event: status\ndata: COMPLETE\n\n"


def test_sse_follows_live_output_and_late_subscriber_gets_replay(dash_db):
    async def scenario():
        live = rm._LiveLog()
        rm._live_logs["live1"] = live
        rm.insert_run("live1", "{}")
        await live.append("first")
        early = asyncio.create_task(_collect("live1"))
        await asyncio.sleep(0.1)
        await live.append("second")
        live.final_status = "FAILED"
        await live.finish()
        late = await _collect("live1")  # arrives after the run ended: still sees everything
        return await early, late

    early, late = asyncio.run(scenario())
    for chunks in (early, late):
        assert chunks == ["data: first\n\n", "data: second\n\n", "event: status\ndata: FAILED\n\n"]


def test_live_log_buffer_is_bounded(dash_db, monkeypatch):
    monkeypatch.setattr(rm, "LIVE_LOG_MAX_LINES", 3)

    async def scenario():
        live = rm._LiveLog()
        for i in range(10):
            await live.append(str(i))
        await live.finish()
        rm._live_logs["b1"] = live
        return await _collect("b1")

    chunks = asyncio.run(scenario())
    assert chunks[:-1] == ["data: 7\n\n", "data: 8\n\n", "data: 9\n\n"]


def test_run_record_api_exposes_status_fields(dash_client, dash_make_run):
    dash_make_run("api1", status="FAILED", error_tail="Process exited with code 1\nKeyError: 'x'", exit_code=1)
    body = dash_client.get("/api/runs/api1").json()
    assert body["status"] == "FAILED" and body["exit_code"] == 1
    assert "KeyError" in body["error_tail"]
    assert "log_path" in body


def test_orphans_get_an_explanation(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "DB_PATH", tmp_path / "orph.db")
    rm.init_db()
    rm.insert_run("orph", "{}")
    rm.mark_orphans_failed()
    run = rm.get_run("orph")
    assert run["status"] == "FAILED"
    assert "restarted" in run["error_tail"]


def test_init_db_migrates_old_schema(tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT NOT NULL, config_json TEXT, "
        "started_at TEXT, ended_at TEXT, output_folder TEXT)"
    )
    conn.execute("INSERT INTO runs (run_id, status) VALUES ('legacy', 'COMPLETE')")
    conn.commit()
    conn.close()
    monkeypatch.setattr(rm, "DB_PATH", db)
    rm.init_db()
    rm.init_db()  # idempotent
    row = rm.get_run("legacy")
    assert row["status"] == "COMPLETE" and row["exit_code"] is None and row["error_tail"] is None


def test_real_main_py_failure_is_reported(dash_db, tmp_path, monkeypatch):
    """No mocking: a config missing required keys makes the real main.py exit non-zero."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    cfg = _write_config(tmp_path, "real1")
    _launch("real1", cfg)
    run = rm.get_run("real1")
    assert run["status"] == "FAILED" and run["exit_code"] not in (None, 0)
    assert "KeyError" in run["error_tail"] or "Error" in run["error_tail"]
