"""DELETE /api/runs/{id}: only a live run is cancelled; finished runs keep their status."""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import api.run_manager as rm
from tests.test_api_run_status import _fake_python, _write_config

REPO = Path(__file__).parent.parent


@pytest.mark.parametrize("status, tail", [("COMPLETE", None), ("FAILED", "Process exited with code 3\nValueError: x")])
def test_cancel_finished_run_is_409_and_keeps_status(dash_client, dash_make_run, status, tail):
    dash_make_run("done", status=status, exit_code=0 if status == "COMPLETE" else 3, error_tail=tail)
    before = rm.get_run("done")
    resp = dash_client.delete("/api/runs/done")
    assert resp.status_code == 409
    assert resp.json()["status"] == status and status in resp.json()["detail"]
    assert rm.get_run("done") == before  # nothing rewritten (status, error_tail, ended_at)


def test_cancel_orphaned_running_record_is_409(dash_client, dash_make_run):
    """RUNNING in the DB but no process in this API (e.g. launched by another server)."""
    dash_make_run("orphan", status="RUNNING")
    resp = dash_client.delete("/api/runs/orphan")
    assert resp.status_code == 409 and resp.json()["status"] == "RUNNING"
    assert rm.get_run("orphan")["status"] == "RUNNING"


def test_cancel_after_process_exit_but_before_status_update_is_409(dash_db, dash_make_run, monkeypatch):
    """The process was reaped (returncode set) but launch_run has not written COMPLETE yet."""
    dash_make_run("racing", status="RUNNING")
    killed = []
    monkeypatch.setattr(rm.os, "kill", lambda *a: killed.append(a))
    monkeypatch.setattr(rm.os, "killpg", lambda *a: killed.append(a))
    rm._processes["racing"] = SimpleNamespace(pid=999999, returncode=0)
    try:
        assert rm.cancel_run("racing") is False
    finally:
        rm._processes.pop("racing", None)
    assert killed == []
    assert rm.get_run("racing")["status"] == "RUNNING"


def test_cancel_live_run_via_api(dash_client, dash_db, tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "sys", SimpleNamespace(executable=_fake_python(tmp_path, "exec sleep 30\n")))
    cfg = _write_config(tmp_path, "live1")
    rm.insert_run("live1", cfg.read_text())

    async def scenario():
        task = asyncio.create_task(rm.launch_run("live1", str(cfg), REPO))
        while not rm.is_live("live1"):
            await asyncio.sleep(0.02)
        resp = await asyncio.to_thread(dash_client.delete, "/api/runs/live1")
        await asyncio.wait_for(task, 20)
        return resp

    resp = asyncio.run(scenario())
    assert resp.status_code == 200 and resp.json()["status"] == "FAILED"
    run = rm.get_run("live1")
    assert run["status"] == "FAILED" and run["error_tail"] == "Cancelled by user"
    # a second DELETE on the now-finished run is a 409, still FAILED / cancelled
    second = dash_client.delete("/api/runs/live1")
    assert second.status_code == 409 and rm.get_run("live1")["error_tail"] == "Cancelled by user"
