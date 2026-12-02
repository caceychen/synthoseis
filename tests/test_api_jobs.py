"""Job manager (api/jobs.py): timeout, cancel, failure, bounded concurrency, cleanup.

Uses tiny ``python -c`` workers instead of the real pipeline so the tests are fast.
"""
from __future__ import annotations

import sys
import time

import pytest

from api import jobs

PY = sys.executable

SLEEP = [PY, "-c", "import time; time.sleep(60)"]
OK = [PY, "-c", "import json,sys; json.dump({'answer': 42}, open(sys.argv[1] + '/result.json', 'w'))", "{job_dir}"]
FAIL = [PY, "-c", "import sys; print('about to fail'); raise RuntimeError('boom from worker')"]


@pytest.fixture()
def mgr():
    m = jobs.JobManager(max_concurrent=2, max_pending=2)
    yield m
    m.shutdown()


def test_success_returns_result_and_cleans_job_dir(mgr):
    job = mgr.submit("t", OK, timeout_s=20)
    job_dir = job.job_dir
    done = mgr.wait(job.job_id, 20)
    assert done.status == jobs.COMPLETE
    assert done.result == {"answer": 42}
    assert done.message is None
    assert not job_dir.exists(), "job temp dir must be removed after completion"


def test_timeout_kills_worker_and_reports_timeout(mgr):
    job = mgr.submit("t", SLEEP, timeout_s=0.5)
    t0 = time.time()
    done = mgr.wait(job.job_id, 20)
    assert done.status == jobs.TIMEOUT
    assert "0.5s timeout" in done.message
    assert done.result is None
    assert time.time() - t0 < 10
    # the worker process is really gone
    assert done._proc.poll() is not None


def test_timeout_kills_child_processes_too(mgr, tmp_path):
    """A worker that spawns a grandchild must not leave it running (process-group kill)."""
    pidfile = tmp_path / "grandchild.pid"
    code = (
        "import subprocess,sys,time;"
        f"p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);"
        f"open({str(pidfile)!r},'w').write(str(p.pid)); time.sleep(60)"
    )
    job = mgr.submit("t", [PY, "-c", code], timeout_s=1.5)
    done = mgr.wait(job.job_id, 20)
    assert done.status == jobs.TIMEOUT
    import os

    pid = int(pidfile.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("grandchild process survived the timeout")


def test_failure_reports_last_error_line_and_log_tail(mgr):
    job = mgr.submit("t", FAIL, timeout_s=20)
    done = mgr.wait(job.job_id, 20)
    assert done.status == jobs.FAILED
    assert done.exit_code == 1
    assert "RuntimeError: boom from worker" in done.message
    assert "about to fail" in done.log_tail


def test_missing_executable_is_failed_not_exception(mgr):
    job = mgr.submit("t", ["/no/such/binary"], timeout_s=5)
    done = mgr.wait(job.job_id, 20)
    assert done.status == jobs.FAILED
    assert "Could not start worker" in done.message


def test_cancel_running_job(mgr):
    job = mgr.submit("t", SLEEP, timeout_s=60)
    for _ in range(100):
        if mgr.get(job.job_id).status == jobs.RUNNING:
            break
        time.sleep(0.05)
    mgr.cancel(job.job_id)
    done = mgr.wait(job.job_id, 20)
    assert done.status == jobs.CANCELLED
    assert "Cancelled" in done.message


def test_cancel_is_idempotent_and_ignores_finished_jobs(mgr):
    job = mgr.submit("t", OK, timeout_s=20)
    mgr.wait(job.job_id, 20)
    assert mgr.cancel(job.job_id).status == jobs.COMPLETE
    assert mgr.cancel("nope") is None


def test_concurrency_is_bounded_and_queue_is_bounded(mgr):
    a = mgr.submit("t", SLEEP, timeout_s=60)
    b = mgr.submit("t", SLEEP, timeout_s=60)
    c = mgr.submit("t", SLEEP, timeout_s=60)  # queued behind a, b
    d = mgr.submit("t", SLEEP, timeout_s=60)  # queued
    for _ in range(100):
        if mgr.get(a.job_id).status == jobs.RUNNING and mgr.get(b.job_id).status == jobs.RUNNING:
            break
        time.sleep(0.05)
    statuses = [mgr.get(j.job_id).status for j in (a, b, c, d)]
    assert statuses == [jobs.RUNNING, jobs.RUNNING, jobs.QUEUED, jobs.QUEUED]
    with pytest.raises(jobs.QueueFull):
        mgr.submit("t", SLEEP, timeout_s=60)

    # cancelling a queued job frees its place without ever starting it
    mgr.cancel(c.job_id)
    done_c = mgr.wait(c.job_id, 10)
    assert done_c.status == jobs.CANCELLED and done_c.started_at is None
    # cancelling a running job lets the queued one start
    mgr.cancel(a.job_id)
    mgr.wait(a.job_id, 10)
    for _ in range(100):
        if mgr.get(d.job_id).status == jobs.RUNNING:
            break
        time.sleep(0.05)
    assert mgr.get(d.job_id).status == jobs.RUNNING


def test_timeout_clock_starts_when_running_not_while_queued():
    m = jobs.JobManager(max_concurrent=1, max_pending=2)
    try:
        first = m.submit("t", [PY, "-c", "import time; time.sleep(1.5)"], timeout_s=30)
        second = m.submit("t", OK, timeout_s=1.0)  # would time out if queue time counted
        assert m.wait(first.job_id, 20).status == jobs.COMPLETE
        assert m.wait(second.job_id, 20).status == jobs.COMPLETE
    finally:
        m.shutdown()


def test_shutdown_kills_running_jobs(mgr):
    job = mgr.submit("t", SLEEP, timeout_s=60)
    for _ in range(100):
        if mgr.get(job.job_id).status == jobs.RUNNING:
            break
        time.sleep(0.05)
    mgr.shutdown()
    assert mgr.wait(job.job_id, 10).status == jobs.CANCELLED
    with pytest.raises(RuntimeError):
        mgr.submit("t", OK, timeout_s=5)


def test_finished_jobs_are_evicted_by_count():
    m = jobs.JobManager(max_concurrent=2, max_pending=5, max_finished=2)
    try:
        ids = []
        for _ in range(4):
            j = m.submit("t", OK, timeout_s=20)
            m.wait(j.job_id, 20)
            ids.append(j.job_id)
        m.submit("t", OK, timeout_s=20)  # triggers eviction
        kept = [i for i in ids if m.get(i) is not None]
        assert len(kept) <= 2
        assert ids[-1] in kept
    finally:
        m.shutdown()


def test_to_dict_shape(mgr):
    job = mgr.submit("t", OK, timeout_s=20, meta={"seed": 5})
    done = mgr.wait(job.job_id, 20)
    d = done.to_dict(include_result=True)
    assert {"job_id", "kind", "status", "message", "timeout_s", "elapsed_s", "exit_code", "log_tail", "meta", "result"} <= set(d)
    assert d["meta"] == {"seed": 5}
    assert "result" not in done.to_dict()


def test_unexpected_runner_error_fails_the_job_and_frees_the_slot(monkeypatch):
    """Regression: a non-OSError in _execute left the job RUNNING, leaking its queue slot."""
    m = jobs.JobManager(max_concurrent=1, max_pending=0)
    try:
        def broken(*a, **kw):
            raise TypeError("bad argv")

        monkeypatch.setattr(jobs.subprocess, "Popen", broken)
        first = m.wait(m.submit("t", OK, timeout_s=20).job_id, 10)
        assert first.status == jobs.FAILED
        assert first.message == "Job runner error: TypeError: bad argv"
        assert not first.job_dir.exists()
        monkeypatch.undo()
        # the only slot is free again (submit would raise QueueFull if it had leaked)
        second = m.wait(m.submit("t", OK, timeout_s=20).job_id, 20)
        assert second.status == jobs.COMPLETE
    finally:
        m.shutdown()


def test_error_after_start_kills_the_worker(monkeypatch, mgr):
    monkeypatch.setattr(jobs, "_POLL_S", "not-a-number")  # proc.wait(timeout=...) raises TypeError
    job = mgr.submit("t", SLEEP, timeout_s=20)
    done = mgr.wait(job.job_id, 20)
    assert done.status == jobs.FAILED and "TypeError" in done.message
    assert done._proc.poll() is not None


def test_kill_group_skips_a_reaped_process(monkeypatch):
    import subprocess

    proc = subprocess.Popen([PY, "-c", "pass"], start_new_session=True)
    proc.wait()
    calls = []
    monkeypatch.setattr(jobs.os, "killpg", lambda *a: calls.append(a))
    jobs._kill_group(proc)
    assert calls == []
