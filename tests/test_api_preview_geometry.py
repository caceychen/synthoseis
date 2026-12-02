"""Geometry preview: background job endpoints (POST/GET/DELETE /api/preview/geometry).

Most tests use fake workers (fast); ``test_real_pipeline_*`` run the actual
Horizons+Faults pipeline on a 30x30 cube (~10 s each, run concurrently).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pytest

PY = sys.executable

# Fake workers: argv gets "{job_dir}" substituted by the job manager.
ECHO_SPEC = [
    PY, "-c",
    "import json,sys; d=sys.argv[1]; spec=json.load(open(d+'/spec.json')); json.dump({'echo': spec}, open(d+'/result.json','w'))",
    "{job_dir}",
]
SLEEP = [PY, "-c", "import time; time.sleep(60)", "{job_dir}"]
CRASH = [PY, "-c", "raise IndexError('index 164 is out of bounds for axis 0 with size 120')", "{job_dir}"]


def _use_worker(monkeypatch, argv):
    import api.routes_preview as rp

    monkeypatch.setattr(rp, "GEOMETRY_WORKER_ARGV", argv)


def _poll(client, job_id, until=("complete", "failed", "timeout", "cancelled"), timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/preview/geometry/{job_id}").json()
        if body["status"] in until:
            return body
        time.sleep(0.1)
    raise AssertionError(f"job did not reach {until}: {body}")


def test_post_returns_202_with_job_id_and_seed(dash_client, dash_jobs, monkeypatch):
    _use_worker(monkeypatch, ECHO_SPEC)
    r = dash_client.post("/api/preview/geometry", json={"seed": 7})
    assert r.status_code == 202
    body = r.json()
    assert body["job_id"] and body["kind"] == "geometry_preview"
    assert body["status"] in ("queued", "running", "complete")
    assert body["meta"]["seed"] == 7 and body["timeout_s"] == 180


def test_status_then_result_with_spec_passthrough(dash_client, dash_jobs, monkeypatch):
    _use_worker(monkeypatch, ECHO_SPEC)
    job = dash_client.post("/api/preview/geometry", json={
        "seed": 11, "include_faults": False, "grid_size": 40, "n_samples": 450,
        "geometry": {"max_number_faults": 9, "thickness_max": 20},
    }).json()
    done = _poll(dash_client, job["job_id"])
    assert done["status"] == "complete" and done["message"] is None
    spec = done["result"]["echo"]
    assert spec["seed"] == 11 and spec["include_faults"] is False
    assert spec["grid_size"] == 40 and spec["n_samples"] == 450
    assert spec["geometry"] == {"max_number_faults": 9, "thickness_max": 20}  # only provided keys


def test_seed_is_drawn_and_echoed_when_omitted(dash_client, dash_jobs, monkeypatch):
    _use_worker(monkeypatch, ECHO_SPEC)
    job = dash_client.post("/api/preview/geometry", json={}).json()
    done = _poll(dash_client, job["job_id"])
    assert isinstance(job["meta"]["seed"], int)
    assert done["result"]["echo"]["seed"] == job["meta"]["seed"]


def test_timeout_is_reported_explicitly_not_silently(dash_client, dash_jobs, monkeypatch):
    _use_worker(monkeypatch, SLEEP)
    job = dash_client.post("/api/preview/geometry", json={"seed": 1, "timeout_s": 1}).json()
    done = _poll(dash_client, job["job_id"])
    assert done["status"] == "timeout"
    assert "1s timeout" in done["message"] and "killed" in done["message"]
    assert "result" not in done


def test_worker_failure_surfaces_exception_and_log_tail(dash_client, dash_jobs, monkeypatch):
    _use_worker(monkeypatch, CRASH)
    job = dash_client.post("/api/preview/geometry", json={"seed": 1}).json()
    done = _poll(dash_client, job["job_id"])
    assert done["status"] == "failed"
    assert done["exit_code"] == 1
    assert "IndexError: index 164 is out of bounds" in done["message"]
    assert "Traceback" in done["log_tail"]
    assert "result" not in done


def test_cancel_running_job(dash_client, dash_jobs, monkeypatch):
    _use_worker(monkeypatch, SLEEP)
    job = dash_client.post("/api/preview/geometry", json={"seed": 1}).json()
    _poll(dash_client, job["job_id"], until=("running",))
    r = dash_client.delete(f"/api/preview/geometry/{job['job_id']}")
    assert r.status_code == 200
    done = _poll(dash_client, job["job_id"])
    assert done["status"] == "cancelled"
    # idempotent
    assert dash_client.delete(f"/api/preview/geometry/{job['job_id']}").json()["status"] == "cancelled"


def test_unknown_job_is_404(dash_client, dash_jobs):
    assert dash_client.get("/api/preview/geometry/nope").status_code == 404
    assert dash_client.delete("/api/preview/geometry/nope").status_code == 404


def test_queue_full_returns_429(dash_client, dash_jobs, monkeypatch):
    _use_worker(monkeypatch, SLEEP)
    for _ in range(4):  # 2 running + 2 queued (dash_jobs limits)
        assert dash_client.post("/api/preview/geometry", json={"seed": 1}).status_code == 202
    r = dash_client.post("/api/preview/geometry", json={"seed": 1})
    assert r.status_code == 429
    assert "try again" in r.json()["detail"]


@pytest.mark.parametrize(
    "body, field",
    [
        ({"geometry": {"min_number_faults": 5, "max_number_faults": 2}}, "geometry.max_number_faults"),
        ({"geometry": {"thickness_min": 9, "thickness_max": 9}}, "geometry.thickness_max"),
        ({"geometry": {"digi": 20}}, "geometry.digi"),
        ({"geometry": {"seabed_min_depth": [50, 20]}}, "geometry.seabed_min_depth.1"),
        ({"geometry": {"sand_layer_fraction": {"min": 0.5, "max": 0.1}}}, "geometry.sand_layer_fraction.max"),
        ({"geometry": {"nonsense": 1}}, "geometry.nonsense"),
        ({"grid_size": 10}, "grid_size"),
        ({"grid_size": 500}, "grid_size"),
        ({"n_samples": 50}, "n_samples"),
        ({"timeout_s": 0}, "timeout_s"),
        ({"seed": -1}, "seed"),
    ],
)
def test_geometry_request_validation(dash_client, dash_jobs, body, field):
    r = dash_client.post("/api/preview/geometry", json=body)
    assert r.status_code == 422, r.text
    assert field in r.json()["fields"], r.json()["fields"]
    assert dash_jobs.list_jobs() == [], "no job may be started for an invalid request"


# --------------------------------------------------------------------------- #
# Real pipeline (tiny cube)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def real_results():
    """Run four real previews (faults on, faults off x2, faults that miss the grid) concurrently."""
    from fastapi.testclient import TestClient

    from api import jobs
    from api.main import app

    jobs.set_manager(jobs.JobManager(max_concurrent=4, max_pending=0, cwd=jobs.Path(__file__).parent.parent))
    try:
        with TestClient(app) as c:
            ids = {}
            for name, extra in (("faults", {}), ("off_a", {"include_faults": False}), ("off_b", {"include_faults": False}),
                                ("miss", {"seed": 5})):
                r = c.post("/api/preview/geometry", json={"seed": 1, "grid_size": 30, "n_samples": 500, "timeout_s": 240, **extra})
                assert r.status_code == 202, r.text
                ids[name] = r.json()["job_id"]
            yield {name: _poll(c, jid, timeout=240) for name, jid in ids.items()}
    finally:
        jobs.set_manager(None)


def test_real_pipeline_with_faults(real_results):
    done = real_results["faults"]
    assert done["status"] == "complete", done.get("message") or done.get("log_tail")
    res = done["result"]
    sec = res["section"]
    assert res["grid"] == {"n_inline": 30, "n_crossline": 30, "n_time": 500}  # square grid
    assert len(sec["x"]) == 30
    n_h = res["summary"]["n_horizons"]
    assert len(sec["horizons_ms"]) == n_h and all(len(h) == 30 for h in sec["horizons_ms"])
    assert len(sec["layer_facies"]) == n_h - 1
    assert res["summary"]["n_faults"] >= 1
    assert res["summary"]["fault_voxels_in_cube"] > 0 and res["warnings"] == []
    f = sec["faults"]
    assert len(f["inline"]) == len(f["time_ms"]) == res["summary"]["fault_points_in_section"] > 0
    # overlay clipping: no fault point above the shallowest horizon or below the deepest
    h = np.array(sec["horizons_ms"])
    assert min(f["time_ms"]) >= h.min() - 1e-6 and max(f["time_ms"]) <= h.max() + 1e-6
    # horizons are ordered shallow -> deep on every trace (faulted section stays sane)
    assert np.all(np.diff(h, axis=0) >= -1e-3)


def test_real_pipeline_faults_off_keeps_geometry_and_is_reproducible(real_results):
    a, b = real_results["off_a"], real_results["off_b"]
    assert a["status"] == b["status"] == "complete", (a.get("message"), b.get("message"))
    ha = np.array(a["result"]["section"]["horizons_ms"])
    hb = np.array(b["result"]["section"]["horizons_ms"])
    np.testing.assert_array_equal(ha, hb)  # same seed => identical section
    assert a["result"]["summary"]["n_faults"] == 0 and a["result"]["section"]["faults"]["inline"] == []
    assert a["result"]["warnings"] == []
    # identity displacement: horizons keep their structure instead of collapsing flat
    assert np.ptp(ha[ha.shape[0] // 2]) > 10  # ms of relief along a mid-stack horizon
    assert len({round(float(v), 1) for v in ha[ha.shape[0] // 2]}) > 5


def test_real_pipeline_warns_when_faults_miss_the_preview_cube(real_results):
    """Seed 5 draws 7 relay-ramp faults on a 30x30 grid, none of which intersect it."""
    done = real_results["miss"]
    assert done["status"] == "complete", done.get("message") or done.get("log_tail")
    res = done["result"]
    assert res["summary"]["n_faults"] > 0 and res["summary"]["fault_voxels_in_cube"] == 0
    assert any("none intersect" in w and "grid_size" in w for w in res["warnings"])
