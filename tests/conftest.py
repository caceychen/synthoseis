"""Shared fixtures for the dashboard-review API tests (``tests/test_api_*``).

Fixture names are prefixed ``dash_`` so they cannot shadow the per-file ``client`` /
``test_db`` fixtures of the older API tests.
"""
from __future__ import annotations

import json

import pytest

DASH_VALID_CONFIG = {
    "project": "example",
    "project_folder": "/tmp/synthoseis_test",
    "work_folder": "/tmp",
    "cube_shape": [300, 300, 1250],
    "incident_angles": [7, 15, 24],
    "digi": 4,
    "infill_factor": 10,
    "initial_layer_stdev": [7.0, 25.0],
    "thickness_min": 2,
    "thickness_max": 12,
    "seabed_min_depth": [20, 50],
    "signal_to_noise_ratio_db": [7.5, 12.5, 17.5],
    "bandwidth_low": [3.0, 6.0],
    "bandwidth_high": [20.0, 35.0],
    "bandwidth_ord": 4,
    "dip_factor_max": 2.0,
    "min_number_faults": 1,
    "max_number_faults": 6,
    "pad_samples": 10,
    "max_column_height": [150.0, 150.0],
    "closure_types": ["simple", "faulted", "onlap"],
    "min_closure_voxels_simple": 500,
    "min_closure_voxels_faulted": 2500,
    "min_closure_voxels_onlap": 500,
    "sand_layer_thickness": 2,
    "sand_layer_fraction": {"min": 0.05, "max": 0.25},
}


@pytest.fixture()
def dash_valid_config(tmp_path):
    return {**DASH_VALID_CONFIG, "project_folder": str(tmp_path / "proj"), "work_folder": str(tmp_path)}


@pytest.fixture()
def dash_db(tmp_path, monkeypatch):
    """Isolated SQLite run database."""
    import api.run_manager as rm
    from api import zarr_access

    zarr_access.reset()  # /api/zarr allow-list is derived from the (per-test) DB
    path = tmp_path / "runs_test.db"
    monkeypatch.setattr(rm, "DB_PATH", path)
    monkeypatch.setattr(rm, "mark_orphans_failed", lambda: None)
    rm.init_db()
    rm._processes.clear()
    rm._live_logs.clear()
    return path


@pytest.fixture()
def dash_client(dash_db):
    from fastapi.testclient import TestClient

    from api import jobs
    from api.main import app

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c
    jobs.set_manager(None)


@pytest.fixture()
def dash_jobs():
    """A small, fast job manager installed as the process-wide one."""
    from api import jobs

    mgr = jobs.JobManager(max_concurrent=2, max_pending=2)
    jobs.set_manager(mgr)
    yield mgr
    jobs.set_manager(None)


@pytest.fixture()
def dash_make_run(dash_db):
    """Insert a run record (optionally with output folder / status / config)."""
    import api.run_manager as rm

    def make(run_id, config=None, status="COMPLETE", output_folder=None, error_tail=None, exit_code=None):
        rm.insert_run(run_id, json.dumps({**(config or {}), "run_id": run_id}))
        rm._update_status(run_id, status, output_folder=output_folder, exit_code=exit_code, error_tail=error_tail)
        return rm.get_run(run_id)

    return make
