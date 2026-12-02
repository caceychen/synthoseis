"""run_id validation and duplicate handling on POST /api/runs."""
from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock

import pytest

import api.run_manager as rm


@pytest.fixture()
def client(dash_client, monkeypatch):
    monkeypatch.setattr(rm, "launch_run", AsyncMock())
    return dash_client


@pytest.mark.parametrize(
    "run_id",
    ["review_a", "a.b-c_1", "R", "x" * 64, str(uuid.uuid4()), "dashboard_smoke", "1201_2150"],
)
def test_safe_run_ids_are_accepted(client, dash_valid_config, run_id):
    resp = client.post("/api/runs", json={**dash_valid_config, "run_id": run_id})
    assert resp.status_code == 200, resp.text
    assert resp.json()["run_id"] == run_id


def test_omitted_run_id_gets_a_valid_uuid(client, dash_valid_config):
    from api.config import RUN_ID_RE

    rid = client.post("/api/runs", json=dash_valid_config).json()["run_id"]
    assert RUN_ID_RE.fullmatch(rid)


@pytest.mark.parametrize(
    "run_id",
    ["../escape", "a/b", "/abs", "a b", 'a"b', "a\nb", "a\r\nX-Injected: 1", "x" * 65, "", "*", "a[b]", "ü", "a;b", "a\n"],
)
def test_unsafe_run_ids_are_rejected_before_anything_is_written(client, dash_valid_config, run_id):
    resp = client.post("/api/runs", json={**dash_valid_config, "run_id": run_id})
    assert resp.status_code == 422
    assert "run_id" in resp.json()["fields"]
    assert rm.list_runs() == []
    proj = dash_valid_config["project_folder"]
    import os

    assert not os.path.exists(proj) or os.listdir(proj) == []


def test_validate_endpoint_reports_bad_run_id_inline(client, dash_valid_config):
    out = client.post("/api/config/validate", json={**dash_valid_config, "run_id": "my run"}).json()
    assert out["valid"] is False
    assert "letters, digits" in out["errors"]["run_id"]


def test_duplicate_run_id_is_409_and_does_not_overwrite(client, dash_valid_config, tmp_path):
    first = client.post("/api/runs", json={**dash_valid_config, "run_id": "dup", "seed": 1})
    assert first.status_code == 200
    cfg_path = tmp_path / "proj" / "config_dup.json"
    before = cfg_path.read_text()

    second = client.post("/api/runs", json={**dash_valid_config, "run_id": "dup", "seed": 2})
    assert second.status_code == 409
    body = second.json()
    assert "already in use" in body["detail"] and "run_id" in body["fields"]
    assert cfg_path.read_text() == before  # not overwritten
    assert json.loads(rm.get_run("dup")["config_json"])["seed"] == 1
    assert len(rm.list_runs()) == 1


def test_existing_config_file_without_db_row_is_409_and_untouched(client, dash_valid_config, tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "config_old.json").write_text("precious")
    resp = client.post("/api/runs", json={**dash_valid_config, "run_id": "old"})
    assert resp.status_code == 409
    assert (proj / "config_old.json").read_text() == "precious"
    assert rm.get_run("old") is None


def test_insert_race_is_409_not_500(client, dash_valid_config, dash_make_run, tmp_path, monkeypatch):
    """If the id appears between the check and the insert, sqlite's IntegrityError becomes 409."""
    import api.main as main

    dash_make_run("racy", status="RUNNING")
    monkeypatch.setattr(main, "get_run", lambda rid: None)  # the pre-check misses it
    resp = client.post("/api/runs", json={**dash_valid_config, "run_id": "racy"})
    assert resp.status_code == 409
    assert not (tmp_path / "proj" / "config_racy.json").exists()  # cleaned up


def test_export_filename_is_sanitised_for_legacy_ids(dash_client, dash_make_run):
    dash_make_run('old"id\r\nX: y', status="COMPLETE")
    resp = dash_client.get("/api/runs/" + 'old"id%0D%0AX: y'.replace(" ", "%20") + "/export/parameters")
    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == 'attachment; filename="run_old_id__X__y_parameters.json"'


def test_launch_task_is_strongly_referenced_until_done(dash_client, dash_valid_config, monkeypatch):
    """asyncio keeps only weak refs to tasks; api_create_run must hold one until it finishes."""
    import api.main as main

    seen = {}

    async def fake_launch(run_id, *a):
        seen["held"] = any(not t.done() for t in main._launch_tasks)

    monkeypatch.setattr(rm, "launch_run", fake_launch)
    assert dash_client.post("/api/runs", json={**dash_valid_config, "run_id": "held"}).status_code == 200
    import time

    for _ in range(100):
        if "held" in seen and not main._launch_tasks:
            break
        time.sleep(0.02)
    assert seen["held"] is True
    assert main._launch_tasks == set()  # discarded once done
