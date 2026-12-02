"""Run manifests for dashboard-launched runs (GET /api/runs/{id}/manifest, GET /api/manifest).

``runs.output_folder`` holds the ``seismic__<stamp>_<id>`` run folder itself (that is what the run
manager records), but ``generate_manifest`` scans a *project* folder for ``seismic__*`` children.
Passing it the run folder therefore returned ``[]`` -- "Open in viewer" on the Runs page said
"Run not found" and the lifecycle smoke test got an empty manifest.
"""
from __future__ import annotations

import json
from urllib.parse import quote

from tests.test_api_review import make_output


def _folders(entries):
    return sorted(e["folder"] for e in entries)


def test_run_manifest_for_a_run_folder_lists_that_run_only(dash_client, dash_make_run, tmp_path):
    proj = tmp_path / "proj"
    a = make_output(proj, "run-a")
    b = make_output(proj, "run-b")
    dash_make_run("run-a", output_folder=str(a))
    dash_make_run("run-b", output_folder=str(b))

    r = dash_client.get("/api/runs/run-a/manifest")
    assert r.status_code == 200
    assert _folders(r.json()) == [a.name]
    assert r.json()[0]["run_id"] == "run-a"
    assert r.json()[0]["volumes"], "entry should list the run's arrays"


def test_run_manifest_is_not_hidden_by_a_stale_project_manifest(dash_client, dash_make_run, tmp_path):
    """generate_manifest(overwrite=False) would serve an old manifest.json that predates the run."""
    proj = tmp_path / "proj"
    a = make_output(proj, "run-a")
    proj.joinpath("manifest.json").write_text("[]")
    dash_make_run("run-a", output_folder=str(a))
    assert _folders(dash_client.get("/api/runs/run-a/manifest").json()) == [a.name]


def test_run_manifest_does_not_write_into_the_run_folder(dash_client, dash_make_run, tmp_path):
    a = make_output(tmp_path / "proj", "run-a")
    dash_make_run("run-a", output_folder=str(a))
    dash_client.get("/api/runs/run-a/manifest")
    assert not (a / "manifest.json").exists()


def test_run_manifest_with_project_folder_output_still_lists_all_runs(dash_client, dash_make_run, tmp_path):
    """Legacy rows whose output_folder is the project folder keep their old behaviour."""
    proj = tmp_path / "proj"
    a, b = make_output(proj, "run-a"), make_output(proj, "run-b")
    dash_make_run("run-a", output_folder=str(proj))
    assert _folders(dash_client.get("/api/runs/run-a/manifest").json()) == sorted([a.name, b.name])


def test_combined_manifest_without_project_folder_uses_the_db_runs(dash_client, dash_make_run, tmp_path):
    proj, other = tmp_path / "proj", tmp_path / "other"
    a, b = make_output(proj, "run-a"), make_output(proj, "run-b")
    make_output(proj, "not-in-db")  # sibling that was not launched from the dashboard
    c = make_output(other, "run-c")
    dash_make_run("run-a", output_folder=str(a))
    dash_make_run("run-b", output_folder=str(b))
    dash_make_run("run-c", output_folder=str(c))
    dash_make_run("run-failed", status="FAILED", output_folder=str(make_output(proj, "run-failed")))

    r = dash_client.get("/api/manifest")
    assert r.status_code == 200
    assert _folders(r.json()) == sorted([a.name, b.name, c.name])


def test_combined_manifest_unlocks_the_run_folders_for_the_viewer(dash_client, dash_make_run, tmp_path):
    a = make_output(tmp_path / "proj", "run-a")
    dash_make_run("run-a", output_folder=str(a))
    entries = dash_client.get("/api/manifest").json()
    assert entries
    vol = entries[0]["volumes"][0]
    url = "/api/zarr" + quote(str(a / vol["store_path"] / "zarr.json"))
    assert dash_client.get(url).status_code == 200
    assert json.loads(dash_client.get(url).text)  # a real zarr.json document
