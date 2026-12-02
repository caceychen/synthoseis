"""GET /api/zarr/{path} serves only files inside run output folders.

Regression for an arbitrary host-file read (``/api/zarr/etc/passwd``); also checks that
everything the dashboard links to (summary array URLs, QC plots, Viewer manifest runs)
is still served.
"""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

import pytest

from tests.test_api_review import make_output


def _url(path: Path | str) -> str:
    return "/api/zarr" + quote(str(path))


@pytest.fixture()
def project(tmp_path):
    return tmp_path / "proj"


@pytest.fixture()
def run_dir(dash_make_run, dash_valid_config, project):
    out = make_output(project, "run-a")
    dash_make_run("run-a", config={**dash_valid_config, "project_folder": str(project)}, output_folder=str(out))
    return out


def test_summary_array_and_qc_urls_are_served(dash_client, run_dir):
    s = dash_client.get("/api/runs/run-a/summary").json()
    arrays, qc = s["output"]["arrays"], s["output"]["qc_plots"]
    assert arrays and {q["type"] for q in qc} == {"png", "html"}
    for a in arrays:
        r = dash_client.get(a["url"] + "/zarr.json")
        assert r.status_code == 200, a["url"]
        assert r.json()["zarr_format"] == 3
    for q in qc:
        assert dash_client.get(q["url"]).status_code == 200, q["url"]


def test_chunk_files_are_served(dash_client, run_dir):
    chunk = next(p for p in (run_dir / "geology/faulted_lithology.zarr").rglob("*") if p.is_file() and p.name != "zarr.json")
    r = dash_client.get(_url(chunk))
    assert r.status_code == 200 and r.content == chunk.read_bytes()


@pytest.mark.parametrize("path", ["/etc/passwd", "/etc/hostname", "/proc/self/environ", "//etc/passwd"])
def test_host_files_are_forbidden(dash_client, run_dir, path):
    assert dash_client.get("/api/zarr" + path).status_code == 403


def test_nonexistent_path_outside_roots_is_403_not_404(dash_client, run_dir):
    """No existence oracle outside the allowed folders."""
    assert dash_client.get("/api/zarr/no/such/file").status_code == 403


def test_dot_dot_traversal_is_forbidden(dash_client, run_dir):
    for enc in ("%2e%2e", "%2E%2E", ".%2e"):
        url = _url(run_dir) + f"/{enc}/{enc}/{enc}/{enc}/{enc}/{enc}/{enc}/{enc}/etc/passwd"
        assert dash_client.get(url).status_code == 403, url


def test_dot_dot_that_stays_inside_is_still_refused(dash_client, run_dir):
    assert dash_client.get(_url(run_dir) + "/geology/%2e%2e/qcplot_3D.html").status_code == 403


def test_symlink_escape_is_forbidden(dash_client, run_dir, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    (run_dir / "link.txt").symlink_to(secret)
    (run_dir / "linkdir").symlink_to(tmp_path)
    assert dash_client.get(_url(run_dir / "link.txt")).status_code == 403
    assert dash_client.get(_url(run_dir / "linkdir" / "secret.txt")).status_code == 403


def test_sibling_with_same_prefix_is_forbidden(dash_client, run_dir):
    evil = run_dir.parent / (run_dir.name + "-evil")
    evil.mkdir()
    (evil / "x.txt").write_text("x")
    assert dash_client.get(_url(evil / "x.txt")).status_code == 403


def test_project_files_outside_the_run_folder_are_forbidden(dash_client, run_dir, project):
    (project / "config_run-a.json").write_text("{}")
    assert dash_client.get(_url(project / "config_run-a.json")).status_code == 403


def test_missing_file_or_directory_inside_a_run_is_404(dash_client, run_dir):
    assert dash_client.get(_url(run_dir / "nope.zarr/zarr.json")).status_code == 404
    assert dash_client.get(_url(run_dir / "geology")).status_code == 404


def test_run_recorded_after_the_cache_was_filled_is_served(dash_client, run_dir, dash_make_run, project):
    assert dash_client.get(_url(run_dir / "qcplot_3D.html")).status_code == 200  # fills the cache
    other = make_output(project, "run-b")
    dash_make_run("run-b", output_folder=str(project))  # project root: resolved by exact id match
    assert dash_client.get(_url(other / "qcplot_3D.html")).status_code == 200


def test_run_of_another_id_is_not_unlocked_by_a_suffix_id(dash_client, dash_make_run, project):
    other = make_output(project, "my_test")
    dash_make_run("test", output_folder=str(project))
    assert dash_client.get(_url(other / "qcplot_3D.html")).status_code == 403


def test_data_roots_env_allows_extra_folders(dash_client, run_dir, tmp_path, monkeypatch):
    extra = tmp_path / "shared"
    extra.mkdir()
    (extra / "f.txt").write_text("ok")
    assert dash_client.get(_url(extra / "f.txt")).status_code == 403
    monkeypatch.setenv("SYNTHOSEIS_DATA_ROOTS", os.pathsep.join([str(tmp_path / "nope"), str(extra)]))
    r = dash_client.get(_url(extra / "f.txt"))
    assert r.status_code == 200 and r.text == "ok"


def test_viewer_manifest_scan_unlocks_its_run_folders(dash_client, tmp_path):
    """The Viewer tab opens projects that are not in the run DB via /api/manifest."""
    proj = tmp_path / "external"
    out = make_output(proj, "ext1")
    target = _url(out / "geology/faulted_lithology.zarr/zarr.json")
    assert dash_client.get(target).status_code == 403
    m = dash_client.get("/api/manifest", params={"project_folder": str(proj)})
    assert m.status_code == 200 and m.json()[0]["folder"] == out.name
    assert dash_client.get(target).status_code == 200
    # ...but only the run folders, not the project folder around them
    assert dash_client.get(_url(proj / "manifest.json")).status_code == 403
