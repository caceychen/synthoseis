"""Review endpoints: run summary, compare, parameter export, click-to-inspect.

Runs are synthetic but use the real on-disk layout: tiny zarr v3 stores written with the
pipeline's own ``write_volume_to_zarr`` inside ``seismic__<MMDD_HHMM>_<run_id>/``.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from datagenerator.output_writer import write_volume_to_zarr

STAMP = "1201_2115"
DIMS = ("inline", "crossline", "time")
SHAPE = (6, 5, 8)


def _cube(offset: float, shape=SHAPE) -> np.ndarray:
    il, xl, t = np.indices(shape)
    return (offset + il * 100 + xl * 10 + t).astype("float32")


def make_output(project: Path, run_id: str, *, shape=SHAPE, seed_attr=None, params=None, qc=True) -> Path:
    """Create ``project/seismic__<stamp>_<run_id>/`` with a representative set of stores."""
    run_dir = project / f"seismic__{STAMP}_{run_id}"
    (run_dir / "geology").mkdir(parents=True)
    (run_dir / "seismic").mkdir()
    (run_dir / "closures").mkdir()
    (run_dir / "horizons").mkdir()
    attrs_seed = {"seed": seed_attr} if seed_attr is not None else None

    write_volume_to_zarr(_cube(0.5, shape), str(run_dir / "geology/faulted_lithology.zarr"), name="lithology", dims=DIMS, attrs=attrs_seed)
    write_volume_to_zarr(_cube(1000, shape), str(run_dir / "geology/geologic_age.zarr"), name="age", dims=DIMS)
    write_volume_to_zarr(np.zeros((shape[0], shape[1], 4), "float32"), str(run_dir / "horizons/depth_maps.zarr"), name="depth", dims=("inline", "crossline", "horizon"))
    write_volume_to_zarr(_cube(2000, shape), str(run_dir / f"seismic/qc_volume_vp_{STAMP}.zarr"), name="data", dims=DIMS)
    # seismic has one sample fewer than the geology cube (reflectivity), as in real runs
    amp_shape = (shape[0], shape[1], shape[2] - 1)
    write_volume_to_zarr(_cube(7, amp_shape), str(run_dir / f"seismic/seismicCubes_cumsum__7_degrees_{STAMP}.zarr"),
                         name="amplitude", dims=DIMS, attrs={"angle_deg": 7, "sample_rate_ms": 4})
    write_volume_to_zarr((_cube(0, shape) % 2).astype("uint8"), str(run_dir / f"fault_segments_{STAMP}.zarr"), name="data", dims=DIMS)
    write_volume_to_zarr((_cube(0, shape) % 3).astype("uint8"), str(run_dir / f"trap_label_{STAMP}.zarr"), name="data", dims=DIMS)
    write_volume_to_zarr(np.ones(shape, "uint8"), str(run_dir / "closures/gas.zarr"), name="label", dims=DIMS)
    if qc:
        (run_dir / "QC_plot__AfterFaulting_lithology.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (run_dir / "qcplot_3D.html").write_text("<html></html>")

    p = {"number_faults": "4", "fault_mode": "horst_and_graben", "sn_db": "13.5", "sha": "abc123",
         "cube_shape": "(6, 5, 8)", **(params or {})}
    conn = sqlite3.connect(run_dir / "parameters.db")
    conn.execute(f"CREATE TABLE model_parameters (model_id string primary key, {','.join(p)})")
    conn.execute(f"INSERT INTO model_parameters VALUES ({','.join('?' * (len(p) + 1))})", (run_dir.name, *p.values()))
    conn.commit()
    conn.close()
    return run_dir


@pytest.fixture()
def project(tmp_path):
    return tmp_path / "proj"


@pytest.fixture()
def run_a(dash_make_run, dash_valid_config, project):
    cfg = {**dash_valid_config, "project_folder": str(project), "seed": 111}
    out = make_output(project, "run-a")
    return dash_make_run("run-a", config=cfg, output_folder=str(out))


@pytest.fixture()
def run_b(dash_make_run, dash_valid_config, project):
    cfg = {**dash_valid_config, "project_folder": str(project), "seed": 222, "max_number_faults": 3,
           "sand_layer_fraction": {"min": 0.05, "max": 0.40}}
    out = make_output(project, "run-b", params={"number_faults": "2"})
    return dash_make_run("run-b", config=cfg, output_folder=str(out))


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #

def test_summary_one_page_content(dash_client, run_a):
    r = dash_client.get("/api/runs/run-a/summary")
    assert r.status_code == 200
    s = r.json()
    assert s["status"] == "COMPLETE" and s["error"] is None
    assert s["seed"] == 111 and s["seed_source"] == "run_config"
    assert s["config"]["max_number_faults"] == 6
    kp = {p["key"]: p for p in s["key_parameters"]}
    assert kp["cube_shape"]["value"] == [300, 300, 1250] and "label" in kp["cube_shape"]
    assert s["realised_parameters"]["number_faults"] == 4  # parsed from parameters.db text
    assert s["realised_parameters"]["fault_mode"] == "horst_and_graben"
    assert s["realised_parameters"]["sn_db"] == 13.5

    out = s["output"]
    assert out["exists"] and out["cube_shape"] == list(SHAPE)
    arrays = {a["key"]: a for a in out["arrays"]}
    lith = arrays["geology/faulted_lithology.zarr"]
    assert lith["variable"] == "lithology" and lith["group"] == "Geology"
    assert lith["shape"] == list(SHAPE) and lith["dims"] == list(DIMS) and lith["dtype"] == "float32"
    assert lith["url"].startswith("/api/zarr/") and lith["url"].endswith("faulted_lithology.zarr")
    assert arrays["seismic/seismicCubes_cumsum__7_degrees.zarr"]["attrs"]["angle_deg"] == 7
    assert arrays["fault_segments.zarr"]["group"] == "QC"  # root-level stores are QC, like the manifest
    assert [p["name"] for p in out["qc_plots"]] == ["QC_plot__AfterFaulting_lithology.png", "qcplot_3D.html"]
    assert out["qc_plots"][0]["type"] == "png"
    assert s["unavailable"] == []


def test_summary_urls_resolve_through_zarr_file_server(dash_client, run_a):
    arrays = dash_client.get("/api/runs/run-a/summary").json()["output"]["arrays"]
    url = next(a["url"] for a in arrays if a["key"] == "geology/faulted_lithology.zarr")
    assert dash_client.get(f"{url}/zarr.json").status_code == 200
    png = dash_client.get("/api/runs/run-a/summary").json()["output"]["qc_plots"][0]["url"]
    assert dash_client.get(png).status_code == 200


def test_summary_resolves_run_folder_from_project_root(dash_client, dash_make_run, dash_valid_config, project):
    out = make_output(project, "root1")
    dash_make_run("root1", config=dash_valid_config, output_folder=str(project))  # project root, not run folder
    s = dash_client.get("/api/runs/root1/summary").json()
    assert s["output"]["folder"] == str(out)


def test_seed_from_zarr_attrs_when_config_has_none(dash_client, dash_make_run, dash_valid_config, project):
    out = make_output(project, "attr1", seed_attr=4242)
    dash_make_run("attr1", config=dash_valid_config, output_folder=str(out))
    s = dash_client.get("/api/runs/attr1/summary").json()
    assert s["seed"] == 4242 and s["seed_source"] == "zarr_attrs"


def test_seed_from_parameters_db(dash_client, dash_make_run, dash_valid_config, project):
    out = make_output(project, "pdb1", params={"seed": "99"})
    dash_make_run("pdb1", config=dash_valid_config, output_folder=str(out))
    s = dash_client.get("/api/runs/pdb1/summary").json()
    assert s["seed"] == 99 and s["seed_source"] == "parameters_db"


def test_missing_seed_is_reported_not_invented(dash_client, dash_make_run, dash_valid_config, project):
    out = make_output(project, "noseed")
    dash_make_run("noseed", config=dash_valid_config, output_folder=str(out))
    s = dash_client.get("/api/runs/noseed/summary").json()
    assert s["seed"] is None and s["seed_source"] == "unavailable"
    assert any(u["item"] == "seed" for u in s["unavailable"])


def test_failed_run_summary_shows_error_and_missing_outputs(dash_client, dash_make_run, dash_valid_config):
    dash_make_run("f1", config=dash_valid_config, status="FAILED", exit_code=1,
                  error_tail="Process exited with code 1\nValueError: low >= high")
    s = dash_client.get("/api/runs/f1/summary").json()
    assert s["status"] == "FAILED"
    assert s["error"]["message"] == "Process exited with code 1"
    assert s["error"]["exit_code"] == 1 and "low >= high" in s["error"]["tail"]
    assert s["output"]["exists"] is False and s["output"]["arrays"] == []
    assert any(u["item"] == "outputs" for u in s["unavailable"])


def test_running_run_summary_says_in_progress(dash_client, dash_make_run, dash_valid_config):
    dash_make_run("r1", config=dash_valid_config, status="RUNNING")
    s = dash_client.get("/api/runs/r1/summary").json()
    assert s["status"] == "RUNNING" and s["error"] is None
    assert "in progress" in next(u for u in s["unavailable"] if u["item"] == "outputs")["reason"]


def test_summary_404(dash_client):
    assert dash_client.get("/api/runs/ghost/summary").status_code == 404


# --------------------------------------------------------------------------- #
# Compare
# --------------------------------------------------------------------------- #

def test_compare_parameter_diff(dash_client, run_a, run_b):
    r = dash_client.get("/api/compare", params={"run_a": "run-a", "run_b": "run-b"})
    assert r.status_code == 200
    d = r.json()
    changed = {c["key"]: (c["a"], c["b"]) for c in d["parameter_diff"]["changed"]}
    assert changed["max_number_faults"] == (6, 3)
    assert changed["seed"] == (111, 222)
    assert changed["sand_layer_fraction.max"] == (0.25, 0.40)  # nested dicts are flattened
    assert "sand_layer_fraction.min" not in changed
    assert not any(k in changed for k in ("run_id", "project_folder", "work_folder"))
    assert d["parameter_diff"]["unchanged_count"] > 20
    assert d["parameter_diff"]["only_a"] == [] and d["parameter_diff"]["only_b"] == []
    assert {c["key"]: (c["a"], c["b"]) for c in d["realised_diff"]["changed"]} == {"number_faults": (4, 2)}
    assert d["run_a"]["seed"] == 111 and d["run_b"]["seed"] == 222
    assert d["slice"] is None


def test_compare_lists_common_arrays_with_alignment(dash_client, run_a, run_b):
    d = dash_client.get("/api/compare", params={"run_a": "run-a", "run_b": "run-b"}).json()
    arrays = {a["key"]: a for a in d["arrays"]}
    assert arrays["geology/faulted_lithology.zarr"]["aligned"] is True
    assert arrays["geology/faulted_lithology.zarr"]["shape_a"] == list(SHAPE)


def test_compare_only_in_one_run_keys(dash_client, run_a, dash_make_run, dash_valid_config, project):
    cfg = {**dash_valid_config, "extra_key": 1}
    del cfg["pad_samples"]
    out = make_output(project, "run-c")
    dash_make_run("run-c", config=cfg, output_folder=str(out))
    d = dash_client.get("/api/compare", params={"run_a": "run-a", "run_b": "run-c"}).json()
    assert [x["key"] for x in d["parameter_diff"]["only_a"]] == ["pad_samples", "seed"]
    assert [x["key"] for x in d["parameter_diff"]["only_b"]] == ["extra_key"]


def test_compare_slice_metadata(dash_client, run_a, run_b):
    d = dash_client.get("/api/compare", params={
        "run_a": "run-a", "run_b": "run-b", "array": "geology/faulted_lithology.zarr", "axis": "inline", "index": 2,
    }).json()
    sl = d["slice"]
    assert sl["aligned"] is True and sl["problems"] == []
    assert sl["a"]["available"] and sl["b"]["available"]
    assert sl["a"]["dims"] == list(DIMS) and sl["a"]["shape"] == list(SHAPE)
    assert sl["a"]["url"] != sl["b"]["url"] and sl["a"]["variable"] == "lithology"


def test_compare_slice_misaligned_shapes_and_index_range(dash_client, run_a, dash_make_run, dash_valid_config, project):
    out = make_output(project, "run-small", shape=(4, 5, 8))
    dash_make_run("run-small", config=dash_valid_config, output_folder=str(out))
    params = {"run_a": "run-a", "run_b": "run-small", "array": "geology/geologic_age.zarr", "axis": "inline", "index": 5}
    sl = dash_client.get("/api/compare", params=params).json()["slice"]
    assert sl["aligned"] is False
    assert any("shapes/dims differ" in p for p in sl["problems"])
    assert any("index 5 outside 0..3 for run B" in p for p in sl["problems"])


def test_compare_array_missing_in_one_run(dash_client, run_a, dash_make_run, dash_valid_config, project):
    out = make_output(project, "run-d")
    import shutil

    shutil.rmtree(out / "closures")
    dash_make_run("run-d", config=dash_valid_config, output_folder=str(out))
    sl = dash_client.get("/api/compare", params={"run_a": "run-a", "run_b": "run-d", "array": "closures/gas.zarr"}).json()["slice"]
    assert sl["aligned"] is False and sl["b"]["available"] is False
    assert "no array 'closures/gas.zarr'" in sl["b"]["reason"]


@pytest.mark.parametrize(
    "extra, field",
    [
        ({"array": "does/not/exist.zarr"}, "array"),
        ({"array": "geology/geologic_age.zarr", "axis": "depth", "index": 1}, "axis"),
        ({"array": "geology/geologic_age.zarr", "axis": "inline"}, "index"),
        ({"array": "geology/geologic_age.zarr", "index": 1}, "axis"),
        ({"index": -1}, "index"),
    ],
)
def test_compare_validation(dash_client, run_a, run_b, extra, field):
    r = dash_client.get("/api/compare", params={"run_a": "run-a", "run_b": "run-b", **extra})
    assert r.status_code == 422, r.text
    assert field in r.json()["fields"]


def test_compare_unknown_run_404(dash_client, run_a):
    r = dash_client.get("/api/compare", params={"run_a": "run-a", "run_b": "ghost"})
    assert r.status_code == 404 and "Run B 'ghost'" in r.json()["detail"]


def test_compare_works_for_runs_without_output(dash_client, dash_make_run, dash_valid_config):
    dash_make_run("x1", config=dash_valid_config, status="FAILED")
    dash_make_run("x2", config={**dash_valid_config, "digi": 2}, status="FAILED")
    d = dash_client.get("/api/compare", params={"run_a": "x1", "run_b": "x2"}).json()
    assert [c["key"] for c in d["parameter_diff"]["changed"]] == ["digi"]
    assert d["arrays"] == []


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #

def test_export_parameters_json_download(dash_client, run_a):
    r = dash_client.get("/api/runs/run-a/export/parameters")
    assert r.status_code == 200
    assert r.headers["content-disposition"] == 'attachment; filename="run_run-a_parameters.json"'
    assert r.headers["content-type"].startswith("application/json")
    d = json.loads(r.text)
    assert d["run_id"] == "run-a" and d["seed"] == 111 and d["git_sha"] == "abc123"
    assert d["config"]["run_id"] == "run-a"
    assert "run_id" not in d["launch_config"] and d["launch_config"]["seed"] == 111
    assert d["realised_parameters"]["number_faults"] == 4


def test_exported_launch_config_can_reproduce_the_run(dash_client, run_a, monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    import api.run_manager as rm

    monkeypatch.setattr(rm, "launch_run", AsyncMock())
    launch = dash_client.get("/api/runs/run-a/export/parameters").json()["launch_config"]
    launch["project_folder"] = str(tmp_path / "again")
    resp = dash_client.post("/api/runs", json=launch)
    assert resp.status_code == 200 and resp.json()["seed"] == 111  # same seed carried over


def test_export_404(dash_client):
    assert dash_client.get("/api/runs/ghost/export/parameters").status_code == 404


# --------------------------------------------------------------------------- #
# Click-to-inspect
# --------------------------------------------------------------------------- #

def test_inspect_returns_values_and_lists_unavailable(dash_client, run_a):
    r = dash_client.get("/api/runs/run-a/inspect", params={"i": 3, "j": 2, "k": 5})
    assert r.status_code == 200
    d = r.json()
    assert d["index"] == {"i": 3, "j": 2, "k": 5}
    assert d["axes"] == [{"dim": "inline", "size": 6}, {"dim": "crossline", "size": 5}, {"dim": "time", "size": 8}]
    v = d["values"]
    assert v["lithology"]["value"] == pytest.approx(0.5 + 300 + 20 + 5)
    assert v["lithology"]["array"] == "geology/faulted_lithology.zarr"
    assert v["geologic_age"]["value"] == pytest.approx(1000 + 325)
    assert v["vp"]["value"] == pytest.approx(2000 + 325) and v["vp"]["unit"] == "m/s"
    assert v["fault"]["value"] in (0, 1) and v["fault"]["value"] == (300 + 20 + 5) % 2
    assert v["trap_label"]["value"] == (300 + 20 + 5) % 3
    assert v["gas_closure"]["value"] == 1
    assert v["amplitude_7deg"]["value"] == pytest.approx(7 + 325)
    # nothing is invented for what the run did not write
    unavailable = {u["property"]: u["reason"] for u in d["unavailable"]}
    for name in ("porosity", "vs", "rho", "net_to_gross", "oil_closure", "brine_closure", "sealed_label"):
        assert name in unavailable and "not written" in unavailable[name]
    assert not set(unavailable) & set(v)


def test_inspect_index_outside_a_shorter_array_is_unavailable_not_error(dash_client, run_a):
    d = dash_client.get("/api/runs/run-a/inspect", params={"i": 0, "j": 0, "k": 7}).json()  # amplitude has 7 samples
    assert "lithology" in d["values"] and "amplitude_7deg" not in d["values"]
    reason = next(u["reason"] for u in d["unavailable"] if u["property"] == "amplitude_7deg")
    assert "outside this array's shape" in reason


@pytest.mark.parametrize("params, field", [({"i": 6, "j": 0, "k": 0}, "i"), ({"i": 0, "j": 5, "k": 0}, "j"), ({"i": 0, "j": 0, "k": 8}, "k"), ({"i": -1, "j": 0, "k": 0}, "i")])
def test_inspect_out_of_cube_is_422_on_the_right_field(dash_client, run_a, params, field):
    r = dash_client.get("/api/runs/run-a/inspect", params=params)
    assert r.status_code == 422
    assert field in r.json()["fields"]


def test_inspect_missing_params_422(dash_client, run_a):
    r = dash_client.get("/api/runs/run-a/inspect", params={"i": 1})
    assert r.status_code == 422 and {"j", "k"} <= set(r.json()["fields"])


def test_inspect_run_without_output_is_404(dash_client, dash_make_run, dash_valid_config):
    dash_make_run("nout", config=dash_valid_config, status="FAILED")
    r = dash_client.get("/api/runs/nout/inspect", params={"i": 0, "j": 0, "k": 0})
    assert r.status_code == 404 and "no output folder" in r.json()["detail"]


def test_inspect_unknown_run_404(dash_client):
    assert dash_client.get("/api/runs/ghost/inspect", params={"i": 0, "j": 0, "k": 0}).status_code == 404
