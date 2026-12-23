"""The run manifest (dashboard viewer) lists the opt-in AVA outputs."""
import importlib.util
from pathlib import Path

import numpy as np

from datagenerator.output_writer import write_ava_volumes


def _load_generate_manifest():
    path = Path(__file__).parents[1] / "scripts" / "generate_manifest.py"
    spec = importlib.util.spec_from_file_location("generate_manifest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_includes_ava_stores(tmp_path):
    run_dir = tmp_path / "project" / "seismic__1223_1102_r1"
    run_dir.mkdir(parents=True)
    labels = np.zeros((4, 4, 8), np.uint8)
    labels[1:3, 1:3, 4:6] = 4
    write_ava_volumes(str(run_dir), {"ava_target_observed": (labels, "label", {"description": "test"})})

    gm = _load_generate_manifest()
    manifest = gm.generate_manifest(tmp_path / "project")
    runs = manifest if isinstance(manifest, list) else manifest["runs"]
    vols = [v for run in runs for v in run["volumes"]]
    ava = [v for v in vols if v["group"] == "AVA"]
    assert [v["store_path"] for v in ava] == ["ava/ava_target_observed.zarr"]
    assert ava[0]["variable"] == "label" and ava[0]["shape"] == [4, 4, 8]
