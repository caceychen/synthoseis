"""
Reproducibility test: two build_model() calls with seed=42, test_mode=50
must produce identical faulted_depth_maps arrays.

This test is RED until SeedSequence-based seeding lands in Phase 1.
"""
import json
import pathlib
import tempfile
import numpy as np
import pytest


def _run_model(tmp_path, run_index: int, seed: int = 42, test_mode: int = 50):
    """Run a single model build and return the faulted_depth_maps array."""
    config = {
        "project": "repro_test",
        "project_folder": str(tmp_path / f"project_{run_index}"),
        "work_folder": str(tmp_path),
        "cube_shape": [50, 50, 500],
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
        "dip_factor_max": 2,
        "min_number_faults": 1,
        "max_number_faults": 6,
        "pad_samples": 10,
        "max_column_height": [150.0, 150.0],
        "closure_types": ["simple"],
        "min_closure_voxels_simple": 500,
        "min_closure_voxels_faulted": 2500,
        "min_closure_voxels_onlap": 500,
        "sand_layer_thickness": 2,
        "sand_layer_fraction": {"min": 0.05, "max": 0.25},
        "extra_qc_plots": False,
        "verbose": False,
        "partial_voxels": True,
        "variable_shale_ng": False,
        "basin_floor_fans": False,
        "include_channels": False,
        "include_salt": False,
        "broadband_qc_volume": False,
        "model_qc_volumes": False,
        "model_store_in_memory": True,
        "cleanup_intermediates": False,
    }
    config_path = tmp_path / f"config_{run_index}.json"
    config_path.write_text(json.dumps(config))

    from datagenerator.Parameters import Parameters
    p = Parameters(str(config_path), test_mode=test_mode)
    p.setup_model(seed=seed)
    p.setup_model_store(in_memory=True)

    from datagenerator.Horizons import build_unfaulted_depth_maps
    depth_maps, onlap_list, fan_list, fan_thicknesses = build_unfaulted_depth_maps(p)
    return depth_maps


def test_reproducibility_seed42(tmp_path):
    """Two runs with seed=42 must yield bit-identical faulted_depth_maps."""
    maps_a = _run_model(tmp_path, run_index=0, seed=42)
    maps_b = _run_model(tmp_path, run_index=1, seed=42)
    np.testing.assert_array_equal(
        maps_a,
        maps_b,
        err_msg="faulted_depth_maps differ between two seed=42 runs",
    )


def test_different_seeds_differ(tmp_path):
    """Two runs with different seeds should produce different depth maps."""
    maps_a = _run_model(tmp_path, run_index=2, seed=42)
    maps_b = _run_model(tmp_path, run_index=3, seed=99)
    assert not np.array_equal(maps_a, maps_b), (
        "Expected different seeds to produce different depth_maps"
    )


# ---------------------------------------------------------------------------
# BL-3: seed + provenance in output metadata; global-RNG seeding (opt-in)
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402
import os  # noqa: E402
from types import SimpleNamespace  # noqa: E402


def _base_config(tmp_path, **overrides):
    cfg = {
        "project": "example",
        "project_folder": str(tmp_path / "project"),
        "work_folder": str(tmp_path),
        "cube_shape": [50, 50, 500],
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
        "dip_factor_max": 2,
        "min_number_faults": 1,
        "max_number_faults": 6,
        "pad_samples": 10,
        "max_column_height": [150.0, 150.0],
        "closure_types": ["simple"],
        "min_closure_voxels_simple": 200,
        "min_closure_voxels_faulted": 500,
        "min_closure_voxels_onlap": 200,
        "sand_layer_thickness": 2,
        "sand_layer_fraction": {"min": 0.05, "max": 0.25},
        "extra_qc_plots": False,
        "verbose": False,
        "partial_voxels": True,
        "variable_shale_ng": False,
        "basin_floor_fans": False,
        "include_channels": False,
        "include_salt": False,
        "broadband_qc_volume": False,
        "model_qc_volumes": False,
        "model_store_in_memory": True,
        "cleanup_intermediates": True,
    }
    cfg.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return str(path)


def _file_hashes(store_dir, skip=("zarr.json", ".zattrs", ".zmetadata", ".zgroup")):
    """sha256 of every chunk/array file in a store (group metadata excluded)."""
    out = {}
    for root, _, files in os.walk(store_dir):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), store_dir)
            if rel in skip:  # root group metadata only (where attrs live)
                continue
            with open(os.path.join(root, f), "rb") as fh:
                out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def test_stamp_run_metadata_writes_attrs_without_touching_array_data(tmp_path):
    import xarray as xr
    from datagenerator.output_writer import (
        RUN_METADATA_KEY,
        read_volume_from_zarr,
        stamp_run_metadata,
        write_volume_to_zarr,
    )

    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 7, 8)).astype("float32")
    p1 = str(tmp_path / "out" / "a.zarr")
    p2 = str(tmp_path / "out" / "sub" / "b.zarr")
    os.makedirs(os.path.dirname(p2))
    write_volume_to_zarr(a, p1, name="amplitude", attrs={"angle_deg": 7})
    write_volume_to_zarr(a * 2, p2, name="data")
    (tmp_path / "out" / "notes.txt").write_text("not a store")

    before = {p: _file_hashes(p) for p in (p1, p2)}
    meta = {"seed": 42, "seed_entropy": "42"}
    stamped = stamp_run_metadata(str(tmp_path / "out"), meta)

    assert sorted(stamped) == sorted([p1, p2])
    for p in (p1, p2):
        assert _file_hashes(p) == before[p]  # chunk files byte-identical
        assert xr.open_zarr(p).attrs[RUN_METADATA_KEY] == meta
    # pre-existing (variable-level) attrs survive and array values are unchanged
    assert xr.open_zarr(p1)["amplitude"].attrs["angle_deg"] == 7
    np.testing.assert_array_equal(read_volume_from_zarr(p1, "amplitude"), a)
    np.testing.assert_array_equal(read_volume_from_zarr(p2, "data"), a * 2)


def test_stamp_run_metadata_failure_is_a_warning_not_an_error(tmp_path):
    from datagenerator.output_writer import stamp_run_metadata

    bad = tmp_path / "out" / "broken.zarr"
    bad.mkdir(parents=True)  # a directory that is not a zarr store
    with pytest.warns(UserWarning, match="could not write run metadata"):
        stamped = stamp_run_metadata(str(tmp_path / "out"), {"seed": 1})
    assert stamped == []


def test_build_run_metadata_contents_and_determinism():
    from datagenerator.output_writer import build_run_metadata

    big = 2**100 + 12345  # SeedSequence entropy for random runs can exceed 2**53
    cfg = SimpleNamespace(
        effective_seed=big,
        test_mode=None,
        parameters_json={"cube_shape": [50, 50, 500], "x": (1, 2)},
        seed_global_numpy_rng=True,
        fault_count_from_config=False,
    )
    args = {"seed": None, "rpm_factors": {"a": np.float64(1.5)}, "config_file": "c.json"}
    m1 = build_run_metadata(cfg, args)
    m2 = build_run_metadata(cfg, args)
    assert m1 == m2  # no timestamps
    json.dumps(m1)  # JSON-serialisable
    assert m1["seed"] is None and m1["seed_source"] == "random"
    assert m1["seed_entropy"] == str(big)  # exact, not rounded to a float
    assert m1["config"] == {"cube_shape": [50, 50, 500], "x": [1, 2]}
    assert m1["run_args"]["rpm_factors"] == {"a": 1.5}
    assert m1["seed_global_numpy_rng"] is True and m1["fault_count_from_config"] is False
    assert {"synthoseis", "git_sha", "python", "numpy", "xarray", "zarr"} <= set(m1["versions"])

    cfg.test_mode = 50
    assert build_run_metadata(cfg, {})["seed_source"] == "test_mode"
    assert build_run_metadata(cfg, {"seed": 7})["seed_source"] == "argument"


def test_default_setup_model_leaves_global_numpy_rng_untouched(tmp_path):
    """Default behaviour is unchanged: setup_model never touches np.random's state."""
    from datagenerator.Parameters import Parameters

    np.random.seed(123)
    before = np.random.get_state()
    p = Parameters(_base_config(tmp_path), test_mode=50)
    p.setup_model(seed=5)
    after = np.random.get_state()
    assert p.seed_global_numpy_rng is False
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_flag_seeds_global_numpy_rng_and_keeps_child_streams(tmp_path):
    from datagenerator.Parameters import Parameters

    def draws(seed, flag):
        p = Parameters(_base_config(tmp_path, seed_global_numpy_rng=flag), test_mode=50)
        p.setup_model(seed=seed)
        return np.random.rand(3), p.rng.random(3), p.fault_param

    # global stream reproducible for a seed, different across seeds
    g1, _, _ = draws(5, True)
    np.random.seed(999)  # scramble in between
    g2, _, _ = draws(5, True)
    g3, _, _ = draws(6, True)
    np.testing.assert_array_equal(g1, g2)
    assert not np.array_equal(g1, g3)
    # ... and turning the flag on does not move any spawned child stream
    _, rng_on, faults_on = draws(5, True)
    _, rng_off, faults_off = draws(5, False)
    np.testing.assert_array_equal(rng_on, rng_off)
    assert faults_on == faults_off


def test_flag_must_be_boolean(tmp_path):
    from datagenerator.Parameters import Parameters

    p = Parameters(_base_config(tmp_path, seed_global_numpy_rng="yes"), test_mode=50)
    with pytest.raises(ValueError, match="seed_global_numpy_rng must be true or false"):
        p.setup_model(seed=1)


def test_normalize_seismic_needs_global_seed_to_be_reproducible():
    """Documents the gap the flag closes: normalisation draws from np.random."""
    from datagenerator.histogram_equalizer import normalize_seismic

    data = np.random.default_rng(1).normal(size=(4, 20, 20, 60)).astype("float32")

    def run(seed=None):
        if seed is not None:
            np.random.seed(seed)
        return normalize_seismic(data.copy())

    np.testing.assert_array_equal(run(11), run(11))  # seeded -> identical
    assert not np.array_equal(run(), run())  # unseeded -> differs (legacy default)


def _all_array_hashes(work_dir):
    import zarr

    out = {}
    for root, dirs, _ in os.walk(work_dir):
        for d in list(dirs):
            if d.endswith(".zarr"):
                dirs.remove(d)
                path = os.path.join(root, d)
                group = zarr.open_group(path, mode="r")
                for name, arr in group.arrays():
                    key = os.path.relpath(path, work_dir).rsplit("_", 2)[0] + "/" + name
                    out[key] = hashlib.sha256(np.ascontiguousarray(arr[:]).tobytes()).hexdigest()
    return out


@pytest.mark.slow
def test_full_pipeline_same_seed_is_byte_identical_with_global_seed_flag(tmp_path):
    """End to end: with seed_global_numpy_rng every output array is byte-identical
    for the same seed, and every store carries the seed in its attrs."""
    import xarray as xr
    from main import build_model
    from datagenerator.output_writer import RUN_METADATA_KEY

    factors = dict(layershiftsamples=60, RPshiftsamples=10, shalerho_factor=1.0,
                   shalevp_factor=1.0, shalevs_factor=1.0, sandrho_factor=1.0,
                   sandvp_factor=1.0, sandvs_factor=1.0, nearfactor=1.0,
                   midfactor=1.0, farfactor=1.0)
    hashes, metas = [], []
    for i in range(2):
        run_dir = tmp_path / f"run{i}"
        run_dir.mkdir()
        cfg = _base_config(run_dir, seed_global_numpy_rng=True)
        work = build_model(cfg, f"r{i}", test_mode=None, rpm_factors=factors, seed=7)
        hashes.append(_all_array_hashes(work))
        stores = [os.path.join(r, d) for r, ds, _ in os.walk(work) for d in ds if d.endswith(".zarr")]
        assert stores
        for s in stores:
            metas.append(xr.open_zarr(s).attrs[RUN_METADATA_KEY])
    assert hashes[0] and hashes[0].keys() == hashes[1].keys()
    differing = [k for k in hashes[0] if hashes[0][k] != hashes[1][k]]
    assert not differing, differing
    assert all(m["seed"] == 7 and m["seed_entropy"] == "7" and m["seed_source"] == "argument" for m in metas)
    assert all(m["seed_global_numpy_rng"] is True for m in metas)
