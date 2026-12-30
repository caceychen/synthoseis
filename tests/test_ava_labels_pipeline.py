"""Pipeline wiring of the opt-in ``ava_labels`` flag.

* the flag is read/validated by Parameters and defaults to false;
* with the flag off ``build_seismic_volumes`` never calls the AVA writer and
  the run metadata is unchanged;
* ``SeismicVolume.write_ava_label_volumes`` writes the documented stores;
* (slow) a full run with the flag on gives byte-identical non-AVA volumes.
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from datagenerator.ava import (
    textbook_ava_class_labels,
    AVA_LABEL_ENCODING,
    build_baseline_ava_semantic_labels,
    measure_ava_volumes,
)
from datagenerator.output_writer import AVA_OUTPUT_DIR, build_run_metadata


def _config(tmp_path, **overrides):
    cfg = {
        "project": "example",
        "project_folder": str(tmp_path / "proj"),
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
        "closure_types": ["simple", "faulted", "onlap"],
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
    path = tmp_path / f"cfg_{len(list(tmp_path.glob('cfg_*.json')))}.json"
    path.write_text(json.dumps(cfg))
    return str(path)


# ---------------------------------------------------------------------------
# Parameters / metadata
# ---------------------------------------------------------------------------

def test_flag_defaults_off_and_reads_true(tmp_path):
    from datagenerator.Parameters import Parameters

    p = Parameters(_config(tmp_path), test_mode=50)
    p.setup_model(seed=3)
    assert p.ava_labels is False
    p2 = Parameters(_config(tmp_path, ava_labels=True), test_mode=50)
    p2.setup_model(seed=3)
    assert p2.ava_labels is True


def test_flag_does_not_move_any_rng_stream(tmp_path):
    from datagenerator.Parameters import Parameters

    def state(flag):
        p = Parameters(_config(tmp_path, ava_labels=flag), test_mode=50)
        p.setup_model(seed=11)
        return p.rng.bit_generator.state, p.fault_param, p.sn_db

    assert state(False) == state(True)


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_flag_must_be_boolean(tmp_path, bad):
    from datagenerator.Parameters import Parameters

    p = Parameters(_config(tmp_path, ava_labels=bad), test_mode=50)
    with pytest.raises(ValueError, match="ava_labels must be true or false"):
        p.setup_model(seed=1)


#: Top-level run-metadata keys of a default (legacy) run.
_DEFAULT_META_KEYS = {
    "schema_version", "seed", "seed_entropy", "seed_source", "seed_global_numpy_rng",
    "fault_count_from_config", "run_args", "config", "versions",
}


def test_run_metadata_only_mentions_flag_when_enabled(tmp_path):
    from datagenerator.Parameters import Parameters

    def meta(**overrides):
        p = Parameters(_config(tmp_path, **overrides), test_mode=50)
        p.setup_model(seed=5)
        return p, build_run_metadata(p, {"seed": 5})

    p_absent, absent = meta()                   # key not in the config at all
    p_off, off = meta(ava_labels=False)         # explicitly false
    p_on, on = meta(ava_labels=True)
    assert "ava_labels" not in p_absent.parameters_json
    assert (p_absent.ava_labels, p_off.ava_labels, p_on.ava_labels) == (False, False, True)

    # off / absent: exactly the legacy key set, no ava_labels key
    assert set(absent) == _DEFAULT_META_KEYS
    assert set(off) == _DEFAULT_META_KEYS
    # on: one extra key, True, and the config records the flag
    assert set(on) == _DEFAULT_META_KEYS | {"ava_labels"}
    assert on["ava_labels"] is True
    assert on["config"]["ava_labels"] is True and off["config"]["ava_labels"] is False
    # everything else is the same run description
    for key in ("seed", "seed_entropy", "seed_source", "seed_global_numpy_rng",
                "fault_count_from_config", "run_args", "versions"):
        assert on[key] == off[key] == absent[key], key


def test_api_config_and_example_json_default_off():
    import pathlib
    from api.config import SimulationConfig

    assert SimulationConfig.model_fields["ava_labels"].default is False
    example = json.loads((pathlib.Path(__file__).parent.parent / "config" / "example.json").read_text())
    assert example["ava_labels"] is False


# ---------------------------------------------------------------------------
# Seismic wiring
# ---------------------------------------------------------------------------

def _fake_seismic(tmp_path, flag, angles=(7, 15, 24), shape=(4, 3, 21)):
    from datagenerator.Seismic import SeismicVolume

    rng = np.random.default_rng(0)
    il, xl, nz = shape
    s = SeismicVolume.__new__(SeismicVolume)
    s.cfg = SimpleNamespace(ava_labels=flag, digi=4, work_subfolder=str(tmp_path / "run"),
                            model_qc_volumes=False, verbose=False, legacy_depth_as_time=True,
                            incident_angles=tuple(a for a in angles if a not in (0, 45)))
    s.angles = tuple(angles)
    s.stack_idx = [s.angles.index(a) for a in s.cfg.incident_angles]
    s.rfc_raw = rng.normal(size=(len(angles), il, xl, nz - 1)).astype(np.float32)
    depth = np.zeros((il, xl, 3))
    depth[..., 0] = 8.0
    depth[..., 1] = 9.0  # faulted_depth_maps is in samples -> labels muted above sample 4
    s.faults = SimpleNamespace(faulted_depth_maps=depth)
    oil = np.zeros(shape, np.uint8)
    gas = np.zeros(shape, np.uint8)
    oil[1, 1, 5:9] = 1
    gas[2, 0, 12:15] = 1
    s.traps = SimpleNamespace(oil_closures=oil, gas_closures=gas)
    return s


def _stub_pipeline(monkeypatch, s, calls):
    final = np.full_like(s.rfc_raw, 0.5)
    monkeypatch.setattr(s, "create_rfc_volumes", lambda: calls.append("rfc"))
    monkeypatch.setattr(s, "add_weighted_noise", lambda d: calls.append("noise"))
    monkeypatch.setattr(s, "postprocess_rfc_cubes", lambda *a, **k: (calls.append("post"), final)[1])
    monkeypatch.setattr(s, "apply_augmentations", lambda d, name: calls.append(("aug", name)))
    s.rfc_noise_added = s.rfc_raw
    return final


def test_build_seismic_volumes_flag_off_never_calls_ava(tmp_path, monkeypatch):
    s = _fake_seismic(tmp_path, flag=False)
    calls = []
    _stub_pipeline(monkeypatch, s, calls)

    def boom(*a, **k):
        raise AssertionError("AVA writer called with ava_labels off")

    monkeypatch.setattr(s, "write_ava_label_volumes", boom)
    s.build_seismic_volumes()
    assert calls == ["rfc", "noise", "post", ("aug", "cumsum")]
    assert not os.path.exists(os.path.join(s.cfg.work_subfolder, AVA_OUTPUT_DIR))


def test_build_seismic_volumes_flag_missing_on_cfg_is_off(tmp_path, monkeypatch):
    s = _fake_seismic(tmp_path, flag=False)
    del s.cfg.ava_labels  # Parameters objects built without the key
    calls = []
    _stub_pipeline(monkeypatch, s, calls)
    monkeypatch.setattr(s, "write_ava_label_volumes", lambda d: calls.append("ava"))
    s.build_seismic_volumes()
    assert "ava" not in calls


def test_build_seismic_volumes_flag_on_writes_before_augmentation(tmp_path, monkeypatch):
    s = _fake_seismic(tmp_path, flag=True)
    calls = []
    final = _stub_pipeline(monkeypatch, s, calls)
    seen = []
    monkeypatch.setattr(s, "write_ava_label_volumes", lambda d: (calls.append("ava"), seen.append(d)))
    s.build_seismic_volumes()
    assert calls == ["rfc", "noise", "post", "ava", ("aug", "cumsum")]
    assert seen[0] is final


EXPECTED_STORES = {
    "intercept_clean": ("intercept", "float32", 20),
    "gradient_clean": ("gradient", "float32", 20),
    "ava_measured_clean": ("label", "uint8", 20),
    "intercept_final": ("intercept", "float32", 20),
    "gradient_final": ("gradient", "float32", 20),
    "ava_measured_final": ("label", "uint8", 20),
    "interface_top": ("label", "uint8", 20),
    "ava_validity_body": ("label", "uint8", 21),
}


def test_write_ava_label_volumes_contents(tmp_path):
    s = _fake_seismic(tmp_path, flag=True)
    rfc_before = s.rfc_raw.copy()
    final = np.random.default_rng(1).normal(size=s.rfc_raw.shape).astype(np.float32)
    final_before = final.copy()
    paths = s.write_ava_label_volumes(final)

    out_dir = os.path.join(s.cfg.work_subfolder, AVA_OUTPUT_DIR)
    assert sorted(os.path.basename(p) for p in paths) == sorted(f"{k}.zarr" for k in EXPECTED_STORES)
    depth_samples = s.faults.faulted_depth_maps
    expected = {}
    for tag, data in (("clean", rfc_before), ("final", final_before)):
        i, g, _ = measure_ava_volumes([7, 15, 24], data, depth_samples)
        lab = textbook_ava_class_labels(i, g, depth_samples)  # default class_scheme
        expected.update({f"intercept_{tag}": i, f"gradient_{tag}": g, f"ava_measured_{tag}": lab})
    top, _, _, valid = build_baseline_ava_semantic_labels(s.traps.oil_closures, s.traps.gas_closures)
    expected.update(interface_top=top, ava_validity_body=valid)

    for store, (var, dtype, nt) in EXPECTED_STORES.items():
        ds = xr.open_zarr(os.path.join(out_dir, f"{store}.zarr"))
        da = ds[var]
        assert da.dims == ("inline", "crossline", "time")
        assert da.shape == (4, 3, nt) and str(da.dtype) == dtype
        np.testing.assert_array_equal(da.values, expected[store])
        assert da.attrs["ava_schema_version"] == 1
        assert da.attrs["angles_deg"] == [7, 15, 24]
        assert (da.attrs["near_angle_deg"], da.attrs["far_angle_deg"]) == (7, 24)
        assert da.attrs["sample_rate_ms"] == 4
        if store.startswith("ava_measured"):
            assert da.attrs["encoding"] == AVA_LABEL_ENCODING
    # labels muted above horizon 1 (9 samples) minus 5 samples
    lab = xr.open_zarr(os.path.join(out_dir, "ava_measured_clean.zarr"))["label"].values
    assert not lab[..., :4].any() and lab[..., 4:].any()
    assert xr.open_zarr(os.path.join(out_dir, "interface_top.zarr"))["label"].values.sum() == 2
    # inputs untouched
    np.testing.assert_array_equal(s.rfc_raw, rfc_before)
    np.testing.assert_array_equal(final, final_before)


def test_write_ava_label_volumes_ignores_qc_angles(tmp_path):
    """The 0/45 deg QC angles of model_qc_volumes must not redefine near/far."""
    s = _fake_seismic(tmp_path, flag=True, angles=(0, 7, 15, 24, 45))
    s.write_ava_label_volumes(s.rfc_raw.copy())
    da = xr.open_zarr(os.path.join(s.cfg.work_subfolder, "ava", "ava_measured_final.zarr"))["label"]
    assert da.attrs["angles_deg"] == [7, 15, 24]
    assert (da.attrs["near_angle_deg"], da.attrs["far_angle_deg"]) == (7, 24)


# ---------------------------------------------------------------------------
# End to end (slow)
# ---------------------------------------------------------------------------

def _hash_arrays(work_dir):
    import hashlib
    import re
    import zarr

    out = {}
    for root, dirs, _ in os.walk(work_dir):
        for d in list(dirs):
            if d.endswith(".zarr"):
                dirs.remove(d)
                path = os.path.join(root, d)
                key = re.sub(r"_\d{4}_\d{4}", "", os.path.relpath(path, work_dir))
                for name, arr in zarr.open_group(path, mode="r").arrays():
                    out[f"{key}/{name}"] = hashlib.sha256(np.ascontiguousarray(arr[:]).tobytes()).hexdigest()
    return out


@pytest.mark.slow
def test_full_pipeline_flag_on_leaves_every_other_array_identical(tmp_path):
    from main import build_model

    factors = dict(layershiftsamples=60, RPshiftsamples=10, shalerho_factor=1.0, shalevp_factor=1.0,
                   shalevs_factor=1.0, sandrho_factor=1.0, sandvp_factor=1.0, sandvs_factor=1.0,
                   nearfactor=1.0, midfactor=1.0, farfactor=1.0)
    hashes = {}
    for flag in (False, True):
        run_dir = tmp_path / f"run_{flag}"
        run_dir.mkdir()
        overrides = {"seed_global_numpy_rng": True}  # makes every array comparable
        # 64x64x600: the default 50x50x500 cube hits a pre-existing Closures
        # failure for seed 4 (np.min of an empty avg_sand_thickness), unrelated to AVA.
        overrides["cube_shape"] = [64, 64, 600]
        if flag:
            overrides["ava_labels"] = True
        work = build_model(_config(run_dir, **overrides), f"r{int(flag)}", test_mode=None,
                           rpm_factors=factors, seed=4)
        hashes[flag] = _hash_arrays(work)
    off, on = hashes[False], hashes[True]
    ava_keys = {k for k in on if k.startswith(f"{AVA_OUTPUT_DIR}/")}
    assert not any(k.startswith(f"{AVA_OUTPUT_DIR}/") for k in off)
    assert {k.split("/")[1] for k in ava_keys} == {f"{k}.zarr" for k in EXPECTED_STORES}
    assert set(on) - ava_keys == set(off)
    assert [k for k in off if off[k] != on[k]] == []
