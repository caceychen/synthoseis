"""AVA recipes driving rock properties on the public physical RPM."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from datagenerator.ava import (
    AVA_V0_CALIBRATION_DEPTHS_M,
    AVA_V0_RECIPES,
    AVARecipe,
    admit_v0_recipe,
    apply_v0_recipe_to_voxels,
    apply_v0_recipes_to_cube,
    forward_model_recipe_at_depth,
    unadmitted_ava_classes,
)
from rockphysics.rpm_example import RPMExample
from rockphysics.rpm_physical import RPMPhysical

CALIBRATED = ("III", "IIp", "IV")


@pytest.fixture(scope="module")
def rpm():
    return RPMPhysical(SimpleNamespace())


@pytest.mark.parametrize("target_class", CALIBRATED)
def test_calibrated_recipes_hit_their_class(rpm, target_class):
    for recipe in AVA_V0_RECIPES[target_class]:
        rows = admit_v0_recipe(recipe, rpm)
        assert [r["actual_class"] for r in rows] == [target_class] * len(AVA_V0_CALIBRATION_DEPTHS_M)


def test_unreachable_classes_are_reported(rpm):
    """Class I and II are not reachable with the default public rock physics
    (shale Vp/Vs below brine-sand Vp/Vs); ava_control must refuse them."""
    assert unadmitted_ava_classes(rpm, ["I", "II", "III", "IIp", "IV"]) == ["I", "II"]
    assert unadmitted_ava_classes(rpm, ["III", 5]) == []


def test_recipes_need_an_rpm_with_apply_gassman():
    with pytest.raises(TypeError, match="apply_gassman"):
        forward_model_recipe_at_depth(AVA_V0_RECIPES["III"][0], 2000.0, RPMExample(SimpleNamespace()))


def test_voxel_mixing_end_members(rpm):
    recipe = AVARecipe("III", "clean_gas", "gas", gas_saturation=0.7, shale_vp_factor=0.9)
    z = np.array([2000.0, 2000.0])
    shale = (np.array([2.3, 2.3]), np.array([3000.0, 3000.0]), np.array([1500.0, 1500.0]))
    rho, vp, vs = apply_v0_recipe_to_voxels(rpm, recipe, z, *shale, net_to_gross=np.array([0.0, 1.0]))
    sand = rpm.apply_gassman(z[:1], z[:1], z[:1], "gas", gas_saturation=0.7)
    # ng = 0: pure (scaled) shale; ng = 1: pure recipe sand
    np.testing.assert_allclose([rho[0], vp[0], vs[0]], [2.3, 2700.0, 1350.0], rtol=1e-6)
    np.testing.assert_allclose([rho[1], vp[1], vs[1]], [sand[0][0], sand[1][0], sand[2][0]], rtol=1e-6)


def test_cube_override_touches_only_recipe_closures(rpm):
    shape = (3, 3, 8)
    props = SimpleNamespace(**{n: np.full(shape, v, np.float32) for n, v in
                               (("rho", 2.3), ("vp", 3000.0), ("vs", 1500.0),
                                ("rho_ff", 2.3), ("vp_ff", 3000.0), ("vs_ff", 1500.0))})
    shale = SimpleNamespace(rho=props.rho.copy(), vp=props.vp.copy(), vs=props.vs.copy())
    labels = np.zeros(shape, np.int32)
    labels[1, 1, 3:6] = 1
    ng = np.ones(shape, np.float32)
    ng[1, 1, 5] = 0.0  # a pure-shale voxel inside the closure stays as it is
    recipe = AVARecipe("IV", "soft_gas", "gas", gas_saturation=0.9, shale_vp_factor=1.1)
    depth = np.full(shape, 2000.0)
    counts = apply_v0_recipes_to_cube(props, labels, {1: recipe}, rpm, depth, ng, shale)
    assert counts == {1: 2}
    expected = (labels > 0) & (ng > 0)
    expected[1, 1, 2] = True  # overlying shale scaled by shale_vp_factor
    np.testing.assert_array_equal(props.vp != 3000.0, expected)
    assert props.vp[1, 1, 2] == pytest.approx(3300.0)
    assert np.all(props.vp_ff == 3000.0)  # *_ff (pure shale) untouched


def _config(tmp_path, **overrides):
    cfg = {
        "project": "physical", "project_folder": str(tmp_path / "project"),
        "work_folder": str(tmp_path), "cube_shape": [50, 50, 500],
        "incident_angles": [7, 15, 24], "digi": 4, "infill_factor": 10,
        "initial_layer_stdev": [7.0, 25.0], "thickness_min": 2, "thickness_max": 12,
        "seabed_min_depth": [20, 50], "signal_to_noise_ratio_db": [7.5, 12.5, 17.5],
        "bandwidth_low": [3.0, 6.0], "bandwidth_high": [20.0, 35.0], "bandwidth_ord": 4,
        "dip_factor_max": 2, "min_number_faults": 1, "max_number_faults": 6,
        "pad_samples": 10, "max_column_height": [150.0, 150.0], "closure_types": ["simple"],
        "min_closure_voxels_simple": 200, "min_closure_voxels_faulted": 500,
        "min_closure_voxels_onlap": 200, "sand_layer_thickness": 2,
        "sand_layer_fraction": {"min": 0.2, "max": 0.4}, "extra_qc_plots": False,
        "verbose": False, "partial_voxels": True, "variable_shale_ng": False,
        "basin_floor_fans": False, "include_channels": False, "include_salt": False,
        "broadband_qc_volume": False, "model_qc_volumes": False,
        "model_store_in_memory": True, "cleanup_intermediates": False,
    }
    cfg.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return str(path)


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(ava_control={"enabled": True}), "class_distribution"),
        (dict(ava_control={"enabled": True, "class_distribution": {"II": 1}}), r"\['II'\]"),
        (dict(project="example", ava_control={"enabled": True, "class_distribution": {"III": 1}}),
         "apply_gassman"),
        (dict(physical_rpm={"salinity": 2.0}), "salinity"),
    ],
)
def test_config_validation(tmp_path, overrides, match):
    from datagenerator.Parameters import Parameters

    p = Parameters(_config(tmp_path, **overrides), test_mode=50)
    with pytest.raises(ValueError, match=match):
        p.setup_model(seed=1)


@pytest.mark.slow
def test_pipeline_applies_recipes_and_writes_targets(tmp_path):
    """End to end on a small cube: recipe closures get target labels."""
    import xarray as xr
    from main import build_model

    factors = dict(layershiftsamples=60, RPshiftsamples=10, shalerho_factor=1.0,
                   shalevp_factor=1.0, shalevs_factor=1.0, sandrho_factor=1.0,
                   sandvp_factor=1.0, sandvs_factor=1.0, nearfactor=1.0,
                   midfactor=1.0, farfactor=1.0)
    cfg = _config(tmp_path, model_store_in_memory=False,
                  ava_control={"enabled": True, "class_distribution": {"III": 1, "IV": 1}})
    work = build_model(cfg, "ava", rpm_factors=factors, seed=21)
    target = xr.open_zarr(f"{work}/ava/ava_target_body.zarr")["label"].values
    closure_id = xr.open_zarr(f"{work}/ava/ava_closure_id.zarr")["label"].values
    assert set(np.unique(target)) <= {0, 4, 5} and target.max() > 0
    np.testing.assert_array_equal(target > 0, closure_id > 0)


def test_pipeline_water_depth_is_seabed_in_metres(monkeypatch):
    """faulted_depth_maps is in samples; the RPM needs metres."""
    import datagenerator.Seismic as seismic

    rpm = RPMPhysical(SimpleNamespace())
    monkeypatch.setattr(seismic, "select_rpm", lambda cfg: rpm)
    stub = SimpleNamespace(
        cfg=SimpleNamespace(digi=4),
        faults=SimpleNamespace(faulted_depth_maps=np.full((2, 2, 3), 250.0)),
        build_property_models_randomised_depth=lambda *a, **k: None,
    )
    seismic.SeismicVolume.build_elastic_properties(stub)
    assert rpm.params.water_depth_m == 1000.0

    fixed = RPMPhysical(SimpleNamespace(physical_rpm={"water_depth_m": 300.0}))
    monkeypatch.setattr(seismic, "select_rpm", lambda cfg: fixed)
    seismic.SeismicVolume.build_elastic_properties(stub)
    assert fixed.params.water_depth_m == 300.0  # user value kept
