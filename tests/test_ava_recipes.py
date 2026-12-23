"""AVA recipes driving rock properties on the public physical RPM."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from datagenerator.ava import AVA_V0_RECIPES, AVARecipe
from datagenerator.ava_recipes import (
    AVA_V0_CALIBRATION_DEPTHS_M,
    admit_v0_recipe,
    apply_v0_recipe_to_voxels,
    apply_v0_recipes_to_cube,
    forward_model_recipe_at_depth,
    unadmitted_ava_classes,
)
from rockphysics.rpm_example import RPMExample
from rockphysics.rpm_physical import RPMPhysical

@pytest.fixture(scope="module")
def rpm():
    return RPMPhysical(SimpleNamespace())


@pytest.mark.parametrize(
    "overrides, scheme, form, unreachable",
    [
        ({}, "legacy", "legacy", ["I"]),
        ({}, "textbook", "legacy", []),
        ({}, "textbook", "exact", []),
        ({"sand_frame": "stiff", "shale_vs": "mudrock"}, "legacy", "legacy", ["I"]),
        ({"sand_frame": "stiff", "shale_vs": "mudrock"}, "textbook", "exact", ["IV"]),
    ],
)
def test_admitted_recipes_hit_their_class(overrides, scheme, form, unreachable):
    """Regression pin of docs/ava-recipes-public-rpm.md (class coverage)."""
    from datagenerator.ava_recipes import admitted_recipes

    r = RPMPhysical(SimpleNamespace(physical_rpm=overrides))
    fwd = dict(class_scheme=scheme, zoeppritz_form=form)
    ok = admitted_recipes(r, **fwd)
    assert sorted(set(AVA_V0_RECIPES) - set(ok)) == sorted(unreachable)
    for name, recipes in ok.items():
        for recipe in recipes:
            rows = admit_v0_recipe(recipe, r, **fwd)
            assert [x["actual_class"] for x in rows] == [name] * len(AVA_V0_CALIBRATION_DEPTHS_M)


def test_unreachable_classes_are_reported(rpm):
    """Regression pin: defaults (textbook classes, exact Zoeppritz) reach all
    five classes; the legacy scheme has no Class I recipe (legacy I needs a
    positive gradient), so ava_control must refuse it there."""
    every = ["I", "II", "III", "IIp", "IV"]
    assert unadmitted_ava_classes(rpm, every) == []
    assert unadmitted_ava_classes(rpm, every, class_scheme="legacy") == ["I"]
    assert unadmitted_ava_classes(rpm, ["III", 5], class_scheme="legacy") == []


def test_recipes_need_an_rpm_with_apply_gassman():
    with pytest.raises(TypeError, match="does not support AVA recipes"):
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


def test_caprock_scaling_covers_the_whole_overlying_layer(rpm):
    shape = (1, 1, 8)
    props = SimpleNamespace(**{n: np.full(shape, v, np.float32) for n, v in
                               (("rho", 2.3), ("vp", 3000.0), ("vs", 1500.0))})
    shale = SimpleNamespace(rho=props.rho.copy(), vp=props.vp.copy(), vs=props.vs.copy())
    labels = np.zeros(shape, np.int32)
    labels[0, 0, 5:7] = 1
    age = np.array([[[1, 1, 2, 2, 2, 3, 3, 4]]])  # caprock = layer 2 (k 2..4)
    recipe = AVARecipe("IV", "soft_gas", "gas", gas_saturation=0.9, shale_vp_factor=1.1)
    apply_v0_recipes_to_cube(props, labels, {1: recipe}, rpm, np.full(shape, 2000.0),
                             np.ones(shape, np.float32), shale, age=age)
    np.testing.assert_allclose(props.vp[0, 0, :5], [3000, 3000, 3300, 3300, 3300])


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
        (dict(ava_control={"enabled": True, "class_scheme": "legacy", "class_distribution": {"I": 1}}),
         r"\['I'\]"),
        (dict(ava_control={"enabled": True, "fluid_policy": "x", "class_distribution": {"III": 1}}),
         "fluid_policy"),
        (dict(project="example", ava_control={"enabled": True, "class_distribution": {"III": 1}}),
         "AVA recipe support"),
        (dict(physical_rpm={"salinity": 2.0}), "salinity"),
        (dict(zoeppritz_form="textbook"), "zoeppritz_form"),
        (dict(ava_control={"enabled": True, "class_scheme": "rw", "class_distribution": {"III": 1}}),
         "class_scheme"),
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
    cfg = _config(tmp_path, model_store_in_memory=False, model_qc_volumes=True,
                  ava_control={"enabled": True, "class_distribution": {"III": 1, "IV": 1}})
    work = build_model(cfg, "ava", rpm_factors=factors, seed=21)
    target = xr.open_zarr(f"{work}/ava/ava_target_body.zarr")["label"].values
    closure_id = xr.open_zarr(f"{work}/ava/ava_closure_id.zarr")["label"].values
    assert set(np.unique(target)) <= {0, 4, 5} and target.max() > 0
    np.testing.assert_array_equal(target > 0, closure_id > 0)
    certified = xr.open_zarr(f"{work}/ava/ava_target_certified.zarr")["label"].values
    assert np.all((certified == 0) | (certified == target))
    observed = xr.open_zarr(f"{work}/ava/ava_target_observed.zarr")["label"].values
    assert np.all((observed == 0) | (observed == certified))
    fluid = xr.open_zarr(f"{work}/ava/ava_recipe_fluid.zarr")["label"].values
    np.testing.assert_array_equal(fluid > 0, closure_id > 0)
    # fluid_policy "match": the recipe fluid is the closure's (gas = 3)
    measured = xr.open_zarr(f"{work}/ava/ava_measured_final.zarr")["label"]
    # labels use the user angles only, not the 0/45 QC angles of model_qc_volumes
    assert list(measured.attrs["angles_deg"]) == [7, 15, 24]


def test_pipeline_water_depth_is_seabed_in_metres():
    """faulted_depth_maps is in samples; the RPM needs metres (per column)."""
    import datagenerator.Seismic as seismic

    maps = np.full((2, 2, 3), 250.0)
    maps[1, :, 0] = 500.0
    stub = SimpleNamespace(cfg=SimpleNamespace(digi=4), faults=SimpleNamespace(faulted_depth_maps=maps))
    rpm = RPMPhysical(SimpleNamespace())
    seismic.SeismicVolume._set_rpm_column_fields(stub, rpm)
    assert rpm.params.water_depth_m == 1500.0  # mean, for 1-D checks
    np.testing.assert_array_equal(rpm._water_map, [[1000.0, 1000.0], [2000.0, 2000.0]])

    fixed = RPMPhysical(SimpleNamespace(physical_rpm={"water_depth_m": 300.0}))
    seismic.SeismicVolume._set_rpm_column_fields(stub, fixed)
    assert fixed.params.water_depth_m == 300.0 and fixed._water_map is None  # user value kept


def test_exact_zoeppritz_matches_bruges_and_legacy_is_unchanged():
    from bruges.reflection import zoeppritz_rpp

    from datagenerator.ava import zoeppritz_pp
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    upper, lower = (3000.0, 1600.0, 2300.0), (3500.0, 2100.0, 2400.0)
    ref = float(np.real(zoeppritz_rpp(*upper, *lower, 30.0)))
    assert zoeppritz_pp(*upper, *lower, 30.0, exact=True) == pytest.approx(ref, rel=1e-9)
    # documented legacy value (docs/zoeppritz-fix.md): about half the textbook one
    assert zoeppritz_pp(*upper, *lower, 30.0, exact=False) == pytest.approx(0.01660, abs=5e-5)

    col = lambda i: np.array([[[upper[i], lower[i]]]], np.float32)
    out = np.zeros((1, 1, 1, 1), np.float32)
    compute_rfc_volumes(col(0), col(1), col(2), [30.0], out, exact=True)
    assert out[0, 0, 0, 0] == pytest.approx(ref, rel=1e-5)


@pytest.mark.parametrize(
    "a, b, expected",
    [(0.10, -0.05, "I"), (0.05, -0.30, "IIp"), (0.01, -0.10, "II"), (0.01, 0.10, None),
     (-0.10, -0.10, "III"), (-0.10, 0.05, "IV"), (0.10, 0.05, None)],
)
def test_textbook_classes(a, b, expected):
    from datagenerator.ava import (
        AVA_CLASS_CODES,
        classify_intercept_gradient_textbook,
        textbook_ava_class_labels,
    )

    assert classify_intercept_gradient_textbook(a, b) == expected
    code = textbook_ava_class_labels(np.array([[[a]]]), np.array([[[b]]]))[0, 0, 0]
    assert code == (AVA_CLASS_CODES[expected] if expected else 0)


def test_stiff_frame_and_mudrock_vs_options():
    from rockphysics.rpm_physical import mudrock_vs

    z = np.array([2000.0])
    soft, stiff = _rpm_with(), _rpm_with(sand_frame="stiff")
    assert stiff.calc_brine_sand_vp(z)[0] > soft.calc_brine_sand_vp(z)[0]
    assert stiff.calc_shale_vp(z)[0] == soft.calc_shale_vp(z)[0]  # shale unaffected
    mud = _rpm_with(shale_vs="mudrock")
    assert mud.calc_shale_vs(z)[0] == pytest.approx(mudrock_vs(soft.calc_shale_vp(z))[0])
    assert mud.calc_shale_vp(z)[0] == soft.calc_shale_vp(z)[0]
    with pytest.raises(ValueError, match="sand_frame"):
        _rpm_with(sand_frame="cemented")


def _rpm_with(**overrides):
    return RPMPhysical(SimpleNamespace(physical_rpm=overrides))


def test_recipe_check_redraws_then_drops_the_closure():
    from numpy.random import default_rng

    from datagenerator.ava import build_ava_semantic_labels

    gas = np.zeros((4, 4, 6), np.uint8)
    gas[1:3, 1:3, 2:4] = 1
    control = {"enabled": True, "recipe_applied": True,
               "class_distribution": {"IV": 1.0}, "depth_overrides": []}
    calls = []
    out = build_ava_semantic_labels(
        np.zeros_like(gas), gas, ava_control=control, rng=default_rng(0), recipes=AVA_V0_RECIPES,
        recipe_check=lambda r, z: calls.append(z) or False,
    )
    target, assignments, ids = out[2], out[5], out[6]
    assert len(calls) == 20 and assignments == {} and target.max() == 0 and ids.max() == 0
    out = build_ava_semantic_labels(
        np.zeros_like(gas), gas, ava_control=control, rng=default_rng(0), recipes=AVA_V0_RECIPES,
        recipe_check=lambda r, z: True,
    )
    assert list(out[5]) == [1] and out[2].max() == 5


def test_certification_detects_hit_and_miss(rpm):
    from datagenerator.ava_recipes import certify_recipe_closures

    z = np.array([2000.0])
    shale = rpm.calc_shale_properties(z, z, z)
    gas = rpm.apply_gassman(z, z, z, "gas", gas_saturation=1.0)
    shape = (2, 2, 4)
    cube = lambda top, bottom: np.concatenate(
        [np.full(shape[:2] + (2,), top, np.float32), np.full(shape[:2] + (2,), bottom, np.float32)], axis=2)
    rho, vp, vs = (cube(shale.rho[0], gas[0][0]), cube(shale.vp[0], gas[1][0]),
                   cube(shale.vs[0], gas[2][0]))
    ids = np.zeros(shape, np.int32)
    ids[:, :, 2:] = 1
    soft_gas = AVARecipe("IV", "soft_gas", "gas", gas_saturation=1.0)
    wrong = AVARecipe("I", "hard_gas", "gas", gas_saturation=1.0)
    assert certify_recipe_closures(rho, vp, vs, ids, {1: soft_gas})[1] == (1.0, True)
    assert certify_recipe_closures(rho, vp, vs, ids, {1: wrong})[1] == (0.0, False)


def test_fluid_policy_match_only_uses_the_closure_fluid():
    from numpy.random import default_rng

    from datagenerator.ava import build_ava_semantic_labels

    oil = np.zeros((4, 4, 6), np.uint8)
    oil[1:3, 1:3, 2:4] = 1
    brine_only = {"II": [AVARecipe("II", "transition_brine", "brine")]}
    for policy, expected in (("match", {}), ("relabel", {1: "brine"})):
        control = {"enabled": True, "recipe_applied": True, "fluid_policy": policy,
                   "class_distribution": {"II": 1.0}, "depth_overrides": []}
        out = build_ava_semantic_labels(oil, np.zeros_like(oil), ava_control=control,
                                        rng=default_rng(0), recipes=brine_only,
                                        recipe_check=lambda r, z: True)
        assert {k: r.fluid_type for k, r in out[5].items()} == expected


def test_column_pressure_matches_homogeneous_shale_column():
    from rockphysics.rpm_physical import column_effective_pressure, effective_pressure

    params = RPMPhysical(SimpleNamespace()).params
    z = np.arange(0.0, 3001.0, 1.0)[None, None, :]
    pe = column_effective_pressure(z, np.zeros_like(z), params)[0, 0, -1]
    sh = params.shale
    ref = effective_pressure(3000.0, sh.phi0, sh.athy_c, sh.rho_m, params.rho_w, params.g)
    assert pe == pytest.approx(ref, rel=2e-3)
    # sand-rich columns are heavier at depth than pure shale (lower porosity)
    assert column_effective_pressure(z, np.ones_like(z), params)[0, 0, -1] != pytest.approx(pe, rel=1e-3)


def test_voxel_context_uses_column_water_depth_and_pressure():
    rpm = RPMPhysical(SimpleNamespace())
    z = np.array([1500.0, 1500.0])
    i, j, k = np.array([0, 1]), np.array([0, 0]), np.array([0, 0])
    rpm.set_column_fields(np.array([[100.0], [3000.0]]), None)
    with rpm.voxel_context(i, j, k):
        rho = rpm.calc_gas_sand_rho(z)
    assert rho[1] > rho[0]  # deeper water -> higher pore pressure -> denser gas
    rpm.set_column_fields(None, np.full((2, 1, 1), 40.0))
    with rpm.voxel_context(i, j, k):
        vp_hi = rpm.calc_shale_vp(z)
    assert vp_hi[0] > rpm.calc_shale_vp(z)[0]  # more effective stress -> stiffer frame


def test_bubble_point_caps_dissolved_gor():
    from rockphysics.rpm_physical import bw_max_gor

    z = np.array([300.0])
    base = RPMPhysical(SimpleNamespace(physical_rpm={"oil_gor": 250.0}))
    capped = RPMPhysical(SimpleNamespace(physical_rpm={"oil_gor": 250.0, "oil_bubble_point": True}))
    assert bw_max_gor(13.0, 13.0, 32.0, 0.6) < 250.0  # shallow: below the bubble point
    assert capped.calc_oil_sand_rho(z)[0] > base.calc_oil_sand_rho(z)[0]  # less dissolved gas


def test_class_is_redrawn_when_no_recipe_fits_the_depth():
    from numpy.random import default_rng

    from datagenerator.ava import build_ava_semantic_labels

    gas = np.zeros((4, 4, 6), np.uint8)
    gas[1:3, 1:3, 2:4] = 1
    control = {"enabled": True, "recipe_applied": True,
               "class_distribution": {"III": 0.5, "IV": 0.5}, "depth_overrides": []}
    for seed in range(5):
        out = build_ava_semantic_labels(
            np.zeros_like(gas), gas, ava_control=control, rng=default_rng(seed),
            recipes=AVA_V0_RECIPES, recipe_check=lambda r, z: r.target_class == "III",
        )
        assert [r.target_class for r in out[5].values()] == ["III"] and out[2].max() == 4
