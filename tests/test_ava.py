"""Unit tests for datagenerator/ava.py (pure numpy AVA labels / recipes).

Golden values are hand-derived in the comments; the recipe, assignment and
classifier tests are adapted from geocrawler-datagenerator
(tests/test_ava_assignment.py, tests/test_endgame_s2.py, tests/test_performance.py).
"""
import numpy as np
import pytest
from numpy.random import default_rng

from datagenerator.ava import (
    AVA_CLASS_CODES,
    AVA_V0_MECHANISM_CODES,
    AVA_V0_RECIPES,
    AVO_IG_CLASS_CODES,
    DEPTH_RANGES_V0,
    AVARecipe,
    build_ava_semantic_labels,
    build_baseline_ava_semantic_labels,
    classify_ava_from_ig,
    classify_intercept_gradient,
    compute_ava_class_labels,
    compute_interface_top_mask,
    compute_intercept_gradient,
    compute_legacy_ava_class,
    get_depth_valid_recipes,
    lsq,
    measure_ava_volumes,
    mute_above_horizon,
    normalise_ava_class_distribution,
    normalise_ava_control_config,
    sample_recipe,
    zoeppritz_pp,
)

# (near, far) -> expected canonical code, one row per rule (hand-derived).
NEAR_FAR_GOLDEN = [
    (0.2, 0.1, 1),     # I:   far > 0 and near > far
    (0.1, 0.2, 0),     #      far > 0 but near < far -> background
    (0.1, -0.1, 2),    # IIp: near > 0, far < 0
    (-0.1, -0.3, 3),   # II:  far < 2.5*near = -0.25
    (-0.1, -0.2, 4),   # III: -0.25 < far < near
    (-0.1, -0.05, 5),  # IV:  far > near
    (-0.1, 0.05, 5),   # IV:  far > near (sign change)
    (0.0, 0.0, 0),
    (0.0, -0.1, 0),    # near == 0 matches no rule
]
LEGACY_VALUE = {0: 0.0, 1: 1.0, 2: 1.5, 3: 2.0, 4: 3.0, 5: 4.0}


def _near_far_arrays():
    near = np.array([[[n for n, _, _ in NEAR_FAR_GOLDEN]]], dtype=np.float32)
    far = np.array([[[f for _, f, _ in NEAR_FAR_GOLDEN]]], dtype=np.float32)
    return near, far


# ---------------------------------------------------------------------------
# near/far class labels
# ---------------------------------------------------------------------------

def test_compute_ava_class_labels_golden():
    near, far = _near_far_arrays()
    labels = compute_ava_class_labels(near, far)
    assert labels.dtype == np.uint8 and labels.shape == near.shape
    assert labels[0, 0].tolist() == [c for _, _, c in NEAR_FAR_GOLDEN]


def test_compute_legacy_ava_class_golden():
    near, far = _near_far_arrays()
    legacy = compute_legacy_ava_class(near, far)
    assert legacy.dtype == np.float32
    assert legacy[0, 0].tolist() == [LEGACY_VALUE[c] for _, _, c in NEAR_FAR_GOLDEN]


def test_labels_only_take_canonical_codes():
    rng = default_rng(3)
    near, far = rng.normal(size=(2, 6, 5, 40)).astype(np.float32)
    labels = compute_ava_class_labels(near, far)
    assert set(np.unique(labels)) <= {0, 1, 2, 3, 4, 5}
    assert AVA_CLASS_CODES == {"I": 1, "IIp": 2, "II": 3, "III": 4, "IV": 5}


# ---------------------------------------------------------------------------
# muting
# ---------------------------------------------------------------------------

def _geocrawler_mute_loop(values, depth_maps):
    """Verbatim copy of geocrawler's ``_mute_above_water_bottom``."""
    muted = np.array(values, copy=True)
    for i in range(depth_maps.shape[0]):
        for j in range(depth_maps.shape[1]):
            muted[i, j, : int(depth_maps[i, j, 1]) - 5] = 0
    return muted


def test_mute_matches_geocrawler_loop_for_valid_depths():
    rng = default_rng(0)
    values = rng.integers(1, 6, size=(5, 4, 30)).astype(np.uint8)
    depth = np.zeros((5, 4, 3))
    depth[..., 1] = rng.uniform(5.0, 40.0, size=(5, 4))  # stop in [0, 35): incl. > nt
    np.testing.assert_array_equal(mute_above_horizon(values, depth), _geocrawler_mute_loop(values, depth))


def test_mute_golden_and_input_untouched():
    values = np.ones((1, 2, 10), dtype=np.uint8)
    depth = np.array([[[0.0, 8.9, 0.0], [0.0, 5.0, 0.0]]])
    out = mute_above_horizon(values, depth)
    # int(8.9) - 5 = 3 -> samples 0..2 muted; int(5.0) - 5 = 0 -> nothing muted
    assert out[0, 0].tolist() == [0, 0, 0] + [1] * 7
    assert out[0, 1].tolist() == [1] * 10
    assert values.min() == 1  # copy, not in place


def test_mute_negative_stop_and_nan_mute_nothing():
    """Deliberate deviation from geocrawler (documented in mute_above_horizon)."""
    values = np.ones((1, 2, 10), dtype=np.uint8)
    depth = np.array([[[0.0, 2.0, 0.0], [0.0, np.nan, 0.0]]])
    out = mute_above_horizon(values, depth)
    np.testing.assert_array_equal(out, values)
    # geocrawler's slice [: 2 - 5] = [:-3] would have zeroed 7 of 10 samples
    assert _geocrawler_mute_loop(values[:, :1], depth[:, :1])[0, 0].tolist() == [0] * 7 + [1] * 3


def test_mute_none_is_identity():
    values = np.ones((2, 2, 3))
    assert mute_above_horizon(values, None) is values


def test_labels_are_muted_with_depth_maps():
    near = np.full((1, 1, 12), -0.1, dtype=np.float32)
    far = np.full((1, 1, 12), -0.2, dtype=np.float32)
    depth = np.array([[[0.0, 9.0]]])
    labels = compute_ava_class_labels(near, far, depth_maps=depth)
    assert labels[0, 0].tolist() == [0, 0, 0, 0] + [4] * 8


# ---------------------------------------------------------------------------
# intercept / gradient
# ---------------------------------------------------------------------------

def test_intercept_gradient_recovers_exact_shuey_line():
    # sin^2 of 0, 30, 90 deg = 0, 0.25, 1 -> R = A + B x
    angles = [0.0, 30.0, 90.0]
    A = np.array([0.1, -0.05, 0.02], dtype=np.float64)
    B = np.array([-0.2, 0.3, -0.01], dtype=np.float64)
    x = np.array([0.0, 0.25, 1.0])
    data = (A[None, :] + B[None, :] * x[:, None]).reshape(3, 1, 1, 3)
    intercept, gradient = compute_intercept_gradient(angles, data)
    assert intercept.dtype == np.float32 and gradient.dtype == np.float32
    assert intercept.shape == (1, 1, 3)
    np.testing.assert_allclose(intercept[0, 0], A, atol=1e-6)
    np.testing.assert_allclose(gradient[0, 0], B, atol=1e-6)


def test_intercept_gradient_flat_traces_are_zero_without_warnings():
    """Zero-variance traces give NaN in the Pearson-r form -> mapped to 0.

    Note (inherited from geocrawler): a constant non-zero trace (B = 0) also
    returns A = 0, not the constant.
    """
    data = np.zeros((3, 2, 2, 4), dtype=np.float32)
    data[:, 1, 1, :] = 0.3
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        intercept, gradient = compute_intercept_gradient([5, 15, 25], data)
    assert not intercept.any() and not gradient.any()


def test_lsq_matches_polyfit():
    rng = default_rng(5)
    x = np.sin(np.deg2rad(np.array([5.0, 15.0, 25.0, 35.0]))) ** 2
    y = rng.normal(size=(4, 7))
    intercept, slope, r = lsq(x[:, None], y, axis=0)
    for t in range(7):
        b, a = np.polyfit(x, y[:, t], 1)
        assert slope[t] == pytest.approx(b, rel=1e-9, abs=1e-12)
        assert intercept[t] == pytest.approx(a, rel=1e-9, abs=1e-12)
        assert r[t] == pytest.approx(np.corrcoef(x, y[:, t])[0, 1], rel=1e-9)


def _old_lsq(x, y, axis=-1):
    """Verbatim copy of ``lsq`` as used by the pre-chunking implementation."""
    r = np.sum(x * y, axis=axis) - np.sum(x, axis=axis) * np.sum(y, axis=axis) / y.shape[axis]
    r /= np.sqrt(
        (np.sum(x ** 2, axis=axis) - np.sum(x, axis=axis) ** 2 / y.shape[axis])
        * (np.sum(y ** 2, axis=axis) - np.sum(y, axis=axis) ** 2 / y.shape[axis])
    )

    slope = r * y.std(axis=axis) / x.std(axis=axis)
    intercept = y.mean(axis=axis) - slope * x.mean(axis=axis)
    return intercept, slope, r


def _old_compute_intercept_gradient(angles_deg, seismic_data):
    """Test oracle: verbatim copy of the former whole-volume implementation
    (several full float64 temporaries of the input's size)."""
    incident_angles = np.asarray(angles_deg, dtype=np.float64)
    incident_angles = np.sin(incident_angles * np.pi / 180.0) ** 2
    reshape = (len(incident_angles),) + (1,) * (np.asarray(seismic_data).ndim - 1)
    incident_angles = incident_angles.reshape(reshape)
    with np.errstate(divide="ignore", invalid="ignore"):
        intercept, slope, _ = _old_lsq(incident_angles, seismic_data, axis=0)
    intercept = np.nan_to_num(intercept, nan=0.0, posinf=0.0, neginf=0.0)
    slope = np.nan_to_num(slope, nan=0.0, posinf=0.0, neginf=0.0)
    return intercept.astype(np.float32, copy=False), slope.astype(np.float32, copy=False)


def _random_angle_data(seed, shape, dtype):
    rng = default_rng(seed)
    data = (rng.normal(size=shape) * rng.uniform(1e-3, 10.0)).astype(dtype)
    data[:, 0, :1, :] = 0.0                       # flat zero traces (NaN -> 0)
    data[:, -1, -1:, :3] = dtype(0.25)            # constant non-zero traces
    data[:, :, :, -1] = -0.0                      # signed zeros
    return data


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("angles, shape", [
    ([7, 15, 24], (3, 9, 5, 17)),
    ([0, 7, 15, 24, 45], (5, 6, 4, 31)),
    ([2, 5, 9, 14, 19, 25, 30, 36, 41, 45], (10, 7, 3, 12)),
    ([10, 30], (2, 5, 1, 8)),
])
@pytest.mark.parametrize("chunk_inlines", [None, 1, 2, 4, 1000])
def test_intercept_gradient_chunked_is_bit_identical_to_old(dtype, angles, shape, chunk_inlines):
    data = _random_angle_data(sum(shape), shape, dtype)
    before = data.copy()
    old_i, old_g = _old_compute_intercept_gradient(angles, data)
    new_i, new_g = compute_intercept_gradient(angles, data, chunk_inlines=chunk_inlines)
    assert new_i.dtype == old_i.dtype == np.float32 and new_i.shape == old_i.shape
    # exact, bit for bit (incl. signed zeros)
    assert new_i.tobytes() == old_i.tobytes()
    assert new_g.tobytes() == old_g.tobytes()
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 6), (3, 0, 2, 5), (3,)])
def test_intercept_gradient_chunked_other_ranks_match_old(shape):
    data = default_rng(3).normal(size=shape).astype(np.float32)
    old_i, old_g = _old_compute_intercept_gradient([5, 15, 25], data)
    new_i, new_g = compute_intercept_gradient([5, 15, 25], data, chunk_inlines=1)
    assert new_i.shape == old_i.shape and new_i.dtype == old_i.dtype
    assert new_i.tobytes() == old_i.tobytes() and new_g.tobytes() == old_g.tobytes()


def test_intercept_gradient_peak_memory_is_about_one_chunk():
    """The old code held several float64 temporaries of the full 4-D input;
    the chunked one only holds temporaries for ``chunk_inlines`` inlines."""
    import tracemalloc

    shape = (3, 32, 32, 256)  # 786k samples, 3 MB float32 input
    data = default_rng(0).normal(size=shape).astype(np.float32)
    out_bytes = 2 * 4 * int(np.prod(shape[1:]))  # two float32 results

    def peak(fn):
        tracemalloc.start()
        tracemalloc.reset_peak()
        fn()
        _, p = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return p

    old_peak = peak(lambda: _old_compute_intercept_gradient([7, 15, 24], data))
    new_peak = peak(lambda: compute_intercept_gradient([7, 15, 24], data, chunk_inlines=2))
    full_tmp = 8 * data.size  # one float64 temporary of the full input
    # measured: old ~9.7 MB (> 1.5 full float64 temporaries), chunked ~2.8 MB
    assert old_peak > full_tmp
    # outputs + float64 temporaries of 2/32 of the volume
    assert new_peak < out_bytes + full_tmp // 4, (new_peak, old_peak)


def test_intercept_gradient_auto_chunk_splits_large_volumes(monkeypatch):
    import datagenerator.ava as ava

    seen = []
    real = ava._shuey_fit
    monkeypatch.setattr(ava, "_shuey_fit", lambda x, y: seen.append(y.shape) or real(x, y))
    data = _random_angle_data(1, (3, 10, 4, 8), np.float32)
    old_i, old_g = _old_compute_intercept_gradient([7, 15, 24], data)
    # 3 angles * 4 * 8 = 96 samples per inline -> 2 inlines per chunk at 200
    monkeypatch.setattr(ava, "AVA_FIT_CHUNK_SAMPLES", 200)
    new_i, new_g = ava.compute_intercept_gradient([7, 15, 24], data)
    assert seen == [(3, 2, 4, 8)] * 5
    assert new_i.tobytes() == old_i.tobytes() and new_g.tobytes() == old_g.tobytes()
    # default budget: this small volume is fitted in one call
    seen.clear()
    monkeypatch.setattr(ava, "AVA_FIT_CHUNK_SAMPLES", 2 ** 22)
    ava.compute_intercept_gradient([7, 15, 24], data)
    assert seen == [(3, 10, 4, 8)]


def test_intercept_gradient_rejects_bad_chunk():
    with pytest.raises(ValueError, match="chunk_inlines"):
        compute_intercept_gradient([5, 15], np.zeros((2, 3, 4)), chunk_inlines=0)


def test_measure_ava_volumes_combines_fit_and_labels():
    rng = default_rng(11)
    data = rng.normal(size=(3, 4, 3, 20)).astype(np.float32)
    depth = np.zeros((4, 3, 2))
    depth[..., 1] = 9.0
    intercept, gradient, labels = measure_ava_volumes([7, 15, 24], data, depth)
    i2, g2 = compute_intercept_gradient([7, 15, 24], data)
    np.testing.assert_array_equal(intercept, i2)
    np.testing.assert_array_equal(gradient, g2)
    np.testing.assert_array_equal(labels, compute_ava_class_labels(data[0], data[-1], depth))
    assert not labels[..., :4].any()
    with pytest.raises(ValueError, match="must match"):
        measure_ava_volumes([7, 15], data)


# ---------------------------------------------------------------------------
# Zoeppritz scalar + classifiers
# ---------------------------------------------------------------------------

SHALE = (2500.0, 1200.0, 2300.0)
GAS_SAND = (2100.0, 1050.0, 2100.0)


def test_zoeppritz_normal_incidence_is_impedance_contrast():
    # (Z2 - Z1) / (Z2 + Z1) = (4.41e6 - 5.75e6) / 10.16e6
    r0 = zoeppritz_pp(*SHALE, *GAS_SAND, 0.0)
    assert r0 == pytest.approx((4.41e6 - 5.75e6) / 10.16e6, rel=1e-12)


@pytest.mark.parametrize("angle", [5.0, 15.0, 30.0, 40.0])
def test_zoeppritz_matches_pipeline_kernel(angle):
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    vp = np.array([[[SHALE[0], GAS_SAND[0]]]], dtype=np.float32)
    vs = np.array([[[SHALE[1], GAS_SAND[1]]]], dtype=np.float32)
    rho = np.array([[[SHALE[2], GAS_SAND[2]]]], dtype=np.float32)
    out = np.zeros((1, 1, 1, 1), dtype=np.float32)
    compute_rfc_volumes(vp, vs, rho, [angle], out)
    assert zoeppritz_pp(*SHALE, *GAS_SAND, angle) == pytest.approx(float(out[0, 0, 0, 0]), abs=2e-6)


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (0.1, -0.05, "IIp"),   # A > 0, B < 0 (precedence)
        (0.1, 0.05, "I"),      # B > 0 and A > B
        (0.05, 0.1, None),     # B > A > 0
        (-0.1, -0.3, "II"),    # B < 2.5 A
        (-0.1, -0.2, "III"),   # 2.5 A < B < A
        (-0.1, 0.0, "IV"),     # B > A
        (0.0, 0.0, None),
    ],
)
def test_classify_intercept_gradient_golden(a, b, expected):
    assert classify_intercept_gradient(a, b) == expected


def test_classify_intercept_gradient_agrees_with_near_far_rules_off_iip():
    """Same rule set as compute_ava_class_labels except IIp's precedence."""
    for near, far, code in NEAR_FAR_GOLDEN:
        name = classify_intercept_gradient(near, far)
        assert (AVA_CLASS_CODES[name] if name else 0) == code


@pytest.mark.parametrize(
    "a, b, name",
    [(-0.05, -0.06, "III"), (0.05, 0.02, "I"), (0.03, -0.04, "IIp"), (-0.04, 0.05, "IV"),
     (0.01, -0.02, "II"), (-0.02, 0.03, "II"), (0.05, 0.0, "I"), (0.0, 0.5, "UNKNOWN")],
)
def test_classify_ava_from_ig_quadrants(a, b, name):
    out = classify_ava_from_ig(np.array([a]), np.array([b]))
    assert out.dtype == np.int8
    assert out[0] == AVO_IG_CLASS_CODES[name]


def test_classify_ava_from_ig_shape_preserved():
    rng = default_rng(2)
    shape = (3, 5, 7)
    assert classify_ava_from_ig(rng.normal(size=shape), rng.normal(size=shape)).shape == shape


def test_geocrawler_private_aliases_exist():
    from datagenerator import ava

    assert ava._zoeppritz_pp is zoeppritz_pp
    assert ava._classify_ava_from_ig is classify_ava_from_ig
    assert ava._classify_intercept_gradient is classify_intercept_gradient
    assert ava._AVO_CLASS_CODES is AVO_IG_CLASS_CODES


# ---------------------------------------------------------------------------
# config normalisation
# ---------------------------------------------------------------------------

def test_normalise_class_distribution_aliases_and_weights():
    assert normalise_ava_class_distribution({"iii": 2, 4: 2, "I": 0}) == {"III": 1.0}
    out = normalise_ava_class_distribution({"IV": 2, "IIP": 1, "2": 1})
    assert list(out) == ["IIp", "IV"]  # canonical code order
    assert out == {"IIp": 0.5, "IV": 0.5}
    assert normalise_ava_class_distribution(None) == {}
    assert normalise_ava_class_distribution({"III": 0}) == {}


@pytest.mark.parametrize("bad", [{"III": -1}, {"VI": 1}, {"x": 1}])
def test_normalise_class_distribution_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        normalise_ava_class_distribution(bad)


def test_normalise_ava_control_config_defaults_and_overrides():
    assert normalise_ava_control_config(None) == {
        "enabled": False, "recipe_applied": False, "class_scheme": "textbook", "fluid_policy": "match",
        "class_distribution": {}, "depth_overrides": [],
    }
    with pytest.raises(ValueError, match="class_scheme"):
        normalise_ava_control_config({"class_scheme": "rw"})
    out = normalise_ava_control_config({
        "enabled": 1,
        "class_distribution": {"III": 3, "II": 1},
        "depth_overrides": [
            {"z_min": 2000, "class_distribution": {"IV": 1}},
            {"name": "shallow", "min_depth": 0, "max_depth": 1000, "class_distribution": {"II": 1}},
            {"name": "open"},
        ],
    })
    assert out["enabled"] is True and out["recipe_applied"] is False
    assert out["class_distribution"] == {"II": 0.25, "III": 0.75}
    assert [o["name"] for o in out["depth_overrides"]] == ["shallow", "override_1", "open"]
    assert out["depth_overrides"][1] == {
        "name": "override_1", "min_depth": 2000.0, "max_depth": None, "class_distribution": {"IV": 1.0},
    }


# ---------------------------------------------------------------------------
# semantic labels / assignment
# ---------------------------------------------------------------------------

def test_interface_top_marks_each_segment_start():
    body = np.zeros((1, 1, 7), dtype=np.uint8)
    body[0, 0, 2:4] = 1
    body[0, 0, 5:7] = 1
    expected = np.zeros((1, 1, 6), dtype=np.uint8)
    expected[0, 0, 1] = 1
    expected[0, 0, 4] = 1
    np.testing.assert_array_equal(compute_interface_top_mask(body), expected)
    assert compute_interface_top_mask(np.ones((2, 2, 1))).shape == (2, 2, 0)


def test_baseline_semantic_labels():
    oil = np.zeros((2, 2, 6), dtype=np.uint8)
    gas = np.zeros((2, 2, 6), dtype=np.uint8)
    oil[1, 1, 2:4] = 1
    gas[0, 0, 4:6] = 1
    top, t_iface, t_body, valid = build_baseline_ava_semantic_labels(oil, gas)
    assert top.shape == (2, 2, 5) and np.count_nonzero(top) == 2
    assert top[1, 1, 1] == 1 and top[0, 0, 3] == 1
    assert not t_iface.any() and not t_body.any()
    np.testing.assert_array_equal(valid, ((oil + gas) > 0).astype(np.uint8))
    assert valid.dtype == np.uint8


def _build_fluid_volumes():
    """Two oil and two gas closures, spatially separated (geocrawler fixture)."""
    oil = np.zeros((2, 2, 10), dtype=np.uint8)
    gas = np.zeros((2, 2, 10), dtype=np.uint8)
    oil[0, 0, 1:3] = 1
    oil[1, 1, 6:8] = 1
    gas[0, 1, 2:4] = 1
    gas[1, 0, 5:7] = 1
    return oil, gas


_CONTROL = normalise_ava_control_config(
    # "relabel": any recipe fluid (geocrawler's assignment), so these tests
    # check numbering / volume consistency independent of the closure fluid.
    {"enabled": True, "recipe_applied": True, "fluid_policy": "relabel",
     "class_distribution": {"II": 0.5, "III": 0.5}}
)


def test_depth_overrides_select_class_per_closure():
    oil = np.zeros((1, 1, 8), dtype=np.uint8)
    gas = np.zeros((1, 1, 8), dtype=np.uint8)
    oil[0, 0, 2:4] = 1  # top k=2 -> depth 8 with digi=4: outside [16, 32] -> III
    gas[0, 0, 5:7] = 1  # top k=5 -> depth 20: inside override -> IIp
    control = normalise_ava_control_config({
        "enabled": True, "recipe_applied": True, "class_distribution": {"III": 1.0},
        "depth_overrides": [{"min_depth": 16.0, "max_depth": 32.0, "class_distribution": {"IIp": 1.0}}],
    })
    top, t_iface, t_body, valid = build_ava_semantic_labels(oil, gas, ava_control=control,
                                                            rng=default_rng(7), digi=4)
    expected_body = np.zeros_like(oil)
    expected_body[0, 0, 2:4] = 4
    expected_body[0, 0, 5:7] = 2
    expected_iface = np.zeros((1, 1, 7), dtype=np.uint8)
    expected_iface[0, 0, 1] = 4
    expected_iface[0, 0, 4] = 2
    np.testing.assert_array_equal(top, compute_interface_top_mask(oil + gas))
    np.testing.assert_array_equal(t_body, expected_body)
    np.testing.assert_array_equal(t_iface, expected_iface)
    np.testing.assert_array_equal(valid, (oil + gas > 0).astype(np.uint8))


@pytest.mark.parametrize("control", [
    None,
    {"enabled": True, "recipe_applied": False, "class_distribution": {"III": 1.0}},
    {"enabled": False, "recipe_applied": True, "class_distribution": {"III": 1.0}},
])
def test_gate_keeps_targets_zero_and_draws_nothing(control):
    oil, gas = _build_fluid_volumes()
    rng = default_rng(42)
    before = rng.bit_generator.state
    out = build_ava_semantic_labels(oil, gas, ava_control=normalise_ava_control_config(control),
                                    rng=rng, recipes=AVA_V0_RECIPES)
    _, t_iface, t_body, valid, mechanism, assignments, ids = out
    assert assignments == {} and ids is None
    assert not t_iface.any() and not t_body.any() and not mechanism.any()
    np.testing.assert_array_equal(valid, ((oil + gas) > 0).astype(np.uint8))
    assert rng.bit_generator.state == before
    assert len(build_ava_semantic_labels(oil, gas)) == 4


def test_all_hc_closures_get_an_assignment_with_consistent_volumes():
    oil, gas = _build_fluid_volumes()
    _, _, t_body, valid, mechanism, assignments, ids = build_ava_semantic_labels(
        oil, gas, ava_control=_CONTROL, rng=default_rng(42), digi=1, recipes=AVA_V0_RECIPES,
    )
    assert sorted(assignments) == [1, 2, 3, 4]
    assert set(np.unique(ids)) == {0, 1, 2, 3, 4}
    # oil closures are numbered first
    assert ids[0, 0, 1] in (1, 2) and ids[1, 1, 6] in (1, 2)
    np.testing.assert_array_equal((ids > 0).astype(np.uint8), valid)
    for cid, recipe in assignments.items():
        mask = ids == cid
        assert set(np.unique(mechanism[mask]).tolist()) == {AVA_V0_MECHANISM_CODES[recipe.mechanism]}
        assert set(np.unique(t_body[mask]).tolist()) == {AVA_CLASS_CODES[recipe.target_class]}


def test_assignment_is_rng_deterministic():
    oil, gas = _build_fluid_volumes()

    def run(seed):
        return build_ava_semantic_labels(oil, gas, ava_control=_CONTROL, rng=default_rng(seed),
                                         digi=1, recipes=AVA_V0_RECIPES)

    a, b, c = run(1234), run(1234), run(9999)
    assert a[5] == b[5]
    np.testing.assert_array_equal(a[2], b[2])
    assert a[5] != c[5] or not np.array_equal(a[2], c[2])


def test_adjacent_oil_and_gas_keep_distinct_ids():
    oil = np.zeros((2, 2, 6), dtype=np.uint8)
    gas = np.zeros((2, 2, 6), dtype=np.uint8)
    oil[0, 0, 2] = 1
    gas[0, 0, 3] = 1
    _, _, _, _, _, assignments, ids = build_ava_semantic_labels(
        oil, gas, ava_control=_CONTROL, rng=default_rng(42), digi=1, recipes=AVA_V0_RECIPES,
    )
    assert set(assignments) == {1, 2}
    assert set(np.unique(ids).tolist()) == {0, 1, 2}


@pytest.mark.parametrize("cls", ["I", "IIp", "II", "III", "IV"])
def test_every_class_has_a_recipe(cls):
    oil, gas = _build_fluid_volumes()
    control = normalise_ava_control_config(
        {"enabled": True, "recipe_applied": True, "fluid_policy": "relabel",
         "class_distribution": {cls: 1.0}}
    )
    _, _, t_body, valid, mechanism, assignments, _ = build_ava_semantic_labels(
        oil, gas, ava_control=control, rng=default_rng(42), digi=1, recipes=AVA_V0_RECIPES,
    )
    assert len(assignments) == 4 and mechanism.any() and valid.any()
    assert set(np.unique(t_body).tolist()) == {0, AVA_CLASS_CODES[cls]}


# ---------------------------------------------------------------------------
# recipes
# ---------------------------------------------------------------------------

def test_recipe_library_covers_all_classes_and_known_values():
    assert set(AVA_V0_RECIPES) == {"I", "IIp", "II", "III", "IV"}
    r3 = AVA_V0_RECIPES["III"][0]
    assert (r3.mechanism, r3.fluid_type) == ("clean_gas", "gas")
    assert {(r.mechanism, r.fluid_type) for r in AVA_V0_RECIPES["II"]} == {
        ("transition_brine", "brine"), ("dim_gas", "gas"), ("dim_oil", "oil")}
    assert {r.mechanism for r in AVA_V0_RECIPES["IIp"]} == {"near_critical_gas", "oil_iip"}
    for recipes in AVA_V0_RECIPES.values():
        for recipe in recipes:
            assert recipe.mechanism in AVA_V0_MECHANISM_CODES
            assert recipe.mechanism in DEPTH_RANGES_V0


def test_recipe_is_frozen_with_v0_fields_only():
    recipe = AVA_V0_RECIPES["III"][0]
    with pytest.raises(Exception):
        recipe.porosity_shift = 0.5  # type: ignore[misc]
    assert set(AVARecipe.__dataclass_fields__) == {
        "target_class", "mechanism", "fluid_type", "gas_saturation", "oil_saturation",
        "porosity_shift", "shale_vp_factor",
    }


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(target_class="X", mechanism="x", fluid_type="brine"), "target_class"),
        (dict(target_class="II", mechanism="", fluid_type="brine"), "mechanism"),
        (dict(target_class="III", mechanism="x", fluid_type="condensate"), "fluid_type"),
        (dict(target_class="III", mechanism="x", fluid_type="gas", gas_saturation=0.0), "gas_saturation > 0"),
        (dict(target_class="III", mechanism="x", fluid_type="oil", oil_saturation=0.0), "oil_saturation > 0"),
        (dict(target_class="II", mechanism="x", fluid_type="brine", gas_saturation=0.2), "brine"),
        (dict(target_class="III", mechanism="x", fluid_type="gas", gas_saturation=0.5, oil_saturation=0.5), "both"),
        (dict(target_class="II", mechanism="x", fluid_type="brine", porosity_shift=0.11), "porosity_shift"),
        (dict(target_class="III", mechanism="x", fluid_type="gas", gas_saturation=1.1), "saturation"),
        (dict(target_class="III", mechanism="x", fluid_type="gas", gas_saturation=0.8, shale_vp_factor=1.25),
         "shale_vp_factor"),
    ],
)
def test_recipe_admission_invariants(kwargs, match):
    with pytest.raises(ValueError, match=match):
        AVARecipe(**kwargs)


def test_sample_recipe_golden_draw_order_and_bounds():
    base = AVA_V0_RECIPES["III"][0]
    out = sample_recipe(default_rng(0), base)
    ref = default_rng(0)
    u_por, u_shale, u_sg = ref.uniform(-0.02, 0.02), ref.uniform(-0.02, 0.02), ref.uniform(-0.05, 0.05)
    assert out.porosity_shift == base.porosity_shift + u_por
    assert out.shale_vp_factor == base.shale_vp_factor + u_shale
    assert out.gas_saturation == min(1.0, base.gas_saturation + u_sg)
    assert (out.target_class, out.mechanism, out.oil_saturation) == ("III", "clean_gas", 0.0)

    brine = sample_recipe(default_rng(1), next(r for r in AVA_V0_RECIPES["II"] if r.fluid_type == "brine"))
    assert brine.gas_saturation == brine.oil_saturation == 0.0
    oil = sample_recipe(default_rng(1), next(r for r in AVA_V0_RECIPES["IIp"] if r.fluid_type == "oil"))
    assert oil.gas_saturation == 0.0 and abs(oil.oil_saturation - next(r for r in AVA_V0_RECIPES["IIp"] if r.fluid_type == "oil").oil_saturation) <= 0.05
    assert oil.oil_saturation > 0.0  # calibrated saturations stay valid under jitter
    # clipped at the admissible bound
    edge = AVARecipe(target_class="IV", mechanism="soft_gas", fluid_type="gas",
                     gas_saturation=1.0, porosity_shift=0.10)
    for seed in range(20):
        s = sample_recipe(default_rng(seed), edge)
        assert s.porosity_shift <= 0.10 and s.gas_saturation <= 1.0


def test_depth_valid_recipes():
    assert get_depth_valid_recipes("III", 2000.0) == AVA_V0_RECIPES["III"]
    # near_critical_gas valid from 1200 m, oil_iip from 800 m
    assert {r.mechanism for r in get_depth_valid_recipes("IIp", 1000.0)} == {"oil_iip"}
    assert {r.mechanism for r in get_depth_valid_recipes("IIp", 2000.0)} == {"near_critical_gas", "oil_iip"}
    # hard_gas (Class I) needs >= 1500 m: falls back to the full list when shallow
    assert get_depth_valid_recipes("I", 100.0) == AVA_V0_RECIPES["I"]
    assert get_depth_valid_recipes("I", 2000.0, rpm_name="WATM") == []
    assert get_depth_valid_recipes("I", 2000.0, rpm_name="example") == AVA_V0_RECIPES["I"]
    assert get_depth_valid_recipes("UNKNOWN", 2000.0) == []
