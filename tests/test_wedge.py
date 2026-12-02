"""Tests for datagenerator.wedge.WedgeModel.

Adapted from geocrawler-datagenerator tests/test_wedge.py (WATM config ->
synthoseis RPMExample / manual properties), plus hand-derived goldens for the
reflection coefficients, the thickness taper and the time alignment, and
checks of the two geocrawler bugs fixed on port (trend depth, time shift).
"""
from __future__ import annotations

import numpy as np
import pytest

from datagenerator.wedge import WedgeModel, intercept_gradient
from datagenerator.zoeppritz_kernel import compute_rfc_volumes

SHALE = (2500.0, 1200.0, 2.30)
SAND = (2100.0, 1050.0, 2.10)
_DEFAULT_KWARGS = dict(
    angles_deg=[5, 15, 25],
    thickness_range=(0, 80),
    n_traces=50,
    n_samples=300,
    reservoir_top_sample=100,
    digi=4,
    wavelet_peak_hz=30,
)


def _make_rpm():
    from rockphysics.rpm_example import RPMExample

    return RPMExample(cfg=None)


def _make_manual_wm(**override_kwargs):
    kwargs = dict(_DEFAULT_KWARGS)
    kwargs.update(override_kwargs)
    return WedgeModel.from_properties(SHALE, SAND, SHALE, **kwargs)


# ---------------------------------------------------------------------------
# geocrawler tests 2.1-2.8 (adapted)
# ---------------------------------------------------------------------------

def test_construct_rpm_path():
    rpm = _make_rpm()
    wm = WedgeModel(rpm=rpm, depth_m=2000, **_DEFAULT_KWARGS)
    assert wm.rpm is rpm and wm.depth_m == 2000.0 and wm._avo_class is None


def test_construct_manual_path():
    wm = _make_manual_wm()
    assert wm._reservoir["vp"] == 2100.0
    assert wm._upper_shale["vp"] == 2500.0
    assert wm._lower_shale["rho"] == 2.30


def test_set_avo_class_valid_and_missing():
    ava = pytest.importorskip("datagenerator.ava")  # lives on feat/ava-labels
    wm = _make_manual_wm()
    assert wm.set_avo_class("class_III") is wm
    assert wm._avo_class == "class_III" and wm._active_recipe == ava.AVA_V0_RECIPES["III"][0]
    assert wm._fluid == "gas"
    with pytest.warns(UserWarning, match="class_UNKNOWN"):
        wm.set_avo_class("class_UNKNOWN")
    assert wm._avo_class == "class_UNKNOWN" and wm._active_recipe == ava.AVA_V0_RECIPES["III"][0]
    wm.set_avo_class("II", gas_saturation=None)
    assert wm._fluid == "brine"
    wm.set_avo_class("IIp", oil_saturation=None, gas_saturation=0.5)
    assert wm._active_recipe.gas_saturation == 0.5 and wm._fluid == "gas"


def test_build_manual_path_shape():
    result = _make_manual_wm().build()
    assert result["synthetics"].shape == (3, 50, 300) and result["synthetics"].dtype == np.float32
    assert result["rc_top"].shape == (3, 50) and result["rc_base"].shape == (3, 50)
    assert result["reflectivity"].shape == (3, 50, 299)
    assert result["wavelet"].shape == (300,)
    assert result["thickness_ms"].shape == (50,)


def test_build_deterministic():
    wm = _make_manual_wm()
    assert np.array_equal(wm.build()["synthetics"], wm.build()["synthetics"])


def test_build_no_rpm_no_properties_raises():
    wm = WedgeModel(rpm=None, depth_m=2000, **_DEFAULT_KWARGS)
    with pytest.raises(ValueError, match="no RPM and no manually set layer properties"):
        wm.build()
    assert _make_manual_wm().build()["synthetics"] is not None


def test_plot_axes_count():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = _make_manual_wm().plot()
    assert len(fig.axes) == len(_DEFAULT_KWARGS["angles_deg"]) + 2
    plt.close("all")


# ---------------------------------------------------------------------------
# goldens
# ---------------------------------------------------------------------------

def test_thickness_taper_golden():
    wm = _make_manual_wm(n_traces=5, thickness_range=(0, 80))
    # 0, 20, 40, 60, 80 ms -> 0, 5, 10, 15, 20 samples
    np.testing.assert_array_equal(wm.thickness_samples(), [0, 5, 10, 15, 20])
    np.testing.assert_array_equal(wm.build()["thickness_ms"], [0, 20, 40, 60, 80])
    clipped = _make_manual_wm(n_traces=2, n_samples=120, thickness_range=(8, 400))
    np.testing.assert_array_equal(clipped.thickness_samples(), [2, 19])  # max 120 - 100 - 1


def test_normal_incidence_rc_golden():
    # (Z2 - Z1) / (Z2 + Z1) with Z in m/s * g/cc: sand 4410, shale 5750
    wm = _make_manual_wm(angles_deg=[0, 15, 30], n_traces=3)
    r = wm.build()
    r0 = (4410.0 - 5750.0) / (4410.0 + 5750.0)
    np.testing.assert_allclose(r["rc_top"][0, 1:], [r0, r0], rtol=1e-5)
    np.testing.assert_allclose(r["rc_base"][0, 1:], [-r0, -r0], rtol=1e-5)
    # zero thickness: upper and lower shale identical -> no interface
    np.testing.assert_allclose(r["rc_top"][:, 0], 0.0, atol=1e-7)
    np.testing.assert_allclose(r["rc_base"][:, 0], 0.0, atol=1e-7)
    np.testing.assert_allclose(r["synthetics"][:, 0, :], 0.0, atol=1e-7)


def test_synthetic_is_time_aligned_with_reflectors():
    """Fixed on port: geocrawler put the top-reservoir event ~n_samples/4 early."""
    wm = _make_manual_wm(angles_deg=[0], n_traces=2, thickness_range=(0, 80))
    r = wm.build()
    trace = r["synthetics"][0, 1]
    top, base = 100, 120
    assert int(np.argmin(trace)) == top and int(np.argmax(trace)) == base
    # Ricker side lobes are negligible 80 ms away at 30 Hz -> amplitudes are the RCs
    assert trace[top] == pytest.approx(float(r["rc_top"][0, 1]), abs=1e-6)
    assert trace[base] == pytest.approx(float(r["rc_base"][0, 1]), abs=1e-6)
    assert r["wavelet"][300 // 4] == pytest.approx(1.0)
    # what geocrawler's np.convolve(mode="same") would have produced
    geo = np.convolve(r["reflectivity"][0, 1], r["wavelet"], mode="same")
    assert int(np.argmin(geo)) == top - 75


def test_vectorised_reflectivity_matches_per_trace_kernel_calls():
    """One kernel call for all traces == geocrawler's per-trace (1, 1, n) calls."""
    wm = _make_manual_wm(n_traces=7)
    r = wm.build()
    up, res, lo = (r["layers"][k] for k in ("upper_shale", "reservoir", "lower_shale"))
    for t, thick in enumerate(wm.thickness_samples()):
        top, base = 100, 100 + int(thick)
        vols = []
        for p in ("vp", "vs", "rho"):
            v = np.full((1, 1, 300), up[p], dtype=np.float32)
            v[0, 0, top:base] = res[p]
            v[0, 0, base:] = lo[p]
            vols.append(v)
        out = np.zeros((3, 1, 1, 299), dtype=np.float32)
        compute_rfc_volumes(vols[0], vols[1], vols[2], [5, 15, 25], out)
        np.testing.assert_array_equal(r["reflectivity"][:, t], out[:, 0, 0])


def test_rpm_path_uses_trends_at_depth_m():
    """Fixed on port: geocrawler read the trends at depth_m / digi."""
    from rockphysics.rpm_example import RPMExample as R

    wm = WedgeModel(_make_rpm(), depth_m=2000, **_DEFAULT_KWARGS)
    up, res, lo = wm._get_layer_properties()
    assert up == lo == {"vp": R.calc_shale_vp(2000.0), "vs": R.calc_shale_vs(2000.0), "rho": R.calc_shale_rho(2000.0)}
    assert res == {"vp": R.calc_brine_sand_vp(2000.0), "vs": R.calc_brine_sand_vs(2000.0),
                   "rho": R.calc_brine_sand_rho(2000.0)}
    assert up["vp"] != R.calc_shale_vp(500.0)
    wm.set_fluid("gas")
    _, gas, _ = wm._get_layer_properties()
    assert gas["vp"] == R.calc_gas_sand_vp(2000.0) and gas["rho"] == R.calc_gas_sand_rho(2000.0)
    assert wm.build()["fluid"] == "gas"
    wm.set_reservoir_properties(*SAND)
    assert wm._get_layer_properties()[1] == {"vp": 2100.0, "vs": 1050.0, "rho": 2.1}


def test_gas_sand_is_softer_than_brine_on_example_rpm():
    brine = WedgeModel(_make_rpm(), depth_m=2000, **_DEFAULT_KWARGS).build()
    gas = WedgeModel(_make_rpm(), depth_m=2000, **_DEFAULT_KWARGS).set_fluid("gas").build()
    assert gas["rc_top"][0, -1] < brine["rc_top"][0, -1]


def test_intercept_gradient_recovers_line_and_validates():
    angles = [0.0, 30.0, 90.0]  # sin^2 = 0, 0.25, 1
    a, b = np.array([0.1, -0.05]), np.array([-0.2, 0.3])
    refl = a[None, :] + b[None, :] * np.array([0.0, 0.25, 1.0])[:, None]
    ia, gb = intercept_gradient(angles, refl)
    np.testing.assert_allclose(ia, a, atol=1e-12)
    np.testing.assert_allclose(gb, b, atol=1e-12)
    with pytest.raises(ValueError, match="two distinct angles"):
        intercept_gradient([10, 10], np.zeros((2, 3)))


@pytest.mark.parametrize("kwargs, match", [
    (dict(angles_deg=[]), "at least one angle"),
    (dict(n_traces=0), "n_traces"),
    (dict(reservoir_top_sample=0), "reservoir_top_sample"),
    (dict(reservoir_top_sample=300), "reservoir_top_sample"),
    (dict(digi=0), "positive"),
    (dict(thickness_range=(-4, 10)), "thickness_range"),
])
def test_constructor_validation(kwargs, match):
    args = dict(_DEFAULT_KWARGS)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        WedgeModel(rpm=None, **args)


def test_property_and_fluid_validation():
    with pytest.raises(ValueError, match="positive"):
        WedgeModel.from_properties(SHALE, (2100.0, 0.0, 2.1), SHALE, **_DEFAULT_KWARGS)
    with pytest.raises(ValueError, match="fluid must be one of"):
        _make_manual_wm().set_fluid("condensate")


def test_wedge_is_not_imported_by_the_pipeline():
    import pathlib
    import subprocess
    import sys

    code = "import sys, main; print('WEDGE', 'datagenerator.wedge' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                         cwd=pathlib.Path(__file__).resolve().parent.parent)
    assert out.returncode == 0, out.stderr
    assert "WEDGE False" in out.stdout
