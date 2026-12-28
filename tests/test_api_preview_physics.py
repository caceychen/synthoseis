"""Physics preview endpoints (api/previews/physics.py + /api/preview/*)."""
from __future__ import annotations

import numpy as np
import pytest

from api.previews import physics


# --------------------------------------------------------------------------- #
# Module-level
# --------------------------------------------------------------------------- #

def test_supported_projects_match_select_rpm():
    from types import SimpleNamespace

    from rockphysics.RockPropertyModels import select_rpm

    names = physics.supported_rpm_projects()
    assert {"example", "tagilsk"} <= set(names)
    for n in names:
        rpm = select_rpm(SimpleNamespace(project=n, cube_shape=(1, 1, 1), digi=1))
        assert type(physics.get_rpm(n)) is type(rpm)


def test_shuey_matches_zoeppritz_for_small_contrast():
    up, lo = (2500.0, 1200.0, 2.30), (2550.0, 1230.0, 2.32)
    a, b = physics.shuey_intercept_gradient(up, lo)
    angles = np.array([0.0, 10.0, 20.0])
    exact = physics.reflectivity(up, lo, angles)
    approx = a + b * np.sin(np.radians(angles)) ** 2
    np.testing.assert_allclose(exact, approx, atol=5e-4)


def test_reflectivity_is_antisymmetric_at_normal_incidence():
    up, lo = (2500.0, 1200.0, 2.30), (3000.0, 1500.0, 2.50)
    down = physics.reflectivity(up, lo, [0.0])[0]
    upward = physics.reflectivity(lo, up, [0.0])[0]
    assert down > 0 and upward == pytest.approx(-down, rel=1e-4)


def test_ricker_is_symmetric_unit_peak_at_zero():
    t, w = physics.ricker(30, 4)
    assert len(w) % 2 == 1
    assert t[len(t) // 2] == 0
    assert w[len(w) // 2] == pytest.approx(1.0)
    np.testing.assert_allclose(w, w[::-1], atol=1e-12)


def test_wedge_pinch_out_has_single_interface_and_tuning():
    out = physics.wedge(
        rpm_name="example", depth_m=2000, fluid="gas", angles_deg=[7, 24],
        min_thickness_ms=0, max_thickness_ms=60, n_traces=31, n_samples=250,
        reservoir_top_sample=100, digi_ms=4, wavelet_hz=30,
    )
    synth = np.array(out["synthetics"])
    assert synth.shape == (2, 31, 250)
    assert out["thickness_ms"][0] == 0 and out["thickness_ms"][-1] == 60
    # shale over identical shale at zero thickness => no reflection at all
    assert np.abs(synth[:, 0, :]).max() < 1e-6
    # thick end: top and base reflections have opposite sign (gas sand)
    assert out["rc_top"][0] * out["rc_base"][0] < 0


def test_wedge_manual_layers_override_rpm():
    layers = {"upper_shale": (2500, 1200, 2.3), "reservoir": (3200, 1700, 2.5), "lower_shale": (2500, 1200, 2.3)}
    out = physics.wedge(
        rpm_name=None, depth_m=0, fluid="gas", angles_deg=[10], min_thickness_ms=0, max_thickness_ms=40,
        n_traces=5, n_samples=100, reservoir_top_sample=30, digi_ms=4, wavelet_hz=25, layers=layers,
    )
    assert out["layer_source"] == "manual"
    assert out["rc_top"][0] > 0  # hard sand: positive top reflection


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

def test_rpm_trends_endpoint(dash_client):
    r = dash_client.post("/api/preview/rpm-trends", json={"rpm": "example", "z_min": 500, "z_max": 3000, "z_step": 100})
    assert r.status_code == 200
    d = r.json()
    n = len(d["depth_m"])
    assert n == 26 and d["depth_m"][0] == 500 and d["depth_m"][-1] == 3000
    assert set(d["curves"]) == {"shale", "brine_sand", "oil_sand", "gas_sand"}
    for lith in d["curves"].values():
        assert set(lith) == {"vp", "vs", "rho"}
        assert all(len(v) == n for v in lith.values())
    # gas sand is slower and lighter than brine sand
    assert d["curves"]["gas_sand"]["vp"][10] < d["curves"]["brine_sand"]["vp"][10]
    assert d["units"]["vp"] == "m/s"


def test_rpm_trends_defaults_work_with_empty_body(dash_client):
    r = dash_client.post("/api/preview/rpm-trends", json={})
    assert r.status_code == 200 and len(r.json()["depth_m"]) == 101


@pytest.mark.parametrize(
    "body, field",
    [
        ({"rpm": "nope"}, "rpm"),
        ({"z_min": 3000, "z_max": 1000}, "z_max"),
        ({"z_step": 0}, "z_step"),
        ({"z_min": 0, "z_max": 20000, "z_step": 1}, "z_step"),
        ({"bogus": 1}, "bogus"),
    ],
)
def test_rpm_trends_validation(dash_client, body, field):
    r = dash_client.post("/api/preview/rpm-trends", json=body)
    assert r.status_code == 422
    assert field in r.json()["fields"]


def test_avo_endpoint_returns_rpm_fluids_and_reference_classes(dash_client):
    r = dash_client.post("/api/preview/avo", json={"rpm": "example", "depth_m": 2000, "incident_angles": [7, 15, 24]})
    assert r.status_code == 200
    d = r.json()
    kinds = [p["kind"] for p in d["points"]]
    assert kinds == ["rpm_fluid"] * 3 + ["reference_class"] * 5
    cls = {p["avo_class"]: p for p in d["points"] if p["kind"] == "reference_class"}
    assert cls["I"]["intercept"] > 0 > cls["I"]["gradient"]   # Class I: +A, -B
    assert cls["III"]["intercept"] < 0 < cls["III"]["gradient"]  # Class III: -A, +B (Shuey form)
    assert [x["angle_deg"] for x in d["points"][0]["rpp"]] == [7, 15, 24]
    assert d["axes"]["x"].startswith("intercept")


def test_avo_without_reference_classes(dash_client):
    r = dash_client.post("/api/preview/avo", json={"include_reference_classes": False})
    assert len(r.json()["points"]) == 3


@pytest.mark.parametrize(
    "body, field",
    [
        ({"incident_angles": []}, "incident_angles"),
        ({"incident_angles": [7, 120]}, "incident_angles.1"),
        ({"depth_m": -5}, "depth_m"),
        ({"rpm": "nope"}, "rpm"),
    ],
)
def test_avo_validation(dash_client, body, field):
    r = dash_client.post("/api/preview/avo", json=body)
    assert r.status_code == 422
    assert field in r.json()["fields"]


def test_wavelet_endpoint(dash_client):
    r = dash_client.post("/api/preview/wavelet", json={"peak_hz": 30, "digi": 2})
    assert r.status_code == 200
    d = r.json()
    assert len(d["time_ms"]) == len(d["amplitude"])
    assert max(d["amplitude"]) == pytest.approx(1.0)
    spec = d["spectrum"]
    peak = spec["frequency_hz"][int(np.argmax(spec["amplitude"]))]
    assert 20 <= peak <= 40  # spectrum peaks near the nominal frequency


@pytest.mark.parametrize("body, field", [({"peak_hz": 0}, "peak_hz"), ({"digi": -1}, "digi"), ({"peak_hz": 500}, "peak_hz")])
def test_wavelet_validation(dash_client, body, field):
    r = dash_client.post("/api/preview/wavelet", json=body)
    assert r.status_code == 422 and field in r.json()["fields"]


def test_wedge_endpoint_happy_path(dash_client):
    r = dash_client.post("/api/preview/wedge", json={"n_traces": 21, "n_samples": 200, "max_thickness_ms": 40})
    assert r.status_code == 200
    d = r.json()
    assert len(d["synthetics"]) == 3 and len(d["synthetics"][0]) == 21 and len(d["synthetics"][0][0]) == 200
    assert len(d["time_ms"]) == 200 and len(d["thickness_ms"]) == 21
    assert d["layer_source"].startswith("rpm:example")


def test_wedge_manual_layers_endpoint(dash_client):
    body = {
        "rpm": None, "n_traces": 5, "n_samples": 100, "reservoir_top_sample": 30, "max_thickness_ms": 20,
        "layers": {
            "upper_shale": {"vp": 2500, "vs": 1200, "rho": 2.3},
            "reservoir": {"vp": 2200, "vs": 1100, "rho": 2.15},
            "lower_shale": {"vp": 2500, "vs": 1200, "rho": 2.3},
        },
    }
    r = dash_client.post("/api/preview/wedge", json=body)
    assert r.status_code == 200 and r.json()["layer_source"] == "manual"


@pytest.mark.parametrize(
    "body, field",
    [
        ({"fluid": "water"}, "fluid"),
        ({"n_samples": 100, "reservoir_top_sample": 95, "max_thickness_ms": 60}, "reservoir_top_sample"),
        ({"min_thickness_ms": 50, "max_thickness_ms": 10}, "max_thickness_ms"),
        ({"n_traces": 500, "n_samples": 1500}, "n_traces"),
        ({"n_traces": 1}, "n_traces"),
        ({"rpm": None}, "rpm"),
        ({"incident_angles": [95]}, "incident_angles.0"),
        ({"layers": {"upper_shale": {"vp": -1, "vs": 1, "rho": 1}, "reservoir": {"vp": 1, "vs": 1, "rho": 1},
                     "lower_shale": {"vp": 1, "vs": 1, "rho": 1}}}, "layers.upper_shale.vp"),
    ],
)
def test_wedge_validation(dash_client, body, field):
    r = dash_client.post("/api/preview/wedge", json=body)
    assert r.status_code == 422, r.text
    assert field in r.json()["fields"]


def test_bandpass_matches_the_pipeline_filter_and_spans_the_ranges(dash_client):
    from datagenerator.Seismic import apply_butterworth_bandpass, derive_butterworth_bandpass

    r = dash_client.post("/api/preview/bandpass", json={"bandwidth_low": [3, 6], "bandwidth_high": [20, 35], "bandwidth_ord": 4, "digi": 4})
    assert r.status_code == 200, r.text
    cases = r.json()["cases"]
    assert (cases["widest"]["low_hz"], cases["widest"]["high_hz"]) == (3, 35)
    assert (cases["narrowest"]["low_hz"], cases["narrowest"]["high_hz"]) == (6, 20)
    typical = cases["typical"]
    gain, freq = np.array(typical["gain"]), np.array(typical["frequency_hz"])
    assert gain[np.argmin(abs(freq - 12))] > 0.95 and gain[np.argmin(abs(freq - 1))] < 0.05

    # The impulse response is exactly the pipeline's filtfilt Butterworth.
    spike = np.zeros(1024)
    spike[512] = 1.0
    b, a = derive_butterworth_bandpass(4.5, 27.5, 4, order=4)
    h = apply_butterworth_bandpass(spike, b, a)
    centre = typical["time_ms"].index(0)
    assert typical["amplitude"][centre] == pytest.approx(1.0)
    assert typical["amplitude"][centre + 3] == pytest.approx(h[515] / h[512], abs=1e-5)


def test_bandpass_rejects_high_cut_above_nyquist(dash_client):
    r = dash_client.post("/api/preview/bandpass", json={"bandwidth_high": [20, 90], "digi": 8})
    assert r.status_code == 422 and "bandwidth_high" in r.json()["fields"]


def test_wedge_uses_pipeline_bandpass_when_given(dash_client):
    body = {"n_traces": 5, "n_samples": 120, "reservoir_top_sample": 40, "max_thickness_ms": 20,
            "bandwidth_low": [3, 6], "bandwidth_high": [20, 35], "bandwidth_ord": 4}
    d = dash_client.post("/api/preview/wedge", json=body).json()
    assert d["wavelet"]["kind"] == "butterworth_bandpass" and d["wavelet"]["low_hz"] == 4.5


def test_gather_endpoint_one_trace_per_angle(dash_client):
    r = dash_client.post("/api/preview/gather", json={"angle_min": 0, "angle_max": 40, "angle_step": 5, "fluid": "gas"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["angles_deg"] == [0, 5, 10, 15, 20, 25, 30, 35, 40]
    assert len(d["traces"]) == 9 and len(d["traces"][0]) == len(d["time_ms"])
    assert d["wavelet"]["kind"] == "butterworth_bandpass"


def test_gather_endpoint_validates_angle_range(dash_client):
    r = dash_client.post("/api/preview/gather", json={"angle_min": 30, "angle_max": 10})
    assert r.status_code == 422 and "angle_max" in r.json()["fields"]
