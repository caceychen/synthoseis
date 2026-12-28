"""Pre-stack angle gathers (config ``angle_gathers``)."""
import os
from pathlib import Path

import numpy as np
import pytest

from datagenerator.angle_gathers import angle_gather_errors, gather_angles, parse_angle_gathers


def test_gather_angles_include_both_ends():
    assert gather_angles(5, 45, 2) == tuple(float(a) for a in range(5, 46, 2))
    assert gather_angles(0, 30, 7.5) == (0.0, 7.5, 15.0, 22.5, 30.0)


@pytest.mark.parametrize(
    "raw, field",
    [
        ({"enabled": True, "angle_min": 30, "angle_max": 10}, "angle_gathers.angle_max"),
        ({"enabled": True, "angle_max": 75}, "angle_gathers.angle_max"),
        ({"enabled": True, "angle_step": 0}, "angle_gathers.angle_step"),
        ({"enabled": True, "angle_min": 0, "angle_max": 60, "angle_step": 0.5}, "angle_gathers.angle_step"),
        ({"enabled": "yes"}, "angle_gathers.enabled"),
        ({"enabled": True, "angles": [1, 2]}, "angle_gathers"),
    ],
)
def test_invalid_settings_are_attributed_to_the_field(raw, field):
    assert field in angle_gather_errors(raw)
    with pytest.raises(ValueError):
        parse_angle_gathers(raw)


def test_disabled_or_missing_gathers_resolve_no_angles():
    assert parse_angle_gathers(None)["angles"] == ()
    assert parse_angle_gathers({"enabled": False})["angles"] == ()


def test_api_validation_reports_gather_fields():
    from api.validation import validate_config

    res = validate_config({"angle_gathers": {"enabled": True, "angle_min": 40, "angle_max": 20}})
    assert "angle_max must be >= " in res["errors"]["angle_gathers.angle_max"]


def _stores(work):
    import zarr

    out = {}
    for root, dirs, _ in os.walk(work):
        for d in list(dirs):
            if d.endswith(".zarr"):
                dirs.remove(d)
                key = os.path.relpath(os.path.join(root, d), work).rsplit("_", 2)[0]
                out[key] = {n: np.asarray(a[:]) for n, a in zarr.open_group(os.path.join(root, d), mode="r").arrays()}
    return out


@pytest.mark.slow
def test_gather_matches_stack_and_leaves_other_outputs_unchanged(tmp_path):
    """Gathers add one store and draw no random numbers: every other array is identical."""
    import xarray as xr
    from main import build_model
    from tests.test_reproducibility import _base_config

    factors = dict(layershiftsamples=60, RPshiftsamples=10, shalerho_factor=1.0, shalevp_factor=1.0,
                   shalevs_factor=1.0, sandrho_factor=1.0, sandvp_factor=1.0, sandvs_factor=1.0,
                   nearfactor=1.0, midfactor=1.0, farfactor=1.0)
    runs = {}
    for name, gathers in (("off", None), ("on", {"enabled": True, "angle_min": 3, "angle_max": 27, "angle_step": 4})):
        run_dir = tmp_path / name
        run_dir.mkdir()
        extra = {"angle_gathers": gathers} if gathers else {}
        cfg = _base_config(run_dir, seed_global_numpy_rng=True, signal_to_noise_ratio_db=[19, 19.5, 20], **extra)
        runs[name] = Path(build_model(cfg, name, test_mode=None, rpm_factors=factors, seed=3))

    off, on = _stores(runs["off"]), _stores(runs["on"])
    assert set(on) - set(off) == {"seismic/angle_gather"}
    for key in off:
        for var in off[key]:
            np.testing.assert_array_equal(off[key][var], on[key][var], err_msg=f"{key}/{var}")

    gather_path = next(p for p in (runs["on"] / "seismic").iterdir() if p.name.startswith("angle_gather_"))
    da = xr.open_zarr(gather_path)["amplitude"]
    assert da.dims == ("angle", "inline", "crossline", "time")
    np.testing.assert_allclose(da["angle"].values, np.arange(3, 28, 4))
    assert da.attrs["sample_rate_ms"] == 4 and "bandpass_low_hz" in da.attrs
    values = da.values
    assert np.isfinite(values).all()
    np.testing.assert_allclose(np.mean([values[i].std() for i in range(values.shape[0])]), 100, rtol=1e-3)

    # The 15-degree gather trace volume is the 15-degree RFC stack up to scale and noise mixing.
    stack = on["seismic/seismicCubes_RFC__15_degrees"]["amplitude"]
    gather_15 = values[list(da["angle"].values).index(15)]
    assert stack.shape == gather_15.shape
    assert np.corrcoef(stack.ravel(), gather_15.ravel())[0, 1] > 0.95
