"""Fast, synchronous physics previews (RPM trends, AVO crossplot, wavelet, wedge).

Ported in spirit from geocrawler's ``app/compute.py`` but returning plain
JSON-serialisable data (plotting happens in the browser) and built on this
repository's own components:

* rock-physics trends come from the ``rockphysics`` package (the same classes
  ``select_rpm`` hands to the real pipeline), so the preview cannot drift from
  what a run uses;
* reflectivity comes from ``datagenerator.zoeppritz_kernel`` (the pipeline's
  Zoeppritz kernel) rather than a separate implementation.

There is deliberately no dependency on the geocrawler ``WedgeModel`` /
``ava`` modules (they are not part of this repo, see ADR 0004): the wedge here
is a ~40-line convolutional model that only needs two reflectivities.

All functions raise :class:`PreviewError` (a ``ValueError``) for inputs the
models cannot handle; the API layer maps those to HTTP 422.
"""
from __future__ import annotations

import importlib
import inspect
import re
from types import SimpleNamespace
from typing import Any

import numpy as np

UNITS = {"depth": "m", "vp": "m/s", "vs": "m/s", "rho": "g/cc", "time": "ms", "frequency": "Hz"}

#: Hard limit on points in any returned array dimension / total payload.
MAX_DEPTH_POINTS = 5000
MAX_WEDGE_VALUES = 400_000  # n_angles * n_traces * n_samples

#: (vp m/s, vs m/s, rho g/cc) upper then lower half-space for the classic AVO
#: classes.  Representative values carried over from geocrawler's crossplot.
AVO_CLASS_PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "I": ((2650, 1400, 2.35), (3200, 1700, 2.50)),
    "IIp": ((2500, 1200, 2.30), (2600, 1300, 2.32)),
    "II": ((2500, 1200, 2.30), (2500, 1300, 2.28)),
    "III": ((2500, 1200, 2.30), (2200, 1100, 2.15)),
    "IV": ((2500, 1200, 2.30), (2300, 1400, 2.25)),
}

FLUIDS = ("brine", "oil", "gas")


class PreviewError(ValueError):
    """Input the physics model cannot handle (maps to HTTP 422).

    ``field`` optionally names the request field to attach the message to.
    """

    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


# --------------------------------------------------------------------------- #
# RPM access
# --------------------------------------------------------------------------- #

def supported_rpm_projects() -> list[str]:
    """Project names accepted by ``rockphysics.select_rpm`` (single source of truth).

    ``select_rpm`` calls ``sys.exit(1)`` for unknown names, so callers must
    check against this list first.  The names are read from its source so that
    adding a new ``if cfg.project == "foo":`` branch is picked up automatically.
    """
    from rockphysics.RockPropertyModels import select_rpm

    src = inspect.getsource(select_rpm)
    return sorted(set(re.findall(r"cfg\.project\s*==\s*['\"]([\w\-]+)['\"]", src)))


def get_rpm(name: str):
    """Instantiate the RPM that ``select_rpm`` would pick for project ``name``."""
    known = supported_rpm_projects()
    if name not in known:
        raise PreviewError(f"unknown rpm '{name}'; available: {', '.join(known)}", field="rpm")
    from rockphysics.RockPropertyModels import select_rpm

    # cube_shape/digi are only used by create_1d_trends when z is None.
    return select_rpm(SimpleNamespace(project=name, cube_shape=(1, 1, 1), digi=1))


def _trends(rpm, z: np.ndarray) -> dict[str, np.ndarray]:
    # Both bundled RPMs take store_in_hdf; pass False so nothing is written.
    d = rpm.create_1d_trends(z=z, store_in_hdf=False)
    for key, arr in d.items():
        if not np.all(np.isfinite(arr)):
            raise PreviewError(
                f"rpm trend '{key}' is not finite over the requested depth range; "
                "choose a range inside the model's validity limits"
            )
    return d


def _props_at(trends: dict[str, np.ndarray], prefix: str, idx: int = 0) -> tuple[float, float, float]:
    return (
        float(trends[f"{prefix}_vp"][idx]),
        float(trends[f"{prefix}_vs"][idx]),
        float(trends[f"{prefix}_rho"][idx]),
    )


# --------------------------------------------------------------------------- #
# Reflectivity
# --------------------------------------------------------------------------- #

def reflectivity(upper: tuple[float, float, float], lower: tuple[float, float, float],
                 angles_deg) -> np.ndarray:
    """Zoeppritz PP reflectivity of one interface for each angle (float64, shape ``(n_ang,)``)."""
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    angles = np.asarray(angles_deg, dtype=float)
    vp = np.array([[[upper[0], lower[0]]]], dtype=np.float32)
    vs = np.array([[[upper[1], lower[1]]]], dtype=np.float32)
    rho = np.array([[[upper[2], lower[2]]]], dtype=np.float32)
    out = np.zeros((len(angles), 1, 1, 1), dtype=np.float32)
    compute_rfc_volumes(vp, vs, rho, angles, out)
    return out[:, 0, 0, 0].astype(np.float64)


def shuey_intercept_gradient(upper, lower) -> tuple[float, float]:
    """Aki-Richards / Shuey two-term intercept ``A`` and gradient ``B``.

    ``Rpp(theta) ~= A + B sin^2(theta)`` with
    ``A = (dVp/Vp + dRho/Rho) / 2`` and
    ``B = dVp/(2 Vp) - 2 (Vs/Vp)^2 (dRho/Rho + 2 dVs/Vs)``.
    (geocrawler's crossplot omitted the factor 2 on the dVs term.)
    """
    vp1, vs1, r1 = upper
    vp2, vs2, r2 = lower
    vp, vs, rho = (vp1 + vp2) / 2, (vs1 + vs2) / 2, (r1 + r2) / 2
    dvp, dvs, drho = (vp2 - vp1) / vp, (vs2 - vs1) / vs, (r2 - r1) / rho
    a = 0.5 * (dvp + drho)
    b = 0.5 * dvp - 2.0 * (vs / vp) ** 2 * (drho + 2.0 * dvs)
    return float(a), float(b)


def _round(a, nd: int = 6) -> list:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


# --------------------------------------------------------------------------- #
# 1. RPM depth trends
# --------------------------------------------------------------------------- #

def rpm_trends(rpm_name: str, z_min: float, z_max: float, z_step: float) -> dict[str, Any]:
    if z_min < 0:
        raise PreviewError("z_min must be >= 0")
    if z_max <= z_min:
        raise PreviewError("z_max must be greater than z_min", field="z_max")
    if z_step <= 0:
        raise PreviewError("z_step must be > 0", field="z_step")
    n = int((z_max - z_min) // z_step) + 1
    if n > MAX_DEPTH_POINTS:
        raise PreviewError(
            f"{n} depth samples requested; the limit is {MAX_DEPTH_POINTS}. Increase z_step.",
            field="z_step",
        )
    z = np.arange(z_min, z_max + z_step * 1e-9, z_step, dtype=np.float32)
    d = _trends(get_rpm(rpm_name), z)
    curves: dict[str, dict[str, list]] = {}
    for lith in ("shale", "brine_sand", "oil_sand", "gas_sand"):
        curves[lith] = {p: _round(d[f"{lith}_{p}"], 4) for p in ("vp", "vs", "rho")}
    return {
        "rpm": rpm_name,
        "depth_m": _round(z, 3),
        "curves": curves,
        "units": {k: UNITS[k] for k in ("depth", "vp", "vs", "rho")},
    }


# --------------------------------------------------------------------------- #
# 2. AVO crossplot
# --------------------------------------------------------------------------- #

def _avo_point(label: str, kind: str, upper, lower, angles) -> dict[str, Any]:
    a, b = shuey_intercept_gradient(upper, lower)
    rpp = reflectivity(upper, lower, angles)
    return {
        "label": label,
        "kind": kind,
        "intercept": round(a, 6),
        "gradient": round(b, 6),
        "upper": {"vp": upper[0], "vs": upper[1], "rho": upper[2]},
        "lower": {"vp": lower[0], "vs": lower[1], "rho": lower[2]},
        "rpp": [{"angle_deg": float(t), "rpp": round(float(r), 6)} for t, r in zip(angles, rpp)],
    }


def avo_crossplot(rpm_name: str, depth_m: float, angles_deg: list[float],
                  include_reference_classes: bool = True) -> dict[str, Any]:
    """Intercept/gradient of shale-over-sand at ``depth_m`` for brine/oil/gas, plus class presets.

    ``intercept``/``gradient`` are the analytic Shuey terms; ``rpp`` is the exact
    Zoeppritz reflectivity at the requested angles (for an R(theta) plot).
    """
    if not angles_deg:
        raise PreviewError("incident_angles must contain at least one angle")
    if depth_m < 0:
        raise PreviewError("depth_m must be >= 0")
    d = _trends(get_rpm(rpm_name), np.array([depth_m], dtype=np.float32))
    shale = _props_at(d, "shale")
    points = [
        _avo_point(f"{fluid} sand @ {depth_m:g} m", "rpm_fluid", shale, _props_at(d, f"{fluid}_sand"), angles_deg)
        for fluid in FLUIDS
    ]
    for p, fluid in zip(points, FLUIDS):
        p["fluid"] = fluid
    if include_reference_classes:
        for cls, (up, lo) in AVO_CLASS_PRESETS.items():
            p = _avo_point(f"Class {cls}", "reference_class", up, lo, angles_deg)
            p["avo_class"] = cls
            points.append(p)
    return {
        "rpm": rpm_name,
        "depth_m": depth_m,
        "incident_angles": [float(a) for a in angles_deg],
        "points": points,
        "axes": {"x": "intercept (A)", "y": "gradient (B)"},
        "units": {"vp": "m/s", "vs": "m/s", "rho": "g/cc"},
    }


# --------------------------------------------------------------------------- #
# 3. Wavelet
# --------------------------------------------------------------------------- #

def ricker(peak_hz: float, digi_ms: float, half_length_ms: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase Ricker wavelet ``(time_ms, amplitude)``, odd length, centred on t=0."""
    if peak_hz <= 0:
        raise PreviewError("peak_hz must be > 0")
    if digi_ms <= 0:
        raise PreviewError("digi must be > 0")
    if half_length_ms is None:
        half_length_ms = 1500.0 / peak_hz  # ~1.5 periods each side: effectively zero beyond
    half = max(int(np.ceil(half_length_ms / digi_ms)), 1)
    t = np.arange(-half, half + 1) * digi_ms
    arg = (np.pi * peak_hz * t / 1000.0) ** 2
    return t, (1.0 - 2.0 * arg) * np.exp(-arg)


def wavelet(peak_hz: float, digi_ms: float) -> dict[str, Any]:
    t, w = ricker(peak_hz, digi_ms)
    nfft = int(2 ** np.ceil(np.log2(max(len(w) * 8, 256))))
    spec = np.abs(np.fft.rfft(w, nfft))
    freq = np.fft.rfftfreq(nfft, d=digi_ms / 1000.0)
    keep = freq <= min(freq[-1], max(peak_hz * 4, 10.0))
    return {
        "kind": "ricker",
        "peak_hz": peak_hz,
        "digi_ms": digi_ms,
        "time_ms": _round(t, 3),
        "amplitude": _round(w),
        "spectrum": {
            "frequency_hz": _round(freq[keep], 3),
            "amplitude": _round(spec[keep] / spec.max()),
        },
        "units": {"time": "ms", "frequency": "Hz"},
    }


# --------------------------------------------------------------------------- #
# 3b. Production bandpass filter (what every angle stack and gather goes through)
# --------------------------------------------------------------------------- #

def _check_bandpass(low_hz: float, high_hz: float, order: int, digi_ms: float) -> None:
    nyquist = 500.0 / digi_ms
    if not 0 < low_hz < high_hz:
        raise PreviewError("low-cut must be > 0 and below the high-cut", field="bandwidth_high")
    if high_hz >= nyquist:
        raise PreviewError(
            f"high-cut {high_hz:g} Hz must be below the Nyquist frequency ({nyquist:g} Hz at {digi_ms:g} ms)",
            field="bandwidth_high",
        )
    if order < 1:
        raise PreviewError("bandwidth_ord must be >= 1", field="bandwidth_ord")


def apply_bandpass(data: np.ndarray, low_hz: float, high_hz: float, order: int, digi_ms: float) -> np.ndarray:
    """The pipeline's zero-phase Butterworth bandpass along the last axis (``Seismic.apply_bandlimits``)."""
    from datagenerator.Seismic import apply_butterworth_bandpass, derive_butterworth_bandpass

    _check_bandpass(low_hz, high_hz, order, digi_ms)
    b, a = derive_butterworth_bandpass(low_hz, high_hz, digi_ms, order=order)
    return apply_butterworth_bandpass(data, b, a)


def bandpass_case(low_hz: float, high_hz: float, order: int, digi_ms: float, n: int = 1024) -> dict[str, Any]:
    """Impulse response and gain of the production filter for one low/high-cut pair."""
    spike = np.zeros(n)
    spike[n // 2] = 1.0
    h = apply_bandpass(spike, low_hz, high_hz, order, digi_ms)
    gain = np.abs(np.fft.rfft(h))
    freq = np.fft.rfftfreq(n, d=digi_ms / 1000.0)
    peak = np.abs(h).max()
    idx = np.nonzero(np.abs(h) > 0.01 * peak)[0]
    half = int(max(n // 2 - idx.min(), idx.max() - n // 2)) + 2
    lo, hi = max(0, n // 2 - half), min(n, n // 2 + half + 1)
    keep = freq <= min(freq[-1], high_hz * 2.0)
    return {
        "low_hz": round(float(low_hz), 3),
        "high_hz": round(float(high_hz), 3),
        "time_ms": _round((np.arange(lo, hi) - n // 2) * digi_ms, 3),
        "amplitude": _round(h[lo:hi] / peak),
        "frequency_hz": _round(freq[keep], 3),
        "gain": _round(gain[keep]),
    }


def bandpass(bandwidth_low: list[float], bandwidth_high: list[float], order: int, digi_ms: float) -> dict[str, Any]:
    """Filter responses spanning the configured low/high-cut ranges.

    A run draws its low-cut uniformly from ``bandwidth_low`` and its high-cut
    from ``bandwidth_high``: the "widest" and "narrowest" cases bound every
    possible run, "typical" uses the middle of both ranges.
    """
    if bandwidth_low[0] > bandwidth_low[1]:
        raise PreviewError("bandwidth_low must be [min, max]", field="bandwidth_low")
    if bandwidth_high[0] > bandwidth_high[1]:
        raise PreviewError("bandwidth_high must be [min, max]", field="bandwidth_high")
    cases = {
        "widest": (bandwidth_low[0], bandwidth_high[1]),
        "typical": (float(np.mean(bandwidth_low)), float(np.mean(bandwidth_high))),
        "narrowest": (bandwidth_low[1], bandwidth_high[0]),
    }
    return {
        "order": order,
        "digi_ms": digi_ms,
        "nyquist_hz": 500.0 / digi_ms,
        "cases": {name: bandpass_case(lo, hi, order, digi_ms) for name, (lo, hi) in cases.items()},
        "description": "Zero-phase (forward-backward) Butterworth bandpass, as applied to every angle stack and gather",
    }


def typical_bandpass(bandwidth_low: list[float], bandwidth_high: list[float], order: int) -> tuple[float, float, int]:
    return float(np.mean(bandwidth_low)), float(np.mean(bandwidth_high)), int(order)


# --------------------------------------------------------------------------- #
# 4. Wedge gather
# --------------------------------------------------------------------------- #

def wedge(
    *,
    rpm_name: str | None,
    depth_m: float,
    fluid: str,
    angles_deg: list[float],
    min_thickness_ms: float,
    max_thickness_ms: float,
    n_traces: int,
    n_samples: int,
    reservoir_top_sample: int,
    digi_ms: float,
    wavelet_hz: float = 30.0,
    layers: dict[str, tuple[float, float, float]] | None = None,
    bandpass_filter: tuple[float, float, int] | None = None,
) -> dict[str, Any]:
    """Reservoir wedge between two shales, bandlimited like the pipeline.

    With ``bandpass_filter=(low_hz, high_hz, order)`` the reflectivity goes
    through the pipeline's zero-phase Butterworth bandpass (what the angle
    stacks and gathers use); without it, it is convolved with a Ricker wavelet
    of ``wavelet_hz`` (kept for API compatibility).

    Layer properties come from ``layers`` if given, else from the RPM at
    ``depth_m`` (shale / ``fluid`` sand / shale).  Reflectivity is Zoeppritz at
    each angle for three interface types: top (upper->reservoir), base
    (reservoir->lower) and, where the wedge has pinched out, upper->lower.
    The reflection of an interface between sample ``k-1`` and ``k`` is placed on
    sample ``k``.
    """
    from scipy.signal import fftconvolve

    if fluid not in FLUIDS:
        raise PreviewError(f"fluid must be one of {', '.join(FLUIDS)}", field="fluid")
    if not angles_deg:
        raise PreviewError("incident_angles must contain at least one angle", field="incident_angles")
    if max_thickness_ms < min_thickness_ms:
        raise PreviewError("max_thickness_ms must be >= min_thickness_ms", field="max_thickness_ms")
    n_ang = len(angles_deg)
    if n_ang * n_traces * n_samples > MAX_WEDGE_VALUES:
        raise PreviewError(
            f"{n_ang} angles x {n_traces} traces x {n_samples} samples exceeds the "
            f"{MAX_WEDGE_VALUES} value limit; reduce n_traces or n_samples",
            field="n_traces",
        )
    max_thick_s = int(np.ceil(max_thickness_ms / digi_ms))
    if reservoir_top_sample + max_thick_s + 1 >= n_samples:
        raise PreviewError(
            f"wedge does not fit: reservoir_top_sample ({reservoir_top_sample}) + max thickness "
            f"({max_thick_s} samples) + 1 must be < n_samples ({n_samples})",
            field="reservoir_top_sample",
        )

    if layers is not None:
        upper, res, lower = layers["upper_shale"], layers["reservoir"], layers["lower_shale"]
        source = "manual"
    else:
        if rpm_name is None:
            raise PreviewError("either rpm or layers must be provided", field="rpm")
        d = _trends(get_rpm(rpm_name), np.array([depth_m], dtype=np.float32))
        upper = lower = _props_at(d, "shale")
        res = _props_at(d, f"{fluid}_sand")
        source = f"rpm:{rpm_name}@{depth_m:g}m"

    top_rc = reflectivity(upper, res, angles_deg)
    base_rc = reflectivity(res, lower, angles_deg)
    thin_rc = reflectivity(upper, lower, angles_deg)

    thick_ms = np.linspace(min_thickness_ms, max_thickness_ms, n_traces)
    thick_s = np.rint(thick_ms / digi_ms).astype(int)
    rc = np.zeros((n_ang, n_traces, n_samples))
    top = reservoir_top_sample
    for t, ns in enumerate(thick_s):
        if ns == 0:
            rc[:, t, top] = thin_rc
        else:
            rc[:, t, top] = top_rc
            rc[:, t, top + ns] = base_rc

    if bandpass_filter is not None:
        low, high, order = bandpass_filter
        synth = apply_bandpass(rc, low, high, order, digi_ms)
        case = bandpass_case(low, high, order, digi_ms)
        wt, w = np.asarray(case["time_ms"]), np.asarray(case["amplitude"])
        wavelet_info = {"kind": "butterworth_bandpass", "low_hz": low, "high_hz": high, "order": order}
    else:
        wt, w = ricker(wavelet_hz, digi_ms)
        synth = fftconvolve(rc, w[None, None, :], mode="same", axes=-1)
        wavelet_info = {"kind": "ricker", "peak_hz": wavelet_hz}

    def layer(p):
        return {"vp": p[0], "vs": p[1], "rho": p[2]}

    return {
        "angles_deg": [float(a) for a in angles_deg],
        "time_ms": _round(np.arange(n_samples) * digi_ms, 3),
        "thickness_ms": _round(thick_s * digi_ms, 3),
        "synthetics": _round(synth),  # [angle][trace][sample]
        "rc_top": _round(top_rc),     # [angle]
        "rc_base": _round(base_rc),   # [angle]
        "wavelet": {"time_ms": _round(wt, 3), "amplitude": _round(w), **wavelet_info},
        "layers": {"upper_shale": layer(upper), "reservoir": layer(res), "lower_shale": layer(lower)},
        "layer_source": source,
        "axes": {"x": "trace (reservoir thickness, ms)", "y": "time (ms)"},
        "units": {"time": "ms", "vp": "m/s", "vs": "m/s", "rho": "g/cc"},
    }


# --------------------------------------------------------------------------- #
# 5. Pre-stack angle gather of one reservoir
# --------------------------------------------------------------------------- #

def angle_gather(
    *,
    rpm_name: str,
    depth_m: float,
    fluid: str,
    thickness_ms: float,
    angles_deg: list[float],
    digi_ms: float,
    bandpass_filter: tuple[float, float, int],
    n_samples: int = 160,
) -> dict[str, Any]:
    """One trace per angle for shale / ``fluid`` sand of ``thickness_ms`` / shale.

    Same physics as a pipeline gather (Zoeppritz at every angle, production
    bandpass) for a single reservoir instead of the 3-D model; no noise.
    """
    top = n_samples // 3
    w = wedge(
        rpm_name=rpm_name, depth_m=depth_m, fluid=fluid, angles_deg=angles_deg,
        min_thickness_ms=thickness_ms, max_thickness_ms=thickness_ms, n_traces=2,
        n_samples=n_samples, reservoir_top_sample=top, digi_ms=digi_ms,
        bandpass_filter=bandpass_filter,
    )
    return {
        "angles_deg": w["angles_deg"],
        "time_ms": w["time_ms"],
        "traces": [tr[0] for tr in w["synthetics"]],  # [angle][sample]
        "rc_top": w["rc_top"],
        "rc_base": w["rc_base"],
        "thickness_ms": w["thickness_ms"][0],
        "reservoir_top_ms": top * digi_ms,
        "layers": w["layers"],
        "layer_source": w["layer_source"],
        "wavelet": w["wavelet"],
    }
