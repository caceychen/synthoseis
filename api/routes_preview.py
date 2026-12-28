"""``/api/preview/*`` routes: synchronous physics previews + background geometry preview."""
from __future__ import annotations

import secrets
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field

from api import jobs
from api.previews import geometry as geom
from api.previews import physics
from api.validation import validate_config

router = APIRouter(prefix="/api/preview", tags=["preview"])

DEFAULT_GEOMETRY_TIMEOUT_S = 180.0
#: Worker command; ``{job_dir}`` is substituted by the job manager.  Module-level so tests
#: can swap in a fake (slow / failing) worker.
GEOMETRY_WORKER_ARGV = [sys.executable, "-m", "api.previews.geometry", "{job_dir}"]
_ANGLE = Field(ge=0, le=89)


# --------------------------------------------------------------------------- #
# Request models (Pydantic -> FastAPI 422 with per-field messages)
# --------------------------------------------------------------------------- #

class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RpmTrendsRequest(_Req):
    rpm: str = "example"
    z_min: float = Field(0, ge=0, le=20000)
    z_max: float = Field(5000, gt=0, le=20000)
    z_step: float = Field(50, gt=0, le=5000)


class AvoRequest(_Req):
    rpm: str = "example"
    depth_m: float = Field(2000, ge=0, le=20000)
    incident_angles: list[float] = Field(default=[7, 15, 24], min_length=1, max_length=10)
    include_reference_classes: bool = True


class WaveletRequest(_Req):
    peak_hz: float = Field(30, ge=1, le=200)
    digi: float = Field(4, gt=0, le=16, description="sample interval, ms")


class LayerProps(_Req):
    vp: float = Field(gt=0, description="m/s")
    vs: float = Field(gt=0, description="m/s")
    rho: float = Field(gt=0, description="g/cc")

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.vp, self.vs, self.rho)


class ManualLayers(_Req):
    upper_shale: LayerProps
    reservoir: LayerProps
    lower_shale: LayerProps


class BandpassRequest(_Req):
    bandwidth_low: list[float] = Field(default=[3.0, 6.0], min_length=2, max_length=2)
    bandwidth_high: list[float] = Field(default=[20.0, 35.0], min_length=2, max_length=2)
    bandwidth_ord: int = Field(4, ge=1, le=8)
    digi: float = Field(4, gt=0, le=16, description="sample interval, ms")


class WedgeRequest(_Req):
    rpm: str | None = "example"
    depth_m: float = Field(2000, ge=0, le=20000)
    fluid: str = "gas"
    incident_angles: list[float] = Field(default=[7, 15, 24], min_length=1, max_length=5)
    min_thickness_ms: float = Field(0, ge=0, le=1000)
    max_thickness_ms: float = Field(60, gt=0, le=1000)
    n_traces: int = Field(100, ge=2, le=500)
    n_samples: int = Field(250, ge=20, le=1500)
    reservoir_top_sample: int = Field(100, ge=1, le=1500)
    digi: float = Field(4, gt=0, le=16, description="sample interval, ms")
    wavelet_hz: float = Field(30, ge=1, le=200)
    layers: ManualLayers | None = Field(
        default=None, description="Overrides the RPM-derived shale/reservoir/shale properties"
    )
    #: When all three are given the wedge uses the pipeline bandpass (middle of both ranges)
    #: instead of the Ricker wavelet.
    bandwidth_low: list[float] | None = Field(default=None, min_length=2, max_length=2)
    bandwidth_high: list[float] | None = Field(default=None, min_length=2, max_length=2)
    bandwidth_ord: int | None = Field(default=None, ge=1, le=8)


class GatherRequest(_Req):
    rpm: str = "example"
    depth_m: float = Field(2000, ge=0, le=20000)
    fluid: str = "gas"
    thickness_ms: float = Field(20, ge=0, le=200)
    angle_min: float = 5
    angle_max: float = 45
    angle_step: float = 2
    bandwidth_low: list[float] = Field(default=[3.0, 6.0], min_length=2, max_length=2)
    bandwidth_high: list[float] = Field(default=[20.0, 35.0], min_length=2, max_length=2)
    bandwidth_ord: int = Field(4, ge=1, le=8)
    digi: float = Field(4, gt=0, le=16, description="sample interval, ms")


def _check_angles(angles: list[float], field: str = "incident_angles") -> None:
    for i, a in enumerate(angles):
        if not 0 <= a <= 89:
            _raise_field(f"{field}.{i}", f"incident angle must be between 0 and 89 degrees (got {a:g})")


def _raise_field(field: str, msg: str) -> None:
    """Raise a FastAPI-style 422 for a single field (handler adds the ``fields`` map)."""
    raise RequestValidationError([{"loc": ("body", *field.split(".")), "msg": msg, "type": "value_error"}])


def _physics_call(fn, field_hint: str | None = None, **kw):
    try:
        return fn(**kw)
    except physics.PreviewError as exc:
        _raise_field(exc.field or field_hint or "_", str(exc))


# --------------------------------------------------------------------------- #
# Physics (synchronous)
# --------------------------------------------------------------------------- #

@router.post("/rpm-trends")
def preview_rpm_trends(req: RpmTrendsRequest) -> dict[str, Any]:
    """Vp / Vs / density depth trends of shale and brine/oil/gas sand for an RPM."""
    return _physics_call(physics.rpm_trends, rpm_name=req.rpm, z_min=req.z_min, z_max=req.z_max, z_step=req.z_step)


@router.post("/avo")
def preview_avo(req: AvoRequest) -> dict[str, Any]:
    """AVO intercept/gradient crossplot points (RPM fluids + reference classes) and R(theta)."""
    _check_angles(req.incident_angles)
    return _physics_call(
        physics.avo_crossplot, rpm_name=req.rpm, depth_m=req.depth_m,
        angles_deg=req.incident_angles, include_reference_classes=req.include_reference_classes,
    )


@router.post("/wavelet")
def preview_wavelet(req: WaveletRequest) -> dict[str, Any]:
    """Ricker wavelet (time domain) and its amplitude spectrum."""
    return _physics_call(physics.wavelet, peak_hz=req.peak_hz, digi_ms=req.digi)


@router.post("/wedge")
def preview_wedge(req: WedgeRequest) -> dict[str, Any]:
    """Wedge gather: synthetic traces per incident angle for a thinning reservoir."""
    _check_angles(req.incident_angles)
    layers = None
    if req.layers is not None:
        layers = {k: getattr(req.layers, k).as_tuple() for k in ("upper_shale", "reservoir", "lower_shale")}
    bp = None
    if req.bandwidth_low is not None and req.bandwidth_high is not None and req.bandwidth_ord is not None:
        bp = physics.typical_bandpass(req.bandwidth_low, req.bandwidth_high, req.bandwidth_ord)
    return _physics_call(
        physics.wedge,
        rpm_name=req.rpm, depth_m=req.depth_m, fluid=req.fluid, angles_deg=req.incident_angles,
        min_thickness_ms=req.min_thickness_ms, max_thickness_ms=req.max_thickness_ms,
        n_traces=req.n_traces, n_samples=req.n_samples, reservoir_top_sample=req.reservoir_top_sample,
        digi_ms=req.digi, wavelet_hz=req.wavelet_hz, layers=layers, bandpass_filter=bp,
    )


@router.post("/bandpass")
def preview_bandpass(req: BandpassRequest) -> dict[str, Any]:
    """Impulse response and gain of the pipeline bandpass at the widest / typical / narrowest cuts."""
    return _physics_call(
        physics.bandpass, bandwidth_low=req.bandwidth_low, bandwidth_high=req.bandwidth_high,
        order=req.bandwidth_ord, digi_ms=req.digi,
    )


@router.post("/gather")
def preview_gather(req: GatherRequest) -> dict[str, Any]:
    """Pre-stack angle gather (one trace per angle) of one reservoir, pipeline bandpass, no noise."""
    from datagenerator.angle_gathers import angle_gather_errors, gather_angles

    settings = {"enabled": True, "angle_min": req.angle_min, "angle_max": req.angle_max, "angle_step": req.angle_step}
    for key, msg in angle_gather_errors(settings).items():
        _raise_field(key.split(".", 1)[-1], msg)
    return _physics_call(
        physics.angle_gather,
        rpm_name=req.rpm, depth_m=req.depth_m, fluid=req.fluid, thickness_ms=req.thickness_ms,
        angles_deg=list(gather_angles(req.angle_min, req.angle_max, req.angle_step)), digi_ms=req.digi,
        bandpass_filter=physics.typical_bandpass(req.bandwidth_low, req.bandwidth_high, req.bandwidth_ord),
    )


# --------------------------------------------------------------------------- #
# Geometry (background job)
# --------------------------------------------------------------------------- #

class GeometryParams(_Req):
    """Geometry-related config inputs.  Omitted fields use the example-config defaults."""

    digi: int | None = None
    infill_factor: int | None = None
    thickness_min: int | None = None
    thickness_max: int | None = None
    initial_layer_stdev: list[float] | None = None
    seabed_min_depth: list[int] | None = None
    dip_factor_max: float | None = None
    min_number_faults: int | None = None
    max_number_faults: int | None = None
    sand_layer_thickness: int | None = None
    sand_layer_fraction: dict[str, float] | None = None


class GeometryPreviewRequest(_Req):
    geometry: GeometryParams = Field(default_factory=GeometryParams)
    seed: int | None = Field(default=None, ge=0, lt=2**31, description="random if omitted; echoed back")
    include_faults: bool = True
    grid_size: int = Field(50, ge=30, le=100, description="inline == crossline count of the preview cube")
    n_samples: int = Field(500, ge=300, le=1000, description="time samples of the preview cube")
    timeout_s: float = Field(DEFAULT_GEOMETRY_TIMEOUT_S, ge=1, le=900,
                             description="wall-clock limit once the worker starts; exceeded => status 'timeout'")


def _validate_geometry(spec: dict[str, Any]) -> None:
    """Range/ordering checks on the geometry inputs via the shared config validator."""
    cfg = geom.build_pipeline_config(spec, Path("/tmp"))
    cfg["cube_shape"] = [300, 300, 1250]  # the preview cube is smaller than a run cube; checked by grid_size/n_samples
    result = validate_config(cfg)
    relevant = set(geom.GEOMETRY_DEFAULTS)
    errs = {k: v for k, v in result["errors"].items() if k.split(".")[0] in relevant}
    if errs:
        raise RequestValidationError(
            [{"loc": ("body", "geometry", *k.split(".")), "msg": m, "type": "value_error"} for k, m in errs.items()]
        )


@router.post("/geometry", status_code=202)
def start_geometry_preview(req: GeometryPreviewRequest) -> dict[str, Any]:
    """Start the real Horizons+Faults pipeline on a small cube as a background job.

    Returns ``202`` with ``{job_id, status, seed, ...}``.  Poll
    ``GET /api/preview/geometry/{job_id}``; cancel with ``DELETE``.
    """
    spec: dict[str, Any] = {
        "geometry": {k: v for k, v in req.geometry.model_dump().items() if v is not None},
        "seed": req.seed if req.seed is not None else secrets.randbelow(2**31),
        "include_faults": req.include_faults,
        "grid_size": req.grid_size,
        "n_samples": req.n_samples,
    }
    _validate_geometry(spec)
    try:
        job = jobs.get_manager().submit(
            "geometry_preview",
            GEOMETRY_WORKER_ARGV,
            spec=spec,
            timeout_s=req.timeout_s,
            meta={"seed": spec["seed"], "include_faults": req.include_faults,
                  "grid_size": req.grid_size, "n_samples": req.n_samples},
        )
    except jobs.QueueFull as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return job.to_dict()


def _get_job(job_id: str) -> jobs.Job:
    job = jobs.get_manager().get(job_id)
    if job is None or job.kind != "geometry_preview":
        raise HTTPException(status_code=404, detail=f"Geometry preview job '{job_id}' not found (jobs are kept in memory for 1 h)")
    return job


@router.get("/geometry/{job_id}")
def get_geometry_preview(job_id: str) -> dict[str, Any]:
    """Job status; ``result`` is included once ``status == 'complete'``.

    ``status`` is one of ``queued, running, complete, failed, timeout, cancelled``.
    ``message`` explains failed/timeout/cancelled; ``log_tail`` has the worker's last lines.
    """
    job = _get_job(job_id)
    return job.to_dict(include_result=job.status == jobs.COMPLETE)


@router.delete("/geometry/{job_id}")
def cancel_geometry_preview(job_id: str) -> dict[str, Any]:
    """Cancel a queued/running job (kills the worker process group). Idempotent."""
    _get_job(job_id)
    job = jobs.get_manager().cancel(job_id)
    assert job is not None
    return job.to_dict()
