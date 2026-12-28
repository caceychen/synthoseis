"""Configuration of the opt-in pre-stack angle gathers (config key ``angle_gathers``).

An angle gather holds one bandlimited reflectivity trace per incidence angle
from ``angle_min`` to ``angle_max`` in steps of ``angle_step`` (degrees), for
every inline/crossline position.  It is written next to the angle stacks as
``seismic/angle_gather_<stamp>.zarr`` with dimensions
``(angle, inline, crossline, time)``.

Shared by ``datagenerator.Parameters`` (fails the run fast) and
``api.validation`` (per-field dashboard messages), so the two cannot disagree.
"""
from __future__ import annotations

from typing import Any

#: Incidence angles allowed in a gather (degrees). Beyond ~60 degrees the
#: Zoeppritz response passes the critical angle for typical shale/sand contrasts.
ANGLE_RANGE: tuple[float, float] = (0.0, 60.0)
STEP_RANGE: tuple[float, float] = (0.5, 30.0)
MAX_ANGLES = 61

DEFAULTS: dict[str, Any] = {"enabled": False, "angle_min": 5, "angle_max": 45, "angle_step": 2}
_KEYS = ("enabled", "angle_min", "angle_max", "angle_step")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def gather_angles(angle_min: float, angle_max: float, angle_step: float) -> tuple[float, ...]:
    """Angles ``angle_min, angle_min + step, ...`` up to and including ``angle_max``."""
    n = int((angle_max - angle_min) / angle_step + 1e-9) + 1
    return tuple(round(angle_min + i * angle_step, 6) for i in range(n))


def angle_gather_errors(raw: Any) -> dict[str, str]:
    """``{"angle_gathers.<field>": message}`` for an invalid ``angle_gathers`` value."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        return {"angle_gathers": "angle_gathers must be an object"}
    errors: dict[str, str] = {}
    unknown = sorted(set(raw) - set(_KEYS))
    if unknown:
        errors["angle_gathers"] = f"unknown angle_gathers key(s): {', '.join(unknown)}"
    cfg = {**DEFAULTS, **raw}
    if not isinstance(cfg["enabled"], bool):
        errors["angle_gathers.enabled"] = "angle_gathers.enabled must be true or false"
    lo, hi = ANGLE_RANGE
    for key in ("angle_min", "angle_max"):
        v = cfg[key]
        if not _is_num(v):
            errors[f"angle_gathers.{key}"] = f"angle_gathers.{key} must be a number"
        elif not lo <= v <= hi:
            errors[f"angle_gathers.{key}"] = f"angle_gathers.{key} must be between {lo:g} and {hi:g} degrees (got {v:g})"
    step = cfg["angle_step"]
    if not _is_num(step):
        errors["angle_gathers.angle_step"] = "angle_gathers.angle_step must be a number"
    elif not STEP_RANGE[0] <= step <= STEP_RANGE[1]:
        errors["angle_gathers.angle_step"] = (
            f"angle_gathers.angle_step must be between {STEP_RANGE[0]:g} and {STEP_RANGE[1]:g} degrees (got {step:g})"
        )
    if errors:
        return errors
    if cfg["angle_max"] < cfg["angle_min"]:
        return {"angle_gathers.angle_max": "angle_gathers.angle_max must be >= angle_gathers.angle_min"}
    n = len(gather_angles(cfg["angle_min"], cfg["angle_max"], step))
    if n > MAX_ANGLES:
        return {
            "angle_gathers.angle_step": (
                f"{n} gather angles requested; the limit is {MAX_ANGLES}. Increase angle_step or narrow the range."
            )
        }
    return {}


def parse_angle_gathers(raw: Any) -> dict[str, Any]:
    """Validated settings plus the resolved ``angles`` tuple; raises ``ValueError``."""
    errors = angle_gather_errors(raw)
    if errors:
        raise ValueError("; ".join(errors.values()))
    cfg = {**DEFAULTS, **(raw or {})}
    cfg["angles"] = gather_angles(cfg["angle_min"], cfg["angle_max"], cfg["angle_step"]) if cfg["enabled"] else ()
    return cfg
