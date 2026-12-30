"""Per-field configuration validation for the dashboard.

``SimulationConfig`` (Pydantic) rejects malformed payloads, but it reports a
single list of errors that is awkward to show next to individual inputs and it
knows nothing about *sensible* ranges.  This module wraps it and adds:

* **range checks** (``FIELD_RANGES``) ported from the geocrawler Panel app's
  parameter bounds (``app/state.py``), applied element-wise to list fields;
* **cross-field checks** (``max_number_faults > min_number_faults``,
  ``thickness_min < thickness_max``, ordered low/high pairs, ...), each
  attributed to the *field the user should edit*;
* **warnings** for configurations that are legal but known to fail or be
  surprising in the pipeline (e.g. ``max_number_faults <= 5`` with the
  stair-case fault mode).  ``min_number_faults == max_number_faults`` is an
  *error*: ``Parameters._fault_settings`` calls ``rng.integers(n, n)``, which
  always raises.  Both legacy rules apply only while ``fault_count_from_config``
  is off; with it on the draw is inclusive (min == max = fixed count) and the
  flag's own rules (``min >= 1``, ``max >= 2``) are reported instead.

The result is always a ``field -> message`` map, keyed by the JSON path of the
offending value (``"max_number_faults"``, ``"sand_layer_fraction.max"``,
``"cube_shape.2"``).  Nothing here touches the filesystem except an optional
``work_folder`` existence warning.
"""
from __future__ import annotations

import os
import tempfile
from typing import Any

from pydantic import ValidationError

from api.config import SimulationConfig
from api.previews.physics import supported_rpm_projects
from datagenerator.angle_gathers import ANGLE_RANGE, MAX_ANGLES, STEP_RANGE, angle_gather_errors

# --------------------------------------------------------------------------- #
# Range tables
# --------------------------------------------------------------------------- #

# field -> (min, max) inclusive.  Scalars.
SCALAR_RANGES: dict[str, tuple[float, float]] = {
    "digi": (1, 8),
    "infill_factor": (1, 20),
    "thickness_min": (1, 20),
    "thickness_max": (2, 50),
    "dip_factor_max": (0, 10),
    "min_number_faults": (0, 20),
    "max_number_faults": (0, 30),
    "pad_samples": (0, 50),
    "bandwidth_ord": (1, 8),
    "sand_layer_thickness": (1, 10),
    "min_closure_voxels_simple": (100, 10000),
    "min_closure_voxels_faulted": (100, 10000),
    "min_closure_voxels_onlap": (100, 10000),
}

# field -> list of (min, max) per element.  Lists.
LIST_RANGES: dict[str, list[tuple[float, float]]] = {
    "cube_shape": [(50, 2000), (50, 2000), (200, 5000)],
    "initial_layer_stdev": [(0.5, 100), (0.5, 100)],
    "seabed_min_depth": [(5, 500), (5, 500)],
    "signal_to_noise_ratio_db": [(0, 20), (0, 20), (0, 20)],
    "bandwidth_low": [(1, 20), (1, 20)],
    "bandwidth_high": [(20, 100), (20, 100)],
    "max_column_height": [(10, 1000), (10, 1000)],
}

# Applied to every element of ``incident_angles`` (degrees).
INCIDENT_ANGLE_RANGE: tuple[float, float] = (0, 89)

# sand_layer_fraction.{min,max}
SAND_FRACTION_RANGE: tuple[float, float] = (0.01, 1.0)


def field_ranges() -> dict[str, Any]:
    """Return the range table as JSON-serialisable data (for ``GET /api/config/ranges``)."""
    out: dict[str, Any] = {}
    for name, (lo, hi) in SCALAR_RANGES.items():
        out[name] = {"min": lo, "max": hi}
    for name, rng in LIST_RANGES.items():
        out[name] = {"items": [{"min": lo, "max": hi} for lo, hi in rng]}
    out["incident_angles"] = {
        "items_min": INCIDENT_ANGLE_RANGE[0],
        "items_max": INCIDENT_ANGLE_RANGE[1],
        "min_length": 1,
        "max_length": 5,
    }
    out["sand_layer_fraction"] = {
        "min": {"min": SAND_FRACTION_RANGE[0], "max": SAND_FRACTION_RANGE[1]},
        "max": {"min": SAND_FRACTION_RANGE[0], "max": SAND_FRACTION_RANGE[1]},
    }
    out["angle_gathers"] = {
        "angle_min": {"min": ANGLE_RANGE[0], "max": ANGLE_RANGE[1]},
        "angle_max": {"min": ANGLE_RANGE[0], "max": ANGLE_RANGE[1]},
        "angle_step": {"min": STEP_RANGE[0], "max": STEP_RANGE[1]},
        "max_angles": MAX_ANGLES,
    }
    return out


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _fmt(v: float) -> str:
    return f"{v:g}"


def _pydantic_errors(exc: ValidationError) -> tuple[dict[str, str], list[str]]:
    """Split Pydantic errors into (field-attributed, model-level) messages."""
    fields: dict[str, str] = {}
    model_level: list[str] = []
    for err in exc.errors():
        msg = err["msg"]
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        loc = [str(p) for p in err["loc"]]
        if not loc:
            model_level.append(msg)
            continue
        key = ".".join(loc)
        fields.setdefault(key, msg)
    return fields, model_level


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def validate_config(raw: Any) -> dict[str, Any]:
    """Validate a raw config payload and return per-field messages.

    Returns ``{"valid": bool, "errors": {field: msg}, "warnings": {field: msg}}``.
    ``valid`` is ``True`` iff ``errors`` is empty.  Never raises for bad input.
    """
    if not isinstance(raw, dict):
        return {
            "valid": False,
            "errors": {"_": "Config must be a JSON object"},
            "warnings": {},
        }

    errors: dict[str, str] = {}
    warnings: dict[str, str] = {}

    # 1. Structural / type validation (Pydantic).
    model_level: list[str] = []
    try:
        SimulationConfig.model_validate(raw)
    except ValidationError as exc:
        errors, model_level = _pydantic_errors(exc)

    def bad(key: str) -> bool:
        """True if this field already has an error (skip dependent checks)."""
        return key in errors or any(k.startswith(key + ".") for k in errors) or key not in raw

    # 2. Scalar ranges.
    for name, (lo, hi) in SCALAR_RANGES.items():
        if bad(name):
            continue
        v = raw[name]
        if _is_num(v) and not lo <= v <= hi:
            errors[name] = f"{name} must be between {_fmt(lo)} and {_fmt(hi)} (got {_fmt(v)})"

    # 3. List element ranges.
    for name, bounds in LIST_RANGES.items():
        if bad(name) or not isinstance(raw[name], list):
            continue
        for i, (lo, hi) in enumerate(bounds[: len(raw[name])]):
            v = raw[name][i]
            if f"{name}.{i}" in errors:
                continue
            if _is_num(v) and not lo <= v <= hi:
                errors[f"{name}.{i}"] = (
                    f"{name}[{i}] must be between {_fmt(lo)} and {_fmt(hi)} (got {_fmt(v)})"
                )

    if not bad("incident_angles") and isinstance(raw["incident_angles"], list):
        lo, hi = INCIDENT_ANGLE_RANGE
        for i, v in enumerate(raw["incident_angles"]):
            if f"incident_angles.{i}" not in errors and _is_num(v) and not lo <= v <= hi:
                errors[f"incident_angles.{i}"] = (
                    f"incident angle must be between {_fmt(lo)} and {_fmt(hi)} degrees (got {_fmt(v)})"
                )
        if 0 < len(raw["incident_angles"]) < 3:
            # Seismic.write_final_cubes_to_disk scales stacks 0, 1, 2 by the near/mid/far factors.
            errors["incident_angles"] = (
                "angle stacks need at least 3 incident angles (near, mid, far); "
                "use angle_gathers for other angle sampling"
            )

    slf = raw.get("sand_layer_fraction")
    if isinstance(slf, dict):
        lo, hi = SAND_FRACTION_RANGE
        for sub in ("min", "max"):
            key = f"sand_layer_fraction.{sub}"
            v = slf.get(sub)
            if key not in errors and _is_num(v) and not lo <= v <= hi:
                errors[key] = f"sand_layer_fraction.{sub} must be between {_fmt(lo)} and {_fmt(hi)} (got {_fmt(v)})"

    # 4. Cross-field rules, attributed to the field the user should change.
    def num(name: str) -> float | None:
        if bad(name):
            return None
        v = raw[name]
        return v if _is_num(v) else None

    def pair(name: str) -> tuple[float, ...] | None:
        if bad(name) or not isinstance(raw[name], list):
            return None
        vals = raw[name]
        if not all(_is_num(x) for x in vals):
            return None
        return tuple(vals)

    mn, mx = num("min_number_faults"), num("max_number_faults")
    # ``fault_count_from_config`` switches every fault mode to an *inclusive* draw from
    # [min, max] (Parameters._draw_fault_count).  Under it min == max is a valid fixed count
    # and the legacy exclusive-draw rules below do not apply; instead the flag's own
    # requirements are reported against the field to edit (they are also enforced, as a
    # model-level error, by SimulationConfig).
    count_from_config = raw.get("fault_count_from_config") is True
    if mn is not None and mx is not None and mn > mx and "max_number_faults" not in errors:
        errors["max_number_faults"] = (
            f"max_number_faults ({_fmt(mx)}) must be >= min_number_faults ({_fmt(mn)})"
        )
    elif count_from_config:
        if mn is not None and mn < 1 and "min_number_faults" not in errors:
            errors["min_number_faults"] = (
                "min_number_faults must be >= 1 when fault_count_from_config is true"
            )
        if mx is not None and mx < 2 and "max_number_faults" not in errors:
            errors["max_number_faults"] = (
                "max_number_faults must be >= 2 when fault_count_from_config is true "
                "(the stair_case and horst_and_graben fault modes need at least 2 faults)"
            )
    elif mn is not None and mx is not None and mn == mx and "max_number_faults" not in errors:
        # Parameters._fault_settings draws rng.integers(min, max) (max exclusive), which
        # raises 'low >= high' when they are equal: the run would always fail.
        errors["max_number_faults"] = (
            f"max_number_faults must be greater than min_number_faults (both {_fmt(mn)}): the fault "
            f"count is drawn from integers(min, max) with max exclusive. For exactly {_fmt(mn)} "
            f"fault(s) use max = {_fmt(mn + 1)}."
        )

    tmin, tmax = num("thickness_min"), num("thickness_max")
    if tmin is not None and tmax is not None and tmin >= tmax and "thickness_max" not in errors:
        errors["thickness_max"] = (
            f"thickness_max ({_fmt(tmax)}) must be greater than thickness_min ({_fmt(tmin)})"
        )

    if isinstance(slf, dict) and _is_num(slf.get("min")) and _is_num(slf.get("max")):
        if slf["min"] >= slf["max"] and "sand_layer_fraction.max" not in errors:
            errors["sand_layer_fraction.max"] = (
                "sand_layer_fraction.max must be greater than sand_layer_fraction.min"
            )

    # Ordered (low, high) pairs.  seabed_min_depth is drawn with rng.integers(low, high),
    # which needs low < high; the others use uniform() so equality is fine.
    for name, strict in (
        ("seabed_min_depth", True),
        ("initial_layer_stdev", False),
        ("bandwidth_low", False),
        ("bandwidth_high", False),
        ("max_column_height", False),
    ):
        p = pair(name)
        if p is None or len(p) != 2 or f"{name}.1" in errors:
            continue
        if (p[0] >= p[1]) if strict else (p[0] > p[1]):
            rel = "greater than" if strict else "greater than or equal to"
            errors[f"{name}.1"] = f"{name}[1] ({_fmt(p[1])}) must be {rel} {name}[0] ({_fmt(p[0])})"

    snr = pair("signal_to_noise_ratio_db")
    if snr is not None and len(snr) == 3:
        if snr[0] > snr[1] and "signal_to_noise_ratio_db.1" not in errors:
            errors["signal_to_noise_ratio_db.1"] = "SNR mode must be >= SNR minimum"
        elif snr[1] > snr[2] and "signal_to_noise_ratio_db.2" not in errors:
            errors["signal_to_noise_ratio_db.2"] = "SNR maximum must be >= SNR mode"

    # 5. Project must be a model that select_rpm knows (otherwise the run sys.exit()s).
    for key, msg in angle_gather_errors(raw.get("angle_gathers")).items():
        errors.setdefault(key, msg)

    proj = raw.get("project")
    if isinstance(proj, str) and "project" not in errors:
        known = supported_rpm_projects()
        if known and proj not in known:
            errors["project"] = (
                f"project '{proj}' has no rock-physics model in select_rpm; use one of: "
                + ", ".join(known)
            )

    # 6. Pydantic model-level errors not already covered by a field message.
    if model_level and not errors:
        errors["_"] = "; ".join(model_level)

    # 7. Warnings: legal but known to bite.
    if mn is not None and mx is not None and "max_number_faults" not in errors and not count_from_config:
        if mx <= 5:
            warnings["max_number_faults"] = (
                "max_number_faults <= 5: the stair-case fault mode draws integers(5, max) "
                "and the run can fail. Use max >= 6, or expect the occasional failed run."
            )
    wf = raw.get("work_folder")
    pf = raw.get("project_folder")
    # POST /api/runs creates project_folder before the run starts, so it may be used as work_folder.
    same_as_project = isinstance(pf, str) and os.path.expanduser(wf or "") == os.path.expanduser(pf)
    if isinstance(wf, str) and "work_folder" not in errors and wf and not same_as_project:
        if not os.path.exists(os.path.expanduser(wf)):
            warnings["work_folder"] = (
                f"work_folder does not exist; the pipeline will silently use {tempfile.gettempdir()} instead (set TMPDIR to change it)."
            )

    return {"valid": not errors, "errors": errors, "warnings": warnings}
