"""``/api/config/*`` routes: inline validation + the range table the form can render."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body

from api.validation import field_ranges, validate_config

router = APIRouter(prefix="/api/config", tags=["config"])


@router.post("/validate")
def api_validate_config(config: Any = Body(...)) -> dict[str, Any]:
    """Validate a (possibly partial / in-progress) config without launching anything.

    Always ``200``.  Body is the raw config object (same keys as ``POST /api/runs``).
    ``errors`` / ``warnings`` map the JSON path of the offending value
    (``max_number_faults``, ``sand_layer_fraction.max``, ``cube_shape.2``) to a message.
    ``valid`` is true iff ``errors`` is empty.  Missing required fields appear as
    errors ("Field required") so a half-filled form reports what is still missing.
    """
    return validate_config(config)


@router.get("/ranges")
def api_config_ranges() -> dict[str, Any]:
    """Allowed ``min``/``max`` per field (scalars) or per element (lists) for input hints."""
    return field_ranges()
