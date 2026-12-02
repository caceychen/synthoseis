"""Review routes: run summary, run comparison, parameter export, click-to-inspect."""
from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response

from api import review
from api import run_manager as rm

router = APIRouter(tags=["review"])


def _run_or_404(run_id: str, label: str = "Run") -> dict:
    run = rm.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"{label} '{run_id}' not found")
    return run


def _bad(exc: review.ReviewError) -> RequestValidationError:
    return RequestValidationError([{"loc": ("query", exc.field), "msg": str(exc), "type": "value_error"}])


@router.get("/api/runs/{run_id}/summary")
def api_run_summary(run_id: str) -> dict[str, Any]:
    """One-page review of a run: status/error, seed, config, key + realised parameters,
    output arrays (with zarr URLs) and QC plots.  Works for running/failed runs too;
    missing pieces are listed under ``unavailable`` with the reason."""
    return review.run_summary(_run_or_404(run_id))


@router.get("/api/compare")
def api_compare_runs(
    run_a: str = Query(..., description="first run id"),
    run_b: str = Query(..., description="second run id"),
    array: str | None = Query(None, description="array key from 'arrays' (datestamp-free store path)"),
    axis: str | None = Query(None, description="dimension to slice (e.g. inline, crossline, time)"),
    index: int | None = Query(None, ge=0, description="index along axis"),
) -> dict[str, Any]:
    """Parameter diff between two runs, plus aligned array/axis metadata for the same slice.

    The slice itself is read client-side from each run's zarr store (``url``)."""
    a = _run_or_404(run_a, "Run A")
    b = _run_or_404(run_b, "Run B")
    try:
        return review.compare_runs(a, b, array=array, axis=axis, index=index)
    except review.ReviewError as exc:
        raise _bad(exc) from exc


@router.get("/api/runs/{run_id}/export/parameters")
def api_export_parameters(run_id: str) -> Response:
    """Download the run's parameters as JSON (``Content-Disposition: attachment``)."""
    run = _run_or_404(run_id)
    data = review.export_parameters(run)
    # New ids are validated at launch (a no-op here); ids recorded before that are
    # sanitised so a quote/CR/LF can never break out of the header.
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", run["run_id"])[:64]
    return Response(
        content=json.dumps(data, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="run_{safe_id}_parameters.json"'},
    )


@router.get("/api/runs/{run_id}/inspect")
def api_inspect(
    run_id: str,
    i: int = Query(..., ge=0, description="inline index"),
    j: int = Query(..., ge=0, description="crossline index"),
    k: int = Query(..., ge=0, description="time-sample index"),
) -> dict[str, Any]:
    """Values at voxel (i, j, k) of the run's arrays; properties the run did not write are
    listed under ``unavailable`` instead of being guessed."""
    run = _run_or_404(run_id)
    try:
        return review.inspect_point(run, i, j, k)
    except review.ReviewError as exc:
        if exc.field == "run_id":  # no output folder: not a bad parameter, the resource is absent
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise _bad(exc) from exc
