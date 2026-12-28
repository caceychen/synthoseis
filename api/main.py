"""FastAPI application for the Synthoseis simulation launcher.

Routes:
  GET  /api/models                   - List available rock-physics models
  GET  /api/browse-directory         - Open native OS folder-picker dialog
  GET  /api/manifest                 - Combined manifest for all COMPLETE runs
  GET  /api/runs                     - List all runs
  POST /api/runs                     - Submit a new simulation run
  GET  /api/runs/{run_id}            - Get a single run record
  GET  /api/runs/{run_id}/logs       - Stream live logs via SSE
  GET  /api/runs/{run_id}/manifest   - Return the run's zarr manifest JSON
  DELETE /api/runs/{run_id}          - Cancel a running simulation

Dashboard review routes (contract: docs/dashboard-review-api.md):
  POST /api/config/validate          - Per-field config validation (errors/warnings maps)
  GET  /api/config/ranges            - Allowed ranges per config field
  POST /api/preview/rpm-trends       - RPM depth trends            (synchronous)
  POST /api/preview/avo              - AVO intercept/gradient      (synchronous)
  POST /api/preview/wavelet          - Ricker wavelet + spectrum   (synchronous)
  POST /api/preview/wedge            - Wedge gather                (synchronous)
  POST /api/preview/bandpass         - Production bandpass response (synchronous)
  POST /api/preview/gather           - Pre-stack angle gather of one reservoir (synchronous)
  POST /api/preview/geometry         - Start real-pipeline geometry preview (background job, 202)
  GET  /api/preview/geometry/{job}   - Job status / result (queued|running|complete|failed|timeout|cancelled)
  DELETE /api/preview/geometry/{job} - Cancel a geometry preview job
  GET  /api/runs/{run_id}/summary    - One-page run review (status, seed, config, arrays, QC plots)
  GET  /api/compare                  - Parameter diff + aligned slice metadata for two runs
  GET  /api/runs/{run_id}/export/parameters - Parameters JSON download
  GET  /api/runs/{run_id}/inspect    - Values at voxel (i, j, k)

Files:
  GET  /api/zarr/{abs path}          - zarr/QC files, only inside run output folders (403 otherwise)

Static files (production):
  If webapp/dist/index.html exists, the built frontend is served at /.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api import jobs
from api import run_manager
from api import zarr_access
from api.config import SimulationConfig
from api.previews.physics import supported_rpm_projects
from api.routes_config import router as config_router
from api.routes_preview import router as preview_router
from api.routes_review import router as review_router
from api.run_manager import (
    get_run,
    init_db,
    insert_run,
    list_runs,
    mark_orphans_failed,
    stream_logs,
)
from api.validation import validate_config

REPO_ROOT = pathlib.Path(__file__).parent.parent

#: Strong references to running launch_run tasks (see api_create_run).
_launch_tasks: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan: clean up orphaned RUNNING records on startup."""
    init_db()
    mark_orphans_failed()
    yield
    # Shutdown: kill any still-running preview jobs and runs so no worker outlives the API
    # (both run in their own process groups).
    jobs.shutdown_manager()
    run_manager.shutdown()


app = FastAPI(title="Synthoseis Launcher API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 with the standard FastAPI ``detail`` list **plus** a ``fields`` map.

    ``fields`` maps the dotted request path of each offending value (``body``/``query``
    prefix dropped, e.g. ``sand_layer_fraction.max``) to its message, so forms can show
    inline errors without parsing ``loc`` tuples.  Errors that belong to no field are
    under ``"_"``.
    """
    errors = jsonable_encoder(exc.errors(), custom_encoder={Exception: str})
    fields: dict[str, str] = {}
    for err in errors:
        loc = [str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path")]
        msg = err.get("msg", "invalid value")
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        fields.setdefault(".".join(loc) or "_", msg)
    # Model-level schema errors (e.g. min/max faults) have no field in ``loc``; for the launch
    # endpoint re-run the shared validator on the raw body so they land on the right input.
    if request.method == "POST" and request.url.path == "/api/runs" and isinstance(exc.body, dict):
        attributed = validate_config(exc.body)["errors"]
        if attributed:
            fields.pop("_", None)
            fields = {**fields, **attributed}
    return JSONResponse(status_code=422, content={"detail": errors, "fields": fields})


app.include_router(config_router)
app.include_router(preview_router)
app.include_router(review_router)


# ---------------------------------------------------------------------------
# Rock-physics model discovery
# ---------------------------------------------------------------------------

@app.get("/api/models", response_model=list[str])
def get_models() -> list[str]:
    """Return the rock-physics model (``project``) names a run can actually use.

    Only names that ``rockphysics.select_rpm`` dispatches on are listed: it calls
    ``sys.exit(1)`` for anything else, so listing every ``rockphysics/*.py`` file
    (as before: ``abc``, ``tagilsk_trends``) offered choices that crashed mid-run.
    """
    return supported_rpm_projects()


@app.get("/api/browse-directory", response_model=dict)
def browse_directory(initial_dir: str | None = None) -> dict:
    """Open a native OS folder-picker dialog and return the selected path.

    Uses platform-native subprocesses — no Python UI toolkit required, so it
    works correctly from a FastAPI thread on macOS (tkinter crashes with
    NSInternalInconsistencyException when called off the main thread):

      macOS  : osascript (AppleScript) — always available, no thread restriction
      Linux  : zenity (GNOME) or kdialog (KDE), whichever is on PATH
      Windows: PowerShell FolderBrowserDialog

    Returns {"path": "<absolute path>"} or {"path": null} if the user cancels.
    Raises HTTP 501 if no supported dialog tool is found.
    """
    import shutil

    start = str(pathlib.Path(initial_dir).expanduser().resolve()) if initial_dir else str(pathlib.Path.home())

    chosen: str | None = None

    if sys.platform == "darwin":
        # AppleScript: runs in its own process, no Cocoa main-thread requirement.
        script = (
            f'POSIX path of (choose folder '
            f'with prompt "Select folder" '
            f'default location POSIX file "{start}")'
        )
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            chosen = result.stdout.strip().rstrip("/") or None

    elif sys.platform.startswith("linux"):
        if shutil.which("zenity"):
            result = subprocess.run(
                ["zenity", "--file-selection", "--directory",
                 "--title=Select folder", f"--filename={start}/"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                chosen = result.stdout.strip() or None
        elif shutil.which("kdialog"):
            result = subprocess.run(
                ["kdialog", "--getexistingdirectory", start],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                chosen = result.stdout.strip() or None
        else:
            raise HTTPException(
                status_code=501,
                detail="No folder picker found. Install zenity (GNOME) or kdialog (KDE).",
            )

    elif sys.platform == "win32":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
            f"$f.SelectedPath = '{start}'; "
            "if ($f.ShowDialog() -eq 'OK') {{ Write-Output $f.SelectedPath }}"
        )
        result = subprocess.run(
            ["powershell", "-Command", ps_script],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            chosen = result.stdout.strip() or None

    else:
        raise HTTPException(
            status_code=501,
            detail=f"Folder picker not supported on platform: {sys.platform}",
        )

    return {"path": chosen}


# ---------------------------------------------------------------------------
# Run management
# ---------------------------------------------------------------------------

@app.get("/api/runs")
def api_list_runs() -> list[dict]:
    return list_runs()


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> dict:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return run


def _run_id_conflict(run_id: str, reason: str) -> JSONResponse:
    """409 with a ``fields`` map (like 422s) so the launch form shows it under Run ID."""
    msg = f"run_id '{run_id}' is already in use: {reason}. Choose another id or leave it empty."
    return JSONResponse(status_code=409, content={"detail": msg, "fields": {"run_id": msg}})


@app.post("/api/runs", response_model=None)
async def api_create_run(config: SimulationConfig) -> dict | JSONResponse:
    """Validate config, persist a RUNNING record, and launch the subprocess.

    Beyond the schema, the same range / cross-field checks as
    ``POST /api/config/validate`` apply: violations return ``422`` with a ``fields`` map.
    ``seed`` is optional; if omitted one is drawn and recorded (returned here and stored in
    the run's config) so the run is reproducible and the summary can show it.
    A ``run_id`` that is already in use returns ``409`` (``fields.run_id``) and writes nothing.
    """
    checked = validate_config(config.model_dump())
    if checked["errors"]:
        raise RequestValidationError(
            [
                {"loc": ("body", *key.split(".")), "msg": msg, "type": "value_error"}
                for key, msg in checked["errors"].items()
            ]
        )

    run_id = config.run_id or str(uuid.uuid4())
    seed = config.seed if config.seed is not None else secrets.randbelow(2**32)

    # A run id names files and folders: never reuse one (no config overwrite, no
    # sqlite IntegrityError 500).  Checked before anything is written.
    if get_run(run_id) is not None:
        return _run_id_conflict(run_id, "a run with this id already exists")

    # Write config JSON into the project folder (exclusive create: never overwrite)
    project_folder = pathlib.Path(config.project_folder)
    project_folder.mkdir(parents=True, exist_ok=True)
    config_path = project_folder / f"config_{run_id}.json"
    config_dict = config.to_config_json()
    config_dict["run_id"] = run_id
    config_dict["seed"] = seed
    try:
        with open(config_path, "x") as fh:
            fh.write(json.dumps(config_dict, indent=2))
    except FileExistsError:
        return _run_id_conflict(
            run_id, f"{config_path} already exists (a run with this id was launched before)"
        )

    # Insert RUNNING record
    try:
        insert_run(run_id, json.dumps(config_dict))
    except sqlite3.IntegrityError:  # lost a race with a concurrent request
        config_path.unlink(missing_ok=True)
        return _run_id_conflict(run_id, "a run with this id already exists")

    # Fire-and-forget — create_task schedules on the running event loop.
    # do not await so the HTTP response returns immediately.
    # (Looked up on the module so tests can patch run_manager.launch_run.)
    # The loop keeps only weak references to tasks: hold one until it finishes, or the
    # task can be garbage-collected mid-run (asyncio docs, create_task).
    task = asyncio.create_task(run_manager.launch_run(run_id, str(config_path), REPO_ROOT))
    _launch_tasks.add(task)
    task.add_done_callback(_launch_tasks.discard)

    return {"run_id": run_id, "status": "RUNNING", "seed": seed, "warnings": checked["warnings"]}


@app.delete("/api/runs/{run_id}", response_model=None)
def api_cancel_run(run_id: str) -> dict | JSONResponse:
    """Cancel a live run (-> FAILED, "Cancelled by user").

    ``409`` with the current ``status`` if the run has no live process (already
    COMPLETE/FAILED, or orphaned by an API restart); the record is left unchanged.
    """
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if not run_manager.cancel_run(run_id):
        status = (get_run(run_id) or run)["status"]
        return JSONResponse(
            status_code=409,
            content={
                "detail": f"Run '{run_id}' is not running (status {status}); nothing to cancel.",
                "run_id": run_id,
                "status": status,
            },
        )
    return {"run_id": run_id, "status": "FAILED"}


# ---------------------------------------------------------------------------
# SSE log streaming
# ---------------------------------------------------------------------------

@app.get("/api/runs/{run_id}/logs")
async def api_run_logs(run_id: str) -> StreamingResponse:
    """Stream live stdout from the simulation as Server-Sent Events."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return StreamingResponse(
        stream_logs(run_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

@app.get("/api/manifest")
def api_manifest(project_folder: str | None = None) -> list:
    """Return the combined manifest for completed runs.

    If *project_folder* is supplied (a server-side path, ``~`` is expanded),
    that folder is scanned directly via generate_manifest and the result is
    returned immediately (manifest.json is always regenerated so the viewer
    reflects the current state on disk).

    Without *project_folder* the endpoint falls back to the runs DB: it
    collects the output_folder of every COMPLETE run and merges the manifest
    entries of exactly those run folders (project folders are re-scanned, so a
    stale manifest.json never hides a run).
    """
    import os as _os
    import sys as _sys
    _sys.path.insert(0, str(REPO_ROOT))
    from scripts.generate_manifest import generate_manifest

    if project_folder:
        import re as _re
        folder = str(pathlib.Path(_os.path.expanduser(project_folder)).resolve())
        if not pathlib.Path(folder).exists():
            raise HTTPException(
                status_code=404,
                detail=f"project_folder does not exist: {folder}",
            )
        # Auto-detect: if the user passed a seismic__* run folder directly,
        # step up to the parent so generate_manifest can scan all siblings.
        _run_folder_re = _re.compile(r"^seismic__(\d{8}|\d{4}_\d{4})_.+$")
        if _run_folder_re.match(pathlib.Path(folder).name):
            folder = str(pathlib.Path(folder).parent)
        try:
            entries = generate_manifest(folder, overwrite=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        # Let /api/zarr serve the run folders the Viewer is about to open.
        zarr_access.register_run_dirs(pathlib.Path(folder) / str(e.get("folder", "")) for e in entries)
        return entries

    # --- DB fallback ---------------------------------------------------------
    # runs.output_folder is the seismic__* run folder (not the project folder), so
    # collect the folders of the COMPLETE runs and scan their projects once each.
    run_dirs: list[pathlib.Path] = []
    seen_folders: set[str] = set()
    for run in list_runs():
        if run.get("status") != "COMPLETE":
            continue
        raw_folder = run.get("output_folder")
        if not raw_folder:
            continue
        folder = str(pathlib.Path(_os.path.expanduser(raw_folder)).resolve())
        if folder in seen_folders or not pathlib.Path(folder).exists():
            continue
        seen_folders.add(folder)
        run_dirs.append(pathlib.Path(folder))
    return _manifest_entries_for_run_dirs(run_dirs, strict=False)


def _manifest_entries_for_run_dirs(run_dirs: list[pathlib.Path], *, strict: bool) -> list:
    """Manifest entries for exactly these run folders.

    ``generate_manifest`` scans a *project* folder for ``seismic__*`` children, whereas the run
    manager records the run folder itself.  A ``seismic__*`` folder is therefore scanned through
    its parent (always regenerated, so a stale ``manifest.json`` cannot hide a new run) and the
    result is filtered to the requested folders; anything else is treated as a project folder
    (legacy rows whose output_folder fell back to the project root).  The run folders found are
    unlocked for ``/api/zarr`` like the project-folder scan does.
    """
    import sys as _sys
    _sys.path.insert(0, str(REPO_ROOT))
    from scripts.generate_manifest import generate_manifest

    wanted: dict[pathlib.Path, set[str]] = {}
    for d in run_dirs:
        if zarr_access.RUN_FOLDER_RE.match(d.name):
            wanted.setdefault(d.parent, set()).add(d.name)
        else:
            wanted.setdefault(d, set())  # empty set = every run under this project folder
    entries: list = []
    for project, names in wanted.items():
        try:
            found = generate_manifest(str(project), overwrite=True)
        except Exception as exc:
            if strict:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            print(f"WARNING: could not generate manifest for {project}: {exc}")
            continue
        found = [e for e in found if not names or e.get("folder") in names]
        zarr_access.register_run_dirs(project / str(e.get("folder", "")) for e in found)
        entries.extend(found)
    return entries


@app.get("/api/runs/{run_id}/manifest")
def api_run_manifest(run_id: str) -> list:
    """Return the zarr manifest entries for a single completed run's output folder."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    raw_folder = run.get("output_folder")
    if not raw_folder:
        raise HTTPException(status_code=404, detail="output_folder not set for this run")

    import os as _os

    folder = str(pathlib.Path(_os.path.expanduser(raw_folder)).resolve())
    if not pathlib.Path(folder).exists():
        raise HTTPException(status_code=404, detail=f"output_folder does not exist: {folder}")
    return _manifest_entries_for_run_dirs([pathlib.Path(folder)], strict=True)


# ---------------------------------------------------------------------------
# Zarr file server — serves files inside run output folders for the browser zarr client
# ---------------------------------------------------------------------------

@app.get("/api/zarr/{file_path:path}")
def serve_zarr_file(file_path: str) -> FileResponse:
    """Serve zarr chunk files, metadata and QC plots from run output folders.

    The browser-side zarrita client (FetchStore) fetches zarr.json metadata and
    chunk files via HTTP. This endpoint maps URL path segments back to absolute
    filesystem paths so those files can be reached.

    Example:
      GET /api/zarr/Users/alice/synthoseis_output/seismic__0517_2351_a/x.zarr/zarr.json
      → serves /Users/alice/synthoseis_output/seismic__0517_2351_a/x.zarr/zarr.json

    Only files whose real path is inside a run output folder known to the run DB, a
    run folder found by ``/api/manifest`` or a ``SYNTHOSEIS_DATA_ROOTS`` folder are
    served (``api/zarr_access.py``): anything else is ``403``, a missing file inside
    an allowed folder ``404``.
    """
    import mimetypes as _mimetypes
    try:
        full_path = zarr_access.resolve_served_file(file_path, list_runs)
    except zarr_access.Forbidden as exc:
        raise HTTPException(
            status_code=403,
            detail=f"Forbidden: {exc}. Set {zarr_access.DATA_ROOTS_ENV} to serve other folders.",
        ) from None
    except (FileNotFoundError, OSError, ValueError):
        raise HTTPException(status_code=404, detail="Not found") from None
    media_type = _mimetypes.guess_type(str(full_path))[0] or "application/octet-stream"
    return FileResponse(str(full_path), media_type=media_type)


# ---------------------------------------------------------------------------
# Static frontend (production only)
# ---------------------------------------------------------------------------

_dist = REPO_ROOT / "webapp" / "dist"
if (_dist / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="static")
