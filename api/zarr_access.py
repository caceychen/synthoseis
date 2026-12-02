"""Which files ``GET /api/zarr/{path}`` may serve.

The route maps a URL path to an absolute host path (``/api/zarr/abs/run/x.zarr/zarr.json``
-> ``/abs/run/x.zarr/zarr.json``) for the browser zarr client and the QC-plot links.
Without a policy that is an arbitrary file read (``/api/zarr/etc/passwd``), and the API
binds to ``0.0.0.0`` by default.  A file is served only if its *real* path (symlinks
resolved) lies inside an allowed root:

* a run output folder recorded in the run DB (``runs.output_folder``, matched exactly
  with :func:`api.run_folders.find_run_dir`);
* a run folder (``seismic__<stamp>_<id>``) found by a ``/api/manifest`` scan in this API
  process -- this is how the Viewer tab reaches runs that were not launched from the
  dashboard;
* any folder listed in ``SYNTHOSEIS_DATA_ROOTS`` (``os.pathsep``-separated).

``..`` segments are refused outright; symlinks that leave a root are refused after
resolution.  Refusals never reveal whether the path exists.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath

from api.run_folders import RUN_FOLDER_RE, find_run_dir

DATA_ROOTS_ENV = "SYNTHOSEIS_DATA_ROOTS"
#: The DB-derived roots are cached this long; a miss always re-reads the DB before refusing.
CACHE_TTL_S = 5.0

_lock = threading.Lock()
_registered: set[Path] = set()
_cache: tuple[float, tuple[Path, ...]] = (0.0, ())


class Forbidden(PermissionError):
    """The path is outside every allowed root (HTTP 403)."""


def env_roots() -> list[Path]:
    raw = os.environ.get(DATA_ROOTS_ENV, "")
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


def register_run_dirs(paths: Iterable[str | Path]) -> None:
    """Allow run folders discovered by a manifest scan (only real ``seismic__*`` dirs)."""
    found = set()
    for p in paths:
        real = Path(p).expanduser().resolve()
        if RUN_FOLDER_RE.match(real.name) and real.is_dir():
            found.add(real)
    with _lock:
        _registered.update(found)


def _db_run_dirs(runs: Iterable[dict]) -> list[Path]:
    out = []
    for run in runs:
        raw = run.get("output_folder")
        if raw:
            d = find_run_dir(raw, run["run_id"])
            if d is not None:
                out.append(d.resolve())
    return out


def allowed_roots(list_runs: Callable[[], list[dict]], refresh: bool = False) -> tuple[Path, ...]:
    global _cache
    now = time.monotonic()
    with _lock:
        stamp, roots = _cache
        registered = tuple(_registered)
    if refresh or now - stamp > CACHE_TTL_S:
        roots = tuple(_db_run_dirs(list_runs()))
        with _lock:
            _cache = (now, roots)
    return (*env_roots(), *roots, *registered)


def _inside(target: Path, roots: Iterable[Path]) -> bool:
    return any(target.is_relative_to(r) for r in roots)


def resolve_served_file(file_path: str, list_runs: Callable[[], list[dict]]) -> Path:
    """Real path of the file to serve.

    Raises :class:`Forbidden` (403) outside the allowed roots or for ``..`` and
    :class:`FileNotFoundError` (404) for a missing file / directory inside them.
    """
    if "\x00" in file_path or ".." in PurePosixPath(file_path).parts:
        raise Forbidden("'..' and NUL are not allowed in served paths")
    target = Path("/" + file_path.lstrip("/")).resolve()
    if not _inside(target, allowed_roots(list_runs)):
        # Cache may predate a run that just finished: re-read the DB once before refusing.
        if not _inside(target, allowed_roots(list_runs, refresh=True)):
            raise Forbidden("path is outside the dashboard's run output folders")
    if not target.is_file():
        raise FileNotFoundError(file_path)
    return target


def reset() -> None:
    """Forget registered folders and the cache (tests)."""
    global _cache
    with _lock:
        _registered.clear()
        _cache = (0.0, ())
