"""xarray/zarr output writer for synthoseis final volumes.

Every final pipeline output is written as a zarr store that conforms to
the xarray/CF-conventions layout, readable with xarray.open_zarr(path).

Compression note (OPT-2):
    zarr 3.1.6 (zarr-v3 format, verified 2026-05-06) requires the zarr-native
    codec API for the encoding dict.  Specifically:
      - encoding key: ``"compressors"`` (list of BytesBytesCodec objects)
      - codec class:  ``zarr.codecs.BloscCodec``
    The legacy ``numcodecs.Blosc`` / ``"compressor"`` (singular) key is
    deprecated in zarr 3.x and raises a type error when used directly.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import warnings
import numpy as np
import xarray as xr
import zarr
from zarr.codecs import BloscCodec, BloscShuffle

# ---------------------------------------------------------------------------
# Module-level default compressor (OPT-2)
# zarr 3.x BloscCodec with zstd + bitshuffle gives ≈3–4× ratio on float32
# seismic data at clevel=5 with negligible CPU overhead.
# ---------------------------------------------------------------------------
_DEFAULT_COMPRESSOR = BloscCodec(
    cname="zstd",
    clevel=5,
    shuffle=BloscShuffle.bitshuffle,
)


def write_volume_to_zarr(
    arr: np.ndarray,
    path: str,
    name: str = "data",
    dims: tuple[str, ...] = ("inline", "crossline", "time"),
    coords: dict | None = None,
    attrs: dict | None = None,
    chunks: dict | None = None,
    compressor: BloscCodec | None = _DEFAULT_COMPRESSOR,
) -> None:
    """Write a numpy array as a CF-convention xarray zarr store.

    Parameters
    ----------
    arr : np.ndarray
        Array to write (any shape, any dtype).
    path : str
        Output zarr path (directory). Created if absent.
    name : str
        Variable name inside the dataset (default "data").
    dims : tuple[str, ...]
        Dimension names, length must match arr.ndim.
    coords : dict | None
        Coordinate arrays keyed by dim name. Optional.
    attrs : dict | None
        Global dataset attributes (e.g. angle_deg, sample_rate_ms).
    chunks : dict | None
        Chunk sizes keyed by dim name. None = xarray auto-chunking.
    compressor : BloscCodec | None
        zarr 3.x codec to apply when writing chunks.  Defaults to
        ``BloscCodec(cname="zstd", clevel=5, shuffle=bitshuffle)``.
        Pass ``None`` to write without compression (useful for benchmarks).
    """
    # np.asarray is a no-op for a C-contiguous ndarray but avoids the caller
    # needing to pre-convert; for zarr/memmap proxies it forces a single
    # materialise here rather than letting xarray create an implicit copy later.
    da = xr.DataArray(np.asarray(arr, dtype=getattr(arr, 'dtype', None)), dims=dims, coords=coords or {}, attrs=attrs or {})
    ds = da.to_dataset(name=name)

    # Build encoding dict combining chunk spec and compressor.
    encoding: dict = {}
    if chunks:
        encoding.setdefault(name, {})["chunks"] = [chunks.get(d, -1) for d in dims]
    if compressor is not None:
        # zarr 3.x uses "compressors" (list) not legacy "compressor" (scalar).
        encoding.setdefault(name, {})["compressors"] = [compressor]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*[Cc]onsolidated metadata.*", category=UserWarning)
        ds.to_zarr(path, mode="w", consolidated=True, encoding=encoding or None)


def read_volume_from_zarr(path: str, name: str = "data") -> np.ndarray:
    """Read a zarr volume back as a numpy array.

    Parameters
    ----------
    path : str
        Path to the zarr store written by write_volume_to_zarr.
    name : str
        Variable name inside the dataset.
    """
    ds = xr.open_zarr(path)
    return ds[name].values


#: Gather chunk footprint (inline x crossline traces per chunk, one angle per chunk):
#: angles are written one at a time, and reading one CDP gather touches one small
#: chunk per angle instead of a whole angle volume.
GATHER_TRACE_CHUNK = 16


def create_angle_gather_store(
    path: str,
    angles,
    spatial_shape: tuple[int, int, int],
    name: str = "amplitude",
    attrs: dict | None = None,
    compressor: BloscCodec | None = _DEFAULT_COMPRESSOR,
) -> zarr.Array:
    """Create an empty ``(angle, inline, crossline, time)`` store to fill one angle at a time.

    The layout matches :func:`write_volume_to_zarr` (one data variable plus an
    ``angle`` coordinate, dimension names in the zarr v3 metadata), so
    ``xarray.open_zarr`` and the dashboard read it like any other output.  Call
    :func:`finalize_store` once every angle is written.
    """
    angles = np.asarray(angles, dtype="float32")
    root = zarr.open_group(path, mode="w", zarr_format=3)
    coord = root.create_array("angle", shape=angles.shape, dtype="float32", dimension_names=["angle"])
    coord[:] = angles
    coord.attrs["units"] = "degrees"
    il, xl, nt = spatial_shape
    arr = root.create_array(
        name,
        shape=(len(angles), il, xl, nt),
        dtype="float32",
        chunks=(1, min(GATHER_TRACE_CHUNK, il), min(GATHER_TRACE_CHUNK, xl), nt),
        compressors=[compressor] if compressor is not None else None,
        dimension_names=["angle", "inline", "crossline", "time"],
        fill_value=0.0,
    )
    arr.attrs.update(_json_safe(attrs or {}))
    return arr


def finalize_store(path: str) -> None:
    """Consolidate a store's metadata (what ``xarray.open_zarr`` looks for first)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*[Cc]onsolidated metadata.*", category=UserWarning)
        zarr.consolidate_metadata(path)


# ---------------------------------------------------------------------------
# Opt-in AVA outputs (config flag ``ava_labels``)
# ---------------------------------------------------------------------------
#: Sub-folder of the run folder that holds the opt-in AVA stores.
AVA_OUTPUT_DIR = "ava"
#: Bumped when the layout or meaning of the AVA stores changes.
AVA_SCHEMA_VERSION = 1


def write_ava_volumes(
    work_subfolder: str,
    volumes: dict,
    common_attrs: dict | None = None,
    dims: tuple[str, ...] = ("inline", "crossline", "time"),
) -> list[str]:
    """Write the opt-in AVA volumes, one xarray/zarr store each, to ``<run>/ava/``.

    Same one-variable-per-store layout as ``closures/`` and ``seismic/`` so the
    manifest and viewer can read them unchanged.

    Parameters
    ----------
    work_subfolder : str
        Run output folder; stores go to ``<work_subfolder>/ava/<name>.zarr``.
    volumes : dict
        ``store name -> (array, variable name, attrs)``.
    common_attrs : dict | None
        Attributes added to every variable (store-specific attrs win).
    """
    out_dir = os.path.join(work_subfolder, AVA_OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    common = {"ava_schema_version": AVA_SCHEMA_VERSION, **(common_attrs or {})}
    paths = []
    for store_name, (arr, var_name, attrs) in volumes.items():
        path = os.path.join(out_dir, f"{store_name}.zarr")
        write_volume_to_zarr(
            arr, path, name=var_name, dims=dims,
            attrs=_json_safe({**common, **(attrs or {})}),
        )
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Run metadata (BL-3): seed + provenance stored in each output store's attrs
# ---------------------------------------------------------------------------
#: Root-attribute key under which run metadata is stored in every output store.
RUN_METADATA_KEY = "synthoseis_run"


def _json_safe(obj):
    """Round-trip through JSON so numpy scalars, tuples, Paths etc. become plain types."""
    return json.loads(json.dumps(obj, default=str))


def _git_sha(repo_dir: str) -> str | None:
    """Commit hash of the checkout containing ``repo_dir``; None if unavailable."""
    try:
        out = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def build_run_metadata(cfg, run_args: dict | None = None) -> dict:
    """Collect reproducibility metadata for a finished run (JSON-serialisable).

    Contains the seed information (the ``SeedSequence`` entropy that fully
    determines the run), the config and arguments used, and the package / git /
    library versions. Deliberately free of timestamps so that two runs with the
    same seed and config produce identical metadata.

    Parameters
    ----------
    cfg : Parameters
        The run's ``Parameters`` object (after ``setup_model``).
    run_args : dict | None
        Arguments passed to ``build_model`` (config file, run id, test mode,
        seed, rpm factors ...).
    """
    run_args = dict(run_args or {})
    requested_seed = run_args.get("seed")
    if requested_seed is not None:
        seed_source = "argument"
    elif getattr(cfg, "test_mode", None) is not None:
        seed_source = "test_mode"
    else:
        seed_source = "random"
    try:
        package_version = importlib.metadata.version("synthoseis")
    except importlib.metadata.PackageNotFoundError:
        package_version = None
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    meta = {
        "schema_version": 1,
        # Requested seed (None if not given) and the entropy that was actually
        # used. Entropy is a string because it can exceed 2**53 for random seeds.
        "seed": requested_seed,
        "seed_entropy": str(getattr(cfg, "effective_seed", None)),
        "seed_source": seed_source,
        "seed_global_numpy_rng": bool(getattr(cfg, "seed_global_numpy_rng", False)),
        "fault_count_from_config": bool(getattr(cfg, "fault_count_from_config", False)),
        "run_args": run_args,
        "config": getattr(cfg, "parameters_json", None),
        "versions": {
            "synthoseis": package_version,
            "git_sha": _git_sha(repo_dir),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xarray": xr.__version__,
            "zarr": zarr.__version__,
        },
    }
    # Recorded only when enabled, so default-run metadata is unchanged.
    if getattr(cfg, "ava_labels", False) is True:
        meta["ava_labels"] = True
    return _json_safe(meta)


def stamp_run_metadata(root_dir: str, metadata: dict, extra_stores=()) -> list[str]:
    """Add ``metadata`` to the root attrs of every ``*.zarr`` store under ``root_dir``.

    Only group attributes are touched (``zarr.json`` / ``.zattrs``); array data
    and chunk files are not rewritten, so volumes stay byte-identical.
    Consolidated metadata is refreshed so ``xarray.open_zarr`` sees the attrs.

    Returns the list of stores that were stamped. Per-store failures are
    reported with a warning rather than raised: provenance must not abort a
    long run whose volumes are already on disk.
    """
    paths = []
    for dirpath, dirnames, _ in os.walk(root_dir):
        for d in list(dirnames):
            if d.endswith(".zarr"):
                paths.append(os.path.join(dirpath, d))
                dirnames.remove(d)  # do not descend into a store
    paths.extend(str(p) for p in extra_stores if p and os.path.isdir(str(p)))

    stamped = []
    for path in paths:
        try:
            group = zarr.open_group(path, mode="r+")
            group.attrs[RUN_METADATA_KEY] = metadata
            if getattr(group.metadata, "consolidated_metadata", None) is not None:
                zarr.consolidate_metadata(path)
            stamped.append(path)
        except Exception as exc:  # noqa: BLE001 - metadata is best-effort
            warnings.warn(f"could not write run metadata to {path}: {exc}", stacklevel=2)
    return stamped
