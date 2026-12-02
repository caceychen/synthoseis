"""Review helpers: run summary, run comparison, parameter export, click-to-inspect.

Everything here is read-only over (a) the SQLite run record and (b) the run's
output folder (``seismic__<MMDD_HHMM>_<run_id>/``).  Heavy pixel data is never
returned: slices are read client-side from the zarr stores (``/api/zarr/...``);
this module supplies the metadata needed to find and align them, plus the few
point values the click-to-inspect popup needs.

Nothing is guessed: a property that the run did not write is listed under
``unavailable`` with the reason, never filled with a default.
"""
from __future__ import annotations

import ast
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Sub-directory -> group name (same convention as scripts/generate_manifest.py).
SUBDIR_GROUP = {"seismic": "Seismic", "geology": "Geology", "horizons": "Horizons", "closures": "Closures"}
_RUN_FOLDER_RE = re.compile(r"^seismic__(\d{8}|\d{4}_\d{4})_(.+)$")
_STAMP_RE = re.compile(r"_\d{4}_\d{4}(?=\.zarr$)")

#: Config keys that identify *where* a run lives, not how it was parameterised.
IGNORED_DIFF_KEYS = ("run_id", "project_folder", "work_folder")

#: Realised (randomly drawn / measured) values worth surfacing, from parameters.db.
REALISED_KEYS = (
    "number_faults", "fault_mode", "noise_level", "lateral_filter_size", "sn_db",
    "bandpass_bandlimit_low", "bandpass_bandlimit_high", "initial_layer_stdev",
    "number_layers", "number_onlap_episodes", "salt_inserted", "sand_voxel_pct",
    "number_hc_closures", "closure_voxel_pct", "elapsed_time", "sha",
)


# --------------------------------------------------------------------------- #
# Locating a run's files
# --------------------------------------------------------------------------- #

def run_dir_for(run: dict) -> Path | None:
    """The ``seismic__*_<run_id>`` folder of a run, or ``None`` if it does not exist (yet)."""
    raw = run.get("output_folder")
    if not raw:
        return None
    base = Path(raw).expanduser()
    if not base.is_dir():
        return None
    if _RUN_FOLDER_RE.match(base.name):
        return base
    matches = sorted(base.glob(f"seismic__*_{run['run_id']}"), key=lambda p: p.stat().st_mtime)
    return matches[-1] if matches else None


def array_key(store_rel_path: str) -> str:
    """Datestamp-free identifier of a store, stable across runs (``seismic/x_7_degrees.zarr``)."""
    return _STAMP_RE.sub("", store_rel_path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _store_arrays(store: Path) -> list[tuple[str, dict]]:
    """``[(variable, zarr array metadata)]`` for one zarr v3 store, from zarr.json only."""
    meta = _read_json(store / "zarr.json")
    if not isinstance(meta, dict):
        return []
    if meta.get("node_type") == "array":
        return [(store.stem, meta)]
    consolidated = (meta.get("consolidated_metadata") or {}).get("metadata")
    if consolidated:
        return [(k, v) for k, v in consolidated.items() if v.get("node_type") == "array"]
    out = []
    for child in sorted(p for p in store.iterdir() if p.is_dir()):
        m = _read_json(child / "zarr.json")
        if isinstance(m, dict) and m.get("node_type") == "array":
            out.append((child.name, m))
    return out


def scan_arrays(run_dir: Path) -> list[dict[str, Any]]:
    """Describe every zarr array in a run folder (cheap: reads metadata JSON only)."""
    stores: list[tuple[Path, str]] = []
    for sub, group in SUBDIR_GROUP.items():
        d = run_dir / sub
        if d.is_dir():
            stores += [(p, group) for p in sorted(d.iterdir()) if p.suffix == ".zarr"]
    stores += [(p, "QC") for p in sorted(run_dir.iterdir()) if p.suffix == ".zarr"]

    out: list[dict[str, Any]] = []
    for store, group in stores:
        for var, meta in _store_arrays(store):
            rel = str(store.relative_to(run_dir))
            attrs = {k: v for k, v in (meta.get("attributes") or {}).items() if k != "_FillValue"}
            out.append({
                "key": array_key(rel),
                "name": store.stem,
                "store_path": rel,
                "variable": var,
                "group": group,
                "shape": list(meta.get("shape", [])),
                "dtype": meta.get("data_type"),
                "dims": list(meta.get("dimension_names") or []),
                "attrs": attrs,
                "url": f"/api/zarr{store}",  # store is absolute; route maps back to '/' + path
            })
    return out


def read_parameters_db(run_dir: Path) -> dict[str, str]:
    db = run_dir / "parameters.db"
    if not db.exists():
        return {}
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            cur = conn.execute("SELECT * FROM model_parameters LIMIT 1")
            cols = [d[0] for d in cur.description]
            row = cur.fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return {c: ("" if v is None else str(v)) for c, v in zip(cols, row or [])} if row else {}


def _parse(v: str) -> Any:
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def realised_parameters(params: dict[str, str]) -> dict[str, Any]:
    return {k: _parse(params[k]) for k in REALISED_KEYS if k in params}


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #

def run_config(run: dict) -> dict[str, Any]:
    try:
        cfg = json.loads(run.get("config_json") or "{}")
    except ValueError:
        return {}
    return cfg if isinstance(cfg, dict) else {}


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts to dotted keys; lists stay whole (a bound pair is one parameter)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def diff_flat(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    changed = [{"key": k, "a": a[k], "b": b[k]} for k in sorted(a.keys() & b.keys()) if a[k] != b[k]]
    return {
        "changed": changed,
        "only_a": [{"key": k, "value": a[k]} for k in sorted(a.keys() - b.keys())],
        "only_b": [{"key": k, "value": b[k]} for k in sorted(b.keys() - a.keys())],
        "unchanged_count": sum(1 for k in a.keys() & b.keys() if a[k] == b[k]),
    }


_KEY_PARAMS = (
    ("project", "Rock-physics model"), ("cube_shape", "Cube shape (inline, crossline, time samples)"),
    ("digi", "Sample interval (ms)"), ("incident_angles", "Incident angles (deg)"),
    ("infill_factor", "Infill factor"), ("min_number_faults", "Min faults"), ("max_number_faults", "Max faults"),
    ("thickness_min", "Layer thickness min"), ("thickness_max", "Layer thickness max"),
    ("sand_layer_fraction", "Sand layer fraction"), ("closure_types", "Closure types"),
    ("include_salt", "Salt"), ("include_channels", "Channels"), ("basin_floor_fans", "Basin-floor fans"),
    ("signal_to_noise_ratio_db", "SNR (dB: min, mode, max)"), ("bandwidth_low", "Low-cut range (Hz)"),
    ("bandwidth_high", "High-cut range (Hz)"),
)


def key_parameters(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "label": label, "value": cfg[k]} for k, label in _KEY_PARAMS if k in cfg]


# --------------------------------------------------------------------------- #
# Seed
# --------------------------------------------------------------------------- #

def find_seed(cfg: dict[str, Any], arrays: list[dict], params: dict[str, str]) -> tuple[int | None, str]:
    """Seed and where it came from: run config, zarr attrs, parameters.db, or unavailable."""
    if cfg.get("seed") is not None:
        return int(cfg["seed"]), "run_config"
    for a in arrays:
        if a["attrs"].get("seed") is not None:
            return int(a["attrs"]["seed"]), "zarr_attrs"
    for key in ("seed", "effective_seed"):
        if params.get(key):
            try:
                return int(float(params[key])), "parameters_db"
            except ValueError:
                pass
    return None, "unavailable"


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #

def _qc_plots(run_dir: Path) -> list[dict[str, str]]:
    return [
        {"name": p.name, "type": p.suffix[1:], "url": f"/api/zarr{p}"}
        for p in sorted(run_dir.iterdir())
        if p.is_file() and p.suffix in (".png", ".html")
    ]


def _first_line(text: str | None) -> str | None:
    if not text:
        return None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else None


def run_summary(run: dict) -> dict[str, Any]:
    cfg = run_config(run)
    run_dir = run_dir_for(run)
    unavailable: list[dict[str, str]] = []
    arrays: list[dict] = []
    qc: list[dict] = []
    params: dict[str, str] = {}
    cube_shape: list[int] = []

    if run_dir is None:
        reason = (
            "run is still in progress" if run["status"] == "RUNNING"
            else "output folder not found (run failed before writing output, or it was moved/deleted)"
        )
        unavailable.append({"item": "outputs", "reason": reason})
    else:
        arrays = scan_arrays(run_dir)
        qc = _qc_plots(run_dir)
        params = read_parameters_db(run_dir)
        cube_shape = next((a["shape"] for a in arrays if len(a["shape"]) == 3), [])
        if not params:
            unavailable.append({"item": "realised_parameters", "reason": "parameters.db not found (written at the end of a successful run)"})
        if not qc:
            unavailable.append({"item": "qc_plots", "reason": "no QC PNG/HTML files in the run folder (extra_qc_plots may be off)"})

    seed, seed_source = find_seed(cfg, arrays, params)
    if seed is None:
        unavailable.append({
            "item": "seed",
            "reason": "no seed was recorded for this run (launched from the CLI without --seed, or before the dashboard recorded seeds)",
        })

    error = None
    if run["status"] == "FAILED":
        tail = run.get("error_tail")
        error = {
            "message": _first_line(tail) or "Run failed (no error output was captured)",
            "exit_code": run.get("exit_code"),
            "tail": tail,
        }

    return {
        "run_id": run["run_id"],
        "status": run["status"],
        "started_at": run.get("started_at"),
        "ended_at": run.get("ended_at"),
        "exit_code": run.get("exit_code"),
        "error": error,
        "seed": seed,
        "seed_source": seed_source,
        "config": cfg,
        "key_parameters": key_parameters(cfg),
        "realised_parameters": realised_parameters(params),
        "parameters_db": params,
        "output": {
            "folder": str(run_dir) if run_dir else None,
            "exists": run_dir is not None,
            "cube_shape": cube_shape,
            "arrays": arrays,
            "qc_plots": qc,
        },
        "unavailable": unavailable,
    }


# --------------------------------------------------------------------------- #
# Compare
# --------------------------------------------------------------------------- #

class ReviewError(ValueError):
    """Bad request detail (``field`` names the offending query parameter)."""

    def __init__(self, message: str, field: str = "_") -> None:
        super().__init__(message)
        self.field = field


def _side(run: dict) -> tuple[dict, dict[str, dict], dict[str, str]]:
    run_dir = run_dir_for(run)
    arrays = {a["key"]: a for a in (scan_arrays(run_dir) if run_dir else [])}
    params = read_parameters_db(run_dir) if run_dir else {}
    return run_config(run), arrays, params


def compare_runs(run_a: dict, run_b: dict, array: str | None = None,
                 axis: str | None = None, index: int | None = None) -> dict[str, Any]:
    cfg_a, arr_a, par_a = _side(run_a)
    cfg_b, arr_b, par_b = _side(run_b)

    def clean(cfg: dict) -> dict[str, Any]:
        return flatten({k: v for k, v in cfg.items() if k not in IGNORED_DIFF_KEYS})

    keys = sorted(arr_a.keys() | arr_b.keys())
    arrays = []
    for k in keys:
        a, b = arr_a.get(k), arr_b.get(k)
        arrays.append({
            "key": k, "in_a": a is not None, "in_b": b is not None,
            "shape_a": a["shape"] if a else None, "shape_b": b["shape"] if b else None,
            "aligned": bool(a and b and a["shape"] == b["shape"] and a["dims"] == b["dims"]),
        })

    out: dict[str, Any] = {
        "run_a": {"run_id": run_a["run_id"], "status": run_a["status"], "seed": find_seed(cfg_a, list(arr_a.values()), par_a)[0]},
        "run_b": {"run_id": run_b["run_id"], "status": run_b["status"], "seed": find_seed(cfg_b, list(arr_b.values()), par_b)[0]},
        "ignored_keys": list(IGNORED_DIFF_KEYS),
        "parameter_diff": diff_flat(clean(cfg_a), clean(cfg_b)),
        "realised_diff": diff_flat(realised_parameters(par_a), realised_parameters(par_b)),
        "arrays": arrays,
        "slice": None,
    }

    if array is not None:
        a, b = arr_a.get(array), arr_b.get(array)
        if a is None and b is None:
            raise ReviewError(f"array '{array}' exists in neither run; see 'arrays' for valid keys", "array")
        slice_info: dict[str, Any] = {"array": array, "axis": axis, "index": index}
        for tag, meta in (("a", a), ("b", b)):
            slice_info[tag] = (
                {"available": True, **{k: meta[k] for k in ("store_path", "variable", "shape", "dims", "dtype", "attrs", "url")}}
                if meta else {"available": False, "reason": f"run {tag.upper()} has no array '{array}'"}
            )
        problems = []
        if a is None or b is None:
            problems.append("array is missing in one run")
        elif a["shape"] != b["shape"] or a["dims"] != b["dims"]:
            problems.append(f"shapes/dims differ: A {a['shape']} {a['dims']} vs B {b['shape']} {b['dims']}")
        ref = a or b
        if axis is not None:
            if axis not in ref["dims"]:
                raise ReviewError(f"axis '{axis}' is not a dimension of '{array}' ({', '.join(ref['dims'])})", "axis")
            ax = ref["dims"].index(axis)
            if index is None:
                raise ReviewError("index is required when axis is given", "index")
            for tag, meta in (("a", a), ("b", b)):
                if meta is not None and not 0 <= index < meta["shape"][ax]:
                    problems.append(f"index {index} outside 0..{meta['shape'][ax] - 1} for run {tag.upper()}")
        elif index is not None:
            raise ReviewError("axis is required when index is given", "axis")
        slice_info["aligned"] = not problems
        slice_info["problems"] = problems
        out["slice"] = slice_info
    return out


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #

def export_parameters(run: dict) -> dict[str, Any]:
    cfg = run_config(run)
    summary = run_summary(run)
    launch = {k: v for k, v in cfg.items() if k != "run_id"}
    return {
        "run_id": run["run_id"],
        "status": run["status"],
        "seed": summary["seed"],
        "seed_source": summary["seed_source"],
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": summary["realised_parameters"].get("sha"),
        "config": cfg,
        "launch_config": launch,  # valid body for POST /api/runs to reproduce this run
        "realised_parameters": summary["realised_parameters"],
    }


# --------------------------------------------------------------------------- #
# Click-to-inspect (BL-5)
# --------------------------------------------------------------------------- #

#: property -> (array keys to try in order, unit, description).  Anything not found is
#: reported as unavailable; no value is ever invented.
INSPECT_PROPERTIES: list[tuple[str, tuple[str, ...], str | None, str]] = [
    ("lithology", ("geology/faulted_lithology.zarr", "faulted_lithology.zarr"), None,
     "-1 = water column; 0..1 = sand fraction of the voxel"),
    ("net_to_gross", ("faulted_net_to_gross.zarr",), None, "net-to-gross fraction"),
    ("geologic_age", ("geology/geologic_age.zarr", "faulted_age.zarr"), None, "relative geologic age / layer index"),
    ("porosity", ("porosity.zarr", "seismic/qc_volume_porosity.zarr"), None, "porosity"),
    ("vp", ("seismic/qc_volume_vp.zarr",), "m/s", "P-wave velocity"),
    ("vs", ("seismic/qc_volume_vs.zarr",), "m/s", "S-wave velocity"),
    ("rho", ("seismic/qc_volume_rho.zarr",), "g/cc", "density"),
    ("fault", ("fault_segments.zarr",), None, "fault plane flag (1 = fault)"),
    ("fault_throw", ("fault_segments_throw.zarr",), None, "fault throw"),
    ("fault_intersection", ("fault_intersection_segments.zarr",), None, "fault intersection flag"),
    ("trap_label", ("trap_label.zarr",), None, "trap (closure) label; non-zero = in a trap"),
    ("reservoir_label", ("reservoir_label.zarr",), None, "reservoir flag"),
    ("sealed_label", ("sealed_label.zarr",), None, "sealed-label flag; non-zero = sealed"),
    ("hc_closure", ("closures/hc_labels.zarr",), None, "hydrocarbon closure label"),
    ("gas_closure", ("closures/gas.zarr",), None, "gas closure label"),
    ("oil_closure", ("closures/oil.zarr",), None, "oil closure label"),
    ("brine_closure", ("closures/brine.zarr",), None, "brine closure label"),
]
_AMPLITUDE_RE = re.compile(r"^seismic/seismicCubes_cumsum__(\d+)_degrees\.zarr$")


def inspect_point(run: dict, i: int, j: int, k: int) -> dict[str, Any]:
    import zarr

    run_dir = run_dir_for(run)
    if run_dir is None:
        raise ReviewError("this run has no output folder yet (still running, failed, or deleted)", "run_id")
    by_key = {a["key"]: a for a in scan_arrays(run_dir)}
    shape = next((a["shape"] for a in by_key.values() if len(a["shape"]) == 3), None)
    if shape is None:
        raise ReviewError("run has no 3-D arrays to inspect", "run_id")
    for name, val, size in zip(("i", "j", "k"), (i, j, k), shape):
        if not 0 <= val < size:
            raise ReviewError(f"{name}={val} is outside the cube (0..{size - 1})", name)

    wanted = [(name, keys, unit, desc) for name, keys, unit, desc in INSPECT_PROPERTIES]
    for key in sorted(by_key):
        m = _AMPLITUDE_RE.match(key)
        if m:
            wanted.append((f"amplitude_{m.group(1)}deg", (key,), None, f"seismic amplitude at {m.group(1)} degrees"))

    values: dict[str, Any] = {}
    unavailable: list[dict[str, str]] = []
    for name, keys, unit, desc in wanted:
        meta = next((by_key[k] for k in keys if k in by_key), None)
        if meta is None:
            unavailable.append({"property": name, "reason": "not written by this run (no matching array in the output folder)"})
            continue
        if len(meta["shape"]) != 3:
            unavailable.append({"property": name, "reason": f"array is {len(meta['shape'])}-D, not a cube"})
            continue
        if not all(v < s for v, s in zip((i, j, k), meta["shape"])):
            unavailable.append({"property": name, "reason": f"index outside this array's shape {meta['shape']}"})
            continue
        store = run_dir / meta["store_path"]
        try:
            raw = zarr.open_group(str(store), mode="r")[meta["variable"]][i, j, k]
        except Exception as exc:  # corrupt/partial store: say so, keep going
            unavailable.append({"property": name, "reason": f"could not read {meta['store_path']}: {type(exc).__name__}: {exc}"})
            continue
        v = raw.item() if hasattr(raw, "item") else raw
        values[name] = {"value": v, "unit": unit, "description": desc, "array": meta["key"]}

    return {
        "run_id": run["run_id"],
        "index": {"i": i, "j": j, "k": k},
        "axes": [{"dim": "inline", "size": shape[0]}, {"dim": "crossline", "size": shape[1]}, {"dim": "time", "size": shape[2]}],
        "values": values,
        "unavailable": unavailable,
    }
