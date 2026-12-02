"""Geometry preview: the REAL Horizons + Geomodel + Faults pipeline on a small cube.

Why the real pipeline (geocrawler decision record 2026-05-22): a sketch of the
geometry inevitably diverges from production.  This module therefore runs the
same ``Parameters -> build_unfaulted_depth_maps -> create_facies_array ->
Geomodel -> Faults`` chain as ``main.build_model`` on a scaled-down cube and
returns one 2-D section as JSON arrays for the browser to plot.

It is **not** meant to be called in the API process: it can take tens of
seconds and (like any numerical code) can hang.  ``api/jobs.py`` launches this
module as a killable subprocess::

    python -m api.previews.geometry <job_dir>

reading ``<job_dir>/spec.json`` and writing ``<job_dir>/result.json``.

Preview fixes carried over from geocrawler (``app/compute.py``):

* **square grid** - ``Faults.xyz_dis`` builds a ``(5*ny, 5*nx)`` grid and slices
  it with ``nx`` offsets, so X != Y can crash with a reshape error;
* **fault throw floor** - the real ``Parameters`` already sets
  ``low_fault_throw = 5 * infill_factor`` (geocrawler had to clamp its mock
  config to >= 5); we assert the invariant instead of re-implementing it;
* **identity displacement when faults are off** - with no faults the
  displacement LUT stays all-zero and ``np.interp`` collapses every trace to
  sample 0 (flat geometry).  ``_FaultsOff`` initialises the identity mapping;
* **fault overlay clipping** - fault voxels above the shallowest horizon (the
  water column) are dropped so they do not float above the geology.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

#: Defaults for every key ``Parameters`` reads that is not a geometry input.
#: Salt, channels and fans are off: the preview covers horizons, faults and
#: facies only (fans/channels write QC figures and are far slower).
_BASE_CONFIG: dict[str, Any] = {
    "project": "example",
    "incident_angles": [7, 15, 24],
    "initial_layer_stdev": [7.0, 25.0],
    "signal_to_noise_ratio_db": [7.5, 12.5, 17.5],
    "bandwidth_low": [3.0, 6.0],
    "bandwidth_high": [20.0, 35.0],
    "bandwidth_ord": 4,
    "pad_samples": 10,
    "max_column_height": [150.0, 150.0],
    "closure_types": ["simple"],
    "min_closure_voxels_simple": 500,
    "min_closure_voxels_faulted": 2500,
    "min_closure_voxels_onlap": 500,
    "extra_qc_plots": False,
    "verbose": False,
    "partial_voxels": True,
    "variable_shale_ng": False,
    "basin_floor_fans": False,
    "include_channels": False,
    "include_salt": False,
    "broadband_qc_volume": False,
    "model_qc_volumes": False,
    "model_store_in_memory": True,
    "cleanup_intermediates": True,
}

#: Geometry inputs a request may override (everything else comes from ``_BASE_CONFIG``).
GEOMETRY_DEFAULTS: dict[str, Any] = {
    "digi": 4,
    "infill_factor": 10,
    "thickness_min": 2,
    "thickness_max": 12,
    "initial_layer_stdev": [7.0, 25.0],
    "seabed_min_depth": [20, 50],
    "dip_factor_max": 2.0,
    "min_number_faults": 1,
    "max_number_faults": 6,
    "sand_layer_thickness": 2,
    "sand_layer_fraction": {"min": 0.05, "max": 0.25},
}

MAX_FAULT_POINTS = 4000


def build_pipeline_config(spec: dict[str, Any], tmp: Path) -> dict[str, Any]:
    """Full ``Parameters`` config for the preview cube (square grid, real z)."""
    grid = int(spec["grid_size"])
    cfg = {**_BASE_CONFIG, **{k: v for k, v in GEOMETRY_DEFAULTS.items()}}
    cfg.update({k: v for k, v in spec.get("geometry", {}).items() if k in GEOMETRY_DEFAULTS})
    cfg["cube_shape"] = [grid, grid, int(spec["n_samples"])]
    cfg["project_folder"] = str(tmp / "project")
    cfg["work_folder"] = str(tmp)
    return cfg


def _make_faults_off_class():
    from datagenerator.Faults import Faults

    class _FaultsOff(Faults):
        """``Faults`` that applies no faults but keeps the horizon geometry intact."""

        def generate_faults(self):
            shape = self.displacement_vectors.shape
            # Identity LUT: np.interp(arange, arange, trace) == trace.  (zarr arrays
            # do not broadcast on assignment, so materialise the full array.)
            identity = np.broadcast_to(np.arange(shape[-1], dtype="float32"), shape)
            self.displacement_vectors[:] = np.ascontiguousarray(identity)
            return np.zeros(shape, dtype="float32")

    return _FaultsOff


def run_geometry_preview(spec: dict[str, Any]) -> dict[str, Any]:
    """Run the pipeline and return the section dict (see docs/dashboard-review-api.md)."""
    from datagenerator.Faults import Faults
    from datagenerator.Geomodels import Geomodel
    from datagenerator.Horizons import build_unfaulted_depth_maps, create_facies_array
    from datagenerator.Parameters import Parameters

    include_faults = bool(spec.get("include_faults", True))
    seed = int(spec["seed"])
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="geom_preview_"))
    try:
        (tmp / "project").mkdir()
        cfg = build_pipeline_config(spec, tmp)
        cfg_path = tmp / "config.json"
        cfg_path.write_text(json.dumps(cfg))

        p = Parameters(str(cfg_path), runid="preview")
        p.setup_model(seed=seed)
        p.setup_model_store(in_memory=True)

        # Throw floor (geocrawler fix): the pipeline derives it from infill_factor; make
        # sure nothing upstream lowered it, otherwise xyz_dis's throw LUT is invalid.
        assert p.low_fault_throw >= 5.0 * p.infill_factor, "fault throw floor violated"

        depth_maps, onlap_list, fan_list, fan_thick = build_unfaulted_depth_maps(p)
        facies = create_facies_array(p, depth_maps, onlap_list, fan_list)
        gm = Geomodel(p, depth_maps, onlap_list, facies)
        gm.build_unfaulted_geomodels()

        faults_cls = Faults if include_faults else _make_faults_off_class()
        f = faults_cls(p, depth_maps, onlap_list, gm, fan_list, fan_thick)
        f.apply_faulting_to_geomodels_and_depth_maps()

        digi = float(p.digi)
        mid = p.cube_shape[1] // 2
        dm = np.asarray(f.faulted_depth_maps[:, mid, :], dtype=float)  # (n_il, n_horizons) samples
        fp = np.asarray(f.fault_planes[:, mid, :])                    # (n_il, n_time) binary-ish

        fault_il: list[int] = []
        fault_ms: list[float] = []
        if include_faults and fp.max() > 0:
            il_idx, z_idx = np.where(fp > 0)
            keep = (z_idx >= dm.min()) & (z_idx <= dm.max())  # clip water-column voxels
            il_idx, z_idx = il_idx[keep], z_idx[keep]
            if len(il_idx) > MAX_FAULT_POINTS:
                sel = np.linspace(0, len(il_idx) - 1, MAX_FAULT_POINTS).astype(int)
                il_idx, z_idx = il_idx[sel], z_idx[sel]
            fault_il, fault_ms = il_idx.astype(int).tolist(), (z_idx * digi).round(2).tolist()

        n_hz = dm.shape[1]
        facies_layers = [int(x) if float(x) == int(x) else float(x) for x in np.asarray(facies)[: n_hz - 1]]

        # Faults are placed by the pipeline in fractions of the cube; on a small grid they can all
        # miss it (or just the mid section).  Say so instead of showing a "7 faults" label over
        # a fault-free picture.
        n_fault_voxels = int((np.asarray(f.fault_planes[:]) > 0).sum()) if include_faults else 0
        n_faults = int(p.number_faults) if include_faults else 0
        warnings: list[str] = []
        if include_faults and n_faults > 0 and n_fault_voxels == 0:
            warnings.append(
                f"{n_faults} faults were drawn but none intersect the {p.cube_shape[0]}x{p.cube_shape[1]} "
                "preview cube; increase grid_size or try another seed."
            )
        elif include_faults and n_fault_voxels > 0 and not fault_il:
            warnings.append(
                "faults intersect the preview cube but not the displayed section "
                f"(crossline {mid}); try another seed."
            )
        return {
            "seed": seed,
            "include_faults": include_faults,
            "grid": {"n_inline": p.cube_shape[0], "n_crossline": p.cube_shape[1], "n_time": p.cube_shape[2]},
            "digi_ms": digi,
            "infill_factor": int(p.infill_factor),
            "section": {
                "fixed_axis": "crossline",
                "fixed_index": int(mid),
                "x_axis": "inline",
                "x": list(range(dm.shape[0])),
                # one list per horizon, top (shallow) to bottom, depth in ms
                "horizons_ms": (dm.T * digi).round(2).tolist(),
                # facies of the layer between horizon i and i+1: -1 water, 0 shale, 1 sand
                "layer_facies": facies_layers,
                "faults": {"inline": fault_il, "time_ms": fault_ms,
                           "clipped_to_geology": True, "max_points": MAX_FAULT_POINTS},
            },
            "summary": {
                "n_horizons": int(n_hz),
                "n_faults": n_faults,
                "fault_mode": str(p.fmode) if include_faults else "none",
                "n_onlap_episodes": int(len(onlap_list)) if onlap_list is not None else 0,
                "fault_voxels_in_cube": n_fault_voxels,
                "fault_points_in_section": len(fault_il),
                "sand_fraction_target": round(float(p.sand_layer_pct), 4),
                "elapsed_s": round(time.time() - t0, 2),
            },
            "warnings": warnings,
            "units": {"time": "ms", "inline": "trace index"},
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str]) -> int:
    """Subprocess entry point: ``python -m api.previews.geometry <job_dir>``."""
    job_dir = Path(argv[1])
    spec = json.loads((job_dir / "spec.json").read_text())
    try:
        result = run_geometry_preview(spec)
    except BaseException:  # noqa: BLE001 - report everything, never fall back silently
        traceback.print_exc()
        return 1
    tmp = job_dir / "result.json.tmp"
    tmp.write_text(json.dumps(result))
    os.replace(tmp, job_dir / "result.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
