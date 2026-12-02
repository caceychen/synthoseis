"""Runtime and peak-RSS estimate scaled from a measured baseline run.

Ported from geocrawler-datagenerator ``datagenerator/recipe/runtime_estimate.py``
(Cacey Chen, 37d55cd). Changes on port: the baseline file is synthoseis's own
``config/benchmarks/runtime_baseline.json`` (geocrawler's numbers were WATM
runs of a different pipeline), and the baseline cube shape is read from that
file instead of being hard-coded. The estimate is linear in angle count and in
voxel count, so it is only a rough guide (seismic stages scale with angles,
geometry stages do not).
"""
from __future__ import annotations

import json
import pathlib

_REPO_ROOT = pathlib.Path(__file__).parents[2]
_BASELINE = _REPO_ROOT / "config" / "benchmarks" / "runtime_baseline.json"

_DEFAULT_BASELINE_CUBE_SHAPE = (50, 50, 256)


def estimate_runtime(
    angle_count: int,
    cube_shape: tuple[int, int, int] | None = None,
    baseline_path: str | pathlib.Path | None = None,
) -> dict:
    """Return ``{"wall_time_s_est", "peak_rss_gb_est", "stale_warning"}``.

    Estimates are ``None`` (with ``stale_warning`` explaining why) when the
    baseline file is missing, unreadable or has no results.
    """
    path = pathlib.Path(baseline_path) if baseline_path else _BASELINE

    result = {"wall_time_s_est": None, "peak_rss_gb_est": None, "stale_warning": None}

    if not path.exists():
        result["stale_warning"] = f"Runtime baseline not found at {path}; cannot estimate runtime."
        return result

    try:
        with path.open() as fh:
            baseline = json.load(fh)
    except Exception as e:  # noqa: BLE001 - any read/parse problem just disables the estimate
        result["stale_warning"] = f"Could not read runtime baseline: {e}"
        return result

    results = baseline.get("results", {})
    best_key = min(results.keys(), key=lambda k: abs(int(k) - angle_count), default=None)
    if best_key is None:
        result["stale_warning"] = "No results in runtime baseline."
        return result

    ref = results[best_key]
    ref_angles = int(best_key)
    ref_wall = ref.get("wall_time_s", None)
    ref_rss = ref.get("peak_rss_gb", None)

    angle_scale = angle_count / ref_angles if ref_angles > 0 else 1.0

    base_shape = tuple(baseline.get("cube_shape") or _DEFAULT_BASELINE_CUBE_SHAPE)
    base_voxels = base_shape[0] * base_shape[1] * base_shape[2]
    voxel_scale = 1.0
    if cube_shape is not None:
        voxel_scale = (cube_shape[0] * cube_shape[1] * cube_shape[2]) / base_voxels

    if ref_wall is not None:
        result["wall_time_s_est"] = ref_wall * angle_scale * voxel_scale
    if ref_rss is not None:
        result["peak_rss_gb_est"] = ref_rss * voxel_scale  # RSS does not scale with angles here
    return result
