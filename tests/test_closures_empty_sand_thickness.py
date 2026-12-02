"""Regression: ``create_closure_labels_from_all_depth_maps`` must not crash when no
sand (or shale) layer yields a closure.

Per-unit thickness lists are only filled for layers that produce a closure, so on
small cubes they can be empty and ``np.min``/``np.max`` raised
``ValueError: zero-size array to reduction operation minimum``. The fix reports the
statistic as NaN and logs a warning instead of crashing (no silent zeros).
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from datagenerator.Closures import Closures, _thickness_or_nan


class _FakeCfg:
    """Minimal stand-in for ``Parameters`` recording ``write_to_logfile`` calls."""

    def __init__(self, cube_shape):
        self.cube_shape = cube_shape
        self.verbose = False
        self.digi = 4
        self.partial_voxels = True
        self.messages: list[str] = []
        self.sqldict: dict[str, dict] = {}

    def write_to_logfile(self, msg, mainkey=None, subkey=None, val=""):
        if msg is not None:
            self.messages.append(msg)
        if mainkey is not None:
            self.sqldict.setdefault(mainkey, {})[subkey] = val


def _closures_with_ramp_layers(facies):
    """Closures object over tiny planar (dipping, closure-free) layers."""
    nx = ny = 8
    nlayers = len(facies)
    nz = 40
    cfg = _FakeCfg((nx, ny, nz))
    obj = Closures.__new__(Closures)  # skip the heavy __init__ (zarr arrays etc.)
    obj.cfg = cfg
    obj.faults = SimpleNamespace(faulted_lithology=np.zeros((nx, ny, nz), "float32"))
    obj.facies = np.asarray(facies, dtype="float64")
    # Planar ramps dip monotonically along x, so nothing can trap a column.
    ramp = np.tile(np.arange(nx, dtype="float64")[:, None], (1, ny)) * 4.0
    depth_maps = np.stack([ramp + 40.0 * (k + 1) for k in range(nlayers)], axis=-1)
    return obj, depth_maps


def test_no_closure_layers_does_not_crash_and_reports_nan(caplog):
    obj, depth_maps = _closures_with_ramp_layers([0.0, 1.0, 1.0, 0.0])
    max_col_height = np.full(depth_maps.shape[2], 20.0)

    with caplog.at_level(logging.WARNING, logger="datagenerator.Closures"):
        segments = obj.create_closure_labels_from_all_depth_maps(
            depth_maps, depth_maps, max_col_height
        )

    assert segments.shape == (8, 8, 40)
    assert not segments.any()  # no closures -> all-zero labels, not wrong labels
    mp = obj.cfg.sqldict["model_parameters"]
    for stat in ("mean", "std", "min", "max"):
        assert np.isnan(mp[f"sand_unit_thickness_{stat}"])
        assert np.isnan(mp[f"shale_unit_thickness_{stat}"])
    assert any("No sand layers with closures" in r.getMessage() for r in caplog.records)
    assert any("No sand layers with closures" in m for m in obj.cfg.messages)


def test_thickness_or_nan_passes_non_empty_through_unchanged():
    cfg = _FakeCfg((1, 1, 1))
    values = [1.5, 2.5, 4.0]
    assert _thickness_or_nan(values, "Sand", cfg) is values
    assert cfg.messages == []  # nothing logged on the normal path


def test_thickness_or_nan_empty_gives_nan_and_logs(caplog):
    cfg = _FakeCfg((1, 1, 1))
    with caplog.at_level(logging.WARNING, logger="datagenerator.Closures"):
        got = _thickness_or_nan([], "Shale", cfg)
    assert len(got) == 1 and np.isnan(got[0])
    assert np.isnan(np.min(got)) and np.isnan(np.max(got))  # reductions no longer raise
    assert any("No shale layers with closures" in m for m in cfg.messages)
    assert any("Shale unit thickness statistics are NaN" in r.getMessage() for r in caplog.records)
