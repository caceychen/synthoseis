"""Depth-to-two-way-time conversion of the model (config ``legacy_depth_as_time`` = False).

The geology and rock properties are built on a depth grid of ``digi`` metres
per sample. The seismic is recorded in two-way time (TWT) with ``digi``
milliseconds per sample. ``DepthToTime`` converts between them with the
P-velocity of every cell:

* ``twt_top[i, j, k]`` is the TWT (ms) to the top of depth cell ``k``
  (``twt_top[..., 0] = 0`` at the sea surface), ``2 * sum(dz / vp)``.
* Reflectivity: the coefficient of the interface below cell ``m`` is placed at
  the TWT of that interface. Sample ``n`` of a reflectivity trace stands for the
  time ``(n + 1) * dt``, so where ``vp = 2000 m/s`` (one 4 m cell = one 4 ms
  sample) the result equals the depth series. A time between two samples is
  split linearly between them.
* Cell properties and labels: time sample ``n`` (the interval ``[n dt, (n+1) dt)``)
  takes the cell that contains ``(n + 0.5) dt`` (nearest-neighbour, so labels
  stay integers).
* Times below the base of the model keep the deepest cell (labels) or zero
  reflectivity; ``bottom_twt_ms`` records where each trace's model ends.
"""
from __future__ import annotations

import numpy as np


class DepthToTime:
    def __init__(self, vp: np.ndarray, dz_m: float, dt_ms: float):
        vp = np.asarray(vp, dtype=np.float64)
        self.shape = vp.shape
        self.dt = float(dt_ms)
        cell_twt = 2000.0 * float(dz_m) / vp  # ms per cell
        self.twt_top = np.concatenate(
            [np.zeros(vp.shape[:2] + (1,)), np.cumsum(cell_twt, axis=-1)], axis=-1
        )
        self.bottom_twt_ms = self.twt_top[..., -1].astype(np.float32)
        self._cell_index = None

    # ------------------------------------------------------------------ labels
    def cell_index(self) -> np.ndarray:
        """``(il, xl, nt)`` index of the depth cell at the centre of each time sample."""
        if self._cell_index is None:
            nz = self.shape[2]
            times = (np.arange(nz) + 0.5) * self.dt
            dtype = np.int16 if nz < 32767 else np.int32
            idx = np.empty(self.shape, dtype=dtype)
            for i in range(self.shape[0]):
                for j in range(self.shape[1]):
                    k = np.searchsorted(self.twt_top[i, j], times, side="right") - 1
                    idx[i, j] = np.clip(k, 0, nz - 1)
            self._cell_index = idx
        return self._cell_index

    def volume_to_time(self, vol: np.ndarray) -> np.ndarray:
        """Nearest-cell resampling of a ``(il, xl, nz)`` cell volume (labels, properties)."""
        vol = np.asarray(vol)
        if vol.shape != self.shape:
            raise ValueError(f"volume shape {vol.shape} differs from the model {self.shape}")
        return np.take_along_axis(vol, self.cell_index().astype(np.intp), axis=-1)

    # ---------------------------------------------------------------- horizons
    def depth_samples_to_time(self, depth_samples: np.ndarray) -> np.ndarray:
        """Depths in samples, ``(il, xl, ...)``, to TWT in samples (``nan`` stays ``nan``)."""
        d = np.asarray(depth_samples, dtype=np.float64)
        nz = self.shape[2]
        flat = d.reshape(self.shape[0], self.shape[1], -1)
        k0 = np.clip(np.floor(np.nan_to_num(flat, nan=0.0)), 0, nz - 1).astype(np.intp)
        frac = np.clip(np.nan_to_num(flat, nan=0.0) - k0, 0.0, 1.0)
        t0 = np.take_along_axis(self.twt_top, k0, axis=-1)
        t1 = np.take_along_axis(self.twt_top, k0 + 1, axis=-1)
        out = (t0 + frac * (t1 - t0)) / self.dt
        out[np.isnan(flat)] = np.nan
        return out.reshape(d.shape)

    # ------------------------------------------------------------ reflectivity
    def reflectivity_to_time(self, rfc: np.ndarray, rows: int = 16) -> np.ndarray:
        """``(..., il, xl, nz - 1)`` interface series to TWT samples (same shape)."""
        rfc = np.asarray(rfc)
        lead = rfc.shape[:-3]
        il, xl, nr = rfc.shape[-3:]
        if (il, xl, nr + 1) != self.shape:
            raise ValueError(f"reflectivity shape {rfc.shape} does not match the model {self.shape}")
        out = np.zeros_like(rfc)
        src = rfc.reshape(-1, il, xl, nr)
        dst = out.reshape(-1, il, xl, nr)
        for i0 in range(0, il, rows):
            i1 = min(il, i0 + rows)
            pos = self.twt_top[i0:i1, :, 1:nr + 1] / self.dt - 1.0  # interface below cell m
            n0 = np.floor(pos).astype(np.int64)
            w1 = pos - n0
            n_traces = (i1 - i0) * xl
            base = (np.arange(n_traces) * nr).reshape(i1 - i0, xl, 1)
            for a in range(src.shape[0]):
                r = src[a, i0:i1].astype(np.float64)
                acc = np.zeros(n_traces * nr)
                for n, w in ((n0, 1.0 - w1), (n0 + 1, w1)):
                    ok = (n >= 0) & (n < nr)
                    acc += np.bincount((base + n)[ok], weights=(r * w)[ok], minlength=n_traces * nr)
                dst[a, i0:i1] = acc.reshape(i1 - i0, xl, nr).astype(rfc.dtype)
        return out


def convert_stores_to_time(run_dir: str, d2t: "DepthToTime") -> dict:
    """Resample every depth-domain cube store in a run folder to TWT, in place.

    Stores written after the conversion carry ``vertical_domain = "twt"`` and are
    skipped. Cubes with the model's shape are resampled (nearest cell); horizon
    maps keep their depths (``horizons/twt_maps.zarr`` holds their times). Returns
    ``{"converted": [...], "left_in_depth": [...]}`` (relative store paths).
    """
    import os
    import warnings

    import zarr

    done = {"converted": [], "left_in_depth": []}
    for root, dirs, _ in os.walk(run_dir):
        for d in sorted(dirs):
            if not d.endswith(".zarr"):
                continue
            path = os.path.join(root, d)
            rel = os.path.relpath(path, run_dir)
            group = zarr.open_group(path, mode="r+")
            touched = False
            for name, arr in group.arrays():
                if arr.attrs.get("vertical_domain") == "twt" or arr.ndim != 3:
                    continue
                if tuple(arr.shape) == tuple(d2t.shape):
                    arr[:] = d2t.volume_to_time(arr[:])
                    arr.attrs.update({"vertical_domain": "twt", "sample_rate_ms": d2t.dt})
                    touched = True
                elif (getattr(arr.metadata, "dimension_names", None) or ("",))[-1] == "time":
                    arr.attrs["vertical_domain"] = "depth"
                    done["left_in_depth"].append(f"{rel}/{name}")
            if touched:
                done["converted"].append(rel)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    zarr.consolidate_metadata(path)
        dirs[:] = [d for d in dirs if not d.endswith(".zarr")]
    return done
