"""Lightweight wedge model for AVO preview.

Provides :class:`WedgeModel`, a 2-D synthetic seismic forward model that
thins a reservoir layer from a maximum thickness on one side to a minimum on
the other. It uses the pipeline's Zoeppritz kernel
(``datagenerator.zoeppritz_kernel.compute_rfc_volumes``) and the RPM depth
trends, but runs in well under a second. It is standalone: nothing in the
3-D pipeline imports it.

Ported from geocrawler-datagenerator ``datagenerator/wedge.py`` (Cacey Chen,
commits 9cbd133 and 7cde49c, 2026-05-13/18). Changes on port:

* **RPM trends are evaluated at ``depth_m``.** geocrawler indexed the trend
  arrays (1 m spacing) with ``depth_m / digi``, i.e. read the properties at
  500 m when asked for 2000 m with 4 ms sampling. synthoseis RPMs take a
  depth array, so the trends are evaluated at exactly ``depth_m``.
* **Synthetics are time-aligned.** geocrawler used ``np.convolve(...,
  mode="same")`` with a wavelet centred at ``n_samples // 4``, which moved
  every event ~``n_samples / 4`` samples early (top reflector at sample 100
  showed at sample 25). Here the reflectivity at the top of sample ``s`` is
  convolved so that its wavelet peak lands on sample ``s``.
* **Plot intercept/gradient** use a proper least-squares fit
  (``intercept_gradient``); geocrawler plotted the mean R(theta) as the
  intercept.
* Reflectivity for all traces is computed in one kernel call (same values as
  per-trace calls; the kernel is per-voxel).
* ``set_fluid`` selects the reservoir fluid directly. ``set_avo_class`` maps an
  AVO class to a fluid through the AVA recipe library (``datagenerator.ava``),
  which it imports lazily; only the recipe's ``fluid_type`` changes the model.
* RPM path uses the synthoseis RPM API (``create_1d_trends(z=..., store_in_hdf=False)``).

Path A — RPM-driven::

    from rockphysics.rpm_example import RPMExample
    wm = WedgeModel(RPMExample(cfg=None), depth_m=2000, angles_deg=[5, 15, 25])
    wm.set_fluid("gas")
    result = wm.build()

Path B — fully manual (no config, no RPM)::

    wm = WedgeModel.from_properties(
        upper_shale=(2500, 1200, 2.3),
        reservoir=(2100, 1050, 2.1),
        lower_shale=(2500, 1200, 2.3),
        angles_deg=[5, 15, 25],
    )
    result = wm.build()
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np

from datagenerator.zoeppritz_kernel import compute_rfc_volumes

_FLUIDS = ("brine", "oil", "gas")


def _normalize_avo_key(avo_class: str) -> str:
    """Return the bare recipe key (strip a leading ``class_`` if present)."""
    if avo_class.startswith("class_"):
        return avo_class[len("class_"):]
    return avo_class


def _layer(props) -> dict:
    vp, vs, rho = (float(x) for x in props)
    if min(vp, vs, rho) <= 0:
        raise ValueError(f"layer properties must be positive (vp, vs, rho); got {tuple(props)!r}")
    return {"vp": vp, "vs": vs, "rho": rho}


def intercept_gradient(angles_deg, reflectivity):
    """Least-squares Shuey fit ``R = A + B sin^2(theta)`` along axis 0.

    ``reflectivity`` has shape ``(n_angles, ...)``; returns ``(A, B)`` with
    the remaining shape. Needs at least two distinct angles.
    """
    x = np.sin(np.deg2rad(np.asarray(angles_deg, dtype=np.float64))) ** 2
    if np.ptp(x) == 0:
        raise ValueError("intercept_gradient needs at least two distinct angles")
    y = np.asarray(reflectivity, dtype=np.float64)
    shape = (len(x),) + (1,) * (y.ndim - 1)
    xc = (x - x.mean()).reshape(shape)
    gradient = (xc * (y - y.mean(axis=0))).sum(axis=0) / (xc ** 2).sum()
    intercept = y.mean(axis=0) - gradient * x.mean()
    return intercept, gradient


class WedgeModel:
    """2-D wedge model for interactive AVO preview.

    Parameters
    ----------
    rpm:
        Rock-physics model (synthoseis RPM exposing
        ``create_1d_trends(z=..., store_in_hdf=False)``). May be ``None`` when
        layer properties are given with :meth:`from_properties`.
    depth_m:
        Reservoir top depth in metres used for the RPM property look-up.
    angles_deg:
        Incident angles in degrees.
    thickness_range:
        ``(min_ms, max_ms)`` reservoir thickness across the wedge (first to
        last trace), rounded to whole samples.
    n_traces, n_samples:
        Section size.
    reservoir_top_sample:
        Sample index of the first reservoir sample (0-based).
    digi:
        Sample interval in milliseconds.
    wavelet_peak_hz:
        Ricker peak frequency in Hz.
    """

    def __init__(
        self,
        rpm,
        depth_m: float = 2000.0,
        angles_deg=None,
        thickness_range=(0, 80),
        n_traces: int = 50,
        n_samples: int = 300,
        reservoir_top_sample: int = 100,
        digi: float = 4.0,
        wavelet_peak_hz: float = 30.0,
    ) -> None:
        self.rpm = rpm
        self.depth_m = float(depth_m)
        self.angles_deg = list(angles_deg) if angles_deg is not None else [5.0, 15.0, 25.0]
        self.thickness_range = tuple(thickness_range)
        self.n_traces = int(n_traces)
        self.n_samples = int(n_samples)
        self.reservoir_top_sample = int(reservoir_top_sample)
        self.digi = float(digi)
        self.wavelet_peak_hz = float(wavelet_peak_hz)

        if not self.angles_deg:
            raise ValueError("angles_deg must contain at least one angle")
        if self.n_traces < 1 or self.n_samples < 2:
            raise ValueError("n_traces must be >= 1 and n_samples >= 2")
        if not 0 < self.reservoir_top_sample < self.n_samples:
            raise ValueError(
                f"reservoir_top_sample must be in [1, n_samples - 1]; got {self.reservoir_top_sample}"
            )
        if self.digi <= 0 or self.wavelet_peak_hz <= 0:
            raise ValueError("digi and wavelet_peak_hz must be positive")
        if len(self.thickness_range) != 2 or min(self.thickness_range) < 0:
            raise ValueError(f"thickness_range must be (min_ms, max_ms) >= 0; got {thickness_range!r}")

        self._avo_class = None
        self._active_recipe = None
        self._fluid = None
        self._reservoir = None
        self._upper_shale = None
        self._lower_shale = None

    # ------------------------------------------------------------------
    # Construction / configuration
    # ------------------------------------------------------------------

    @classmethod
    def from_properties(cls, upper_shale, reservoir, lower_shale, **kwargs) -> "WedgeModel":
        """Wedge with manual layer properties, each ``(vp_m_s, vs_m_s, rho_g_cc)``.

        ``kwargs`` are forwarded to :meth:`__init__` (``rpm`` is ``None``).
        """
        instance = cls(rpm=None, **kwargs)
        instance._upper_shale = _layer(upper_shale)
        instance._reservoir = _layer(reservoir)
        instance._lower_shale = _layer(lower_shale)
        return instance

    def set_fluid(self, fluid: str) -> "WedgeModel":
        """Use the RPM's ``fluid`` sand trend ("brine", "oil" or "gas") for the reservoir."""
        if fluid not in _FLUIDS:
            raise ValueError(f"fluid must be one of {_FLUIDS}; got {fluid!r}")
        self._fluid = fluid
        return self

    def set_avo_class(self, avo_class: str, gas_saturation: float | None = None,
                      oil_saturation: float | None = None) -> "WedgeModel":
        """Select the first AVA recipe of ``avo_class`` ("III" or "class_III").

        Unknown classes fall back to Class III with a ``UserWarning``. The
        recipe's ``fluid_type`` chooses the RPM sand trend; saturation
        overrides are stored on the active recipe but do not change the RPM
        trends (synthoseis RPMs have no saturation input).
        """
        try:
            from datagenerator.ava import AVA_V0_RECIPES
        except ImportError as exc:  # pragma: no cover - only without datagenerator/ava.py
            raise ImportError(
                "set_avo_class needs the AVA recipe library (datagenerator/ava.py); "
                "use set_fluid() instead"
            ) from exc

        bare_key = _normalize_avo_key(avo_class)
        if bare_key not in AVA_V0_RECIPES:
            warnings.warn(
                f"AVO class '{avo_class}' not available in AVA_V0_RECIPES; falling back to 'III'",
                UserWarning,
                stacklevel=2,
            )
            bare_key = "III"

        recipe = AVA_V0_RECIPES[bare_key][0]
        overrides = {}
        if gas_saturation is not None:
            overrides["gas_saturation"] = float(gas_saturation)
        if oil_saturation is not None:
            overrides["oil_saturation"] = float(oil_saturation)
        if overrides:
            recipe = dataclasses.replace(recipe, **overrides)

        self._avo_class = avo_class
        self._active_recipe = recipe
        self._fluid = recipe.fluid_type
        return self

    def set_reservoir_properties(self, vp: float, vs: float, rho: float) -> "WedgeModel":
        """Set reservoir Vp/Vs/Rho directly (takes precedence over the RPM fluid trend)."""
        self._reservoir = _layer((vp, vs, rho))
        self._active_recipe = None
        return self

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_layer_properties(self):
        """Return ``(upper_shale, reservoir, lower_shale)`` property dicts."""
        if self._upper_shale is not None:
            return self._upper_shale, self._reservoir, self._lower_shale

        if self.rpm is not None:
            z = np.array([self.depth_m], dtype=np.float64)
            trends = self.rpm.create_1d_trends(z=z, store_in_hdf=False)

            def at(prefix):
                return _layer([np.asarray(trends[f"{prefix}_{p}"]).reshape(-1)[0] for p in ("vp", "vs", "rho")])

            upper_shale = at("shale")
            lower_shale = dict(upper_shale)
            if self._reservoir is not None:
                reservoir = self._reservoir
            else:
                reservoir = at(f"{self._fluid or 'brine'}_sand")
            return upper_shale, reservoir, lower_shale

        raise ValueError(
            "WedgeModel has no RPM and no manually set layer properties. "
            "Call from_properties() or set_reservoir_properties() first."
        )

    def _make_ricker(self, n_samples: int) -> np.ndarray:
        """Ricker wavelet ``(1 - 2 pi^2 f^2 t^2) exp(-pi^2 f^2 t^2)``, float32, peak at ``n_samples // 4``."""
        dt = self.digi / 1000.0
        f = self.wavelet_peak_hz
        centre = n_samples // 4
        t = (np.arange(n_samples) - centre) * dt
        pf = (np.pi * f * t) ** 2
        return ((1.0 - 2.0 * pf) * np.exp(-pf)).astype(np.float32)

    def thickness_samples(self) -> np.ndarray:
        """Reservoir thickness per trace in samples (linear taper, clipped to the section)."""
        frac = np.arange(self.n_traces) / (self.n_traces - 1) if self.n_traces > 1 else np.zeros(1)
        t0, t1 = self.thickness_range
        thick = np.array([round(t0 / self.digi + f * (t1 - t0) / self.digi) for f in frac], dtype=np.int64)
        max_thick = self.n_samples - self.reservoir_top_sample - 1
        return np.clip(thick, 0, max_thick)

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------

    def build(self) -> dict:
        """Build the wedge synthetics.

        Returns a dict with:

        ``synthetics``  float32 ``(n_angles, n_traces, n_samples)``; the
            reflection at the top of sample ``s`` peaks at sample ``s``.
        ``rc_top`` / ``rc_base``  float32 ``(n_angles, n_traces)`` Zoeppritz
            reflection coefficients at the interfaces above sample
            ``reservoir_top_sample`` and above the first sample below the
            reservoir (the same interface where the thickness is 0).
        ``reflectivity``  float32 ``(n_angles, n_traces, n_samples - 1)``;
            ``[..., k]`` is the interface between samples ``k`` and ``k + 1``.
        ``wavelet``  float32 Ricker, length ``n_samples``, peak at ``n_samples // 4``.
        ``layers``  ``{"upper_shale", "reservoir", "lower_shale"}`` -> ``{"vp", "vs", "rho"}``.
        ``thickness_ms``  float32 ``(n_traces,)``.
        ``avo_class``, ``fluid``  the active selection (or ``None``).
        """
        upper_shale, reservoir, lower_shale = self._get_layer_properties()
        n_angles = len(self.angles_deg)
        top = self.reservoir_top_sample
        thick = self.thickness_samples()
        base = top + thick

        k = np.arange(self.n_samples)[None, :]
        in_res = (k >= top) & (k < base[:, None])
        below = k >= base[:, None]
        vols = {}
        for p in ("vp", "vs", "rho"):
            v = np.full((1, self.n_traces, self.n_samples), upper_shale[p], dtype=np.float32)
            v[0][in_res] = reservoir[p]
            v[0][below] = lower_shale[p]
            vols[p] = v
        rfc = np.zeros((n_angles, 1, self.n_traces, self.n_samples - 1), dtype=np.float32)
        compute_rfc_volumes(vols["vp"], vols["vs"], vols["rho"], self.angles_deg, rfc)
        rfc = rfc[:, 0]

        wavelet = self._make_ricker(self.n_samples)
        centre = self.n_samples // 4
        # r_top[..., s] = reflection at the top of sample s (r_top[..., 0] = 0)
        r_top = np.concatenate([np.zeros(rfc.shape[:-1] + (1,), np.float32), rfc], axis=-1)
        synthetics = np.zeros((n_angles, self.n_traces, self.n_samples), dtype=np.float32)
        for a in range(n_angles):
            for t in range(self.n_traces):
                full = np.convolve(r_top[a, t], wavelet, mode="full")
                synthetics[a, t] = full[centre:centre + self.n_samples]

        traces = np.arange(self.n_traces)
        # As in geocrawler: the interfaces just above sample `top` and just
        # above sample `base` (the same interface where the reservoir is absent).
        rc_top = np.ascontiguousarray(rfc[:, :, top - 1], dtype=np.float32)
        rc_base = rfc[:, traces, base - 1].astype(np.float32)

        return {
            "synthetics": synthetics,
            "rc_top": rc_top,
            "rc_base": rc_base,
            "reflectivity": rfc,
            "wavelet": wavelet,
            "layers": {"upper_shale": upper_shale, "reservoir": reservoir, "lower_shale": lower_shale},
            "thickness_ms": (thick * self.digi).astype(np.float32),
            "avo_class": self._avo_class,
            "fluid": self._fluid,
        }

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def plot(self, result: dict | None = None):
        """Plot ``n_angles + 2`` panels: one section per angle, R(theta) at the
        top interface for thin/mid/thick traces, and intercept vs gradient.

        Returns the matplotlib figure.
        """
        import matplotlib.pyplot as plt

        if result is None:
            result = self.build()

        synthetics = result["synthetics"]
        rc_top = result["rc_top"]
        n_angles = synthetics.shape[0]
        fig, axs = plt.subplots(1, n_angles + 2, figsize=(4 * (n_angles + 2), 6))
        axs = np.atleast_1d(axs)
        extent = [0, self.n_traces - 1, self.n_samples * self.digi, 0]

        for a, angle in enumerate(self.angles_deg):
            section = synthetics[a]
            vmax = float(np.abs(section).max()) or 1.0
            axs[a].imshow(section.T, aspect="auto", cmap="seismic", vmin=-vmax, vmax=vmax,
                          interpolation="nearest", extent=extent)
            axs[a].set_title(f"{angle}° synthetic")
            axs[a].set_xlabel("Trace (thin → thick)")
            axs[a].set_ylabel("Time (ms)")

        angles = np.asarray(self.angles_deg, dtype=np.float64)
        ax = axs[n_angles]
        for t, style, label in ((0, "b-o", "first"), (self.n_traces // 2, "g-s", "mid"),
                                (self.n_traces - 1, "r-^", "last")):
            ax.plot(angles, rc_top[:, t], style, label=f"{label} trace ({result['thickness_ms'][t]:g} ms)")
        ax.axhline(0, color="k", linewidth=0.5)
        ax.set_xlabel("Angle (°)")
        ax.set_ylabel("R(θ)")
        ax.set_title("Top-interface reflectivity")
        ax.legend(fontsize=8)

        ax_ig = axs[n_angles + 1]
        if len(set(self.angles_deg)) >= 2:
            intercept, gradient = intercept_gradient(angles, rc_top)
            ax_ig.scatter(intercept, gradient, c="steelblue", s=20, alpha=0.7, zorder=3)
        ax_ig.axhline(0, color="k", linewidth=0.5)
        ax_ig.axvline(0, color="k", linewidth=0.5)
        ax_ig.set_xlabel("Intercept A")
        ax_ig.set_ylabel("Gradient B")
        ax_ig.set_title("Intercept / gradient (top interface)")
        fig.tight_layout()
        return fig
