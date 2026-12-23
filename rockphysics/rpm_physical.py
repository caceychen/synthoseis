"""Physical rock-property model built only from published rock physics.

Python port of the Rust kernel ``rust/synthoseis-rpm/src/kernels/physical.rs``
(same equations, same defaults), so a Python run and a Rust run use the same
end-member properties. Select it with ``"project": "physical"``.

Chain, per end-member (shale, or sand with brine / oil / gas):

Athy porosity -> hydrostatic effective pressure -> soft-sand dry frame
(Hertz-Mindlin + modified lower Hashin-Shtrikman) -> Batzle-Wang (1992) brine,
gas and live oil -> Wood mix of hydrocarbon and brine -> Gassmann.

Every number is either a textbook constant or the documented default of the
Rust model (``docs/rock-physics-physical.md``); none comes from a basin
calibration. ``apply_gassman`` also takes a hydrocarbon saturation and an
additive porosity shift, the interface the AVA recipes in
``datagenerator.ava`` need.

Units: depth m (below mudline), pressure MPa, moduli GPa, temperature degC,
density g/cc, velocity m/s.

References
- Athy (1930) AAPG Bull. 14(1); Sclater & Christie (1980) JGR 85(B7) (phi0, c).
- Batzle & Wang (1992) Geophysics 57(11) 1396-1408 (brine S^2 coefficient
  -1820, the erratum to the printed -820).
- Dvorkin & Nur (1996) Geophysics 61(5) 1363-1370 (soft sand).
- Gassmann (1951); Mavko, Mukerji & Dvorkin (2009) The Rock Physics Handbook,
  2nd ed. (Hertz-Mindlin, Hashin-Shtrikman, mineral moduli).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace

import numpy as np

from rockphysics.RockPropertyModels import RockProperties, store_1d_trend_dict_to_hdf
from rockphysics.rpm_abc import RPMABC

#: Quartz and clay (K GPa, mu GPa, rho g/cc), Mavko et al. (2009) mineral table.
QUARTZ = (36.6, 45.0, 2.65)
CLAY = (21.0, 7.0, 2.6)

#: Shale clay fraction and Hertz-Mindlin coordination number. Fit parameters of
#: the Rust model (shale Vp ~ 3000 m/s at 2 km), not measured values.
SHALE_CLAY_FRACTION = 0.30
SHALE_COORDINATION = 12.0

FLUIDS = ("brine", "oil", "gas")


def clay_quartz_mineral(clay):
    """Voigt-Reuss-Hill (K, mu) and mean density of a clay-quartz mineral."""
    q = 1.0 - clay

    def vrh(a, b):
        return 0.5 * ((clay * a + q * b) + 1.0 / (clay / a + q / b))

    return vrh(CLAY[0], QUARTZ[0]), vrh(CLAY[1], QUARTZ[1]), clay * CLAY[2] + q * QUARTZ[2]


@dataclass(frozen=True)
class Lithology:
    """Compaction and mineral of one end-member."""

    phi0: float  # surface porosity
    athy_c: float  # Athy coefficient (1/km)
    k_m: float  # mineral bulk modulus (GPa)
    mu_m: float  # mineral shear modulus (GPa)
    rho_m: float  # mineral density (g/cc)
    phi_c: float  # critical porosity
    coord: float  # Hertz-Mindlin coordination number


def _default_sand():
    return Lithology(0.49, 0.27, QUARTZ[0], QUARTZ[1], QUARTZ[2], 0.40, 9.0)


def _default_shale():
    k, mu, rho = clay_quartz_mineral(SHALE_CLAY_FRACTION)
    return Lithology(0.63, 0.51, k, mu, rho, 0.65, SHALE_COORDINATION)


@dataclass(frozen=True)
class PhysicalParams:
    """Model parameters; defaults equal the Rust ``PhysParams::default()``."""

    sand: Lithology = field(default_factory=_default_sand)
    shale: Lithology = field(default_factory=_default_shale)
    t_seabed: float = 4.0  # degC
    t_gradient: float = 30.0  # degC/km
    salinity: float = 0.035  # NaCl weight fraction
    gas_gravity: float = 0.6
    oil_api: float = 32.0
    oil_gor: float = 100.0  # L/L
    gas_saturation: float = 0.8
    oil_saturation: float = 0.8
    rho_w: float = 1.03  # pore-water density for pore pressure (g/cc)
    g: float = 9.81
    #: Water depth (m) for pore pressure. Unless set in the config, the
    #: pipeline sets it to the run's mean seabed depth (the Rust model uses
    #: each column's own seabed).
    water_depth_m: float = 1000.0

    #: Sand dry frame: "soft" (Dvorkin & Nur 1996 soft sand, = Rust default) or
    #: "stiff" (stiff sand, modified *upper* Hashin-Shtrikman bound; Mavko et
    #: al. 2009, Avseth et al. 2005) for consolidated / cemented sands.
    sand_frame: str = "soft"
    #: Shale Vs: "frame" (soft-sand frame, = Rust) or "mudrock" (Castagna et
    #: al. 1985 mudrock line, Vs = (Vp - 1360) / 1.16 m/s, from the frame Vp).
    shale_vs: str = "frame"

    #: Effective pressure: "lithology" (= Rust; each end-member as its own
    #: homogeneous Athy column) or "column" (the run's real layered
    #: overburden, integrated by the pipeline; one pressure per voxel).
    pressure: str = "lithology"
    #: Cap the dissolved GOR at the Batzle & Wang (1992) eq. 21b maximum for
    #: the local P, T (oil at or below its bubble point; free gas is not
    #: modelled). False = Rust (GOR taken as dissolved at any pressure).
    oil_bubble_point: bool = False

    _CHOICES = {"sand_frame": ("soft", "stiff"), "shale_vs": ("frame", "mudrock"),
                "pressure": ("lithology", "column")}

    #: (name, low, high) range checks, as in the Rust ``PhysParams::validate``.
    _RANGES = (
        ("t_seabed", 0.0, 25.0),
        ("t_gradient", 15.0, 50.0),
        ("salinity", 0.0, 0.3),
        ("gas_gravity", 0.55, 1.0),
        ("oil_api", 10.0, 50.0),
        ("oil_gor", 0.0, 300.0),
        ("gas_saturation", 0.0, 1.0),
        ("oil_saturation", 0.0, 1.0),
        ("water_depth_m", 0.0, 12000.0),
    )

    def validate(self):
        for name, allowed in self._CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"physical_rpm {name} must be one of {allowed}, got {getattr(self, name)!r}")
        checks = list(self._RANGES) + [
            ("sand.phi0", 0.25, 0.6),
            ("sand.athy_c", 0.05, 1.0),
            ("shale.phi0", 0.4, 0.8),
            ("shale.athy_c", 0.1, 1.5),
        ]
        for lith in ("sand", "shale"):
            checks += [
                (f"{lith}.k_m", 1.0, 100.0),
                (f"{lith}.mu_m", 1.0, 100.0),
                (f"{lith}.rho_m", 2.0, 3.5),
                (f"{lith}.phi_c", 0.2, 0.8),
                (f"{lith}.coord", 2.0, 20.0),
            ]
        for name, lo, hi in checks:
            obj, attr = (self, name) if "." not in name else (getattr(self, name.split(".")[0]), name.split(".")[1])
            v = float(getattr(obj, attr))
            if not (np.isfinite(v) and lo <= v <= hi):
                raise ValueError(f"physical_rpm {name} must be in [{lo}, {hi}], got {v}")
        if self.shale.phi_c <= self.shale.phi0:
            raise ValueError("physical_rpm shale critical porosity must exceed shale.phi0")
        if self.sand.phi_c <= 0.02:
            raise ValueError("physical_rpm sand critical porosity too small")
        return self

    @classmethod
    def from_config(cls, overrides=None):
        """Defaults updated with a ``physical_rpm`` config mapping.

        Scalar keys are the field names above; ``sand`` / ``shale`` take a
        mapping of ``Lithology`` fields (e.g. ``{"sand": {"phi0": 0.45}}``).
        """
        overrides = dict(overrides or {})
        params = cls()
        known = {f.name for f in fields(cls)}
        lith_fields = {f.name for f in fields(Lithology)}
        updates = {}
        for key, value in overrides.items():
            if key not in known:
                raise ValueError(f"unknown physical_rpm key {key!r}; known: {sorted(known)}")
            if key in ("sand", "shale"):
                if not isinstance(value, dict):
                    raise ValueError(f"physical_rpm.{key} must be an object, got {value!r}")
                bad = set(value) - lith_fields
                if bad:
                    raise ValueError(f"unknown physical_rpm.{key} keys {sorted(bad)}")
                updates[key] = replace(getattr(params, key), **{k: float(v) for k, v in value.items()})
            elif key in cls._CHOICES:
                updates[key] = str(value)
            elif key == "oil_bubble_point":
                if not isinstance(value, bool):
                    raise ValueError(f"physical_rpm.oil_bubble_point must be true or false, got {value!r}")
                updates[key] = value
            else:
                updates[key] = float(value)
        return replace(params, **updates).validate()


# --------------------------------------------------------------------------- #
# Pointwise physics (numpy, float64, broadcasting)
# --------------------------------------------------------------------------- #

def athy_porosity(phi0, c_per_km, z_m):
    return phi0 * np.exp(-c_per_km * np.asarray(z_m, dtype=np.float64) * 1e-3)


def effective_pressure(z_m, phi0, c_per_km, rho_m, rho_w, g):
    """Effective pressure (MPa) of Athy-compacting sediment, hydrostatic pores."""
    z_m = np.asarray(z_m, dtype=np.float64)
    c = c_per_km * 1e-3
    integ = z_m - phi0 * (1.0 - np.exp(-c * z_m)) / c if c > 0 else z_m * (1.0 - phi0)
    return g * (rho_m - rho_w) * 1000.0 * integ * 1e-6


#: Batzle-Wang pure water velocity coefficients w[i][j] (T^i P^j), Table 1.
_BW_W = np.array([
    [1402.85, 1.524, 3.437e-3, -1.197e-5],
    [4.871, -0.0111, 1.739e-4, -1.628e-6],
    [-0.04783, 2.747e-4, -2.135e-6, 1.237e-8],
    [1.487e-4, -6.503e-7, -1.455e-8, 1.327e-10],
    [-2.197e-7, 7.987e-10, 5.230e-11, -4.614e-13],
])


def bw_water(t, p):
    """Pure water density (g/cc) and velocity (m/s)."""
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    rho = 1.0 + 1e-6 * (
        -80.0 * t - 3.3 * t**2 + 0.00175 * t**3 + 489.0 * p - 2.0 * t * p
        + 0.016 * t**2 * p - 1.3e-5 * t**3 * p - 0.333 * p**2 - 0.002 * t * p**2
    )
    v = np.zeros(np.broadcast(t, p).shape)
    for i in range(5):
        for j in range(4):
            v = v + _BW_W[i, j] * t**i * p**j
    return rho, v


def bw_brine(t, p, s):
    """Brine density (g/cc), velocity (m/s) and bulk modulus (GPa)."""
    rw, vw = bw_water(t, p)
    rho = rw + s * (0.668 + 0.44 * s + 1e-6 * (
        300.0 * p - 2400.0 * p * s + t * (80.0 + 3.0 * t - 3300.0 * s - 13.0 * p + 47.0 * p * s)
    ))
    v = (
        vw
        + s * (1170.0 - 9.6 * t + 0.055 * t**2 - 8.5e-5 * t**3 + 2.6 * p - 0.0029 * t * p - 0.0476 * p**2)
        + s**1.5 * (780.0 - 10.0 * p + 0.16 * p**2)
        - 1820.0 * s**2
    )
    return rho, v, rho * v * v * 1e-6


def bw_gas(t, p, gravity):
    """Gas density (g/cc) and bulk modulus (GPa)."""
    ta = np.asarray(t, dtype=np.float64) + 273.15
    p = np.asarray(p, dtype=np.float64)
    ppr = p / (4.892 - 0.4048 * gravity)
    tpr = ta / (94.72 + 170.75 * gravity)
    a = 0.03 + 0.00527 * (3.5 - tpr) ** 3
    b = 0.642 * tpr - 0.007 * tpr**4 - 0.52
    d = 0.45 + 8.0 * (0.56 - 1.0 / tpr) ** 2
    e = 0.109 * (3.85 - tpr) ** 2 * np.exp(-d * ppr**1.2 / tpr)
    z = a * ppr + b + e
    dz = a - e * d * 1.2 * ppr**0.2 / tpr
    rho = 28.8 * gravity * p / (z * 8.31441 * ta)
    g0 = 0.85 + 5.6 / (ppr + 2.0) + 27.1 / (ppr + 3.5) ** 2 - 8.7 * np.exp(-0.65 * (ppr + 1.0))
    k = p * g0 / (1.0 - ppr / z * dz) * 1e-3
    return rho, k


def bw_max_gor(t, p, api, gravity):
    """Maximum dissolved GOR (L/L) at T (degC), P (MPa): Batzle & Wang (1992) eq. 21b."""
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return 2.03 * gravity * (p * np.exp(0.02878 * api - 0.00377 * t)) ** 1.205


def bw_oil(t, p, api, gor, gravity):
    """Live-oil density (g/cc) at saturation and bulk modulus (GPa), eqs. 20-24."""
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    rho0 = 141.5 / (api + 131.5)
    b0 = 0.972 + 0.00038 * (2.4 * gor * np.sqrt(gravity / rho0) + t + 17.8) ** 1.175
    rho_p = rho0 / b0 / (1.0 + 0.001 * gor)
    rho = (rho0 + 0.0012 * gravity * gor) / b0
    v = (
        2096.0 * np.sqrt(rho_p / (2.6 - rho_p)) - 3.7 * t + 4.64 * p
        + 0.0115 * (4.12 * np.sqrt(1.08 / rho_p - 1.0) - 1.0) * t * p
    )
    return rho, rho * v * v * 1e-6


def wood(s_hc, rho_hc, k_hc, rho_b, k_b):
    """Wood (Reuss) mix of hydrocarbon at saturation ``s_hc`` with brine."""
    return s_hc * rho_hc + (1.0 - s_hc) * rho_b, 1.0 / (s_hc / k_hc + (1.0 - s_hc) / k_b)


def _poisson(k, mu):
    return (3.0 * k - 2.0 * mu) / (2.0 * (3.0 * k + mu))


def hertz_mindlin(k_m, mu_m, phi_c, n, p_gpa):
    nu = _poisson(k_m, mu_m)
    a = n * n * (1.0 - phi_c) ** 2 * mu_m * mu_m * p_gpa
    k = np.cbrt(a / (18.0 * np.pi**2 * (1.0 - nu) ** 2))
    mu = (5.0 - 4.0 * nu) / (5.0 * (2.0 - nu)) * np.cbrt(3.0 * a / (2.0 * np.pi**2 * (1.0 - nu) ** 2))
    return k, mu


def stiff_sand_dry(k_m, mu_m, phi, phi_c, n, p_gpa):
    """Dry moduli, stiff sand: modified upper Hashin-Shtrikman bound between
    the Hertz-Mindlin pack at phi_c and the mineral (Mavko et al. 2009, 7.9)."""
    khm, mhm = hertz_mindlin(k_m, mu_m, phi_c, n, p_gpa)
    a = phi / phi_c
    k = 1.0 / (a / (khm + 4.0 / 3.0 * mu_m) + (1.0 - a) / (k_m + 4.0 / 3.0 * mu_m)) - 4.0 / 3.0 * mu_m
    z = mu_m / 6.0 * (9.0 * k_m + 8.0 * mu_m) / (k_m + 2.0 * mu_m)
    mu = 1.0 / (a / (mhm + z) + (1.0 - a) / (mu_m + z)) - z
    return k, mu


def mudrock_vs(vp):
    """Castagna et al. (1985) mudrock line, m/s."""
    return (np.asarray(vp) - 1360.0) / 1.16


def soft_sand_dry(k_m, mu_m, phi, phi_c, n, p_gpa):
    """Dry moduli, Dvorkin & Nur (1996) soft sand."""
    khm, mhm = hertz_mindlin(k_m, mu_m, phi_c, n, p_gpa)
    a = phi / phi_c
    k = 1.0 / (a / (khm + 4.0 / 3.0 * mhm) + (1.0 - a) / (k_m + 4.0 / 3.0 * mhm)) - 4.0 / 3.0 * mhm
    z = mhm / 6.0 * (9.0 * khm + 8.0 * mhm) / (khm + 2.0 * mhm)
    mu = 1.0 / (a / (mhm + z) + (1.0 - a) / (mu_m + z)) - z
    return k, mu


def gassmann(k_dry, k_m, k_fl, phi):
    """Gassmann saturated bulk modulus (GPa)."""
    den = np.maximum(phi / k_fl + (1.0 - phi) / k_m - k_dry / (k_m * k_m), 1e-9)
    return k_dry + (1.0 - k_dry / k_m) ** 2 / den


def gassmann_inverse(k_sat, k_m, k_fl, phi):
    """Dry bulk modulus from a saturated one."""
    a = k_sat * (phi * k_m / k_fl + 1.0 - phi) - k_m
    b = phi * k_m / k_fl + k_sat / k_m - 1.0 - phi
    return a / b


def elastic_from_moduli(k, mu, rho):
    """(rho, Vp, Vs) from moduli (GPa) and density (g/cc)."""
    return rho, np.sqrt((k + 4.0 / 3.0 * mu) / rho) * 1000.0, np.sqrt(mu / rho) * 1000.0


def _end_member_raw(lith, fluid, z, params, saturation=None, porosity_shift=0.0, w=None, peff=None):
    """(rho, vp, vs, phi) of one end-member at burial depths ``z`` (m).

    ``saturation`` is the hydrocarbon saturation for ``fluid`` oil/gas (default:
    ``params.gas_saturation`` / ``params.oil_saturation``). ``porosity_shift``
    is added to the Athy porosity before the frame and Gassmann (clamped to the
    model's valid porosity range); effective pressure keeps the unshifted
    compaction. ``w`` (water depth, m) and ``peff`` (effective pressure,
    MPa) are optional per-depth overrides of ``params.water_depth_m`` and the
    per-lithology pressure.
    """
    if fluid not in FLUIDS:
        raise ValueError(f"fluid must be one of {FLUIDS}, got {fluid!r}")
    z = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
    w = np.maximum(params.water_depth_m if w is None else np.asarray(w, dtype=np.float64), 0.0)
    if peff is None:
        peff = effective_pressure(z, lith.phi0, lith.athy_c, lith.rho_m, params.rho_w, params.g)
    peff = np.maximum(np.asarray(peff, dtype=np.float64), 0.01)
    phi = np.clip(athy_porosity(lith.phi0, lith.athy_c, z) + float(porosity_shift), 0.01, lith.phi_c - 0.001)
    t = np.clip(params.t_seabed + params.t_gradient * z * 1e-3, 0.0, 200.0)
    pp = np.clip(params.rho_w * 1000.0 * params.g * (w + z) * 1e-6, 0.1, 100.0)
    rb, _, kb = bw_brine(t, pp, float(np.clip(params.salinity, 0.0, 0.3)))
    if fluid == "brine":
        rho_fl, k_fl = rb, kb
    elif fluid == "gas":
        s = params.gas_saturation if saturation is None else float(saturation)
        rg, kg = bw_gas(t, pp, params.gas_gravity)
        rho_fl, k_fl = wood(s, rg, kg, rb, kb)
    else:
        s = params.oil_saturation if saturation is None else float(saturation)
        gor = params.oil_gor
        if params.oil_bubble_point:
            gor = np.minimum(gor, bw_max_gor(t, pp, params.oil_api, params.gas_gravity))
        ro, ko = bw_oil(t, pp, params.oil_api, gor, params.gas_gravity)
        rho_fl, k_fl = wood(s, ro, ko, rb, kb)
    k_fl = np.maximum(k_fl, 1e-4)
    frame = stiff_sand_dry if (lith == params.sand and params.sand_frame == "stiff") else soft_sand_dry
    kd, md = frame(lith.k_m, lith.mu_m, phi, lith.phi_c, lith.coord, peff * 1e-3)
    kd = np.clip(kd, 0.0, lith.k_m)
    md = np.clip(md, 0.0, lith.mu_m)
    ks = gassmann(kd, lith.k_m, k_fl, phi)
    rho_bulk = (1.0 - phi) * lith.rho_m + phi * rho_fl
    rho, vp, vs = elastic_from_moduli(ks, md, rho_bulk)
    if lith == params.shale and params.shale_vs == "mudrock":
        vs = np.clip(mudrock_vs(vp), 0.05 * vp, vp / np.sqrt(2.0))
    return rho, vp, vs, phi


def end_member(lith, fluid, z, params, saturation=None, porosity_shift=0.0, w=None, peff=None):
    """(rho, vp, vs, phi) of one end-member at burial depths ``z`` (m).

    See ``_end_member_raw``. Non-finite results fall back once to brine sand
    at the same depth, as in Rust (no recursion).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        rho, vp, vs, phi = _end_member_raw(lith, fluid, z, params, saturation, porosity_shift, w, peff)
    bad = ~(np.isfinite(rho) & np.isfinite(vp) & np.isfinite(vs) & (rho > 0) & (vp > 0) & (vs >= 0))
    if np.any(bad):
        fb = _end_member_raw(params.sand, "brine", z, params, w=w, peff=peff)
        rho, vp, vs, phi = (np.where(bad, f, v) for f, v in zip(fb, (rho, vp, vs, phi)))
    return rho, vp, vs, phi


def column_effective_pressure(depth_bml, net_to_gross, params):
    """Effective pressure (MPa) of every voxel from its real column.

    Integrates the buoyant weight of the actual layered column down each
    trace: bulk density of each voxel = net-to-gross mix of sand and shale at
    their Athy porosities, brine-filled, minus the pore water (hydrostatic
    pore pressure). ``depth_bml`` is burial depth (m; <= 0 in the water),
    last axis is depth.
    """
    z = np.maximum(np.asarray(depth_bml, dtype=np.float64), 0.0)
    ng = np.clip(np.asarray(net_to_gross, dtype=np.float64), 0.0, 1.0)
    sd, sh = params.sand, params.shale
    phi_sd = athy_porosity(sd.phi0, sd.athy_c, z)
    phi_sh = athy_porosity(sh.phi0, sh.athy_c, z)
    rho_sd = (1 - phi_sd) * sd.rho_m + phi_sd * params.rho_w
    rho_sh = (1 - phi_sh) * sh.rho_m + phi_sh * params.rho_w
    buoyant = (ng * rho_sd + (1 - ng) * rho_sh - params.rho_w) * 1000.0 * params.g  # Pa/m
    dz = np.diff(z, axis=-1, prepend=z[..., :1])
    return np.maximum(np.cumsum(buoyant * np.clip(dz, 0.0, None), axis=-1) * 1e-6, 0.01)


# --------------------------------------------------------------------------- #
# Rock property model
# --------------------------------------------------------------------------- #

class RPMPhysical(RPMABC):
    """Physical rock-property model (``"project": "physical"``).

    Optional config block ``physical_rpm`` overrides ``PhysicalParams`` fields,
    e.g. ``{"physical_rpm": {"salinity": 0.05, "sand": {"phi0": 0.45}}}``.
    """

    def __init__(self, cfg, *args, params=None, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        overrides = getattr(cfg, "physical_rpm", None) or {}
        self.params = params if params is not None else PhysicalParams.from_config(overrides)
        #: True when the config fixes the water depth; the pipeline then keeps it.
        self.water_depth_from_config = "water_depth_m" in overrides

    def set_water_depth(self, water_depth_m):
        """Set the water depth (m) used for pore pressure (1-D / fallback)."""
        self.params = replace(self.params, water_depth_m=float(water_depth_m)).validate()

    def set_column_fields(self, water_depth_map=None, effective_pressure_cube=None):
        """Per-column water depth (il, xl; m) and per-voxel effective pressure
        (il, xl, nz; MPa), used for voxels named by ``voxel_context``."""
        self._water_map = water_depth_map
        self._peff_cube = effective_pressure_cube

    @contextmanager
    def voxel_context(self, i, j, k):
        """Evaluate the next property calls at voxels ``(i, j, k)`` (same
        order as their depth arrays) with the column fields."""
        self._ctx = (i, j, k)
        try:
            yield self
        finally:
            self._ctx = None

    def _context_fields(self, shape):
        ctx = getattr(self, "_ctx", None)
        if ctx is None:
            return None, None
        i, j, k = ctx
        wmap = getattr(self, "_water_map", None)
        pcube = getattr(self, "_peff_cube", None)
        w = None if wmap is None else np.asarray(wmap)[i, j].reshape(shape)
        pe = None if pcube is None else np.asarray(pcube)[i, j, k].reshape(shape)
        return w, pe

    def _props(self, lith, fluid, z, saturation=None, porosity_shift=0.0):
        """(rho, vp, vs, phi) on the unique (z, w, peff) rows (depth volumes repeat a lot)."""
        z = np.asarray(z, dtype=np.float64)
        w, pe = self._context_fields(z.shape)
        if w is None and pe is None:
            uniq, inv = np.unique(z.ravel(), return_inverse=True)
            out = end_member(lith, fluid, uniq, self.params, saturation, porosity_shift)
        else:
            cols = [z.ravel()] + [a.ravel().astype(np.float64) for a in (w, pe) if a is not None]
            rows, inv = np.unique(np.stack(cols, axis=1), axis=0, return_inverse=True)
            col, wv, pv = 1, None, None
            if w is not None:
                wv, col = rows[:, col], col + 1
            if pe is not None:
                pv = rows[:, col]
            out = end_member(lith, fluid, rows[:, 0], self.params, saturation, porosity_shift, wv, pv)
        return tuple(a[inv.ravel()].reshape(z.shape) for a in out)

    def _end_member_properties(self, lith, fluid, z_rho, z_vp, z_vs, saturation=None, porosity_shift=0.0):
        """One rock state per voxel: rho, vp and vs all come from ``z_rho``.

        The pipeline jitters a separate depth for each property; evaluating
        them at different depths would mix three rock states (and break the
        Gassmann consistency of rho, vp, vs). Like the Rust model (one depth
        per layer, the rho shift), only ``z_rho`` is used.
        """
        rho, vp, vs, phi = self._props(lith, fluid, z_rho, saturation, porosity_shift)
        props = RockProperties(rho, vp, vs)
        props.por = phi
        return props

    # Per-property depth functions required by RPMABC
    def calc_shale_rho(self, z):
        return self._props(self.params.shale, "brine", z)[0]

    def calc_shale_vp(self, z):
        return self._props(self.params.shale, "brine", z)[1]

    def calc_shale_vs(self, z):
        return self._props(self.params.shale, "brine", z)[2]

    def calc_brine_sand_rho(self, z):
        return self._props(self.params.sand, "brine", z)[0]

    def calc_brine_sand_vp(self, z):
        return self._props(self.params.sand, "brine", z)[1]

    def calc_brine_sand_vs(self, z):
        return self._props(self.params.sand, "brine", z)[2]

    def calc_oil_sand_rho(self, z):
        return self._props(self.params.sand, "oil", z)[0]

    def calc_oil_sand_vp(self, z):
        return self._props(self.params.sand, "oil", z)[1]

    def calc_oil_sand_vs(self, z):
        return self._props(self.params.sand, "oil", z)[2]

    def calc_gas_sand_rho(self, z):
        return self._props(self.params.sand, "gas", z)[0]

    def calc_gas_sand_vp(self, z):
        return self._props(self.params.sand, "gas", z)[1]

    def calc_gas_sand_vs(self, z):
        return self._props(self.params.sand, "gas", z)[2]

    def calc_brine_sand_por(self, z):
        """Sand porosity (Athy, clamped) at depth ``z``."""
        return self._props(self.params.sand, "brine", z)[3]

    def calc_shale_properties(self, z_rho, z_vp, z_vs):
        return self._end_member_properties(self.params.shale, "brine", z_rho, z_vp, z_vs)

    def calc_brine_sand_properties(self, z_rho, z_vp, z_vs):
        return self._end_member_properties(self.params.sand, "brine", z_rho, z_vp, z_vs)

    def calc_oil_sand_properties(self, z_rho, z_vp, z_vs):
        return self._end_member_properties(self.params.sand, "oil", z_rho, z_vp, z_vs)

    def calc_gas_sand_properties(self, z_rho, z_vp, z_vs):
        return self._end_member_properties(self.params.sand, "gas", z_rho, z_vp, z_vs)

    supports_recipes = True

    def recipe_sand_properties(self, z, fluid, saturation=None, porosity_shift=0.0):
        return self._end_member_properties(self.params.sand, fluid, z, z, z, saturation, porosity_shift)

    def apply_gassman(self, z_rho, z_vp, z_vs, fluid, gas_saturation=None,
                      oil_saturation=None, porosity_shift=0.0):
        """GeoCrawler-compatible wrapper of ``recipe_sand_properties``.

        Returns ``(rho, vp, vs, ai)`` with ``ai = rho * vp``. ``fluid`` may be
        ``"brine"`` (the porosity shift still applies). A saturation of
        ``None`` uses the model default.
        """
        saturation = {"gas": gas_saturation, "oil": oil_saturation}.get(fluid)
        props = self._end_member_properties(
            self.params.sand, fluid, z_rho, z_vp, z_vs, saturation, porosity_shift
        )
        return props.rho, props.vp, props.vs, props.rho * props.vp

    def create_1d_trends(self, z=None, store_in_hdf=True):
        if z is None:
            z = np.arange(self.cfg.cube_shape[-1] * self.cfg.digi)
        z = np.asarray(z, dtype=np.float64)
        d = {"z": z}
        for name, lith, fluid in (
            ("shale", self.params.shale, "brine"),
            ("brine_sand", self.params.sand, "brine"),
            ("oil_sand", self.params.sand, "oil"),
            ("gas_sand", self.params.sand, "gas"),
        ):
            rho, vp, vs, _ = self._props(lith, fluid, z)
            d[f"{name}_vp"], d[f"{name}_vs"], d[f"{name}_rho"] = vp, vs, rho
        if store_in_hdf:
            store_1d_trend_dict_to_hdf(self.cfg, d, z)
        return d
