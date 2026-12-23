"""Calibrate ``AVA_V0_RECIPES`` against the public physical rock-property model.

For every recipe mechanism (target class and fluid fixed), every rock-physics
set-up in ``SETUPS`` and every class scheme in ``SCHEMES``, grid-search the
free parameters inside the ``AVARecipe`` admission bounds:

* ``porosity_shift``   -0.10 .. 0.10 (step 0.01)
* hydrocarbon saturation 0.10 .. 1.00 (step 0.05; gas / oil only; >= 0.10 so
  the +/-0.05 jitter of ``sample_recipe`` can never produce an invalid 0)
* ``shale_vp_factor``  0.80 .. 1.20 (step 0.02)

A candidate must hit its target class at every admission depth
(``AVA_V0_CALIBRATION_DEPTHS_M``). The ``SHORTLIST`` most neutral admitted
candidates (small shift, factor near 1) are scored on ``N_JITTER`` jittered
copies (``sample_recipe``, the jitter the pipeline applies per closure) at
depths every 250 m across the mechanism's ``DEPTH_RANGES_V0`` window, and the
best *pooled* hit rate wins. The CSV reports three rates: pooled
(``robust_hit_rate``), the worst single depth (``worst_depth_hit_rate``) and
the share of copies that hit at every depth (``whole_window_hit_rate``).

Usage::

    python scripts/calibrate_ava_recipes.py            # print table
    python scripts/calibrate_ava_recipes.py --write    # also write the CSV

The CSV (``config/benchmarks/ava_calibration_physical.csv``) is the evidence
for the values in ``datagenerator/ava.py``.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import pathlib
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datagenerator.ava import (  # noqa: E402
    AVA_V0_CALIBRATION_DEPTHS_M,
    AVA_V0_RECIPES,
    DEPTH_RANGES_V0,
    AVARecipe,
    forward_model_recipe_at_depth,
    sample_recipe,
)
from rockphysics.rpm_physical import RPMPhysical  # noqa: E402

CSV_PATH = ROOT / "config" / "benchmarks" / "ava_calibration_physical.csv"
N_JITTER = 40
SEED = 20261223
#: Admitted candidates scored for robustness, most neutral first (keeps the
#: search to minutes); the pick is the best of this shortlist, not a global optimum.
SHORTLIST = 60


def _candidates(base: AVARecipe):
    shifts = np.round(np.arange(-0.10, 0.1001, 0.01), 2)
    factors = np.round(np.arange(0.80, 1.2001, 0.02), 2)
    sats = [0.0] if base.fluid_type == "brine" else np.round(np.arange(0.10, 1.0001, 0.05), 2)
    for shift, sat, fac in itertools.product(shifts, sats, factors):
        yield replace(
            base,
            porosity_shift=float(shift),
            shale_vp_factor=float(fac),
            gas_saturation=float(sat) if base.fluid_type == "gas" else 0.0,
            oil_saturation=float(sat) if base.fluid_type == "oil" else 0.0,
        )


#: Rock-physics set-ups (``physical_rpm`` overrides) and class schemes the
#: library is calibrated for; a run uses the recipes admitted on its own.
SETUPS = {
    "default": {},
    "stiff_mudrock": {"sand_frame": "stiff", "shale_vs": "mudrock"},
}
SCHEMES = ("legacy", "textbook")
_SCHEME = {"value": "legacy"}


def _hits(recipe, rpm, depths):
    return [forward_model_recipe_at_depth(recipe, d, rpm, class_scheme=_SCHEME["value"])["match"]
            for d in depths]


def _window_depths(mechanism):
    lo, hi = DEPTH_RANGES_V0.get(mechanism, (1000.0, 3000.0))
    return np.arange(lo, hi + 1.0, 250.0)


def jitter_hits(recipe, rpm, rng):
    """Boolean (N_JITTER, n_depths) hit matrix of jittered copies over the window."""
    depths = _window_depths(recipe.mechanism)
    return np.array([_hits(sample_recipe(rng, recipe), rpm, depths) for _ in range(N_JITTER)])


def robust_hit_rate(recipe, rpm, rng):
    """Pooled share of (jittered copy, depth) pairs that hit the class."""
    return float(jitter_hits(recipe, rpm, rng).mean())


def _bases():
    """One base recipe per mechanism (target class, fluid fixed)."""
    seen = {}
    for recipes in AVA_V0_RECIPES.values():
        for r in recipes:
            seen.setdefault(r.mechanism, r)
    return list(seen.values())


def calibrate(rpm, setup="default", scheme="legacy"):
    _SCHEME["value"] = scheme
    rows = []
    for base in _bases():
        target_class = base.target_class
        if True:
            admitted = [c for c in _candidates(base) if all(_hits(c, rpm, AVA_V0_CALIBRATION_DEPTHS_M))]
            best, best_score = None, -1.0
            # Score only a neutral-first shortlist so the search stays fast.
            admitted.sort(key=lambda c: (abs(c.porosity_shift) + abs(c.shale_vp_factor - 1.0)))
            best_hits = None
            for cand in admitted[:SHORTLIST]:
                hits = jitter_hits(cand, rpm, np.random.default_rng(SEED))
                score = float(hits.mean())
                if score > best_score + 1e-12:
                    best, best_score, best_hits = cand, score, hits
            rows.append({
                "setup": setup,
                "class_scheme": scheme,
                "target_class": target_class,
                "mechanism": base.mechanism,
                "fluid_type": base.fluid_type,
                "n_admitted": len(admitted),
                "porosity_shift": None if best is None else best.porosity_shift,
                "gas_saturation": None if best is None else best.gas_saturation,
                "oil_saturation": None if best is None else best.oil_saturation,
                "shale_vp_factor": None if best is None else best.shale_vp_factor,
                "robust_hit_rate": None if best is None else round(best_score, 3),
                "worst_depth_hit_rate": None if best is None else round(float(best_hits.mean(axis=0).min()), 3),
                "whole_window_hit_rate": None if best is None else round(float(best_hits.all(axis=1).mean()), 3),
                "window_m": "-".join(str(int(x)) for x in DEPTH_RANGES_V0.get(base.mechanism, ())),
            })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help=f"write {CSV_PATH.relative_to(ROOT)}")
    args = ap.parse_args(argv)
    rows = []
    for setup, overrides in SETUPS.items():
        rpm = RPMPhysical(SimpleNamespace(physical_rpm=overrides))
        for scheme in SCHEMES:
            rows += calibrate(rpm, setup, scheme)
    for r in rows:
        print(r)
    if args.write:
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CSV_PATH.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {CSV_PATH}")


if __name__ == "__main__":
    main()
