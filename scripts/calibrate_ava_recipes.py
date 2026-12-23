"""Calibrate ``AVA_V0_RECIPES`` against the public physical rock-property model.

For every recipe mechanism (target class and fluid fixed), grid-search the
free parameters inside the ``AVARecipe`` admission bounds:

* ``porosity_shift``   -0.10 .. 0.10 (step 0.01)
* hydrocarbon saturation 0.10 .. 1.00 (step 0.05; gas / oil only; >= 0.10 so
  the +/-0.05 jitter of ``sample_recipe`` can never produce an invalid 0)
* ``shale_vp_factor``  0.80 .. 1.20 (step 0.02)

A candidate must hit its target class at every admission depth
(``AVA_V0_CALIBRATION_DEPTHS_M``). Admitted candidates are ranked by their
*robust hit rate*: the fraction of ``N_JITTER`` jittered copies
(``sample_recipe``, the same jitter the pipeline applies per closure) that
hit the target at depths every 250 m across the mechanism's
``DEPTH_RANGES_V0`` window. Ties go to the candidate closest to neutral
(small shift, factor near 1).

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


def _hits(recipe, rpm, depths):
    return [forward_model_recipe_at_depth(recipe, d, rpm)["match"] for d in depths]


def _window_depths(mechanism):
    lo, hi = DEPTH_RANGES_V0.get(mechanism, (1000.0, 3000.0))
    return np.arange(lo, hi + 1.0, 250.0)


def robust_hit_rate(recipe, rpm, rng):
    depths = _window_depths(recipe.mechanism)
    hits = []
    for _ in range(N_JITTER):
        hits.extend(_hits(sample_recipe(rng, recipe), rpm, depths))
    return float(np.mean(hits))


def calibrate(rpm):
    rows = []
    for target_class, recipes in AVA_V0_RECIPES.items():
        for base in recipes:
            admitted = [c for c in _candidates(base) if all(_hits(c, rpm, AVA_V0_CALIBRATION_DEPTHS_M))]
            best, best_score = None, -1.0
            # Score only a neutral-first shortlist so the search stays fast.
            admitted.sort(key=lambda c: (abs(c.porosity_shift) + abs(c.shale_vp_factor - 1.0)))
            for cand in admitted[:60]:
                score = robust_hit_rate(cand, rpm, np.random.default_rng(SEED))
                if score > best_score + 1e-12:
                    best, best_score = cand, score
            rows.append({
                "target_class": target_class,
                "mechanism": base.mechanism,
                "fluid_type": base.fluid_type,
                "n_admitted": len(admitted),
                "porosity_shift": None if best is None else best.porosity_shift,
                "gas_saturation": None if best is None else best.gas_saturation,
                "oil_saturation": None if best is None else best.oil_saturation,
                "shale_vp_factor": None if best is None else best.shale_vp_factor,
                "robust_hit_rate": None if best is None else round(best_score, 3),
                "window_m": "-".join(str(int(x)) for x in DEPTH_RANGES_V0.get(base.mechanism, ())),
            })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help=f"write {CSV_PATH.relative_to(ROOT)}")
    args = ap.parse_args(argv)
    rpm = RPMPhysical(SimpleNamespace())
    rows = calibrate(rpm)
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
