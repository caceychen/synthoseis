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
    AVA_V0_RECIPES,
    DEPTH_RANGES_V0,
    AVARecipe,
    sample_recipe,
)
from datagenerator.ava_recipes import (  # noqa: E402
    AVA_V0_CALIBRATION_DEPTHS_M,
    forward_model_recipe_at_depth,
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


def calibrate_one(setup, scheme, mechanism):
    """Best admitted recipe of one mechanism for one set-up and scheme."""
    rpm = RPMPhysical(SimpleNamespace(physical_rpm=SETUPS[setup]))
    _SCHEME["value"] = scheme
    base = next(b for b in _bases() if b.mechanism == mechanism)
    admitted = [c for c in _candidates(base) if all(_hits(c, rpm, AVA_V0_CALIBRATION_DEPTHS_M))]
    # Score only a neutral-first shortlist so the search stays fast.
    admitted.sort(key=lambda c: (abs(c.porosity_shift) + abs(c.shale_vp_factor - 1.0)))
    best, best_score, best_hits = None, -1.0, None
    for cand in admitted[:SHORTLIST]:
        hits = jitter_hits(cand, rpm, np.random.default_rng(SEED))
        score = float(hits.mean())
        if score > best_score + 1e-12:
            best, best_score, best_hits = cand, score, hits
    return {
        "setup": setup,
        "class_scheme": scheme,
        "target_class": base.target_class,
        "mechanism": mechanism,
        "fluid_type": base.fluid_type,
        "n_admitted": len(admitted),
        "porosity_shift": None if best is None else best.porosity_shift,
        "gas_saturation": None if best is None else best.gas_saturation,
        "oil_saturation": None if best is None else best.oil_saturation,
        "shale_vp_factor": None if best is None else best.shale_vp_factor,
        "robust_hit_rate": None if best is None else round(best_score, 3),
        "worst_depth_hit_rate": None if best is None else round(float(best_hits.mean(axis=0).min()), 3),
        "whole_window_hit_rate": None if best is None else round(float(best_hits.all(axis=1).mean()), 3),
        "window_m": "-".join(str(int(x)) for x in DEPTH_RANGES_V0.get(mechanism, ())),
    }


CLASS_ORDER = ("III", "II", "I", "IIp", "IV")
LIBRARY_START = "AVA_V0_RECIPES: dict = {"
AVA_PY = ROOT / "datagenerator" / "ava.py"


def library_source(rows):
    """Python source of ``AVA_V0_RECIPES``: one recipe per distinct admitted
    (mechanism, parameters), tagged with the set-ups / schemes it came from."""
    def num(x):
        v = round(float(x), 2)
        return repr(0.0 if v == 0 else v)

    entries = {}
    for r in rows:
        if r["porosity_shift"] is None:
            continue
        key = (r["target_class"], r["mechanism"], r["fluid_type"], num(r["porosity_shift"]),
               num(r["gas_saturation"]), num(r["oil_saturation"]), num(r["shale_vp_factor"]))
        entries.setdefault(key, []).append(
            f"{r['setup']}/{r['class_scheme']} {r['robust_hit_rate']:.2f}/{r['worst_depth_hit_rate']:.2f}"
        )
    out = [
        LIBRARY_START,
        "    # Generated by scripts/calibrate_ava_recipes.py --write; do not edit by hand.",
        "    # Each entry: set-up/class scheme it was calibrated for, pooled/worst-depth",
        "    # hit rate (config/benchmarks/ava_calibration_physical.csv). A run keeps the",
        "    # recipes admitted on its own RPM, scheme and Zoeppritz form.",
    ]
    from datagenerator.ava import AVA_V0_MECHANISM_CODES

    for cls in CLASS_ORDER:
        out.append(f'    "{cls}": [')
        # stable order: by mechanism code (geocrawler mechanisms first), then parameters
        keys = sorted((k for k in entries if k[0] == cls),
                      key=lambda k: (AVA_V0_MECHANISM_CODES.get(k[1], 99), k[3:]))
        for key in keys:
            tags = entries[key]
            _, mech, fluid, ps, gs, os_, sf = key
            out += [
                f"        AVARecipe(  # {'; '.join(tags)}",
                f'            target_class="{cls}", mechanism="{mech}", fluid_type="{fluid}",',
                f"            gas_saturation={gs}, oil_saturation={os_},",
                f"            porosity_shift={ps}, shale_vp_factor={sf},",
                "        ),",
            ]
        out.append("    ],")
    out.append("}")
    return "\n".join(out) + "\n"


def write_library(rows):
    src = AVA_PY.read_text()
    start = src.index(LIBRARY_START)
    end = src.index("\n}\n", start) + 3
    AVA_PY.write_text(src[:start] + library_source(rows) + src[end:])


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true",
                    help=f"write {CSV_PATH.relative_to(ROOT)} and the library in datagenerator/ava.py")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--from-csv", action="store_true",
                    help="only regenerate the library in datagenerator/ava.py from the CSV")
    args = ap.parse_args(argv)
    if args.from_csv:
        def val(r, k):
            v = r[k]
            return None if v == "" else (float(v) if k not in ("setup", "class_scheme", "target_class",
                                                                  "mechanism", "fluid_type", "window_m") else v)
        rows = [{k: val(r, k) for k in r} for r in csv.DictReader(CSV_PATH.open())]
        write_library(rows)
        print(f"wrote the library in {AVA_PY}")
        return
    jobs = [(setup, scheme, b.mechanism) for setup in SETUPS for scheme in SCHEMES for b in _bases()]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(calibrate_one, *zip(*jobs)))
    for r in rows:
        print(r)
    if args.write:
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CSV_PATH.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        write_library(rows)
        print(f"wrote {CSV_PATH} and the library in {AVA_PY}")


if __name__ == "__main__":
    main()
