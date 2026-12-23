# AVA recipes on the public rock-physics model

Branch `feat/public-rpm-ava-recipes`. GeoCrawler's AVA target control is
ported onto public physics only: no GeoCrawler basin numbers (WATM etc.) are
used.

## What was added

| Piece | Where |
|---|---|
| Public RPM, `"project": "physical"`: Athy, soft sand, Batzle-Wang, Wood, Gassmann. Same equations and defaults as the Rust kernel | `rockphysics/rpm_physical.py` |
| `apply_gassman(..., gas_saturation, oil_saturation, porosity_shift)`, the interface recipes need | same |
| Recipe → rock physics, written against a generic RPM interface: `forward_model_recipe_at_depth`, `admit_v0_recipe`, `apply_v0_recipe_to_voxels`, `apply_v0_recipes_to_cube`, `unadmitted_ava_classes` | `datagenerator/ava.py` |
| Recipes recalibrated on the public RPM | `AVA_V0_RECIPES`, `scripts/calibrate_ava_recipes.py`, `config/benchmarks/ava_calibration_physical.csv` |
| Pipeline wiring behind `ava_control.enabled`; config keys `ava_control`, `physical_rpm` (also in the dashboard API schema) | `datagenerator/Seismic.py`, `datagenerator/Parameters.py`, `api/config.py` |
| Rust reference fixture for Python/Rust parity | `rust/synthoseis-rpm/src/tests_physical.rs` (ignored test), `tests/fixtures/physical_rpm_reference.json` |
| Tests | `tests/test_rpm_physical.py`, `tests/test_ava_recipes.py` |

Usage: see `ava_control` and `physical_rpm` in
`docs/source/reference/config-schema.md`.

## Calibration result

Grid search inside the recipe bounds; a recipe must hit its class at 1500,
2000 and 2500 m. The 60 most neutral admitted candidates are scored on 40
jittered copies every 250 m across the mechanism's depth window.

| Class | Mechanism | Fluid / Sat | Por. shift | Shale Vp factor | Pooled | Worst depth | Whole window |
|---|---|---|---|---|---|---|---|
| III | clean_gas | gas 1.0 | -0.06 | 0.98 | 0.50 | 0.05 | 0.00 |
| IIp | near_critical_gas | gas 0.10 | -0.10 | 0.88 | 1.00 | 1.00 | 1.00 |
| IIp | oil_iip | oil 0.10 | -0.10 | 1.00 | 1.00 | 1.00 | 1.00 |
| IV | soft_gas | gas 1.0 | 0.00 | 1.00 | 0.99 | 0.83 | 0.83 |
| II, I | – | – | – | – | not reachable | | |

**Class III is depth-dependent**: it hits near the admission depths, but no
jittered copy hits across the whole 800–5000 m window. Treat III targets far
from 1.5–2.5 km as unreliable.

## Verification

- Python port equals the Rust kernel to < 1e-9 relative on 144 reference points.
- Default runs are unchanged: a seeded 50×50×500 run is byte-identical to
  `feat/merge-geocrawler-all` in all 35 output arrays (rechecked after review fixes).
- End to end: recipe closures get target labels (`-m slow` test).
- Python fast suite, webapp tests (218) and build pass; Rust workspace passes
  except `zoeppritz_fix::legacy_zoeppritz_reproduces_master_33a3a93`, which
  also fails on the unmodified base (golden hash, likely dependency versions;
  `rust/Cargo.lock` is not committed).

## Decisions and limits to know

1. **Classes I and II are refused** at start-up with default physics. Defaults
   were kept equal to Rust on purpose.
2. **Zoeppritz form.** The recipe model uses the same legacy `det` Zoeppritz
   as the Python seismic kernel (`docs/zoeppritz-fix.md`: a known typo, fixed
   in Rust only), so targets match the rendered stacks. Checked: the textbook
   form admits exactly the same recipes. Fixing the Python kernel would change
   every default output, so it is left for a separate change.
3. **Classifier**: `classify_intercept_gradient` applies the legacy AVAEDA
   near/far thresholds to Shuey A/B (kept from GeoCrawler). It is not the
   Rutherford-Williams/Castagna scheme: e.g. the `oil_iip` recipe at 2 km
   (A = 0.047, B = -0.119) is "IIp" here but textbook Class I.
4. **Targets are intended, not guaranteed**: jitter, the per-layer depth
   shifts, net-to-gross mixing and `apply_scaling_factors` (applied after the
   recipes) can move a closure off its target class. `ava_measured_*` shows
   what was actually rendered.
5. **Fluid labels are not updated** when a recipe's fluid differs from the
   closure's (as in GeoCrawler).
6. **Overburden scaling** (`shale_vp_factor`) changes only the one voxel above
   each closure column (GeoCrawler behaviour), i.e. a 1-sample caprock.
7. **Water depth**: the run's mean seabed in metres (the Rust model uses each
   column's own seabed); a `physical_rpm.water_depth_m` value is kept.
8. Recipes act on sand voxels only (`net_to_gross > 0`) and use the run's
   mixing method; `ava_validity_body` keeps its meaning (all hydrocarbon
   closures), recipe closures are `ava_recipe_body`.
9. Not ported: AvaEda calibration, GeoCrawler basin RPMs/configs.

## Specialist review: suggested improvements (not implemented)

From a code review and a rock-physics review of this branch. Fixed already:
water depth in samples (now metres), `*_ff` overwritten, redundant shale
cubes, mixing method ignored, depth gate unused, recursive NaN fallback,
unvalidated lithology overrides, user water depth overwritten.

Scientific, highest value first:

1. **Fix the Python Zoeppritz kernel** (`det` → `d`) behind a legacy flag, as
   Rust did; validate against bruges and unit-invariance tests.
2. **Adopt one textbook class scheme** (Rutherford & Williams 1989; Castagna
   et al. 1998; Castagna & Swan 1997) with explicit II/IIp tolerances; keep
   the legacy near/far labels under a separate name.
3. **Make I/II reachable with public models**: shale Vs from the mudrock line
   (Castagna et al. 1985; default shale Vs is ~15 % too high at 2 km: 1633 vs
   1419 m/s) and a stiff-sand / constant-cement frame for consolidated sands
   (Avseth et al. 2005). Reviewer example at 2 km: stiff sand φ 0.20 gives
   Class I, φ 0.28 gives Class II.
4. **Certify what is rendered**: re-check each closure's class after jitter,
   depth shifts, N/G and scaling (or apply recipes after scaling); drop or
   flag misses.
5. **Jointly consistent properties**: perturb porosity/stress/mineralogy and
   derive ρ, Vp, Vs together instead of independent depth shifts per property.
6. **Calibration**: require a minimum per-depth hit rate, report uncertainty
   on held-out seeds, include the actual N/G distribution and a finite-bed
   wedge/tuning test (Widess 1973).
7. **Fluid truth**: restrict recipes to the closure's fluid or rewrite the
   fluid/saturation labels; label fizz gas (low Sg) separately (Brie et al.
   1995 / patchy saturation as alternatives to Wood).
8. **Pressure**: integrate the real layered overburden for effective stress
   (currently per lithology) and use column-local water depth; check live-oil
   bubble point (Batzle & Wang 1992).
9. **Overburden**: apply `shale_vp_factor` to the caprock layer, not one voxel.
10. **Shuey fit**: use dense angles and fit residuals; keep QC angles (0/45°)
    from redefining training labels.

Code structure:

- Move recipe → rock-physics functions out of `ava.py` into
  `datagenerator/ava_recipes.py`.
- Formalise the RPM recipe interface on `RPMABC` (e.g.
  `recipe_sand_properties(z, fluid, saturation, porosity_shift)`) instead of
  duck-typed `apply_gassman`.
- Evaluate the three jittered depth arrays in one pass in `RPMPhysical`.
- Run the reachability check with the run's actual water depth (it currently
  uses 1000 m at config time).
- Pre-existing, outside this branch: `Seismic.write_ava_label_volumes` divides
  the (sample-unit) depth maps by `digi` again for the label mute.
