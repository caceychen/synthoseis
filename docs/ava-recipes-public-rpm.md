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
| Recipes recalibrated on the public RPM (two set-ups × two class schemes) | `AVA_V0_RECIPES`, `scripts/calibrate_ava_recipes.py`, `config/benchmarks/ava_calibration_physical.csv` |
| Exact Zoeppritz option, textbook classes, stiff-sand / mudrock options, per-closure checks and certification | `zoeppritz_kernel.py`, `ava.py`, `rpm_physical.py`, `Seismic.py` |
| Pipeline wiring behind `ava_control.enabled`; config keys `ava_control`, `physical_rpm` (also in the dashboard API schema) | `datagenerator/Seismic.py`, `datagenerator/Parameters.py`, `api/config.py` |
| Rust reference fixture for Python/Rust parity | `rust/synthoseis-rpm/src/tests_physical.rs` (ignored test), `tests/fixtures/physical_rpm_reference.json` |
| Tests | `tests/test_rpm_physical.py`, `tests/test_ava_recipes.py` |

Usage: see `ava_control` and `physical_rpm` in
`docs/source/reference/config-schema.md`.

## Options added after review (all opt-in; defaults unchanged)

| Option | Effect |
|---|---|
| `zoeppritz_form: "exact"` | Textbook Aki & Richards PP coefficient in the seismic kernel and the recipe model (legacy `det` typo otherwise) |
| `ava_control.class_scheme: "textbook"` | Rutherford-Williams classes (+ IIp, IV) for admission, checks and measured labels |
| `physical_rpm.sand_frame: "stiff"` | Stiff-sand frame (modified upper Hashin-Shtrikman) for consolidated sands |
| `physical_rpm.shale_vs: "mudrock"` | Shale Vs from the Castagna (1985) mudrock line |

Always on for `physical` / `ava_control` (new code paths only):

- ρ, Vp, Vs of a voxel come from one depth, so each voxel is one rock (as in Rust).
- Each jittered recipe is checked at its closure's own depth and redrawn on a miss.
- After the full property build, each recipe closure is re-classified on the
  final properties; `ava_target_certified` keeps only closures where at least
  half of the columns show the target. **Use it as training truth.**
- A run uses only the library recipes admitted on its own RPM, scheme and
  Zoeppritz form.

## Calibration result

`scripts/calibrate_ava_recipes.py` grid-searches each mechanism for two
set-ups (`default`, `stiff_mudrock`) × two class schemes; all rates are in
`config/benchmarks/ava_calibration_physical.csv` (pooled, worst-depth and
whole-window hit rates of jittered copies across the depth window).

Classes with an admitted recipe:

| Set-up | Scheme | Zoeppritz | Reachable | Not reachable |
|---|---|---|---|---|
| default | legacy | either | III, IIp, IV | I, II |
| default | textbook | either | II, III, IIp, IV | I |
| stiff + mudrock | legacy | either | II, III, IIp, IV | I |
| stiff + mudrock | textbook | exact | I, II, III, IIp | IV |
| stiff + mudrock | textbook | legacy | II, III, IIp | I, IV |

**Why Class I is hard with gas:** with the stiff frame, gas sand under
mudrock shale gives A ≈ +0.26 and B ≈ −1.7, so the reflection changes
polarity before 30° (IIp, not I). Only brine or oil stiff sands give a stable
Class I. Weakest recipes: III on default/legacy (worst depth 0.05), II on
default/textbook (worst depth 0.0), IV on the stiff set-ups (worst depth 0.0).
Certification catches their misses.

## Verification

- Python port equals the Rust kernel to < 1e-9 relative on 144 reference points.
- `exact` Zoeppritz equals bruges `zoeppritz_rpp`; the legacy path is unchanged
  (numba parity tests pass).
- Default runs are unchanged: a seeded 50×50×500 run is byte-identical to
  `feat/merge-geocrawler-all` in all 35 output arrays.
- End to end (50×50×500): recipe closures certified at 93–95 % of columns,
  for both default/legacy and stiff/textbook/exact.
- Python fast suite (922), slow recipe test, webapp (218) and build pass.
  Rust: `zoeppritz_fix::legacy_zoeppritz_reproduces_master_33a3a93` fails on
  the unmodified base too (golden hash; `rust/Cargo.lock` not committed).

## Decisions and limits to know

1. **Defaults never change.** Every fix is opt-in or only touches the new
   `physical` / `ava_control` paths, because legacy Python output is the
   parity oracle for the Rust engine.
2. **`legacy` class scheme stays the default** (GeoCrawler compatibility). It
   is not the textbook scheme: e.g. the `oil_iip` recipe at 2 km (A = 0.047,
   B = −0.119) is "IIp" there but textbook Class I. Prefer `"textbook"`.
3. **Target ≠ rendered**: `ava_target_body` is the assignment;
   `ava_target_certified` is what the final properties support;
   `ava_measured_*` is what the final stacks show.
4. **Fluid labels are not updated** when a recipe's fluid differs from the
   closure's (as in GeoCrawler).
5. **Overburden scaling** (`shale_vp_factor`) changes one voxel above each
   closure column (a 1-sample caprock), as in GeoCrawler.
6. **Water depth**: the run's mean seabed in metres (Rust: per column); a
   `physical_rpm.water_depth_m` value is kept.
7. Not ported: AvaEda calibration, GeoCrawler basin RPMs/configs.

## Remaining suggestions (not implemented), highest value first

1. **Fluid truth**: restrict recipes to the closure's fluid, or rewrite the
   fluid/saturation labels from the applied recipe; label fizz gas (Sg < 0.3)
   separately (Brie et al. 1995; patchy saturation as alternative to Wood).
2. **Caprock scaling**: apply `shale_vp_factor` to the whole overlying shale
   layer (via the age volume), not one voxel, to avoid a thin-bed artefact.
3. **Effective pressure from the real column**: integrate the layered bulk
   density and use column-local water depth instead of per-lithology
   homogeneous compaction and a mean seabed.
4. **Tuning / finite beds**: calibrate on the actual net-to-gross
   distribution and a wedge (thickness × wavelet) test (Widess 1973); keep
   interface truth and observable-event truth separate.
5. **Shuey fit**: use dense angles with fit residuals; stop the 0°/45° QC
   angles redefining the near/far label endpoints.
6. **Live oil**: check bubble point / admissible GOR (Batzle & Wang 1992).
7. **Default flip** (a policy decision): make `zoeppritz_form: "exact"` and
   `class_scheme: "textbook"` the defaults once the Rust parity oracle no
   longer needs the legacy output.

Code structure:

- Move recipe → rock-physics functions out of `ava.py` into
  `datagenerator/ava_recipes.py`.
- Formalise the recipe interface on `RPMABC` instead of duck-typed
  `apply_gassman`.
- Start-up reachability check uses 1000 m water depth; the run re-checks with
  the real seabed (admitted_recipes), so the start-up check is approximate.
- Pre-existing: `Seismic.write_ava_label_volumes` divides the (sample-unit)
  depth maps by `digi` again for the label mute.
