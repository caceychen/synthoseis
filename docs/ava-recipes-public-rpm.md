# AVA recipes on the public rock-physics model

Branch `feat/public-rpm-ava-recipes`. GeoCrawler's AVA target control is
ported onto public physics only: no GeoCrawler basin numbers (WATM etc.) are
used. Usage of every option: `ava_control`, `physical_rpm` and
`zoeppritz_form` in `docs/source/reference/config-schema.md`.

## What was added

| Piece | Where |
|---|---|
| Public RPM `"project": "physical"`: Athy, soft or stiff sand, Batzle-Wang, Wood, Gassmann; defaults = the Rust kernel | `rockphysics/rpm_physical.py` |
| Recipe interface on the RPM base class (`supports_recipes`, `recipe_sand_properties`) | `rockphysics/rpm_abc.py` |
| Recipe → rock physics, admission, per-closure checks, certification | `datagenerator/ava_recipes.py` |
| Labels, classifiers (legacy and textbook), recipe library | `datagenerator/ava.py` |
| Calibration for 2 rock-physics set-ups × 2 class schemes; regenerates the library | `scripts/calibrate_ava_recipes.py`, `config/benchmarks/ava_calibration_physical.csv` |
| Exact Zoeppritz option in the seismic kernel | `datagenerator/zoeppritz_kernel.py` |
| Pipeline wiring | `datagenerator/Seismic.py`, `datagenerator/Parameters.py`, `api/config.py` |
| Rust reference fixture for Python/Rust parity | `rust/synthoseis-rpm/src/tests_physical.rs` (ignored test), `tests/fixtures/physical_rpm_reference.json` |
| Tests | `tests/test_rpm_physical.py`, `tests/test_ava_recipes.py` |

## Options (all opt-in; defaults unchanged)

| Option | Effect |
|---|---|
| `zoeppritz_form: "exact"` | Textbook Aki & Richards PP coefficient (legacy `det` typo otherwise) |
| `ava_control.class_scheme: "textbook"` | Rutherford-Williams classes (+ IIp, IV) for admission, checks and measured labels |
| `ava_control.fluid_policy: "relabel"` | Recipes may change the closure fluid (default `"match"` keeps it) |
| `physical_rpm.sand_frame: "stiff"` | Stiff-sand frame (modified upper Hashin-Shtrikman) |
| `physical_rpm.shale_vs: "mudrock"` | Shale Vs from the Castagna (1985) mudrock line |
| `physical_rpm.pressure: "column"` | Effective pressure from the run's real layered overburden |
| `physical_rpm.oil_bubble_point: true` | Dissolved GOR capped at the Batzle-Wang maximum for local P, T |

Always on in the new paths (`physical` RPM / `ava_control`):

- ρ, Vp, Vs of a voxel come from one depth (one rock state), as in Rust.
- Per-column water depth for pore pressure, as in Rust.
- Each jittered recipe is checked at its closure's depth and redrawn on a miss.
- The caprock factor (`shale_vp_factor`) scales the whole overlying layer.
- Each recipe closure is re-classified on the final properties
  (`ava_target_certified`) and on the final stacks (`ava_target_observed`).
- A run uses only the library recipes admitted on its own RPM, scheme and
  Zoeppritz form; with `fluid_policy: "match"` only recipes of the closure's fluid.

Truth volumes written to `<run>/ava/` with `ava_control`:

| Volume | Meaning |
|---|---|
| `ava_target_body` | Class assigned to the closure |
| `ava_target_certified` | … where the final rock properties give that class at the top |
| `ava_target_observed` | … where the final stacks (noise, band limit, tuning) also show it — **use for training** |
| `ava_recipe_fluid` | Fluid of the applied recipe (fluid truth) |
| `ava_fizz_gas` | Gas recipes with Sg < 0.3 |

## Calibration result

Classes with an admitted recipe (`fluid_policy` match and relabel give the
same coverage):

| Set-up | Scheme | Zoeppritz | Reachable | Not reachable |
|---|---|---|---|---|
| default | legacy | either | II, III, IIp, IV | I |
| default | **textbook** | either | **I, II, III, IIp, IV** | – |
| stiff + mudrock | legacy | either | II, III, IIp, IV | I |
| stiff + mudrock | textbook | exact | I, II, III, IIp | IV |
| stiff + mudrock | textbook | legacy | II, III, IIp | I, IV |

**Recommended set-up:** default physics, `class_scheme: "textbook"`,
`zoeppritz_form: "exact"`; all five classes, fluid labels stay true.

Robustness (CSV: pooled / worst-depth / whole-window hit rate of jittered
copies across each mechanism's depth window). Weak spots: III on
default/legacy (worst depth 0.05), several Class II mechanisms (worst depth
0–0.25), IV on the stiff set-ups. The per-closure check and certification
remove their misses.

**Class I:** the legacy scheme needs a positive gradient (A > B > 0), which
these sands never give. In the textbook scheme, Class I comes from
low-porosity oil sand (`hard_oil`: porosity −0.10, So 0.10); stiff gas sand
under mudrock shale has A ≈ +0.26, B ≈ −1.7 and reverses polarity before
30° (IIp).

## Verification

- Python port equals the Rust kernel to < 1e-9 relative on 144 reference points.
- `exact` Zoeppritz equals bruges `zoeppritz_rpp`; the legacy path is unchanged.
- Default runs are unchanged: a seeded 50×50×500 run is byte-identical to
  `feat/merge-geocrawler-all` in all 35 output arrays.
- End-to-end runs with the options on (see the test suite, `-m slow`).
- Rust: `zoeppritz_fix::legacy_zoeppritz_reproduces_master_33a3a93` fails on
  the unmodified base too (golden hash; `rust/Cargo.lock` not committed).

## Decisions and limits to know

1. **Defaults never change.** Legacy Python output is the parity oracle of
   the Rust engine, so every fix is opt-in or limited to the new paths.
2. **Changed on existing opt-in outputs (`ava_labels`)**, as bug fixes:
   measured labels now use only the user `incident_angles` (the 0°/45° QC
   angles no longer redefine near/far), and the label mute no longer divides
   the (sample-unit) depth maps by `digi` a second time.
3. **`fluid_policy: "match"` is the default** for `ava_control`, so recipes
   never contradict the fluid labels; three hydrocarbon mechanisms were added
   for classes II and I (`dim_gas`, `dim_oil`, `hard_oil`).
4. **Library is generated** by the calibration script; it may hold several
   recipes per mechanism (one per set-up and scheme).
5. Low-saturation recipes remain (e.g. IIp gas Sg 0.10): physically fizz gas,
   flagged by `ava_fizz_gas`. Free gas below the bubble point is not modelled.
6. Not ported: AvaEda calibration, GeoCrawler basin RPMs/configs.

## Remaining suggestions

1. **Default flip** (policy): make `zoeppritz_form: "exact"` and
   `class_scheme: "textbook"` the defaults once the Rust engine no longer
   needs the legacy Python output as its oracle.
2. Pre-existing, outside the AVA path: `Seismic.apply_augmentations` divides
   the (sample-unit) seabed map by `digi` again; fixing it changes the default
   augmented volumes.
3. Optional study: a wedge (thickness × wavelet) sweep per recipe to map where
   `ava_target_observed` drops (Widess 1973).
