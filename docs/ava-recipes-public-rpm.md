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

## Options

| Option | Default | Effect |
|---|---|---|
| `zoeppritz_form` | **`"exact"`** | Textbook Aki & Richards PP coefficient; `"legacy"` restores the pre-fix `det` typo (all earlier runs) |
| `ava_control.class_scheme` | **`"textbook"`** | Rutherford-Williams classes (+ IIp, IV); `"legacy"` = GeoCrawler near/far rules |
| `ava_control.fluid_policy` | `"match"` | Recipes keep the closure fluid; `"relabel"` lets them change it |
| `physical_rpm.sand_frame` | `"soft"` | `"stiff"`: stiff-sand frame (modified upper Hashin-Shtrikman) |
| `physical_rpm.shale_vs` | `"frame"` | `"mudrock"`: shale Vs from the Castagna (1985) mudrock line |
| `physical_rpm.pressure` | `"lithology"` | `"column"`: effective pressure from the real layered overburden |
| `physical_rpm.oil_bubble_point` | `false` | `true`: dissolved GOR capped at the Batzle-Wang maximum |

The `physical_rpm` defaults equal the Rust model.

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
same coverage). **Defaults (default physics, textbook, exact) reach all five
classes.**

| Set-up | Scheme | Zoeppritz | Reachable | Not reachable |
|---|---|---|---|---|
| default | **textbook** | **exact (default)** | **I, II, III, IIp, IV** | – |
| default | legacy | either | II, III, IIp, IV | I |
| stiff + mudrock | legacy | either | II, III, IIp, IV | I |
| stiff + mudrock | textbook | exact | I, II, III, IIp | IV |

The library is calibrated with the exact Zoeppritz (the default).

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
- Exact Zoeppritz equals bruges; the legacy path still reproduces the stored
  legacy hashes; the size of the change equals the value recorded in the
  legacy fixture (`docs/zoeppritz-fix.md`, "Python fix").
- With `zoeppritz_form: "legacy"`, a seeded 50×50×500 run is byte-identical to
  `feat/merge-geocrawler-all` except the augmented volumes (seabed fix).
- End-to-end runs with recipes, and the whole slow suite, pass.
- Rust: `zoeppritz_fix::legacy_zoeppritz_reproduces_master_33a3a93` fails on
  the unmodified base too (golden hash; `rust/Cargo.lock` not committed).

## Changes to default outputs (for release notes)

1. **Seismic volumes** use the textbook Zoeppritz (`zoeppritz_form: "exact"`).
   Near angles change little (max 0.005 in reflectivity at 7°), far angles
   more (0.056 at 24°, 0.164 at 45°). Geology, closures and labels unchanged.
2. **Augmented volumes** (`*_normalized_augmented`, `hc_closures_augmented`):
   the seabed passed to the time-stretch augmentation was divided by `digi`
   twice (4× too shallow); fixed.
3. **`ava_labels` outputs**: textbook classes by default; only the user
   `incident_angles` define near/far (not the 0°/45° QC angles); the label
   mute uses the depth maps in samples (was divided by `digi` again).

To reproduce earlier runs: `"zoeppritz_form": "legacy"` and
`"ava_control": {"class_scheme": "legacy"}`; the augmentation fix has no
switch.

## Decisions and limits to know

1. **Defaults now follow the physics** (exact Zoeppritz, textbook classes).
   The stored legacy fixtures stay valid (their generator is pinned to
   `"legacy"`), so the Rust parity tests are unaffected.
2. **`fluid_policy: "match"` is the default** for `ava_control`, so recipes
   never contradict the fluid labels; three hydrocarbon mechanisms were added
   for classes II and I (`dim_gas`, `dim_oil`, `hard_oil`).
3. **The library is generated** by the calibration script and may hold
   several recipes per mechanism (one per set-up and scheme).
4. Low-saturation recipes remain (e.g. IIp gas Sg 0.10): physically fizz gas,
   flagged by `ava_fizz_gas`. Free gas below the bubble point is not modelled.
5. Not ported: AvaEda calibration, GeoCrawler basin RPMs/configs.

## Remaining suggestions

1. Optional study: a wedge (thickness × wavelet) sweep per recipe to map
   where `ava_target_observed` drops (Widess 1973).
2. Fix the Rust golden `legacy_zoeppritz_reproduces_master_33a3a93` (commit a
   `Cargo.lock` or re-pin the hash) — unrelated to this branch.
