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
2000 and 2500 m and is ranked by the share of jittered copies that hit the
class every 250 m across its depth window.

| Class | Mechanism | Fluid / Sat | Porosity shift | Shale Vp factor | Robust hit rate |
|---|---|---|---|---|---|
| III | clean_gas | gas 1.0 | -0.06 | 0.98 | 0.50 |
| IIp | near_critical_gas | gas 0.10 | -0.10 | 0.88 | 1.00 |
| IIp | oil_iip | oil 0.10 | -0.10 | 1.00 | 1.00 |
| IV | soft_gas | gas 1.0 | 0.00 | 1.00 | 0.99 |
| II | transition_brine | – | – | – | not reachable |
| I | hard_gas | – | – | – | not reachable |

## Verification

- Python port equals the Rust kernel to < 1e-9 relative on 144 reference points.
- Default runs are unchanged: a seeded 50×50×500 run is byte-identical to
  `feat/merge-geocrawler-all` in all 35 output arrays.
- End to end: recipe closures get target labels (`-m slow` test).

## Decisions and limits to know

1. **Classes I and II are refused** with default physics. The default shale
   (Rust fit: 30 % clay, coordination 12) has Vp/Vs ≈ 1.84 at 2 km, *below*
   the brine sand's 1.88, so brine sands always have a positive gradient. A
   Castagna mudrock-line shale would have Vp/Vs ≈ 2.1. Defaults were kept
   equal to Rust on purpose; a stiffer-Vp/softer-Vs shale via `physical_rpm`
   lets the start-up check admit I/II.
2. **Calibrated values sit at bounds** (porosity shift -0.10, saturation 0.10)
   for IIp; Class III is only 50 % robust. These come from the rock physics
   and the classifier below, not from geology.
3. **Classifier**: admission uses `classify_intercept_gradient`, which applies
   the legacy AVAEDA *near/far* thresholds to Shuey intercept/gradient (kept
   from GeoCrawler). It is not the textbook Rutherford-Williams/Castagna
   scheme, so "Class I" means A > B > 0.
4. **Fluid labels are not updated**: a recipe can carry a different fluid
   from the closure (e.g. an oil recipe on a gas closure); `oil_closures` /
   `gas_closures` still show the original fluid. Same as GeoCrawler.
5. **Water depth**: Python uses the run's mean seabed depth for pore
   pressure; Rust uses each column's own seabed.
6. **Saturation ≥ 0.10** in calibration, so `sample_recipe`'s ±0.05 jitter can
   never produce an invalid zero saturation.
7. Not ported: AvaEda calibration, GeoCrawler basin RPMs/configs.
