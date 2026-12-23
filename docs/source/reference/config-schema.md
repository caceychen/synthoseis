# Config schema reference

All generation parameters are set in a JSON file passed to `--config`. The
schema is enforced by `api.config.SimulationConfig` (Pydantic v2).

## Required fields

| Key | Type | Description |
|-----|------|-------------|
| `project` | `string` | Rock-physics model to use. Must match a `rockphysics/rpm_<project>.py` file. |
| `project_folder` | `string` | Output directory. Created if it does not exist. `~` is expanded. |
| `work_folder` | `string` | Scratch directory. Deleted after a successful run. |
| `cube_shape` | `[int, int, int]` | Model dimensions `[X, Y, Z]` in samples. |
| `incident_angles` | `[int, ...]` | Centre angles for the output seismic angle-stacks (1–5 values). |
| `digi` | `int > 0` | Vertical sampling rate (ms). |
| `infill_factor` | `int > 0` | Over-sampling multiplier in Z for initial horizon construction. |
| `initial_layer_stdev` | `[float, float]` | `[low, high]` range for the standard deviation of the base horizon depth. |
| `thickness_min` | `int > 0` | Minimum layer thickness (samples). Must be < `thickness_max`. |
| `thickness_max` | `int > 0` | Maximum layer thickness (samples). |
| `seabed_min_depth` | `[int, int]` | `[low, high]` range for the minimum seabed depth (samples). |
| `signal_to_noise_ratio_db` | `[float, float, float]` | `[left, mode, right]` of a trimmed triangular distribution for SNR (dB). |
| `bandwidth_low` | `[float, float]` | `[low, high]` range for the bandpass low-cut (Hz). |
| `bandwidth_high` | `[float, float]` | `[low, high]` range for the bandpass high-cut (Hz). |
| `bandwidth_ord` | `int > 0` | Butterworth filter order. |
| `dip_factor_max` | `float ≥ 0` | Maximum dip scaling factor applied to layers. |
| `min_number_faults` | `int ≥ 0` | Minimum number of faults. |
| `max_number_faults` | `int ≥ 0` | Maximum number of faults. Must be ≥ `min_number_faults`. |
| `pad_samples` | `int ≥ 0` | Z padding to reduce edge effects (samples). |
| `max_column_height` | `[float, float]` | `[low, high]` range for the maximum hydrocarbon column height (samples). |
| `closure_types` | `["simple" \| "faulted" \| "onlap", ...]` | Closure styles to include (at least one). |
| `min_closure_voxels_simple` | `int > 0` | Closures with fewer voxels than this are filled with brine (simple closures). |
| `min_closure_voxels_faulted` | `int > 0` | Same for faulted closures. |
| `min_closure_voxels_onlap` | `int > 0` | Same for stratigraphic (onlap) closures. |
| `sand_layer_thickness` | `int > 0` | Mean stacked-sand layer thickness (number of layers). |
| `sand_layer_fraction` | `{"min": float, "max": float}` | A priori sand fraction range. Both values must be in `[0, 1]`; `min < max`. |

## Optional fields (with defaults)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `run_id` | `string \| null` | `null` (UUID generated) | Label appended to the output directory. |
| `extra_qc_plots` | `bool` | `true` | Write additional PNG QC images. |
| `verbose` | `bool` | `true` | Enable verbose logging. |
| `partial_voxels` | `bool` | `true` | Average properties in voxels that span multiple layers. |
| `variable_shale_ng` | `bool` | `false` | Allow shale net-to-gross to vary laterally. |
| `basin_floor_fans` | `bool` | `false` | Include basin floor fan bodies. |
| `include_channels` | `bool` | `false` | Include channel features (deprecated; always `false`). |
| `include_salt` | `bool` | `true` | Include salt bodies. |
| `write_to_hdf` | `bool` | `false` | Write QC volumes to an HDF5 file (legacy). |
| `broadband_qc_volume` | `bool` | `false` | Output a broadband (2–90 Hz) QC seismic volume. |
| `model_qc_volumes` | `bool` | `true` | Save QC volumes to disk. |
| `multiprocess_bp` | `bool` | `true` | Use multiprocessing for bandpass operations. |
| `model_store_in_memory` | `bool` | `false` | Build the Zarr store in memory (faster, no disk writes during generation). |
| `cleanup_intermediates` | `bool` | `true` | Delete `work_folder` contents after a successful run. |
| `seed_global_numpy_rng` | `bool` | `false` | Also seed NumPy's *global* RNG from the run seed so `*_normalized*` and `*_augmented*` volumes are byte-reproducible for a given `--seed` (see below). Changes those volumes relative to legacy runs, which are unseeded. |
| `fault_count_from_config` | `bool` | `false` | Opt in to honouring `min_number_faults` / `max_number_faults` in **every** fault mode (see below). Leave `false` to reproduce legacy output exactly. |
| `ava_labels` | `bool` | `false` | Also write measured AVA class labels, Shuey intercept/gradient and closure AVA semantics to `<run>/ava/` (see below). Extra outputs only; all other volumes are unchanged. |
| `ava_control` | `object` | off | Opt-in AVA target control: each oil/gas closure draws a target class and a recipe that sets its rock properties (see below). Needs `"project": "physical"`. |
| `physical_rpm` | `object` | `{}` | Overrides of the `physical` rock-physics model parameters (see below). |
| `zoeppritz_form` | `string` | `"exact"` | Textbook Aki & Richards PP coefficient in the seismic kernel. `"legacy"` restores the historical expression with the `det` typo, to reproduce runs made before this fix (`docs/zoeppritz-fix.md`). |

### `fault_count_from_config`

By default (legacy behaviour) the number of faults ignores most of the config:
`random` mode draws from `[min_number_faults, max_number_faults)` (upper bound
exclusive), `self_branching` and `relay_ramp` always draw 3–8, `horst_and_graben`
always draws 3–6, and `stair_case` draws from `[5, max_number_faults)`, which
raises `ValueError` when `max_number_faults <= 5`. These draws are kept
bit-for-bit so existing seeds keep producing the same models (the legacy Python
output is the parity oracle for the Rust port).

With `"fault_count_from_config": true` every mode draws its fault count
uniformly from the **inclusive** range `[min_number_faults, max_number_faults]`.
This changes the RNG draws, so models differ from the legacy ones for the same
seed. Validation (clear `ValueError` at start-up):

- `min_number_faults` and `max_number_faults` must be integers.
- `min_number_faults >= 1` and `min_number_faults <= max_number_faults`.
- `max_number_faults >= 2`: the `stair_case` and `horst_and_graben` modes need
  at least 2 faults, so a smaller maximum is rejected up front (whatever mode
  the seed would draw).

Mode-specific fault throw ranges are unchanged.

### `ava_labels`

With `"ava_labels": true` the run additionally writes these stores to
`<run>/ava/` (one variable per store, dims `inline, crossline, time`):

| Store | Variable | dtype | Content |
|---|---|---|---|
| `intercept_clean`, `gradient_clean` | `intercept`, `gradient` | float32 | Shuey fit `R = A + B sin²θ` over all model angles of the noise-free reflectivity |
| `ava_measured_clean` | `label` | uint8 | AVA class from near/far noise-free reflectivity |
| `intercept_final`, `gradient_final`, `ava_measured_final` | as above | | same, from the final (noise added, band-limited, cumsum, normalised) stacks |
| `interface_top` | `label` | uint8 | 1 at the top interface of each oil/gas closure (reflectivity time axis) |
| `ava_validity_body` | `label` | uint8 | 1 inside oil or gas closures (model time axis, as `closures/`) |

Class encoding: 0 background, 1 I, 2 IIp, 3 II, 4 III, 5 IV (legacy AVAEDA
near/far rules, see `datagenerator/ava.py`). Near/far are the first and last
model angles (0° and 45° when `model_qc_volumes` is on); the attrs record
`angles_deg`, `near_angle_deg`, `far_angle_deg`. Labels are zeroed above depth
horizon 1 minus 5 samples. The step only reads existing volumes and draws no
random numbers, so every other output is byte-identical with the flag on or
off.

### `ava_control`

```json
"project": "physical",
"ava_control": {"enabled": true, "class_distribution": {"III": 2, "IIp": 1, "IV": 1},
                "depth_overrides": [{"min_depth": 0, "max_depth": 1500, "class_distribution": {"IV": 1}}]}
```

Each oil/gas closure draws a target class from `class_distribution` (weights,
normalised; the first matching `depth_overrides` entry, by closure top depth,
wins; depth is below mudline) and a jittered recipe from `datagenerator.ava.AVA_V0_RECIPES`. The
recipe's porosity shift, hydrocarbon saturation and overlying-shale Vp factor
replace the closure's sand properties (sand voxels only). With depth measured
below mudline, recipes are limited to their mechanism's depth window. The run
additionally writes `ava_target_body`, `ava_target_interface`,
`ava_mechanism_body`, `ava_recipe_body` and `ava_closure_id` to `<run>/ava/`
(plus the `ava_labels` stores); the recipes
used are logged under `ava_recipes`. Random draws come from a reserved seed
stream, so runs without `ava_control` are unchanged.

`ava_control.class_scheme` picks the class definitions used for recipe
admission, the per-closure checks and the measured labels: `"textbook"`
(default; Rutherford & Williams 1989 with IIp and IV: II |A| ≤ 0.02 and B < 0;
I A > 0.02, B < 0 without polarity reversal by 30°; IIp with reversal;
III A < -0.02, B < 0; IV A < -0.02, B ≥ 0) or `"legacy"` (GeoCrawler's
near/far rules, as before this change).

`ava_control.fluid_policy`: `"match"` (default) only uses recipes whose fluid
is the closure's (oil or gas), so fluid labels stay true; `"relabel"` allows
any recipe fluid and the recipe fluid (`ava_recipe_fluid`) is then the fluid
truth.

Each jittered recipe is forward-modelled at its closure's top depth and
redrawn (up to 20 times) if it misses; a closure with no hit gets no
target. After the whole property build (incl. scaling factors) every recipe
closure is re-checked on the final properties: `ava_target_certified` keeps a
target only where at least half of the closure's columns show the target
class at its top, and `ava_target_observed` keeps those whose top interface
also shows the class in the final stacks (noise, band limit, tuning).
**Use `ava_target_observed` as training truth.** Also written:
`ava_recipe_fluid` (fluid of the applied recipe) and `ava_fizz_gas` (gas
recipes with Sg < 0.3). Per closure results are logged under
`ava_certification`. Measured labels (`ava_labels`) use only the user
`incident_angles`.

Validated at start-up: a non-empty class distribution, an RPM with recipe
support (`physical`), and every requested class reachable by a recipe on that
RPM, class scheme and Zoeppritz form (the library holds recipes for several
set-ups and a run uses those admitted on its own). Reachable classes are
listed in `docs/ava-recipes-public-rpm.md`. Calibration and limits: `docs/ava-recipes-public-rpm.md`.

### `physical_rpm`

Parameters of `"project": "physical"` (`rockphysics/rpm_physical.py`), all
optional, defaults equal to the Rust model: `t_seabed` (4 °C), `t_gradient`
(30 °C/km), `salinity` (0.035), `gas_gravity` (0.6), `oil_api` (32), `oil_gor`
(100 L/L), `gas_saturation` / `oil_saturation` (0.8), `rho_w` (1.03),
`water_depth_m` (default: the run's mean seabed depth), and `sand` /
`shale` objects with `phi0`, `athy_c`, `k_m`, `mu_m`, `rho_m`, `phi_c`, `coord`,
plus two model choices: `sand_frame` (`"soft"`, default = Rust, Dvorkin & Nur
1996; or `"stiff"`, modified upper Hashin-Shtrikman, for consolidated sands)
and `shale_vs` (`"frame"`, default = Rust; or `"mudrock"`, Castagna et al.
1985 Vs = (Vp − 1360)/1.16), `pressure` (`"lithology"`, default = Rust; or
`"column"`, effective pressure from the run's real layered overburden) and
`oil_bubble_point` (`false` = Rust; `true` caps the dissolved GOR at the
Batzle & Wang 1992 maximum). Water depth is per column (as Rust) unless
`water_depth_m` is set. ρ, Vp and Vs of a voxel are computed at one
depth (the jittered ρ depth), as in the Rust model, so each voxel is one
consistent rock. Unknown keys and out-of-range values are rejected.

### Reproducibility and run metadata

`--seed N` fixes every random stream derived from the master `SeedSequence`
(horizons, faults, properties ...). The volumes that depend on those streams
only — closures/labels, RFC and cumsum stacks — are byte-identical between runs
with the same seed. Three code paths still draw from NumPy's *global* RNG
(histogram normalisation of the seismic stacks, augmentation and simplex noise),
so by default the `*_normalized*`, `*_normalized_augmented*` and
`hc_closures_augmented` volumes differ from run to run even with the same seed.
Set `"seed_global_numpy_rng": true` to seed that global RNG as well; the whole
output is then byte-identical for a fixed seed. It is off by default because it
changes those volumes relative to legacy output (the Rust parity oracle).

Every output `*.zarr` store carries a `synthoseis_run` attribute (read it with
`xarray.open_zarr(path).attrs["synthoseis_run"]`) holding: `seed`,
`seed_entropy` (the exact `SeedSequence` entropy, as a string), `seed_source`
(`argument`, `test_mode` or `random`), the `config` and `run_args` used, the
active opt-in flags, and package / git / library versions. It contains no
timestamps, so identical runs give identical metadata.

## Validation rules

- `thickness_min` must be strictly less than `thickness_max`.
- `min_number_faults` must be ≤ `max_number_faults`.
- With `fault_count_from_config: true`, `min_number_faults` must also be ≥ 1 and `max_number_faults` ≥ 2.
- All `cube_shape` dimensions must be positive.
- `sand_layer_fraction.min` must be less than `sand_layer_fraction.max`.

## Example

```json
{
  "project": "example",
  "project_folder": "~/synthoseis_output",
  "work_folder":    "~/synthoseis_work",
  "cube_shape": [300, 300, 1250],
  "incident_angles": [7, 15, 24],
  "digi": 4,
  "infill_factor": 10,
  "initial_layer_stdev": [7.0, 25.0],
  "thickness_min": 2,
  "thickness_max": 12,
  "seabed_min_depth": [20, 50],
  "signal_to_noise_ratio_db": [7.5, 12.5, 17.5],
  "bandwidth_low":  [3.0, 6.0],
  "bandwidth_high": [20.0, 35.0],
  "bandwidth_ord":  4,
  "dip_factor_max": 2,
  "min_number_faults": 1,
  "max_number_faults": 6,
  "pad_samples": 10,
  "max_column_height": [150.0, 150.0],
  "closure_types": ["simple", "faulted", "onlap"],
  "min_closure_voxels_simple":  500,
  "min_closure_voxels_faulted": 2500,
  "min_closure_voxels_onlap":   500,
  "sand_layer_thickness": 2,
  "sand_layer_fraction": {"min": 0.05, "max": 0.25}
}
```
