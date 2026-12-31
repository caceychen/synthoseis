# synthoseis

![Synthoseis logo](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/synthoseis_logo.png)

Generating seismic data and associated labels to train deep learning networks.

## Overview

Synthoseis is an open-source, Python-based tool used for generating pseudo-random seismic data, as described in [Synthetic seismic data for training deep learning networks](https://library.seg.org/doi/abs/10.1190/int-2021-0193.1).

The goal of synthoseis is to generate realistic seismic data for training a deep learning network to identify features of interest in field-acquired seismic data.
Such training data should be plentiful, cover a diverse range of subsurface scenarios and provide quality training labels.

## Documentation

Read our documentation: https://sede-open.github.io/synthoseis/datagenerator.html

GeoCrawler merge (this fork): capabilities, what was and was not carried over,
and how to test — [docs/geocrawler-migration-status.md](docs/geocrawler-migration-status.md).
Public rock physics and AVA target control, decisions and open suggestions —
[docs/ava-recipes-public-rpm.md](docs/ava-recipes-public-rpm.md).
Changes of December 2026 (two-way time, physics fixes, new baseline): start with the
hand-off [docs/session-2026-12-30-handoff.md](docs/session-2026-12-30-handoff.md), then
[docs/new-baseline-validation.md](docs/new-baseline-validation.md).

## Installation

Install with [uv](https://docs.astral.sh/uv/) (recommended). Dependencies are declared in `pyproject.toml` / `uv.lock` — there is no `environment.yml`.

```bash
# Install uv if needed: https://docs.astral.sh/uv/getting-started/installation/
uv sync
```

For development (includes pytest):

```bash
uv sync --group dev
```

### Rust-backed MDIO (maturin / PyO3)

Preferred Python entry for Rust MDIO create / write / read (no `cargo` subprocess).
Requires a **Rust** toolchain and [maturin](https://www.maturin.rs/):

```bash
uv sync --group dev
maturin develop --manifest-path rust/synthoseis-py/Cargo.toml
uv run pytest tests/test_mdio_bindings.py -q
```

Details: [`rust/synthoseis-py/README.md`](rust/synthoseis-py/README.md). The `#8` Python
`mdio` open interop workflow remains available separately.

> **Python version:** Synthoseis requires **Python 3.12 or later** (`requires-python` in `pyproject.toml`).

## Resources

### Quick Start

Run a model with parameters provided in the example config file

```bash
uv sync
uv run python main.py --config config/example.json --num_runs 1 --run_id seismic_example
```

### Interactive Dashboard

Synthoseis ships with an interactive web dashboard that lets you configure and launch generation runs, monitor progress in real time, and explore outputs.

#### Prerequisites

- [uv](https://docs.astral.sh/uv/) — Python package/project manager  
- [Node.js](https://nodejs.org) (includes `npm`) — required for the web frontend

#### Start the dashboard

From the repository root run the single dev-launch script:

```bash
./scripts/dev.sh
```

This starts both services in parallel and shuts them both down cleanly on `Ctrl-C`:

| Service | URL |
|---------|-----|
| REST API (FastAPI / uvicorn) | http://localhost:8000 |
| Web app (Vite / React) | http://localhost:5173 |

On first run `dev.sh` will automatically install the webapp's Node dependencies if `webapp/node_modules` is not present.

#### What you can do in the dashboard

- **Design & Generate** (start page): inputs are grouped by the result they change. Each group
  has a live preview built from exactly those inputs: a small geometry model drawn with the run's
  seed, rock-physics trends and AVO, the production bandpass filter with a wedge model, and a
  pre-stack angle gather. Controls marked *Preview only* steer a preview and are never sent to
  the run. **Generate** builds the full model with the same inputs and seed.
- **Runs**: watch live logs; open a run's review page.
- **Results**: browse the outputs of a project folder. Selecting an output shows only the inputs
  and drawn values that produced it; pre-stack gathers have their own gather display.

Working on a remote machine (for example over SSH from Windows): forward port `5173` in VS Code's
**Ports** panel and open the forwarded address. Port `8000` does not need forwarding.

### Overview of workflow

Each step is computed from the inputs in its row and the result of the steps above it.
*Drawn* values are chosen at random within the input ranges for every run and recorded in the
run's `parameters.db`. Outputs are relative to the run folder
`<project_folder>/seismic__<MMDD_HHMM>_<run_id>/`.

```text
1 Geology ──> 2 Traps & fluids ──> 3 Rock properties (Vp, Vs, rho)
                                        │
                                        ▼
                         4 Zoeppritz reflectivity per angle
                                        │  + noise, bandpass, lateral filter
                     ┌──────────────────┴──────────────────┐
                     ▼                                     ▼
       5 Angle stacks (near / mid / far)      6 Pre-stack angle gathers (opt-in)
```

| Step | Inputs (config keys) | Drawn per run | Outputs |
| --- | --- | --- | --- |
| 1 Geology | `cube_shape`, `digi`, `infill_factor`, `initial_layer_stdev`, `thickness_min`/`max`, `seabed_min_depth`, `dip_factor_max`, `min`/`max_number_faults`, `sand_layer_thickness`, `sand_layer_fraction`, `include_salt`, `basin_floor_fans` | `initial_layer_stdev`, `number_layers`, `number_faults`, `fault_mode`, `seabed_min/mean/max`, `sand_layer_percent_a_posteriori` | `geology/geologic_age.zarr`, `geology/faulted_lithology.zarr`, `horizons/depth_maps.zarr` |
| 2 Traps & fluids | `closure_types`, `min_closure_voxels_simple`/`faulted`/`onlap`, `max_column_height` | fluid of each closure; `number_hc_closures`, `closure_voxel_count_*` | `closures/gas.zarr`, `oil.zarr`, `brine.zarr`, `hc_labels.zarr` |
| 3 Rock properties | `project` (rock-physics model), `partial_voxels`, `variable_shale_ng` | `layershiftsamples`, `RPshiftsamples` | `seismic/qc_volume_vp`/`vs`/`rho_*.zarr` (with `model_qc_volumes`) |
| 4 Reflectivity | `incident_angles` (plus 0° and 45° with `model_qc_volumes`), `zoeppritz_form` | – | `seismic/qc_volume_rfc_raw_<angle>_degrees_*.zarr` (with `model_qc_volumes`) |
| 5 Angle stacks | `incident_angles` (at least 3: near, mid, far), `signal_to_noise_ratio_db`, `bandwidth_low`, `bandwidth_high`, `bandwidth_ord` | `sn_db`, `bandpass_bandlimit_low`/`high`, `lateral_filter_size` | `seismic/seismicCubes_RFC_<angle>_degrees*.zarr` (bandlimited reflectivity), `seismicCubes_cumsum_<angle>_degrees*.zarr` (relative impedance), full stacks, augmented and RMO versions |
| 6 Pre-stack gathers | `angle_gathers` (`enabled`, `angle_min`, `angle_max`, `angle_step`); same filter and noise as step 5 | `angle_gather_angles` | `seismic/angle_gather_<stamp>.zarr`, dims `(angle, inline, crossline, time)` |

Notes:

- The bandpass is a zero-phase Butterworth filter. Each run draws its low-cut from
  `bandwidth_low` and its high-cut from `bandwidth_high`; there is no Ricker wavelet in the
  pipeline.
- Gathers hold bandlimited reflectivity with noise, one trace per angle. They are scaled by one
  factor for the whole gather (mean per-angle standard deviation 100), so amplitude versus angle is
  preserved. Size: angles × inlines × crosslines × samples × 4 bytes before compression.
- Enabling gathers draws no extra random numbers: all other outputs of a seeded run are unchanged.
- Each stack's noise mixes two noise fields with weights cos²θ / sin²θ of its angle, so nearby
  angles get similar noise. Runs made before 30 Dec 2026 used the angle in degrees in these
  functions (a bug from the original code). Set `legacy_noise_angle_weights: true` to reproduce
  them; only the noisy seismic volumes differ.
- The noise level is set from the reflectivity below the seabed. Runs made before 30 Dec 2026
  measured it from higher up, including the strong seabed reflection, and got more noise than
  configured (1.2–3.6 dB, model dependent); `legacy_noise_seabed: true` reproduces them.
- With `model_qc_volumes`, runs made before 30 Dec 2026 wrote the wrong angle under each stack
  file name (the 7/15/24 degree files held 0/7/15 degrees). Fixed; regenerate such data.
- **Seismic and labels are in two-way time** (since 30 Dec 2026). Geology and rock properties are
  built in depth (`digi` m per sample) and converted with the P-velocity; outputs have `digi` ms
  per sample. Where the average velocity exceeds 2000 m/s the deepest time samples lie below the
  model base (`seismic/model_bottom_twt_ms.zarr`). Everything that changed in default outputs,
  the `legacy_*` switches that reproduce older runs, and the validation:
  [docs/new-baseline-validation.md](docs/new-baseline-validation.md).
- The dashboard's geometry preview is a small cube drawn with the run's seed. It shows what the
  settings produce, but the full-size run is a different realization in detail.

### User parameters

An example user-parameter json format file is provided in the config folder, and is used to set parameters for generating a batch of training data.

| Key                        | Description                                                                                                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| project                    | Name of project. Used to select the rock property model associated with the project                                                                                                                     |
| project_folder             | Output directory for models                                                                                                                                                                             |
| work_folder                | Temporary folder used for storing intermediate data. Deleted on model completion                                                                                                                        |
| cube_shape                 | Number of samples in [X, Y, Z] for output data                                                                                                                                                          |
| incident_angles            | Central angles of the output seismic angle stacks; at least 3 (near, mid, far)                                                                                                                         |
| digi                       | Vertical sampling rate                                                                                                                                                                                  |
| infill_factor              | Initial oversampling multiplier in the Z direction. Due to memory contraints, this is only used to construct the initial, unfaulted horizons                                                            |
| initial_layer_stdev        | Standard deviation of the depth of initial horizon at the base of the model, random value is chosen between the provided [low, high] range                                                              |
| thickness_min              | Minimum thickness of layers (in samples)                                                                                                                                                                |
| thickness_max              | Maximum thickness of layers (in samples)                                                                                                                                                                |
| seabed_min_depth           | Random thickness layers are "deposited" on top of previous layers. When a horizon's minimum depth is below this value, this becomes the top-most horizon, usually the seabed                            |
| signal_to_noise_ratio_db   | Signal to noise ratio in decibels to control the noise level of the output seismic data. A random value is chosen from a (trimmed) triangular distribution from the provided [left, mode, right] values |
| bandwidth_low              | Bandpass low-cut value is chosen at random between the [low, high] values provided                                                                                                                      |
| bandwidth_high             | Bandpass high-cut value is chosen at random between the [low, high] values provided                                                                                                                     |
| bandwidth_ord              | Order of the slope used in the bandpass filter                                                                                                                                                          |
| dip_factor_max             | A scaling factor applied to the dip of each layer                                                                                                                                                       |
| min_number_faults          | Minimum number of faults in the model                                                                                                                                                                   |
| max_number_faults          | Maximum number of faults in the model                                                                                                                                                                   |
| pad_samples                | Additional padding in Z-direction to avoid edge effects, given in samples                                                                                                                               |
| max_column_height          | Maximum vertical height of column in a 3D closure                                                                                                                                                       |
| closure_types              | Used to enable specific closure types, from "simple" (4-way), "faulted" (3-way), or "onlap" (stratigraphic)                                                                                             |
| min_closure_voxels_simple  | Oil or gas filled simple closures with fewer voxels than this threshold will be filled with brine                                                                                                       |
| min_closure_voxels_faulted | As min_closure_voxels_simple but for faulted closures                                                                                                                                                   |
| min_closure_voxels_onlap   | As min_closure_voxels_simple but for stratigraphic closures                                                                                                                                             |
| sand_layer_thickness       | Average thickness of stacked sand layers a priori, given in number of layers                                                                                                                            |
| sand_layer_fraction        | Average percentage of sand layers in model a priori                                                                                                                                                     |
| extra_qc_plots             | Switch to turn on/off additional QC output png plots                                                                                                                                                    |
| verbose                    | Switch to turn on/off verbosity                                                                                                                                                                         |
| partial_voxels             | If true, calculate an average property inside voxels that span multiple layers                                                                                                                          |
| variable_shale_ng          | If true, enable net to gross to vary laterally in shale layers, otherwise use a net to gross of 0                                                                                                       |
| basin_floor_fans           | Switch to turn on/off basin floor fan-shaped features in layers                                                                                                                                         |
| include_channels           | Switch to turn on/off channels (deprecated, always false)                                                                                                                                               |
| include_salt               | Switch to turn on/off salt bodies                                                                                                                                                                       |
| write_to_hdf               | Write QC and additional volumes to HDF file                                                                                                                                                             |
| broadband_qc_volume        | Output a bandpassed seismic data with a low-cut of 2Hz and high-cut of 90Hz to simulate broadband seismic                                                                                               |
| model_qc_volumes           | Save QC volumes to disk                                                                                                                                                                                 |
| multiprocess_bp            | Use multiprocessing to speed up the bandpass operations                                                                                                                                                 |
| angle_gathers              | Opt-in pre-stack angle gathers: `{"enabled": true, "angle_min": 5, "angle_max": 45, "angle_step": 2}` (degrees, 0–60, at most 61 angles)                                                                 |
| legacy_noise_angle_weights | `true` reproduces stack noise from runs made before the degree/radian fix (default `false`)                                                                                                             |
| legacy_noise_seabed        | `true` reproduces the noise level of runs made before the seabed fix (more noise, 1.2–3.6 dB; default `false`)                                                                                      |
| legacy_depth_as_time       | `true` uses depth samples as time samples (no depth-to-time conversion) |
| legacy_water_shear         | `true` gives seawater a shear velocity of 1000 m/s |
| legacy_postcritical_real_part | `true` keeps only the real part of post-critical reflection coefficients |
| legacy_histogram_normalization | `true` histogram-equalises the `*_normalized` volumes (not amplitude preserving) |
| legacy_partial_voxel_lithology | `true` counts the first partial-voxel lithology contribution twice |
| legacy_augmentation_seabed | `true` places the augmentation seabed 4x too shallow |

### Rock properties

An example rock property model is provided in [rpm_example.py](rockphysics/rpm_example.py), and consists of trends as functions of depth for Vp, Vs and Rho for shales and fluid-filled sands.

To add a new rock property model, use the `rpm_example.py` as a template to create a similar python script containing the new depth trends for each fluid/facies combination, for example `rockphysics/new_rpm.py`. Create a new config.json file and replace the `project` value to `"new_rpm"`.

## Examples Gallery

Gallery images use version-pinned GitHub URLs so they display in the Agents
window's Markdown editor; viewing them requires an internet connection. The
same images are available locally in [`img/`](img/).

### Geologic Age

| Example 1 | Example 2 | Example 3 |
| --- | --- | --- |
| ![Geologic age example 1](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/geologic_age_01.png) | ![Geologic age example 2](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/geologic_age_02.png) | ![Geologic age example 3](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/geologic_age_03.png) |

### Basin Floor Fans

| Example 1 | Example 2 | Example 3 |
| --- | --- | --- |
| ![Basin floor fan example 1](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/fan_01.png) | ![Basin floor fan example 2](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/fan_02.png) | ![Basin floor fan example 3](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/fan_03.png) |

### Salt Bodies

Cross-section through example salt bodies, coloured by lithology, where shale=0, sand=1, salt=2

| Example 1 | Example 2 | Example 3 |
| --- | --- | --- |
| ![Salt body example 1](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/salt_01.png) | ![Salt body example 2](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/salt_02.png) | ![Salt body example 3](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/salt_03.png) |

### Faulting Styles

Faulting style is chosen from self branching, stair case, horst graben or relay ramp, as shown from left to right. Alternatively, faults can be entirely random (not shown).

| Self branching | Stair case | Horst graben | Relay ramp |
| --- | --- | --- | --- |
| ![Self-branching fault](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/fault_self_branching_01.png) | ![Stair-case faults](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/fault_stair_case_01.png) | ![Horst-graben faults](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/fault_horst_graben_01.png) | ![Relay-ramp faults](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/fault_relay_ramp_01.png) |

### Closures

Example closures, coloured by closure number

| Example 1 | Example 2 | Example 3 |
| --- | --- | --- |
| ![Closure example 1](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/closures_01.png) | ![Closure example 2](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/closures_02.png) | ![Closure example 3](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/closures_03.png) |

### Seismic Data

Cross-sections through the centre of some example models, showing the layered earth model coloured by facies on left, and fullstack RAI seismic data on the right.
Sand content for models is chosen using a Markov process, values a priori (input) and a posteriori (output) are shown in the facies plot.

| Example 1 | Example 2 | Example 3 |
| --- | --- | --- |
| ![Seismic example 1](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/seismic_01.png) | ![Seismic example 2](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/seismic_02.png) | ![Seismic example 3](https://raw.githubusercontent.com/caceychen/synthoseis/7e80f2afe2ac8cababfba6bd939d02eb38276c09/img/seismic_03.png) |

## Contributing

We welcome all kinds of contributions. The preferred way of submitting a contribution is to either make an issue on GitHub or by forking the project on GitHub and making a pull request.

## Citation

```
@article{doi:10.1190/INT-2021-0193.1,
author = {Tom P. Merrifield and Donald P. Griffith and S. Ahmad Zamanian and Stephane Gesbert and Satyakee Sen and Jorge De La Torre Guzman and R. David Potter and Henning Kuehl},
title = {Synthetic seismic data for training deep learning networks},
journal = {Interpretation},
volume = {10},
number = {3},
pages = {SE31-SE39},
year = {2022},
doi = {10.1190/INT-2021-0193.1},
```
