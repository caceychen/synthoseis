# GeoCrawler migration status and capabilities

Source: `geocrawler-datagenerator` branch `fork/refactormodel` (842de0f).
Target: this repo, branch `feat/public-rpm-ava-recipes` (built on
`feat/merge-geocrawler-all`). Details of the rock-physics / AVA work, its
decisions and the open suggestions: [ava-recipes-public-rpm.md](ava-recipes-public-rpm.md).

## What Synthoseis can do now

Two separate engines. The dashboard and every GeoCrawler change use the
**Python** pipeline; the **Rust** engine (`rust/`) is an independent rewrite
with none of the GeoCrawler changes.

| Area | Python pipeline (`main.py`, dashboard) |
|---|---|
| Geology | Horizons, onlaps, fans, salt, faults (5 styles; `fault_count_from_config`), lithology, age |
| Traps | 4-way, faulted, onlap closures; random oil/gas/brine fill |
| Rock physics | `example`, `tagilsk` depth trends; **`physical`** (Athy, soft or stiff sand, Batzle-Wang, Gassmann; options: mudrock shale Vs, column effective pressure, oil bubble point; public, defaults = Rust model) |
| AVA | Measured labels + Shuey A/B (`ava_labels`); **target control** (`ava_control`): legacy or textbook classes, fluid-consistent recipes, certified and observed targets; all five classes with the textbook scheme |
| Zoeppritz | Textbook (default) or legacy (`zoeppritz_form`); default seismic output changed, see `docs/zoeppritz-fix.md` |
| Seismic | Zoeppritz angle stacks, noise, bandpass, augmentation, angle gathers |
| Entry points | `main.py -c config`, `main.py --recipe recipe.yaml`, wedge model (`datagenerator/wedge.py`) |
| Outputs | Zarr volumes with seed/config provenance |
| Dashboard | One Design & Generate page (inputs grouped by result, live previews, Generate with the same seed), live logs, Results viewer showing the inputs and drawn values behind each output, run review / compare |
| Pre-stack gathers | Opt-in `angle_gathers` (`seismic/angle_gather_<stamp>.zarr`), same elastic model, noise and filter as the stacks |

The Rust engine does its own pipeline (incl. time axis, partial voxels,
physical rock physics, multi-worker, MDIO output) via
`cargo run -p synthoseis -- run ...`; see `rust/README.md`.

## Carried over from GeoCrawler

| Item | Where |
|---|---|
| Small-cube guards, NumPy 2 fixes, vectorised loops | `Horizons`, `Faults`, `Closures` |
| Closure crash with no closing layer | `Closures.py` |
| `fault_count_from_config` | `Parameters.py` |
| Seed / run provenance in outputs, `seed_global_numpy_rng` | `output_writer.py`, `main.py` |
| No `os.system` shell-outs | `_fsutil.py` |
| AVA labels, intercept/gradient, recipes | `datagenerator/ava.py`, `ava_metrics.py` |
| Recipe entry point (`--recipe`) | `datagenerator/recipe/` |
| Wedge AVO model | `datagenerator/wedge.py` |
| Panel UI ideas (previews, review) | React dashboard + `api/previews/` |
| AVA recipes driving rock properties | `ava.py` + `rockphysics/rpm_physical.py` (public physics, recalibrated) |

## Not carried over

| Item | Reason / status |
|---|---|
| Basin RPMs and configs (WATM, EGOM, ~20 more) | Likely proprietary; this fork is public. Replaced by the public `physical` model |
| AvaEda pre-calibration (`avaeda_fwd_model.py`) | Depends on basin RPMs; `main.py` uses fixed RPM factors |
| `array_store`, `builder`, `scenario`, `filelock` | GeoCrawler-internal infrastructure |
| Panel `app/` | Replaced by the React dashboard |
| Some AVA classes on some set-ups | e.g. I with the legacy scheme; see the coverage table in the AVA doc |
| Any GeoCrawler change in the Rust engine | Not started |

## How to test

```bash
.venv/bin/python -m pytest -q -m "not slow"     # Python fast suite
.venv/bin/python -m pytest -q -m slow           # end-to-end runs (dashboard, reproducibility, AVA)
npm --prefix webapp test && npm --prefix webapp run build
cd rust && PYO3_PYTHON=$PWD/../.venv/bin/python cargo +1.85.0 test --workspace
```

Rust needs ≥ 1.85 (the system cargo 1.76 cannot parse current crates; this
also makes `tests/test_mdio_rust_interop.py` fail unless run with
`RUSTUP_TOOLCHAIN=1.85.0`) and `PYO3_PYTHON` pointing at Python ≥ 3.7.

Rust MDIO bindings (`tests/test_mdio_bindings.py` skips until built):

```bash
uv pip install --python .venv/bin/python "maturin>=1.7,<2.0"
RUSTUP_TOOLCHAIN=1.85.0 PYO3_PYTHON=$PWD/.venv/bin/python VIRTUAL_ENV=$PWD/.venv \
  PATH=$PWD/.venv/bin:$PATH maturin develop --release --manifest-path rust/synthoseis-py/Cargo.toml
```

Live dashboard on a shared host (the API has no authentication; keep it on
localhost and off ports already in use):

```bash
.venv/bin/python -m api.server --host 127.0.0.1 --port 8110 &
SYNTHOSEIS_API_URL=http://127.0.0.1:8110 webapp/node_modules/.bin/vite --host 127.0.0.1 --port 5190 --strictPort
```

### Results (2026-12-23, branch `feat/public-rpm-ava-recipes`)

| Check | Result |
|---|---|
| Python fast suite (clean worktree) | all pass |
| Slow end-to-end (recipes, AVA labels, reproducibility, dashboard) | all pass |
| Webapp tests + build | all pass (large-chunk warning only) |
| Rust MDIO bindings (maturin) + interop | pass (bindings built with Rust 1.85) |
| Rust workspace | pass except `zoeppritz_fix::legacy_zoeppritz_reproduces_master_33a3a93` (golden hash; also fails on the base; `rust/Cargo.lock` not committed) |
| Live dashboard: models list, submit `physical` + `ava_control` run, poll to COMPLETE, manifest | pass; the manifest now lists the 17 `ava/` volumes (group "AVA"; was missing) |

Found during the live check:

- `config/example.json` could not be submitted to the API as is:
  `sand_on_sand_closures` (read by no code) was removed; `angle_gathers` is
  now part of the API schema, so the file validates.
- The dashboard manifest skipped `<run>/ava/`; fixed (`scripts/generate_manifest.py`,
  `tests/test_manifest_ava.py`).

## Known issues

- Fixed (30 Dec 2026): angle-stack noise mixing passed incident angles in
  degrees to the radian `math.cos`/`sin` (`Seismic.add_weighted_noise`, since
  the 2023 initial commit). Stacks and gathers now use
  `Seismic.hilterman_noise_weights` (radians, = the Rust default);
  `legacy_noise_angle_weights: true` reproduces earlier runs byte for byte.
  See [session-2026-12-30-handoff.md](session-2026-12-30-handoff.md).
- Fixed (30 Dec 2026): the noise level was measured from about 0.21 x the
  seabed sample (included the seabed reflection; noise about 1.5x too strong).
  `legacy_noise_seabed: true` reproduces it.
- Fixed (30 Dec 2026): with `model_qc_volumes`, angle-stack files held the wrong
  angle (the files named 7/15/24 degrees held 0/7/15), full stacks included the
  QC angles and RMO zeroed two channels.
- Open physics issues (depth vs time axis, water shear velocity, post-critical
  phase, histogram-normalised amplitudes, partial-voxel lithology): see
  [session-2026-12-30-handoff.md](session-2026-12-30-handoff.md#3a-review-rock-physics-and-code).
- Rust golden `zoeppritz_fix::legacy_zoeppritz_reproduces_master_33a3a93`
  fails (also on the base; `rust/Cargo.lock` not committed).

## Open decisions

- Port the remaining GeoCrawler pieces privately (plugin repo) or not at all.
- Whether to port GeoCrawler changes to the Rust engine.
- The ranked fixes in [ava-recipes-public-rpm.md](ava-recipes-public-rpm.md#specialist-review-suggested-improvements-not-implemented).
