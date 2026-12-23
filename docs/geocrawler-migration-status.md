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
| Dashboard | Configure (inline validation), launch, live logs, slice viewer, run review / compare, physics + geometry previews |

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
.venv/bin/python -m pytest -q -m slow           # end-to-end runs
npm --prefix webapp test && npm --prefix webapp run build
./scripts/dev.sh                                # manual dashboard check
cd rust && PYO3_PYTHON=../.venv/bin/python cargo +1.85.0 test --workspace
```

Rust needs ≥ 1.85 (the system 1.76 cannot build current dependencies) and
`PYO3_PYTHON` pointing at Python ≥ 3.7. Known Rust failure:
`zoeppritz_fix::legacy_zoeppritz_reproduces_master_33a3a93` (also fails on
the base branch; uncommitted `Cargo.lock`).

## Open decisions

- Port the remaining GeoCrawler pieces privately (plugin repo) or not at all.
- Whether to port GeoCrawler changes to the Rust engine.
- The ranked fixes in [ava-recipes-public-rpm.md](ava-recipes-public-rpm.md#specialist-review-suggested-improvements-not-implemented).
