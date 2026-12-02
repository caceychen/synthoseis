# Recipes

A recipe is a short YAML file that describes *what kind* of synthetic model
you want, without editing a full config. It is resolved onto a reference
config (`reference_rpm`), the plan is printed, and after confirmation the
normal pipeline runs on the resolved config. Recipes are optional: `main.py -c`
is unchanged.

Ported from geocrawler-datagenerator (recipe entry point by Cacey Chen); the
WATM/EGOM reference configs there do not exist in synthoseis, so the only
reference here is `example` (`config/example.json`).

## Minimal recipe

```yaml
reference_rpm: example
seed: 42
cube_shape: [100, 100, 600]
angles:
  count: 3
  increment: 9
  start: 9
noise: medium
```

## Run a recipe

```bash
# Plan only
uv run python main.py --recipe recipes/small_example.yaml --preview_only

# Show plan, then confirm
uv run python main.py --recipe recipes/small_example.yaml

# Skip confirmation (CI / batch); -s overrides the recipe seed
uv run python main.py --recipe recipes/small_example.yaml --yes -n 3 -s 7
```

## Fields

| Field | Meaning |
|---|---|
| `reference_rpm` | Base config: `example` → `config/example.json`. |
| `seed` | Seed passed to the run (`-s` on the command line wins). Not written into the config. |
| `cube_shape` | `[inline, crossline, samples]`. |
| `angles` | List (`[7, 15, 24]`), `{explicit: [...]}` or `{count, increment, start}`. At least 3 (near/mid/far). |
| `noise` | `low` (S/N 10-15-20 dB), `medium` (5-7-9, default), `high` (2-3-5), or `{signal_to_noise_ratio_db: [low, mode, high]}`. |
| `overrides` | Any config keys, deep-merged last. Changes and unknown keys are listed as warnings in the plan. |
| `fluid_distribution`, `avo_distribution` | Accepted for compatibility with geocrawler recipes but **not applied** (synthoseis draws closure fluids uniformly and has no AVA target control yet); the plan shows a warning. |
| `preview_mode` | `quick` only; `geometry` falls back to `quick` with a warning. |

The schema is `datagenerator/recipe/schema.py`. The runtime estimate scales a
measured run (`config/benchmarks/runtime_baseline.json`) linearly with angles
and voxels; treat it as a rough guide.

## Shipped recipes

| File | Cube | Angles |
|---|---|---|
| `small_example.yaml` | 100 × 100 × 600 | 9, 18, 27 |
| `medium_example.yaml` | 150 × 150 × 1000 | 7 … 35 step 4 (8) |
| `large_example_46angle.yaml` | 300 × 300 × 1259 | 5 … 50 (46) |
