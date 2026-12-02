# CLI reference

## `main.py`

Entry point for building synthetic models from the command line.

```
uv run python main.py [OPTIONS]
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--config` | path | required unless `--recipe` | JSON config file. |
| `--num_runs` | int | `1` | Number of independent models to generate. |
| `--run_id` | str | `None` | Label appended to the output directory name. Aliases `-r` and `--r` (kept so `--r` is not ambiguous with `--recipe`). |
| `--test_mode` | int | `None` | Shrink the cube to N × N (must be ≥ 50). |
| `--seed` | int | `None` | Fix the random seed for reproducibility. With `--recipe`, overrides the recipe's `seed`. |
| `--recipe` | path | `None` | Recipe YAML (see `recipes/README.md`) instead of `--config`: resolved onto its reference config, plan printed, then built after confirmation. Cannot be combined with `--config`. |
| `--preview_only` | flag | off | With `--recipe`: print the plan and exit. |
| `--yes` | flag | off | With `--recipe`: do not ask for confirmation (also `SYNTHOSEIS_ASSUME_YES=1`; non-interactive stdin never asks). |

Without `--recipe` the three recipe flags are rejected and the command behaves
exactly as before.

---

## `api/server.py`

Uvicorn entry point for the REST API.

```
uv run python -m api.server [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dev` | `false` | Enable uvicorn auto-reload. |
| `--host` | `0.0.0.0` | Bind address. |
| `--port` | `8000` | Bind port. |

:::{note}
Always start with the default `workers=1`. Multi-worker mode breaks the
in-memory process registry used for log streaming and run cancellation.
:::

---

## `scripts/dev.sh`

Start the API and webapp together.

```
./scripts/dev.sh
```

No flags. Press `Ctrl-C` to stop both services.

---

## `scripts/generate_manifest.py`

Scan a project folder and write `manifest.json`.

```
uv run python scripts/generate_manifest.py <project_folder> [--overwrite]
```

| Argument | Description |
|----------|-------------|
| `project_folder` | Root output directory to scan. |
| `--overwrite` | Regenerate `manifest.json` even if it already exists. |
