# Synthoseis Web Visualization Dashboard

A React 18 web application (Blueprint UI, Plotly, zarrita) for configuring, previewing, launching and
reviewing [Synthoseis](../README.md) runs, and for interactively slicing their 3-D output volumes.
It talks to the FastAPI backend in `api/` (contract for the review features:
[`docs/dashboard-review-api.md`](../docs/dashboard-review-api.md)).

## Pages

| Route | Page | What it shows |
|-------|------|---------------|
| `#/` | Design & Generate | Inputs grouped by result (geology, traps, rock properties, angle stacks, pre-stack gathers), each with a live preview from exactly those inputs (`/api/preview/*`; geometry is a background job with the run's seed); per-field validation; one **Generate** button submits the same config and seed. `#/launch` and `#/preview` open this page too |
| `#/results` | Results | Runs found in a project folder (manifest) → slice viewer; the Parameters tab lists only the inputs and drawn values behind the selected output; gathers get a gather display |
| `#/runs` | Runs | Status badges, exit codes, failed-run error line + log tail, Review link, pick two runs to compare |
| `#/runs/:id/review` | Run review | Status/error banner, seed + source, key and realised parameters, QC plots, arrays, slice explorer |
| `#/compare?a=&b=` | Compare | Parameter diff (changed only / all), realised diff, the same slice from both runs with a shared colour range |
| `#/runs/:id/logs` | Logs | Live SSE log stream |

The slice explorer (viewer and review page) has unit-labelled axes, `seismics` as the default colormap
(symmetric range for seismic amplitudes, min–max otherwise; overridable), outline overlays for
closure/fault/label volumes, **Export PNG**, **Parameters JSON** download, and click-to-inspect
(`/api/runs/{id}/inspect`; values the run did not write are listed as unavailable, never guessed).

Development against a non-default API port: `SYNTHOSEIS_API_URL=http://127.0.0.1:8100 npm run dev`.

---

## Architecture

```
webapp/
  index.html              – root HTML; applies bp5-dark to <body>
  vite.config.ts          – Vite build config; base: "./"
  package.json            – npm deps and build scripts
  tsconfig.json           – TypeScript config (ES2020, bundler resolution)
  src/
    config.ts             – MANIFEST_URL, ZARR_BASE_URL constants
    types/manifest.ts     – VolumeInfo, ManifestEntry TypeScript interfaces
    main.tsx              – ReactDOM.createRoot mount
    App.tsx               – hash-based router (see Pages)
    api/client.ts         – typed fetch wrappers; ApiError carries status + per-field `fields`
    types/review.ts       – review/preview/validation API types
    hooks/
      useManifest.ts      – fetch + parse manifest.json
      zarrSlice.ts        – zarrita open.v3(FetchStore) slice loader + shared LRU cache, useSliceAt/useSlices
      useZarrSlice.ts     – slice of a store inside a run folder (wraps useSliceAt)
      useDebounced.ts     – debounced value / debounced request hooks
    components/
      ProjectDashboard.tsx – card grid of all runs
      RunCard.tsx          – single run summary card
      RunViewer.tsx        – manifest run → SliceExplorer + MetadataPanel
      SliceExplorer.tsx    – volume/colormap/range/overlay controls, export, click-to-inspect
      SliceViewer.tsx      – loads a slice (+ overlays) and renders SliceHeatmap
      SliceHeatmap.tsx     – Plotly heatmap with unit axes, overlays, marker, click → voxel
      InspectPanel.tsx     – values at a voxel (/inspect)
      RunReview.tsx        – one-page run review (/summary)
      RunCompare.tsx       – two-run comparison (/compare)
      RunsPanel.tsx        – run table with status/errors
      DesignPanel.tsx      – Design & Generate page (inputs per result, live previews, Generate)
      resultInputs.ts      – which config inputs / drawn values produce which result (shared table)
      volumeParameters.ts  – parameters behind one output volume (uses resultInputs)
      GeometryPreview.tsx  – geometry preview job (auto-run from the design inputs)
      PhysicsPreview.tsx   – RPM trend and AVO charts
      WedgePreview.tsx     – wedge chart
      SeismicCharts.tsx    – bandpass filter and angle gather charts
      GatherViewer.tsx     – gather display for 4-D angle gather stores
      VolumeSelector.tsx   – Blueprint Select2 grouped by subdir
      ColormapSelector.tsx – colormap picker (default `seismics`) with a Reverse toggle
      MetadataPanel.tsx    – parameters used by the selected volume + Volumes metadata tabs
```

---

## Prerequisites

- **Node.js ≥ 20** (tested with v25) and **npm ≥ 10**
- **Python 3.11** with the synthoseis virtual environment activated

---

## Step 1 — Run the Pipeline

Generate zarr v3 outputs with synthoseis:

```bash
# From the repository root
source .venv/bin/activate
python main.py --config config/example.json --num_runs 1 --run_id seismic_example
```

This writes run outputs under `<project_folder>/seismic__<datestamp>_seismic_example/`.

---

## Step 2 — Generate `manifest.json`

Scan the project folder for completed runs and write a `manifest.json` at its root:

```bash
python scripts/generate_manifest.py \
  --project-folder /path/to/synthoseis_example

# To regenerate an existing manifest:
python scripts/generate_manifest.py \
  --project-folder /path/to/synthoseis_example \
  --overwrite
```

**What the script does:**
- Matches subdirectories named `seismic__<datestamp>_<run_id>/`
- For each run, scans `seismic/`, `geology/`, `horizons/`, `closures/` and root-level QC stores (`*.zarr`)
- Opens each store with `zarr.open_consolidated(path, zarr_format=3)` + `xr.open_zarr(path)` to extract variable name, shape, dtype, dims, chunks, compressor, and attrs
- Reads `parameters.db` (SQLite, table `model_parameters`: the pipeline's one-row table, or key/value rows) for the run's drawn and measured parameters
- Reads the run config and seed stamped into the stores' attributes (`config`, `seed`)
- Writes `manifest.json` as a JSON array of run entries
- Missing `parameters.db` → `parameters: {}` (warning logged, no crash)
- Corrupted/unreadable zarr stores are skipped with a warning

### Manifest schema example

```json
[
  {
    "run_id": "seismic_example",
    "folder": "seismic__20260517_seismic_example",
    "datestamp": "20260517",
    "cube_shape": [300, 300, 1250],
    "volumes": [
      {
        "name": "seismicCubes_RFC_7_degrees_20260517",
        "store_path": "seismic/seismicCubes_RFC_7_degrees_20260517.zarr",
        "variable": "amplitude",
        "group": "Seismic",
        "shape": [300, 300, 1250],
        "dtype": "float32",
        "dims": ["inline", "crossline", "time"],
        "chunks": [1, 300, 128],
        "compressor": "blosc:zstd:5:bitshuffle",
        "attrs": {"angle_deg": 7, "sample_rate_ms": 4}
      }
    ],
    "parameters": {
      "cube_shape": "[300, 300, 1250]",
      "incident_angles": "[7, 15, 24]"
    }
  }
]
```

---

## Step 3 — Build the Webapp

```bash
cd webapp
npm install
npm run build        # TypeScript check + Vite production build → dist/
```

---

## Step 4 — Serve the App

Copy (or symlink) `manifest.json` and the run folder(s) into `dist/`, then serve:

```bash
# Simple: copy manifest and run data into dist/
cp /path/to/synthoseis_example/manifest.json webapp/dist/
cp -r /path/to/synthoseis_example/seismic__*/  webapp/dist/

# Serve
python -m http.server 5173 --directory webapp/dist
```

Open **http://localhost:5173** in Chrome 120+ or Firefox 120+.

> **No backend required.** The webapp reads `manifest.json` and fetches zarr chunk files
> directly via HTTP range requests. Any static file server (nginx, Caddy, GitHub Pages, etc.) works.

---

## Configuration

Edit `src/config.ts` to change the manifest or base URL (e.g. for CDN deployment):

```ts
export const MANIFEST_URL = "./manifest.json";
export const ZARR_BASE_URL = "./";
```

---

## Colormaps

The default colormap for every volume group is `seismics`. It can be changed
at any time via the colormap selector (choices: `RdBu`, `seismics`, `Gray`,
`Viridis`, `Magma`), with an optional **Reverse** toggle. The choice is
persisted in `localStorage`.

---

## Slice Types

| Tab          | Axis fixed | Resulting shape              |
|--------------|------------|------------------------------|
| Inline       | inline     | `[crossline, time]`          |
| Crossline    | crossline  | `[inline, time]`             |
| Timeslice    | time       | `[inline, crossline]`        |
| Horizon slice| horizon    | `[inline, crossline]`        |

> The third tab is labelled **"Horizon slice"** when `VolumeInfo.dims[2] === "horizon"`
> (i.e. for `horizons/depth_maps.zarr`), otherwise **"Timeslice"**.

**Crossline debounce:** the crossline slider only fires on `mouseUp` / `touchEnd`
to avoid flooding the HTTP server with chunk requests mid-drag. A `Spinner` is
shown while the slice is loading.

---

## Blosc Bitshuffle — WASM Codec Note

The synthoseis pipeline writes zarr v3 stores compressed with
`BloscCodec(cname="zstd", clevel=5, shuffle=BloscShuffle.bitshuffle)`.
zarrita.js decodes chunks via `@zarrita/codecs` (numcodecs-wasm ≥ 0.3),
which supports Blosc + bitshuffle.

**If you encounter a WASM decode error in the browser console** (e.g.
`UnknownCodecError: blosc` or a bitshuffle-specific failure), apply this
one-line fallback in `datagenerator/output_writer.py`:

```python
# Change bitshuffle → shuffle (byte-level, wider WASM support):
_DEFAULT_COMPRESSOR = BloscCodec(
    cname="zstd",
    clevel=5,
    shuffle=BloscShuffle.shuffle,   # was: BloscShuffle.bitshuffle
)
```

Then re-run the pipeline and regenerate `manifest.json`. Byte-level shuffle
still provides good compression ratios for float32 seismic data (≈ 2–3×).

---

## Development

```bash
cd webapp
npm install
npm run dev          # Vite dev server with HMR on http://localhost:5173
```

Place a `manifest.json` in `webapp/` (or point `MANIFEST_URL` to an external URL)
and the run data accessible from the dev server root.

---

## Testing the Python Manifest Generator

```bash
source .venv/bin/activate
pytest tests/test_generate_manifest.py -v
```

All tests use real zarr v3 fixtures via `datagenerator.output_writer.write_volume_to_zarr`.

---

## Browser Support

Chrome 120+, Firefox 120+. Slices use Plotly's standard `heatmap` trace (no WebGL needed): `heatmapgl`
drew its axes in WebGL (y tick labels disappeared with a reversed axis), had no SVG layer for overlays
and click events, and is removed in Plotly 3.
