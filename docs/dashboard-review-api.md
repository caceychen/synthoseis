# Dashboard review API (backend contract)

Backend for the review-friendly dashboard (ADR 0001: React + FastAPI is the single dashboard).
Everything here is plain JSON over HTTP; plotting, PNG export and slice rendering happen in the
browser. Base URL `http://localhost:8000`. The pre-existing run/manifest/zarr endpoints are
documented in [`docs/source/reference/api-endpoints.md`](source/reference/api-endpoints.md).

## Conventions

**Validation errors (422).** Every `422` has the standard FastAPI `detail` list **and** a
`fields` map from the dotted request path to a message, ready for inline form errors:

```json
{
  "detail": [{"loc": ["body", "max_number_faults"], "msg": "...", "type": "value_error"}],
  "fields": {"max_number_faults": "max_number_faults (2) must be >= min_number_faults (5)"}
}
```

`body`/`query` prefixes are dropped; list elements use their index
(`cube_shape.2`, `geometry.seabed_min_depth.1`); errors that belong to no field are under `"_"`.

**Units.** depth `m` (RPM trends), time `ms`, velocities `m/s`, density `g/cc`, angles degrees.

**Never a silent fallback.** Things a run did not write are listed under `unavailable` with a reason;
background jobs end in an explicit `failed` / `timeout` / `cancelled` status with a message.

## Contract summary

| # | Method & path | Request | Response |
|---|---|---|---|
| 1a | `POST /api/preview/rpm-trends` | JSON `{rpm="example", z_min=0, z_max=5000, z_step=50}` | `{rpm, depth_m[], curves{shale,brine_sand,oil_sand,gas_sand}{vp[],vs[],rho[]}, units}` |
| 1b | `POST /api/preview/avo` | `{rpm, depth_m=2000, incident_angles=[7,15,24], include_reference_classes=true}` | `{rpm, depth_m, incident_angles, points[{label, kind, intercept, gradient, upper, lower, rpp[{angle_deg,rpp}], fluid? \| avo_class?}], axes, units}` |
| 1c | `POST /api/preview/wavelet` | `{peak_hz=30, digi=4}` | `{kind, peak_hz, digi_ms, time_ms[], amplitude[], spectrum{frequency_hz[],amplitude[]}, units}` (not used by the dashboard: the pipeline has no Ricker wavelet) |
| 1d | `POST /api/preview/wedge` | `{rpm="example"\|null, depth_m, fluid="gas", incident_angles, min_thickness_ms=0, max_thickness_ms=60, n_traces=100, n_samples=250, reservoir_top_sample=100, digi=4, wavelet_hz=30, layers?, bandwidth_low?, bandwidth_high?, bandwidth_ord?}` | `{angles_deg[], time_ms[], thickness_ms[], synthetics[angle][trace][sample], rc_top[angle], rc_base[angle], wavelet{time_ms[],amplitude[],kind,...}, layers, layer_source, axes, units}` |
| 1e | `POST /api/preview/bandpass` | `{bandwidth_low=[3,6], bandwidth_high=[20,35], bandwidth_ord=4, digi=4}` | `{order, digi_ms, nyquist_hz, cases{widest,typical,narrowest}{low_hz, high_hz, time_ms[], amplitude[], frequency_hz[], gain[]}, description}` |
| 1f | `POST /api/preview/gather` | `{rpm, depth_m=2000, fluid="gas", thickness_ms=20, angle_min=5, angle_max=45, angle_step=2, bandwidth_low, bandwidth_high, bandwidth_ord, digi}` | `{angles_deg[], time_ms[], traces[angle][sample], rc_top[], rc_base[], thickness_ms, reservoir_top_ms, layers, layer_source}` |
| 2a | `POST /api/preview/geometry` → **202** | `{geometry{...}?, seed?, include_faults=true, grid_size=50, n_samples=500, timeout_s=180}` | job record (below) |
| 2b | `GET /api/preview/geometry/{job_id}` | – | job record; `result` present when `status=="complete"` |
| 2c | `DELETE /api/preview/geometry/{job_id}` | – | job record (cancel; idempotent) |
| 3a | `POST /api/config/validate` | raw config object (partial OK) | `{valid, errors{field:msg}, warnings{field:msg}}` (always 200) |
| 3b | `GET /api/config/ranges` | – | `{field: {min,max} \| {items:[{min,max}]} ...}` |
| 3c | `POST /api/runs` (existing) | `SimulationConfig` (+ optional `seed`) | `{run_id, status, seed, warnings}`; 422 + `fields` on range/cross-field errors |
| 4 | `GET /api/runs/{run_id}/summary` | – | one-page run review (below) |
| 5 | `GET /api/compare?run_a=&run_b=[&array=&axis=&index=]` | query | `{run_a, run_b, parameter_diff, realised_diff, arrays[], slice}` |
| 6 | `GET /api/runs/{run_id}/export/parameters` | – | JSON file download (`Content-Disposition: attachment`) |
| 7 | `GET /api/runs/{run_id}/inspect?i=&j=&k=` | query | `{index, axes, values{prop:{value,unit,description,array}}, unavailable[{property,reason}]}` |
| 8 | `GET /api/runs/{run_id}` (existing, extended) | – | run row + `exit_code`, `error_tail`, `log_path` |

Status codes: `200`, `202` (job accepted), `403` (`/api/zarr` path outside the run folders),
`404` (unknown run/job, or run has no output), `409` (`run_id` already used; cancel of a run that is not live),
`422` (validation), `429` (preview queue full). See [Security](#security-and-network-exposure).

---

## 1. Physics previews (synchronous, ~10–100 ms; first AVO/wedge call after server start ~2 s for numba)

RPM names come from `rockphysics.select_rpm` (currently `example`, `tagilsk`). Rock-physics trends
are the same classes a real run uses; reflectivity is the pipeline's own Zoeppritz kernel
(`datagenerator.zoeppritz_kernel`).

* **rpm-trends** – limits: `z_max <= 20000`, at most 5000 depth samples (422 on `z_step`).
* **avo** – `points` has three `kind:"rpm_fluid"` entries (brine/oil/gas sand under shale at `depth_m`)
  and, if requested, five `kind:"reference_class"` entries (`avo_class` I, IIp, II, III, IV; preset
  elastic contrasts carried over from geocrawler). `intercept`/`gradient` are the analytic Shuey
  terms `A`, `B` (`Rpp ≈ A + B sin²θ`); `rpp` is the exact Zoeppritz reflectivity at each angle.
  Deviation from geocrawler: its gradient dropped a factor 2 on the ΔVs term; this uses the correct
  Aki–Richards form (checked against Zoeppritz in the tests).
* **wavelet** – zero-phase Ricker, odd length centred on t = 0, plus normalised amplitude spectrum.
* **wedge** – reservoir between two shales. Layer properties come from the RPM at `depth_m`
  (shale / `fluid` sand / shale) or from `layers` (`{upper_shale,reservoir,lower_shale}` each
  `{vp,vs,rho}`; set `rpm:null`). Thickness runs linearly from `min_thickness_ms` to
  `max_thickness_ms` across `n_traces`; where it is 0 the single interface is upper→lower shale.
  The reflection of an interface between samples *k-1* and *k* is placed on sample *k*, then
  filtered with the pipeline bandpass at the middle of `bandwidth_low` / `bandwidth_high` when all
  three bandwidth fields are given, else convolved with a Ricker of `wavelet_hz`. Limit: `angles × n_traces × n_samples ≤ 400 000` (422 on `n_traces`);
  the wedge must fit in `n_samples` (422 on `reservoir_top_sample`).

* **bandpass** – the pipeline's zero-phase Butterworth bandpass (`Seismic.apply_bandlimits`): impulse
  response (normalised to 1 at t = 0) and gain for the widest (`low[0]`, `high[1]`), typical (middle of
  both ranges) and narrowest (`low[1]`, `high[0]`) cuts. Every run's filter lies between widest and
  narrowest. 422 on `bandwidth_high` when a cut is at or above Nyquist.
* **gather** – shale / `fluid` sand of `thickness_ms` / shale at `depth_m`, one trace per angle from
  `angle_min` to `angle_max` (same limits as the run's `angle_gathers`), typical bandpass, no noise.

## 2. Geometry preview (background job)

Runs the **real** `Parameters → build_unfaulted_depth_maps → create_facies_array → Geomodel →
Faults` chain on a small square cube and returns one inline section, as ADR 0001 requires:
*background job, timeout, explicit failure, no silent fallback*.

Request fields (all optional):

* `geometry` – any of `digi, infill_factor, thickness_min, thickness_max, initial_layer_stdev[2],
  seabed_min_depth[2], dip_factor_max, min_number_faults, max_number_faults, sand_layer_thickness,
  sand_layer_fraction{min,max}`; omitted keys use the `config/example.json` values. Range and
  ordering checks are the same as `/api/config/validate` (errors on `geometry.<field>`).
* `seed` (0 ≤ seed < 2³¹) – random if omitted; always echoed in `meta.seed`. Same seed ⇒ same section.
* `include_faults` (default true). With `false` the horizons are shown unfaulted (identity displacement).
* `grid_size` 30–100 (inline = crossline; **square on purpose**, `Faults.xyz_dis` breaks otherwise), default 50.
* `n_samples` 300–1000, default 500. See *Known limitation* below before going under 500.
* `timeout_s` 1–900, default 180. Clock starts when the worker starts, not while queued.

Salt, channels and basin-floor fans are off in the preview (they write QC figures and are far
slower); the preview covers horizons, faults and facies.

**Job record** (`POST` response, `GET`, `DELETE`):

```json
{
  "job_id": "3f9a1c0b2d44", "kind": "geometry_preview",
  "status": "queued | running | complete | failed | timeout | cancelled",
  "message": null, "timeout_s": 180.0,
  "created_at": 1764645000.1, "started_at": 1764645000.2, "ended_at": null, "elapsed_s": 3.4,
  "exit_code": null, "log_tail": null,
  "meta": {"seed": 1, "include_faults": true, "grid_size": 30, "n_samples": 500}
}
```

* `message` explains `failed` (`"Worker exited with code 1: IndexError: ..."`), `timeout`
  (`"Job exceeded its 180s timeout and was killed. ..."`) and `cancelled`.
* `log_tail` (last 40 lines / 4000 chars of worker output) is set for `failed` and `timeout`.
* `GET` adds `result` when `status == "complete"`:

```json
{
  "seed": 1, "include_faults": true, "digi_ms": 4.0, "infill_factor": 10,
  "grid": {"n_inline": 30, "n_crossline": 30, "n_time": 500},
  "section": {
    "fixed_axis": "crossline", "fixed_index": 15, "x_axis": "inline", "x": [0, 1, "..."],
    "horizons_ms": [[/* per inline, horizon 0 (shallowest) */], "... one list per horizon ..."],
    "layer_facies": [-1, 1, 1, 0, "..."],
    "faults": {"inline": [..], "time_ms": [..], "clipped_to_geology": true, "max_points": 4000}
  },
  "summary": {"n_horizons": 81, "n_faults": 2, "fault_mode": "random", "n_onlap_episodes": 4,
              "fault_voxels_in_cube": 1530, "fault_points_in_section": 104,
              "sand_fraction_target": 0.114, "elapsed_s": 7.6},
  "warnings": [],
  "units": {"time": "ms", "inline": "trace index"}
}
```

`layer_facies[i]` is the facies of the layer between horizon *i* and *i+1*
(−1 water, 0 shale, 1 sand). Plot each layer as `fill_between(horizons_ms[i], horizons_ms[i+1])`
(y axis reversed) and the fault points as a scatter overlay. A fault count of 0 in the section does
not mean 0 faults in the cube (`summary.n_faults`): faults need not cross the middle crossline, and
on small grids they can miss the cube entirely. `warnings` (list of strings, show them) says so
explicitly in both cases, e.g. *"7 faults were drawn but none intersect the 30x30 preview cube;
increase grid_size or try another seed."*

**Job manager semantics** (`api/jobs.py`): each job is a subprocess in its own process group, so
timeout/cancel `SIGKILL` the whole group and a hung worker cannot wedge the API. At most 2 run at
once (`SYNTHOSEIS_JOBS_MAX_CONCURRENT`), up to 6 more wait as `queued`
(`SYNTHOSEIS_JOBS_MAX_PENDING`); beyond that `POST` returns **429**. Finished jobs are kept in
memory for 1 h (newest 100), so a `GET` after that returns 404; a server restart also forgets jobs
(shutdown kills live workers). Single uvicorn worker only, like the run manager.
Typical cost: 30×30×500 ≈ 6–11 s, 50×50×500 ≈ 15–30 s (with faults).

**Polling:** poll `GET` every ~1 s until `status` is not `queued`/`running`; to compare realisations
fire several `POST`s with `seed`, `seed+1`, … (the queue runs two at a time).

## 3. Config validation

`POST /api/config/validate` takes the raw (possibly half-filled) form object and always returns 200:

```json
{"valid": false,
 "errors":   {"max_number_faults": "max_number_faults (2) must be >= min_number_faults (5)",
              "cube_shape.0": "cube_shape[0] must be between 50 and 2000 (got 20)"},
 "warnings": {"max_number_faults": "max_number_faults <= 5: the stair-case fault mode ..."}}
```

* Schema/type errors come from `SimulationConfig`; missing required fields appear as `"Field required"`.
* **Ranges** (`GET /api/config/ranges`) are the geocrawler Panel bounds: `digi` 1–8, `infill_factor`
  1–20, cube `[50–2000, 50–2000, 200–5000]`, angles 0–89° (1–5 of them), faults 0–20/0–30,
  `thickness_min` 1–20 / `thickness_max` 2–50, sand fraction 0.01–1, SNR 0–20 dB, low-cut 1–20 Hz,
  high-cut 20–100 Hz, column height 10–1000, closure voxels 100–10000, …
* **Cross-field rules**, attributed to the field to edit: `max_number_faults > min_number_faults`
  (equal values are an error: the count is drawn with `rng.integers(min, max)`, max exclusive, which
  raises `low >= high`; use `max = min + 1` for exactly `min` faults). **Exception:** with
  `fault_count_from_config: true` the draw is inclusive, so `min == max` is a valid fixed count, the
  `max ≤ 5` warning does not apply, and instead `min_number_faults >= 1` and `max_number_faults >= 2`
  are required (errors on the respective field),
  `thickness_min < thickness_max`, `sand_layer_fraction.min < .max`, `seabed_min_depth[0] < [1]`,
  ordered low/high pairs, SNR `min ≤ mode ≤ max`.
* `project` must be an RPM known to `select_rpm` (the run would `sys.exit` otherwise).
* **Warnings** (legal but known to bite, from `Parameters._fault_settings`): `max ≤ 5` faults can
  make a run fail (the stair-case mode draws `integers(5, max)`); a missing `work_folder` makes the
  pipeline silently use `/tmp`.

`POST /api/runs` runs the same checks and returns 422 + `fields` for errors; `warnings` come back in
its 200 response. It also accepts an optional `seed`; if omitted the API draws one, stores it in the
run's config and passes `--seed` to `main.py`, so every dashboard run is reproducible and shows its
seed in the summary (CLI default behaviour is unchanged).

## 4. Run summary

`GET /api/runs/{run_id}/summary` works for running/failed/finished runs:

```json
{
  "run_id": "...", "status": "COMPLETE", "started_at": "...", "ended_at": "...", "exit_code": 0,
  "error": null,                      // FAILED: {"message": "<first line>", "exit_code": 1, "tail": "..."}
  "seed": 111, "seed_source": "run_config | zarr_attrs | parameters_db | unavailable",
  "config": {"...": "full config as launched"},
  "key_parameters": [{"key": "cube_shape", "label": "Cube shape (...)", "value": [300, 300, 1250]}],
  "realised_parameters": {"number_faults": 4, "fault_mode": "horst_and_graben", "sn_db": 13.46, "...": 0},
  "parameters_db": {"...": "every model_parameters column as text"},
  "output": {
    "folder": "/abs/path/seismic__1201_2115_<run_id>", "exists": true, "cube_shape": [50, 50, 510],
    "arrays": [{"key": "geology/faulted_lithology.zarr", "name": "...", "store_path": "geology/faulted_lithology_1201_2115.zarr",
                "variable": "lithology", "group": "Geology", "shape": [..], "dtype": "float32",
                "dims": ["inline","crossline","time"], "attrs": {}, "url": "/api/zarr/abs/path/to/store.zarr"}],
    "qc_plots": [{"name": "QC_plot__AfterFaulting_lithology.png", "type": "png", "url": "/api/zarr/abs/path/QC.png"}]
  },
  "unavailable": [{"item": "seed", "reason": "..."}]
}
```

* `arrays[].key` is the datestamp-free store path, stable across runs (used by compare/inspect).
  `group` follows the manifest (`Seismic/Geology/Horizons/Closures`, root-level stores = `QC`).
  `url` + `/zarr.json` is what zarrita opens; `qc_plots[].url` is directly usable in an `<img>`.
* Seed lookup order: run config (dashboard launches) → zarr array attrs `seed` → `parameters.db`
  `seed` column → `unavailable`. **CLI runs without `--seed` currently record no seed anywhere**
  (see “Needs attention” in the progress note).

## 5. Compare

`GET /api/compare?run_a=A&run_b=B` →

* `parameter_diff`: `{changed:[{key,a,b}], only_a:[{key,value}], only_b:[...], unchanged_count}` over the
  flattened launch configs. Nested dicts flatten to dotted keys (`sand_layer_fraction.max`); lists stay
  whole. `run_id`, `project_folder`, `work_folder` are ignored (`ignored_keys`).
* `realised_diff`: same shape for the realised values (fault count, SNR, …).
* `arrays`: `[{key, in_a, in_b, shape_a, shape_b, aligned}]` – what can be shown side by side.
* `slice`: `null` unless `array` is given. With `array` (+ `axis` and `index`): `{array, axis, index,
  a:{available, store_path, variable, shape, dims, dtype, attrs, url}, b:{...}, aligned, problems[]}`.
  `problems` lists missing arrays, differing shapes/dims and an `index` outside either run's axis.
  Read the slice itself client-side from `a.url` / `b.url`.

422 on unknown `array`, unknown `axis`, `axis` without `index` (or vice-versa). 404 names the missing run.

## 6. Export

`GET /api/runs/{run_id}/export/parameters` → `{run_id, status, seed, seed_source, exported_at, git_sha,
config, launch_config, realised_parameters}`. `launch_config` is a valid `POST /api/runs` body that
reproduces the run (same seed). PNG export is client-side.

## 7. Click-to-inspect (BL-5)

`GET /api/runs/{run_id}/inspect?i=&j=&k=` (inline, crossline, time-sample index) reads one voxel from each
available array: `lithology` (−1 water, 0…1 sand fraction), `net_to_gross`, `geologic_age`, `vp`/`vs`/`rho`
(needs `model_qc_volumes`), `fault`, `fault_throw`, `fault_intersection`, `trap_label`, `reservoir_label`,
`sealed_label`, `hc_closure`, `gas_closure`, `oil_closure`, `brine_closure`, `amplitude_<angle>deg`.
`porosity` is **never written by this pipeline** and always appears under `unavailable`; so does anything
else absent, or whose array is shorter than `k` (seismic has one sample fewer than the geology cube).
422 if `i/j/k` fall outside the cube (field-attributed); 404 if the run has no output yet.

## 8. Run status and errors

`GET /api/runs/{run_id}` now also returns `exit_code`, `error_tail` and `log_path`.

* `error_tail` (FAILED only): `Process exited with code N` + the last 40 lines (≤ 4000 chars) of the run's
  combined stdout/stderr; `"Cancelled by user"` for `DELETE`; `Could not start the simulation process: ...`
  if the interpreter could not be launched; a restart note for orphans.
* The run's output is always drained into `run_<run_id>.log` (next to `config_<run_id>.json`) and a bounded
  in-memory buffer. Previously an unread stdout pipe filled after ~64 KB and froze the simulation unless the
  UI was streaming logs. `GET /api/runs/{id}/logs` (SSE) now replays everything so far, then follows live,
  and for finished runs replays the log file; the stream always ends with `event: status`.
* Output is read in 64 KiB chunks and split on `\n`, `\r\n` **and `\r`** (tqdm progress updates become
  separate lines; empty lines are dropped; an unbroken line is cut every 1 MiB). The old `readline()`
  raised past 64 KiB without a newline and left the run stuck in RUNNING.
* The subprocess uses `sys.executable` instead of a bare `python` (not on `PATH` on some hosts).
* `DELETE /api/runs/{run_id}` cancels only a run whose process is **live** in this API process
  (→ `FAILED`, `"Cancelled by user"`). Otherwise it returns **409**
  `{"detail": "...not running (status COMPLETE)...", "run_id", "status"}` and leaves the record
  unchanged, so a late cancel can no longer turn a COMPLETE run into FAILED.
* Each run is started in its **own process group**; cancel sends `SIGTERM` to the group and `SIGKILL`
  after 10 s (`run_manager.CANCEL_GRACE_S`) if anything is still alive, so numba/multiprocessing
  children die too. A process that was already reaped is never signalled. API shutdown `SIGKILL`s
  the groups of live runs (they would otherwise outlive the server and be marked FAILED as orphans).

---

## Security and network exposure

**`GET /api/zarr/{abs path}` is restricted to run output folders.** It maps the URL to the host
path (`/api/zarr/data/proj/seismic__1201_2150_a/x.zarr/zarr.json` → `/data/proj/seismic__…/x.zarr/zarr.json`)
for zarrita and the QC-plot links (`arrays[].url`, `qc_plots[].url`, the Viewer tab). A file is
served only if its **real path** (symlinks resolved) is inside one of:

* the output folder of a run in the run DB (`runs.output_folder`, matched exactly to the run id);
* a `seismic__<stamp>_<id>` folder found by `GET /api/manifest` in this API process (how the Viewer
  tab opens projects that were not launched from the dashboard; forgotten on restart, re-registered
  when the Viewer reloads the manifest);
* a folder listed in **`SYNTHOSEIS_DATA_ROOTS`** (`:`-separated, e.g.
  `SYNTHOSEIS_DATA_ROOTS=/data/shared_runs:/scratch/me/proj`).

Anything else — `/api/zarr/etc/passwd`, `..` segments (also `%2e%2e`), symlinks that leave the
folder, the project folder around a run (`config_*.json`, `run_*.log`) — returns **403**, whether or
not the file exists; a missing file inside an allowed folder returns 404.

**Run ids** must match `^[A-Za-z0-9._-]{1,64}$` (they name files, folders and a download header).
`POST /api/runs` with an id that is already used (run DB or an existing `config_<id>.json`) returns
**409** with `fields.run_id` and writes nothing.

**Bind host.** `python -m api.server` binds **`0.0.0.0`** by default (kept for HPC port-forwarding).
The API has **no authentication**: anyone who can reach the port can launch simulations (CPU, disk
writes under any `project_folder` the server user can write), cancel runs, read every run's
outputs and list `seismic__*` folders via `/api/manifest?project_folder=`. On a shared host prefer
`--host 127.0.0.1` with an SSH tunnel (`ssh -L 8000:localhost:8000 host`).

---

## Design decisions

1. **Job manager = subprocess + process group, in-memory state** (not a process pool): the only
   reliable way to kill a hung numba/zarr worker is `SIGKILL` of its group. No new dependencies.
2. **Geometry preview uses the real `Parameters` class** (temp dir, in-memory model store) instead of
   geocrawler's `SimpleNamespace` mock. The mock needed monkey-patches for a stale `Faults` API;
   `Parameters` is the single source of truth, so the preview cannot drift. Cost: ~5 s import +
   10–30 s compute, which is why it is a job.
3. **One job = one realisation** (client fires several seeds) – simple, parallel, per-realisation
   failure reporting.
4. **Dashboard launches always record a seed** (drawn by the API if absent) – satisfies “seed visible on
   the run page” without touching pipeline RNG; CLI default unchanged.
5. **Ranges are errors, risky-but-legal combinations are warnings.** Ranges come from the geocrawler app.
6. **WedgeModel / AVA recipes not ported** (ADR 0004: those modules do not exist here); the wedge is a
   small convolutional model on top of the pipeline's Zoeppritz kernel.

## Known limitations

* **Small preview cubes can fail on the current base.** `Horizons._generate_lookup_tables` has an
  onlap index bug that is seed-dependent and more likely for small `n_samples` (fixed in PR #1,
  `39afd999`, which this branch does not contain). Such a job ends `failed` with the `IndexError` in
  `message`; the default `n_samples=500` has worked for every seed tried. Retry with another `seed`.
* Job and live-log state is per-process and in-memory.
