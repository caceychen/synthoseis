# Tutorial: Interactive dashboard end-to-end

**What you will do:** launch the dashboard, submit a simulation run through the
UI, watch it complete, and explore the output volumes — without touching the
command line again.

**Time:** ~15 minutes (includes a short generation run).

---

## Prerequisites

| Tool | Minimum version |
|------|----------------|
| Python | ≥ 3.10 |
| [uv](https://docs.astral.sh/uv/) | any recent |
| Node.js | ≥ 18 |

## 1. Start both services

```bash
./scripts/dev.sh
```

The script starts two processes and keeps them running until you press
`Ctrl-C`:

| Process | URL |
|---------|-----|
| FastAPI / uvicorn (REST API) | <http://localhost:8000> |
| Vite dev server (React webapp) | <http://localhost:5173> |

On the first run `dev.sh` runs `npm install` automatically.

## 2. Open the webapp

Navigate to [http://localhost:5173](http://localhost:5173). The navigation bar
has five pages: **Viewer** (browse a project folder), **Runs**, **Compare**,
**Preview** and **Configure & Launch**.

## 3. Configure and launch a run

On **Configure & Launch**:

1. **Rock-physics model** — pick `example` (only models that
   `rockphysics.select_rpm` can run are listed).
2. **Project folder** — browse or type a destination directory.
3. **Seed** (optional) — leave blank and the API draws one; either way it is
   recorded and shown on the run's review page.
4. Edit any parameter. Each input shows its allowed range; the form is checked
   against the server as you type (`POST /api/config/validate`), with errors and
   warnings under the offending input and a summary above the button.
   **Run simulation** stays disabled while there are errors.

## 4. Preview before you launch (optional)

**Preview** uses the values from the Configure page:

- **Physics** — rock-physics depth trends, an AVO intercept–gradient crossplot
  (brine/oil/gas sand plus reference AVO classes I–IV) and the Ricker wavelet
  with its spectrum.
- **Model preview** — choose **3-D geometry** *or* **Wedge** (one at a time; the
  green tag shows which is active). The geometry preview runs the real Horizons +
  Faults pipeline on a small cube as a background job: you see its status,
  elapsed time against the timeout, and can **Cancel** it. Failures and timeouts
  are reported with the worker's log tail. The wedge shows the gather for one
  angle and its tuning curve.

## 5. Follow the run

**Runs** lists every run with a status badge and exit code. A failed run shows
its exception line; **Show error log** expands the last lines of output.
**View logs** streams the live log. Tick two runs and click **Compare selected**.

## 6. Review the result

**Review** opens one page per run: status (with a red banner and the error tail
if it failed), seed and where it was recorded, key launch parameters, realised
parameters (fault count, SNR, …), QC plots, and anything the run did not produce
under *Not available*. The **Slices** section shows any output volume:

- labelled axes (traces; time in ms), `seismics` colormap by default with a
  symmetric range for amplitudes and min–max for properties;
- **Overlays** draw closure, fault and label volumes as outlines on the slice;
- click the slice (or *inspect the slice centre*) to see the values at that
  point (lithology, Vp/Vs/ρ, fault and closure flags, amplitudes); properties
  the run did not write are listed as not available;
- **Export PNG** saves the current view; **Parameters JSON** downloads the
  config, seed and realised parameters (its `launch_config` reproduces the run).

## 7. Compare two runs

**Compare** shows the launch parameters that differ (toggle *Show all
parameters*), the realised parameters that differ, and the same slice of the
same array from both runs side by side, with a shared colour range by default.

## 8. Stop the services

Press `Ctrl-C` in the terminal where `dev.sh` is running. Both processes shut
down cleanly.

---

**Next step →** See {doc}`../how-to/custom-rpm` to add your own rock-physics
model.
