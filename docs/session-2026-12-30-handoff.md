# Session hand-off, 30 Dec 2026

What was done while you were away, and what you should know before using the
results. Branch: `feat/public-rpm-ava-recipes` (also fast-forwarded into local
`master`).

## 1. The sessions are merged into one branch

Several Copilot sessions had worked on this repository in parallel (17 git
worktrees, about 20 local branches). Checked on 30 Dec:

| What | State |
| --- | --- |
| Every local branch and worktree (`.worktrees/*`, `../synthoseis.worktrees/*`) | Already contained in this branch; no uncommitted work in any of them |
| `upstream/master` (gavargas22: Rust folds, unconformities, fault heave/tips, salt drag, PRs #55–#61) | **Merged** (commit `9982bde9`). No conflicts; it changes only `rust/`, CI, docs and figures. Upstream nightly CI passed on 29 Dec |
| `fix/webapp-stale-tests` | Its only own commit is the same test fix as `fix/webapp-stale-tests-origin`, which is merged |
| PR #1 `fix/small-cube-numpy2-vectorise` (caceychen) | Contained in this branch; it closes as merged when `master` is pushed |
| `caceychen/feat/notebook_cleanup` (Aug 2024, Guillermo Vargas, notebook only) | **Not merged**: old, outside these sessions, rewrites 13k notebook lines. Merge it yourself if you want it |
| `gavargas22/*` feature branches | Show as "unmerged" only because upstream squash-merges them; their content is in `upstream/master` |

Not committed on purpose:

- `uv.lock`: the local `uv` 0.6.6 rewrites it in an older format on every
  `uv sync`. The committed lock was restored. Note that the committed lock
  says `requires-python >= 3.11` while `pyproject.toml` says `>= 3.12`;
  regenerate it with a current `uv` when convenient.
- `rust/Cargo.lock`: the Rust README says it is deliberately not committed.

The worktrees were left in place (other sessions may still use them). All are
merged, so each can be removed safely with `git worktree remove <path>`; the
branches remain.

## 2. Bug investigated and fixed: noise angle units

**What:** every angle stack gets its own noise, mixed from two random noise
fields as `noise_0deg * cos²θ + noise_45deg * sin²θ`, so stacks at nearby
angles get similar noise. Since the initial 2023 commit,
`Seismic.add_weighted_noise` passed θ in **degrees** to `math.cos`/`math.sin`,
which expect radians.

**Effect** (noise correlation between stacks, before band-pass filtering):

| Angles | Correct (radians) | Before the fix (degrees) |
| --- | --- | --- |
| 7° vs 15° (default near/mid) | 0.998 | 1.000 (identical mix by accident) |
| 7° vs 24° (default near/far) | 0.984 | 0.76 |
| 5° vs 25° | 0.98 | 0.10 (nearly unrelated) |

It also changed the noise statistics (excess kurtosis 1.6 instead of 3.0 at
15°, per the Rust measurements in [filters-port.md](filters-port.md)). The
noise *level* (signal-to-noise ratio) was not affected: each mix is rescaled.

**Why it went unnoticed:** `tests/test_seismic_noise.py` only tested NumPy
trigonometry, never the pipeline code, so it passed with the bug present. It
was replaced by `tests/test_seismic_noise_weights.py`, which tests the function
the pipeline calls.

**The Rust port had already fixed it** (radians by default,
`legacy_angle_weights` opt-out), so Python and Rust disagreed.

**Fix:** `Seismic.hilterman_noise_weights` (radians) is used by the stacks and
the pre-stack gathers. New config key `legacy_noise_angle_weights` (default
`false`; also in the dashboard under *Advanced*) restores the old behaviour.

**Verified:** the same seeded model was built three ways. With
`legacy_noise_angle_weights: true` all 71 output arrays are byte-identical to
the code before the fix. With the fix, only the 26 noisy seismic arrays change;
geology, closures and labels are identical.

**What this means for you:** see section 7 (new baseline).

## 3. Second fix: noise level measured from the wrong depth (fixed)

Each stack's noise is scaled to `std(reflectivity) / (signal-to-noise ratio)`.
The reflectivity was measured below `wb / (digi + 15) * digi`. The depth maps
are in **samples**, so this is about 0.21 × the seabed sample at 4 ms (the Rust
notes assumed metres and quoted 0.84; that was wrong for Python). The window
therefore included the **seabed reflection** (|r| ≈ 0.38, about 70 times typical
sub-seabed reflectivity), which inflated the measured level.

Measured on a seeded 50 × 50 × 400 model: reflectivity std 0.0238 (old window)
vs 0.0157 (below the seabed). **Old runs had about 1.5× too much noise, i.e. an
effective signal-to-noise ratio about 3.6 dB lower than configured.**

Fix: `Seismic.noise_mask_top` measures from the seabed (= the Rust default).
`legacy_noise_seabed: true` reproduces earlier runs (verified byte for byte on
all 71 arrays); the fix changes only the 26 noisy seismic arrays. The gathers
use the same noise level.

Rust finding (not changed): Rust's `legacy_noise_mask_threshold` multiplies the
seabed by `digi` first, so its "legacy" mode does not reproduce Python's legacy
threshold. Only Rust's legacy-comparison statistics are affected.

## 3a. Review: rock physics and code

An independent review read the Python pipeline; every finding acted on was
re-checked on real model output.

### Fixed

| # | Problem | Impact | Fix |
| --- | --- | --- | --- |
| 1 | **Angle stacks written under the wrong angle when QC volumes are on** (`model_qc_volumes`, on in `example.json` and the dashboard). The 0° and 45° QC channels sit at the start/end of the array, but the writer took channels 0, 1, 2: the files named 7°, 15°, 24° held **0°, 7°, 15°**; 24° was never written. Verified: the "24°" file equalled the 15° data to 5e-8. Since the 2023 initial commit | **High**: wrong AVO in every QC-on dataset; disagreed with the AVA labels and gathers (which were indexed correctly) | `SeismicVolume.stack_idx` picks the requested channels for export, full stacks, noise normalisation, closure logging. Verified: each file now matches its angle (misfit 5e-8). QC-off runs are byte-identical to before |
| 2 | Full stacks averaged the 0° and 45° QC channels too | High (QC on) | Same fix: only the requested angles are stacked |
| 3 | RMO augmentation got 5 channels with 3 trajectories: 2 output channels were all zero, the others had wrong-angle moveout | High (QC on) | RMO now receives only the requested stacks; the mean-removal handles any number of angles |
| 4 | The relative-impedance (cumsum) filter's fixed 100 Hz cut is above Nyquist for `digi` ≥ 5 ms: such runs crashed after the expensive geology steps | Medium | Cut capped at 0.8 × Nyquist (= exactly 100 Hz at 4 ms, so default output unchanged) |

No legacy option for 1–3: reproducing mislabelled files has no use. If you
need old QC-on outputs, check out an older commit.

### Not fixed: your decision (ranked)

| # | Problem | Why not fixed now |
| --- | --- | --- |
| A | **Depth vs time.** The vertical axis is built in depth (sample × `digi` metres drives the rock-physics trends), but filters, `sample_rate_ms` and the wedge/gather previews treat `digi` as milliseconds. A 4 m cell at 3000 m/s is 2.7 ms two-way time, not 4 ms, so frequencies, tuning thickness and event times are not physical | The biggest physics issue, but fixing it means a depth-to-time conversion of every volume and label. The Rust engine already does this ([depth-to-time.md](depth-to-time.md)); porting it is a project |
| B | **Seawater has shear velocity 1000 m/s** (`Seismic.water_properties`). Water has none; at 30° the seabed reflection is 0.504 instead of 0.535 | Needs an acoustic–elastic Zoeppritz branch (the kernel divides by Vs); affects only the seabed event |
| C | **Post-critical reflectivity loses its phase**: the kernel keeps only the real part of a complex coefficient (e.g. 124° phase at 40° for a strong velocity increase such as salt) | Needs complex convolution or a post-critical mask; matters for salt and hard interfaces at far angles |
| D | **"Normalized" volumes are histogram-equalised**: a nonlinear mapping (shared by all angles) that distorts amplitude ratios, so intercept/gradient are not preserved; the "final" AVA labels are measured on these | Design choice. For quantitative AVO use the non-normalised `seismicCubes_*_degrees` files |
| E | **Partial-voxel lithology counts each voxel's first contribution twice** (e.g. 25 % sand voxel labelled 0.5); net-to-gross is correct. Original code, kept on purpose by the vectorised port | Changes geology labels; needs its own legacy option |
| F | The optional `backus` mixing averages λ and μ separately (vertical Vp error about −18 %); the default `inv_vel` is not affected | Not used by default |

## 3b. Disk space: use /scratch, not /tmp

`/tmp` is on the root disk (71 GB, was 91 % full); `/scratch` has about 650 GB.
About 5.8 GB of leftovers were removed from `/tmp`: model scratch stores
(`temp_folder__*`) of failed or test runs, and old pytest folders.

Cause: when `work_folder` does not exist, the pipeline silently used a
hard-coded `/tmp`. It now uses the system temp folder, which follows `TMPDIR`.
To keep everything on scratch, add to `~/.bashrc`:

```bash
export TMPDIR=/scratch/$USER/tmp   # created: /scratch/usccki/tmp
```

and point `work_folder` (dashboard: the output folder) at `/scratch/...` for
large runs. Tests: `pytest --basetemp=/scratch/$USER/tmp/pytest`.

## 4. Tests

| Suite | Result |
| --- | --- |
| Python (`pytest tests`, MDIO binding tests excluded: they need the Rust extension) | 969 passed, 34 expected failures (xfail), after all fixes |
| Web app (`npx vitest run`, `tsc`) | 201 passed, type check clean |
| Rust (`cargo test --workspace`) | **Not run locally**: the upstream merge added crate versions that are not cached, and the proxy blocks crates.io. Upstream's nightly CI passed on the same Rust code |

## 5. Earlier work this month (for reference)

Documented in the [README](../README.md) and the
[web app README](../webapp/README.md): the single *Design & Generate* dashboard
page, opt-in pre-stack angle gathers (`angle_gathers`), per-output parameters in
*Results*, the bandpass-filter preview (the pipeline has no Ricker wavelet), and
the fixed reading of `parameters.db`.

## 6. Branches and worktrees

All 16 worktrees and 20 local branches whose commits are contained in this
branch were removed (`fix/webapp-stale-tests` held an identical copy of a merged
commit). Left: `feat/public-rpm-ava-recipes` and `master` (fast-forwarded to
the same commit). The old `uv.lock` stash is still there (`git stash list`).

PR #2 on GitHub (`feat/public-rpm-ava-recipes`) was **not** up to date: the
three commits of this morning had not been pushed, and GitHub had merged newer
upstream work (NMO stretch, CI pins) into the remote branch. Both are now merged
locally without conflicts (commit `461a44f5`).

## 7. New baseline: what changed in default outputs

| Change | Affects | Reproduce old behaviour |
| --- | --- | --- |
| Exact Zoeppritz (23 Dec, other session) | all seismic | `zoeppritz_form: "legacy"` |
| Noise angle weights in radians | noisy seismic | `legacy_noise_angle_weights: true` |
| Noise level measured below the seabed (about 1.5× less noise) | noisy seismic, gathers | `legacy_noise_seabed: true` |
| Stack files hold their labelled angle (QC volumes on) | seismic file contents, full stacks, RMO | none (older commit) |

Geology, horizons, closures and labels are unchanged. Regenerate training data
once on this branch and treat it as the new baseline; mixing old and new data
mixes different noise levels and, for QC-on runs, mislabelled angles.

## 8. What to do next

1. Push: `git push origin feat/public-rpm-ava-recipes master`, then merge PR #2
   (pushing `master` also closes PR #1 as merged).
2. Regenerate the training data you rely on (section 7).
3. Decide on the open physics items, most important first: depth-to-time (A),
   then water shear velocity (B) and post-critical phase (C).
4. Regenerate `uv.lock` with a current `uv`.
