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

**What this means for you:** stacks generated with the default settings
before 30 Dec 2026 have slightly different noise from new ones. If a model was
trained on old data, either regenerate it or set
`legacy_noise_angle_weights: true` to keep producing matching data. Together
with the Zoeppritz default change made in another session on 23 Dec
(`zoeppritz_form: "exact"`, `"legacy"` to reproduce), seismic volumes from this
branch differ from earlier ones by default; geology and labels do not.

## 3. Related issue found, not fixed

The noise level is measured on reflectivity below a threshold
`wb / (digi + 15) * digi` that, despite its name `wb_plus_15samples`, is not 15
samples below the seabed (Rust measured about 0.84 × the seabed sample, so
partly water column). Rust fixed this with a `legacy_seabed` opt-out. Fixing it
in Python changes the noise level of every run, so it was left for your
decision; it is listed in
[geocrawler-migration-status.md](geocrawler-migration-status.md#known-issues).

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
| Python (`pytest tests`, MDIO binding tests excluded: they need the Rust extension) | 962 passed, 34 expected failures (xfail) |
| Web app (`npx vitest run`, `tsc`) | 201 passed, type check clean |
| Rust (`cargo test --workspace`) | **Not run locally**: the upstream merge added crate versions that are not cached, and the proxy blocks crates.io. Upstream's nightly CI passed on the same Rust code |

## 5. Earlier work this month (for reference)

Documented in the [README](../README.md) and the
[web app README](../webapp/README.md): the single *Design & Generate* dashboard
page, opt-in pre-stack angle gathers (`angle_gathers`), per-output parameters in
*Results*, the bandpass-filter preview (the pipeline has no Ricker wavelet), and
the fixed reading of `parameters.db`.

## 6. What to do next

1. Push when ready: `git push origin feat/public-rpm-ava-recipes master`
   (pushing `master` also closes PR #1 as merged).
2. Decide on the seabed-threshold fix (section 3).
3. Regenerate `uv.lock` with a current `uv`.
4. Optionally remove the merged worktrees.
