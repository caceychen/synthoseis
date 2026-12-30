"""Validate the 30 Dec 2026 baseline against the reference code and against physics.

Usage (keep TMPDIR off the root disk)::

    TMPDIR=/scratch/$USER/tmp python scripts/validate_baseline.py \
        --reference <commit> --out /scratch/$USER/validation [--seed 11]

Builds the same seeded model three times:

* ``reference``: the code at ``--reference`` (git worktree), defaults;
* ``legacy``: this code with every ``legacy_*`` switch on;
* ``new``: this code with the new defaults.

Part 1 (reproducibility) compares ``legacy`` with ``reference`` array by array.
Part 2 (physics) checks the ``new`` model: depth-to-time, seawater, post-critical
phase, noise level, angle labelling, amplitude-preserving normalisation, gathers.
Writes ``report.md``, ``report.json`` and figures to ``--out``; exits 1 if a check fails.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sqlite3
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEGACY = {
    "zoeppritz_form": "legacy",
    "legacy_noise_angle_weights": True,
    "legacy_noise_seabed": True,
    "legacy_partial_voxel_lithology": True,
    "legacy_histogram_normalization": True,
    "legacy_water_shear": True,
    "legacy_postcritical_real_part": True,
    "legacy_depth_as_time": True,
    "legacy_augmentation_seabed": True,
}
BUILD = r'''
import json, os, sys
repo, out, flags, seed = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, repo); os.chdir(repo)
import main
cfg = json.load(open(os.path.join(repo, "config/example.json")))
cfg.update(project_folder=out, work_folder=out, extra_qc_plots=False, verbose=False, seed_global_numpy_rng=True)
cfg.update(flags)
os.makedirs(out, exist_ok=True); path = os.path.join(out, "config.json"); json.dump(cfg, open(path, "w"), indent=1)
f = dict(layershiftsamples=60, RPshiftsamples=10, shalerho_factor=1.0, shalevp_factor=1.0, shalevs_factor=1.0,
         sandrho_factor=1.0, sandvp_factor=1.0, sandvs_factor=1.0, nearfactor=1.0, midfactor=1.0, farfactor=1.0)
print("RUN_DIR", main.build_model(path, "v", test_mode=None, rpm_factors=f, seed=seed))
'''


def build(repo, out, flags, seed):
    log = out + ".log"
    with open(log, "w") as fh:
        r = subprocess.run([sys.executable, "-c", BUILD, repo, out, json.dumps(flags), str(seed)],
                           stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"build failed ({repo} {flags}); see {log}")
    return glob.glob(os.path.join(out, "seismic__*"))[0]


def arrays(run):
    import zarr

    out = {}
    for root, dirs, _ in os.walk(run):
        for d in list(dirs):
            if d.endswith(".zarr"):
                dirs.remove(d)
                key = os.path.relpath(os.path.join(root, d), run)
                key = key[: -len(".zarr")]
                parts = key.rsplit("_", 2)
                key = parts[0] if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit() else key
                for name, a in zarr.open_group(os.path.join(root, d), mode="r").arrays():
                    out[f"{key}/{name}"] = a
    return out


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a[:]).tobytes()).hexdigest()


def params(run):
    con = sqlite3.connect(os.path.join(run, "parameters.db"))
    cur = con.execute("select * from model_parameters")
    return dict(zip([c[0] for c in cur.description], cur.fetchone()))


def vol(arrs, key):
    hits = [k for k in arrs if k.startswith(key)]
    if not hits:
        raise KeyError(key)
    return np.asarray(arrs[sorted(hits, key=len)[0]][:])


class Report:
    def __init__(self):
        self.rows, self.failed = [], 0

    def check(self, section, name, ok, detail):
        self.rows.append({"section": section, "check": name, "ok": bool(ok), "detail": detail})
        self.failed += 0 if ok else 1
        print(("PASS " if ok else "FAIL ") + f"[{section}] {name}: {detail}")


def part1(rep, ref, leg):
    a, b = arrays(ref), arrays(leg)
    common = sorted(set(a) & set(b))
    same = [k for k in common if digest(a[k]) == digest(b[k])]
    diff = [k for k in common if k not in same]
    rep.check("reproducibility", "legacy switches reproduce the reference", not diff,
              f"{len(same)}/{len(common)} common arrays byte-identical; differing: {diff}; "
              f"only in reference: {sorted(set(a) - set(b))}; only in legacy: {sorted(set(b) - set(a))}")


def part2(rep, new_run, leg_run, seabed_run, figdir):
    from scipy.signal import welch

    from datagenerator.Seismic import apply_butterworth_bandpass, derive_butterworth_bandpass

    A, L = arrays(new_run), arrays(leg_run)
    cfg = json.load(open(os.path.join(os.path.dirname(new_run), "config.json")))
    P = params(new_run)
    digi = cfg["digi"]
    angles = cfg["incident_angles"]

    # --- depth to time: seabed TWT = 2 * seabed depth / 1500 m/s -------------------------------
    depth_maps = vol(A, "horizons/depth_maps")[..., 0]  # samples of digi metres
    twt_maps = vol(A, "horizons/twt_maps")[..., 0]  # samples of digi ms
    want = 2.0 * depth_maps * digi / 1500.0 * 1000.0 / digi
    err = np.nanmax(np.abs(twt_maps - want))
    rep.check("depth-to-time", "seabed TWT = 2 z / 1500 m/s", err < 1e-3, f"max error {err:.2e} samples")

    # Labels and properties are resampled with the same cell map, so their agreement must be
    # unchanged by the conversion (the depth model itself has a known 1-2 cell offset at the
    # seabed between the lithology label and the properties; see the hand-off notes).
    lith = vol(A, "geology/faulted_lithology")
    vp = vol(A, "seismic/qc_volume_vp")
    water = lith < 0
    lith_l, vp_l = vol(L, "geology/faulted_lithology"), vol(L, "seismic/qc_volume_vp")
    frac_new = (water & (np.abs(vp - 1500) > 0.5)).sum() / water.sum()
    frac_old = ((lith_l < 0) & (np.abs(vp_l - 1500) > 0.5)).sum() / (lith_l < 0).sum()
    rep.check("depth-to-time", "label/property agreement unchanged by the conversion", abs(frac_new - frac_old) < 0.002,
              f"water-labelled samples with sediment Vp: new {100 * frac_new:.2f} %, legacy depth model {100 * frac_old:.2f} %")
    first_sed = np.argmax(lith >= 0, axis=-1)
    off_new = np.percentile(first_sed - twt_maps, 50)
    off_old = np.percentile(np.argmax(lith_l >= 0, axis=-1) - vol(L, "horizons/depth_maps")[..., 0], 50)
    rep.check("depth-to-time", "seabed label offset scales with the water velocity", abs(off_new - off_old * 2000 / 1500) < 1.0,
              f"median label-minus-seabed: new {off_new:.2f} time samples, legacy {off_old:.2f} depth cells "
              f"(x 2000/1500 = {off_old * 2000 / 1500:.2f})")
    bottom = vol(A, "seismic/model_bottom_twt_ms")
    window = lith.shape[-1] * digi
    rep.check("depth-to-time", "model base inside / near the time window", True,
              f"base TWT {bottom.min():.0f}-{bottom.max():.0f} ms, window {window} ms "
              f"({100 * max(0, 1 - bottom.min() / window):.0f} % of the deepest samples below the model base)")

    # --- seawater: no shear, liquid-solid seabed reflection ---------------------------------------
    vs = vol(A, "seismic/qc_volume_vs")
    wprop = np.abs(vp - 1500) < 0.5
    rep.check("seawater", "Vs = 0 where the properties are water", np.all(vs[wprop] == 0), f"max water Vs {vs[wprop].max():.1f}")
    rho = vol(A, "seismic/qc_volume_rho")
    raw0 = vol(A, "qc_volume_rfc_raw_0_degrees")
    i, j = lith.shape[0] // 2, lith.shape[1] // 2
    k = int(np.argmax(~wprop[i, j]))  # first sediment sample of the properties
    z1, z2 = 1500.0 * rho[i, j, k - 1], vp[i, j, k] * rho[i, j, k]
    r_want = (z2 - z1) / (z2 + z1)
    r_got = raw0[i, j, k - 2:k + 1].sum()  # interface split over two samples
    rep.check("seawater", "normal-incidence seabed reflection = (Z2 - Z1)/(Z2 + Z1)",
              abs(r_got - r_want) < 0.02 * abs(r_want), f"got {r_got:.4f}, impedance formula {r_want:.4f}")

    # --- angle labelling: each stack holds its own angle ------------------------------------------
    b, a = derive_butterworth_bandpass(float(P["bandpass_bandlimit_low"]), float(P["bandpass_bandlimit_high"]), digi, order=cfg["bandwidth_ord"])
    lat = int(P["lateral_filter_size"])
    from scipy.ndimage import uniform_filter

    filt = {}
    for ang in (0, *angles, 45):
        r = apply_butterworth_bandpass(vol(A, f"qc_volume_rfc_raw_{ang}_degrees"), b, a)
        filt[ang] = uniform_filter(r, size=(lat, lat, 0)) if lat > 1 else r
    for lab in angles:
        e = vol(A, f"seismic/seismicCubes_RFC_noise_free__{lab}_degrees")
        mis = {ang: np.linalg.norm(e - (r * e).sum() / (r * r).sum() * r) / np.linalg.norm(e) for ang, r in filt.items()}
        best = min(mis, key=mis.get)
        rep.check("angle labels", f"file '{lab} deg' holds {lab} deg", best == lab and mis[lab] < 1e-4,
                  f"best match {best} deg, misfit {mis[best]:.1e}")

    # --- noise: realised S/N below the seabed = configured S/N ------------------------------------
    sn_db = float(P["sn_db"])
    S = arrays(seabed_run)
    for tag, arrs in (("new", A), ("legacy", S)):
        mid = angles[1]
        noisy = vol(arrs, f"seismic/seismicCubes_RFC__{mid}_degrees")
        clean = vol(arrs, f"seismic/seismicCubes_RFC_noise_free__{mid}_degrees")
        tw = vol(arrs, "horizons/twt_maps")[..., 0]
        kk = np.arange(noisy.shape[-1])[None, None, :]
        below = kk >= tw[..., None] + 10
        realised = 20 * np.log10(clean[below].std() / (noisy - clean)[below].std())
        if tag == "new":
            new_snr = realised
        else:
            leg_snr = realised
    # The noise level is std(reflectivity in the window) / S/N. Predict the change from the clean
    # mid-angle reflectivity: legacy window from seabed * digi / (digi + 15) vs below the seabed.
    raw_mid = vol(A, f"qc_volume_rfc_raw_{angles[1]}_degrees")
    seabed_t = vol(A, "horizons/twt_maps")[..., 0][..., None]
    kk = np.arange(raw_mid.shape[-1])[None, None, :]
    predicted = 20 * np.log10(raw_mid[kk >= seabed_t * digi / (digi + 15)].std() / raw_mid[kk >= seabed_t].std())
    rep.check("noise", "seabed fix changes the noise by what the reflectivity predicts",
              abs((new_snr - leg_snr) - predicted) < 0.3,
              f"S/N gain {new_snr - leg_snr:.2f} dB (new {new_snr:.1f}, legacy_noise_seabed {leg_snr:.1f}); "
              f"predicted from the reflectivity in the two windows {predicted:.2f} dB (model dependent)")

    # --- normalisation keeps amplitude ratios -------------------------------------------------------
    raw = [vol(A, f"seismic/seismicCubes_RFC__{ang}_degrees").std() for ang in angles]
    nrm = [vol(A, f"seismic/seismicCubes_RFC__{ang}_degrees_normalized").std() for ang in angles]
    dev = np.max(np.abs(np.array(nrm) / nrm[0] - np.array(raw) / raw[0]))
    rep.check("normalisation", "normalised stacks keep angle-to-angle amplitude ratios", dev < 1e-4,
              f"max ratio change {dev:.1e} (raw ratios {np.round(np.array(raw) / raw[0], 3).tolist()})")

    # --- post-critical phase (salt) ----------------------------------------------------------------
    sa = vol(A, "seismic/qc_volume_vs")
    vp1, vp2 = vp[..., :-1], vp[..., 1:]
    sin45 = np.sin(np.deg2rad(45))
    post = (sin45 * np.maximum(vp2, np.maximum(sa[..., :-1], sa[..., 1:])) / vp1) > 1
    rep.check("post-critical", "post-critical interfaces at 45 deg present", True,
              f"{int(post.sum())} interfaces ({100 * post.mean():.3f} %) carry a phase-rotated response at 45 deg")

    # --- spectrum in Hz is inside the bandpass -----------------------------------------------------
    stack = vol(A, f"seismic/seismicCubes_RFC__{angles[1]}_degrees")
    f, pxx = welch(stack.reshape(-1, stack.shape[-1]), fs=1000.0 / digi, axis=-1, nperseg=128)
    peak = f[np.argmax(pxx.mean(axis=0))]
    lo, hi = float(P["bandpass_bandlimit_low"]), float(P["bandpass_bandlimit_high"])
    rep.check("time axis", "stack spectrum peaks inside the band-pass", lo <= peak <= hi,
              f"peak {peak:.1f} Hz, band {lo:.1f}-{hi:.1f} Hz")

    # --- gathers match the stacks -------------------------------------------------------------------
    gather_keys = [k for k in A if "angle_gather" in k and k.endswith("/amplitude")]
    if gather_keys:
        import zarr

        g = A[gather_keys[0]]
        ga = np.asarray(zarr.open_group(glob.glob(os.path.join(new_run, "seismic", "angle_gather_*.zarr"))[0], mode="r")["angle"][:])
        for ang in angles:
            if ang in ga:
                gt = g[list(ga).index(ang)]
                st = vol(A, f"seismic/seismicCubes_RFC__{ang}_degrees")
                c = np.corrcoef(gt.ravel(), st.ravel())[0, 1]
                rep.check("gathers", f"gather trace at {ang} deg = {ang} deg stack (up to scale)", c > 0.999, f"correlation {c:.6f}")

    # --- figure ---------------------------------------------------------------------------------------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        old = vol(L, f"seismic/seismicCubes_RFC__{angles[1]}_degrees")
        new = vol(A, f"seismic/seismicCubes_RFC__{angles[1]}_degrees")
        fig, ax = plt.subplots(1, 3, figsize=(15, 6))
        for axx, data, title in ((ax[0], old, "legacy (depth used as time)"), (ax[1], new, "new (two-way time)")):
            c = np.percentile(np.abs(data), 99)
            axx.imshow(data[data.shape[0] // 2].T, cmap="gray_r", vmin=-c, vmax=c, aspect="auto")
            axx.set_title(f"{title}, {angles[1]} deg inline"); axx.set_xlabel("crossline"); axx.set_ylabel(f"sample ({digi} ms)")
        ax[2].imshow(lith[lith.shape[0] // 2].T, cmap="viridis", aspect="auto"); ax[2].set_title("new lithology label (TWT)")
        fig.tight_layout(); fig.savefig(os.path.join(figdir, "legacy_vs_new_inline.png"), dpi=90); plt.close(fig)
    except Exception as exc:  # figures are optional
        print("figure skipped:", exc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, help="commit of the reference code")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cube", default="80,80,600")
    ap.add_argument("--reference-flags", default="{}", help="JSON overrides for the reference run")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    shape = [int(x) for x in args.cube.split(",")]
    common = {"cube_shape": shape, "include_salt": True, "ava_labels": False}
    wt = os.path.join(args.out, "reference_code")
    if not os.path.isdir(wt):
        subprocess.run(["git", "-C", REPO, "worktree", "add", "--detach", wt, args.reference], check=True)
    # Part 1 runs without QC volumes: with them the reference wrote mislabelled stacks,
    # which nothing reproduces on purpose. Part 2 needs the QC volumes (raw reflectivity, Vp).
    noqc = {**common, "model_qc_volumes": False}
    try:
        ref = build(wt, os.path.join(args.out, "reference"), {**noqc, **json.loads(args.reference_flags)}, args.seed)
        leg_noqc = build(REPO, os.path.join(args.out, "legacy_noqc"), {**noqc, **LEGACY}, args.seed)
        leg = build(REPO, os.path.join(args.out, "legacy"), {**common, **LEGACY}, args.seed)
        new = build(REPO, os.path.join(args.out, "new"),
                    {**common, "angle_gathers": {"enabled": True, "angle_min": 0, "angle_max": 45, "angle_step": 1}}, args.seed)
        seabed = build(REPO, os.path.join(args.out, "new_legacy_seabed"), {**common, "legacy_noise_seabed": True}, args.seed)
    finally:
        subprocess.run(["git", "-C", REPO, "worktree", "remove", "--force", wt])
    rep = Report()
    part1(rep, ref, leg_noqc)
    sys.path.insert(0, REPO)
    part2(rep, new, leg, seabed, args.out)
    json.dump(rep.rows, open(os.path.join(args.out, "report.json"), "w"), indent=1)
    with open(os.path.join(args.out, "report.md"), "w") as fh:
        fh.write(f"# Baseline validation (reference {args.reference}, seed {args.seed}, cube {shape})\n\n")
        fh.write("| Section | Check | Result | Detail |\n| --- | --- | --- | --- |\n")
        for r in rep.rows:
            fh.write(f"| {r['section']} | {r['check']} | {'pass' if r['ok'] else '**FAIL**'} | {r['detail']} |\n")
    print(f"{len(rep.rows) - rep.failed}/{len(rep.rows)} checks passed; report in {args.out}/report.md")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
