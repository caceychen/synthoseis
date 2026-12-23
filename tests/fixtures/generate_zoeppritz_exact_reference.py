#!/usr/bin/env python3
"""Reference for the corrected (textbook) Zoeppritz on the legacy models.

Reads the legacy elastic cubes stored by ``generate_angle_stack_e2e.py``
(``angle_stack_e2e_seed<N>.bin``), runs the Python kernel
``datagenerator.zoeppritz_kernel.compute_rfc_volumes`` with ``exact=True``
(the default since the Zoeppritz fix) and records, per angle:

* ``fnv1a64`` of the exact ``rfc_raw`` (pins the new default output);
* ``max_abs_vs_bruges``: against bruges ``zoeppritz_rpp`` (independent);
* ``max_abs_change_vs_legacy``: exact minus legacy, which must equal
  ``zoeppritz_paths[*].numba_vs_textbook_max_abs`` recorded in
  ``angle_stack_e2e.json`` when the legacy fixture was made.

Checked by ``tests/test_zoeppritz_exact_reference.py``. Usage (repo root)::

    uv run --frozen python tests/fixtures/generate_zoeppritz_exact_reference.py
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
FIX = REPO / "tests" / "fixtures"
OUT = FIX / "angle_stack_e2e_exact.json"


def load_cubes(case):
    ni, nj, nk = case["shape"]
    n = ni * nj * nk
    raw = np.frombuffer(zlib.decompress((FIX / case["props_blob"]).read_bytes()), "<f4")
    return tuple(raw[i * n:(i + 1) * n].reshape(ni, nj, nk) for i in range(3))


def rfc(vp, vs, rho, angles, exact):
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    ni, nj, nk = vp.shape
    out = np.zeros((len(angles), ni, nj, nk - 1), np.float32)
    compute_rfc_volumes(vp, vs, rho, angles, out, exact=exact)
    return out


def main() -> None:
    from generate_angle_stack_e2e import fnv1a64_f32, textbook_rfc

    legacy = json.loads((FIX / "angle_stack_e2e.json").read_text())
    cases = []
    for case in legacy["cases"]:
        vp, vs, rho = load_cubes(case)
        angles = case["angles_deg"]
        ex = rfc(vp, vs, rho, angles, exact=True)
        lg = rfc(vp, vs, rho, angles, exact=False)
        tb = textbook_rfc(vp, vs, rho, angles)
        cases.append(dict(
            seed=case["seed"],
            props_blob=case["props_blob"],
            angles_deg=angles,
            fnv1a64=[fnv1a64_f32(ex[a]) for a in range(len(angles))],
            max_abs_vs_bruges=[float(np.abs(ex[a].astype(np.float64) - tb[a]).max()) for a in range(len(angles))],
            max_abs_change_vs_legacy=[float(np.abs(ex[a].astype(np.float64) - lg[a]).max())
                                      for a in range(len(angles))],
        ))
    OUT.write_text(json.dumps({"generator": "tests/fixtures/generate_zoeppritz_exact_reference.py",
                               "cases": cases}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
