"""The corrected (default) Zoeppritz on the two stored legacy models.

Fixture: ``tests/fixtures/angle_stack_e2e_exact.json`` (written by
``tests/fixtures/generate_zoeppritz_exact_reference.py``).
"""
import json
import pathlib
import sys

import numpy as np
import pytest

FIX = pathlib.Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIX))

from generate_angle_stack_e2e import fnv1a64_f32, textbook_rfc  # noqa: E402
from generate_zoeppritz_exact_reference import load_cubes, rfc  # noqa: E402

LEGACY = {c["seed"]: c for c in json.loads((FIX / "angle_stack_e2e.json").read_text())["cases"]}
EXACT = json.loads((FIX / "angle_stack_e2e_exact.json").read_text())["cases"]


@pytest.mark.parametrize("case", EXACT, ids=lambda c: f"seed{c['seed']}")
def test_exact_default_matches_bruges_and_expected_change(case):
    legacy = LEGACY[case["seed"]]
    vp, vs, rho = load_cubes(legacy)
    angles = case["angles_deg"]
    ex = rfc(vp, vs, rho, angles, exact=True)
    lg = rfc(vp, vs, rho, angles, exact=False)
    tb = textbook_rfc(vp, vs, rho, angles)
    for a in range(len(angles)):
        # legacy path untouched: still the stored legacy hashes
        assert fnv1a64_f32(lg[a]) == legacy["legacy"]["rfc_raw"]["fnv1a64"][a]
        # corrected path equals the independent textbook implementation
        assert np.abs(ex[a].astype(np.float64) - tb[a]).max() < 1e-6
        # ... and differs from legacy by exactly the amount recorded when the
        # legacy fixture was made (0 at normal incidence, growing with angle)
        change = np.abs(ex[a].astype(np.float64) - lg[a]).max()
        assert change == pytest.approx(legacy["zoeppritz_paths"][a]["numba_vs_textbook_max_abs"], abs=1e-6)
        # new reference pinned
        assert fnv1a64_f32(ex[a]) == case["fnv1a64"][a]


def test_kernel_default_is_exact():
    vp, vs, rho = load_cubes(next(iter(LEGACY.values())))
    np.testing.assert_array_equal(
        rfc(vp[:2, :2], vs[:2, :2], rho[:2, :2], [24.0], exact=True),
        _default(vp[:2, :2], vs[:2, :2], rho[:2, :2], [24.0]),
    )


def _default(vp, vs, rho, angles):
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    out = np.zeros((len(angles), *vp.shape[:2], vp.shape[2] - 1), np.float32)
    compute_rfc_volumes(vp, vs, rho, angles, out)
    return out
