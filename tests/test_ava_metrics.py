"""Tests for datagenerator/ava_metrics.py.

Adapted from geocrawler-datagenerator tests/test_acceptance_gates.py (A4/A5
gates; the contract-file checks are geocrawler benchmark config and are not
ported) plus hand-derived goldens and a check of the vectorised confusion
matrix against geocrawler's original double loop.
"""
import math

import numpy as np
import pytest

from datagenerator.ava import AVA_CLASS_CODES
from datagenerator.ava_metrics import (
    AVO_CLASS_CODES,
    AVO_CODE_NAMES,
    ava_confusion_matrix,
    ava_histogram,
    check_histogram_tolerance,
    check_hit_rate,
)


def _geocrawler_confusion_loop(target, measured, class_codes):
    """Verbatim matrix loop of geocrawler's ava_confusion_matrix."""
    names = list(class_codes.keys())
    codes = [class_codes[n] for n in names]
    n = len(names)
    matrix = np.zeros((n, n), dtype=np.int64)
    t_flat = target.ravel()
    m_flat = measured.ravel()
    for i, tc in enumerate(codes):
        mask = t_flat == tc
        if not mask.any():
            continue
        for j, mc in enumerate(codes):
            matrix[i, j] = int(np.sum((t_flat == tc) & (m_flat == mc)))
    return matrix


def test_codes_match_ava_module():
    assert AVO_CLASS_CODES == AVA_CLASS_CODES
    assert AVO_CODE_NAMES[4] == "III"


def test_confusion_matrix_golden():
    # target  : I I III III III IV 0
    # measured: I II III IV  0   IV 3
    target = np.array([1, 1, 4, 4, 4, 5, 0], dtype=np.int8)
    measured = np.array([1, 3, 4, 5, 0, 5, 3], dtype=np.int8)
    res = ava_confusion_matrix(target, measured)
    expected = np.zeros((5, 5), dtype=np.int64)
    expected[0, 0] = 1  # I -> I
    expected[0, 2] = 1  # I -> II
    expected[3, 3] = 1  # III -> III
    expected[3, 4] = 1  # III -> IV  (III -> 0 is not counted)
    expected[4, 4] = 1  # IV -> IV
    np.testing.assert_array_equal(res["matrix"], expected)
    assert res["class_names"] == ["I", "IIp", "II", "III", "IV"]
    rates = res["per_class_hit_rate"]
    assert rates["I"] == 0.5 and rates["III"] == 0.5 and rates["IV"] == 1.0
    assert math.isnan(rates["IIp"]) and math.isnan(rates["II"])
    # overall over voxels with both codes > 0: 5 voxels, 3 equal
    assert res["overall_hit_rate"] == pytest.approx(3 / 5)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_confusion_matrix_matches_geocrawler_loop(seed):
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 7, size=(6, 5, 9)).astype(np.uint8)  # includes 0 and 6 (unknown)
    measured = rng.integers(0, 7, size=(6, 5, 9)).astype(np.uint8)
    for codes in (AVO_CLASS_CODES, {"III": 4, "II": 3}):
        np.testing.assert_array_equal(
            ava_confusion_matrix(target, measured, class_codes=codes)["matrix"],
            _geocrawler_confusion_loop(target, measured, codes),
        )


def test_confusion_matrix_round_trip_and_misclassification():
    target = np.full((10, 10, 5), AVO_CLASS_CODES["III"], dtype=np.int8)
    res = ava_confusion_matrix(target, target.copy())
    assert res["per_class_hit_rate"]["III"] == 1.0 and res["overall_hit_rate"] == 1.0

    target = np.array([AVO_CLASS_CODES["III"]] * 10, dtype=np.int8)
    measured = np.array([AVO_CLASS_CODES["III"]] * 5 + [AVO_CLASS_CODES["IV"]] * 5, dtype=np.int8)
    assert ava_confusion_matrix(target, measured)["per_class_hit_rate"]["III"] == pytest.approx(0.5)


def test_confusion_matrix_empty_and_shape_mismatch():
    res = ava_confusion_matrix(np.zeros(4, np.uint8), np.zeros(4, np.uint8))
    assert not res["matrix"].any() and math.isnan(res["overall_hit_rate"])
    with pytest.raises(ValueError, match="shape"):
        ava_confusion_matrix(np.zeros(4), np.zeros(5))


def test_histogram_golden():
    labels = np.array([0, 0, 1, 4, 4, 4, 5, 5])
    assert ava_histogram(labels) == {"I": 1 / 6, "IIp": 0.0, "II": 0.0, "III": 0.5, "IV": 2 / 6}
    assert ava_histogram(labels, normalize=False) == {"I": 1.0, "IIp": 0.0, "II": 0.0, "III": 3.0, "IV": 2.0}
    assert ava_histogram(np.zeros(3)) == {k: 0.0 for k in AVO_CLASS_CODES}


def test_check_hit_rate():
    perfect = {"per_class_hit_rate": {"II": 1.0, "III": 1.0, "IV": 0.8}, "overall_hit_rate": 0.93}
    assert all(check_hit_rate(perfect, min_hit_rate=0.50).values())
    mixed = {"per_class_hit_rate": {"II": 0.3, "III": 0.8, "IV": float("nan")}}
    gates = check_hit_rate(mixed, min_hit_rate=0.50)
    assert gates == {"II": False, "III": True, "IV": True}  # NaN passes vacuously
    with pytest.raises(AssertionError, match=r"\['II'\]"):
        check_hit_rate(mixed, raise_on_fail=True)


def test_check_histogram_tolerance():
    target = {"II": 0.30, "III": 0.50, "IV": 0.20}
    close = {"II": 0.35, "III": 0.48, "IV": 0.17}
    assert all(check_histogram_tolerance(target, close, which="clean").values())
    far = {"II": 0.50, "III": 0.30, "IV": 0.20}
    res = check_histogram_tolerance(target, far, which="clean")
    assert res == {"II": False, "III": False, "IV": True}
    # 0.12 off: fails the clean (10 pp) gate, passes the final (15 pp) gate
    off12 = {"II": 0.42, "III": 0.38, "IV": 0.20}
    assert check_histogram_tolerance(target, off12, which="clean")["II"] is False
    assert all(check_histogram_tolerance(target, off12, which="final").values())
    with pytest.raises(AssertionError, match="tolerance"):
        check_histogram_tolerance(target, far, raise_on_fail=True)
    # missing measured class counts as 0
    assert check_histogram_tolerance({"I": 0.05}, {})["I"] is True
