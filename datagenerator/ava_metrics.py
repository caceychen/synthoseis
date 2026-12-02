"""AVO target-vs-measured reporting utilities.

Confusion matrices, class-distribution histograms and hit-rate / histogram
tolerance checks. Pure numpy; nothing here is used by the default pipeline.

Ported from geocrawler-datagenerator ``datagenerator/ava_metrics.py``
(Cacey Chen, commit fe41bd7, 2026-05-14). Change on port: the confusion
matrix is filled with one ``np.bincount`` instead of a per-class double loop
(same counts; tested against the loop).

Usage::

    from datagenerator.ava_metrics import (
        ava_confusion_matrix,
        ava_histogram,
        check_hit_rate,
        check_histogram_tolerance,
    )
"""
from __future__ import annotations

from typing import Any

import numpy as np

# AVO class names in canonical order (index = code - 1 for codes 1..5); same
# encoding as ``datagenerator.ava.AVA_CLASS_CODES``.
AVO_CLASS_NAMES = ["I", "IIp", "II", "III", "IV"]
AVO_CLASS_CODES = {name: i + 1 for i, name in enumerate(AVO_CLASS_NAMES)}
AVO_CODE_NAMES = {v: k for k, v in AVO_CLASS_CODES.items()}


def ava_confusion_matrix(
    target: np.ndarray,
    measured: np.ndarray,
    *,
    class_codes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Per-class confusion matrix of AVO target vs measured labels.

    Parameters
    ----------
    target, measured:
        Integer-coded label arrays with the same shape. 0 = UNKNOWN /
        non-closure voxel.
    class_codes:
        Mapping from class name to integer code. Defaults to
        ``AVO_CLASS_CODES``.

    Returns
    -------
    dict with keys:
        - ``matrix``: int64 array ``(n_classes, n_classes)``; rows = target,
          columns = measured. Voxels whose target or measured code is not in
          ``class_codes`` (e.g. 0) are not counted.
        - ``class_names``: list of class names (row/column order)
        - ``per_class_hit_rate``: class name -> diagonal / row sum (NaN if
          the class has no target voxels)
        - ``overall_hit_rate``: fraction of voxels with both codes > 0 where
          target == measured (NaN if there are none)
    """
    if class_codes is None:
        class_codes = AVO_CLASS_CODES

    target = np.asarray(target)
    measured = np.asarray(measured)
    if target.shape != measured.shape:
        raise ValueError(f"target shape {target.shape} != measured shape {measured.shape}")

    names = list(class_codes.keys())
    codes = np.array([class_codes[n] for n in names], dtype=np.int64)
    n = len(names)

    t_flat = target.ravel().astype(np.int64, copy=False)
    m_flat = measured.ravel().astype(np.int64, copy=False)

    # Map codes -> row/column index (-1 for codes outside class_codes).
    t_idx = np.full(t_flat.shape, -1, dtype=np.int64)
    m_idx = np.full(m_flat.shape, -1, dtype=np.int64)
    for i, code in enumerate(codes):
        t_idx[t_flat == code] = i
        m_idx[m_flat == code] = i
    keep = (t_idx >= 0) & (m_idx >= 0)
    matrix = np.bincount(
        t_idx[keep] * n + m_idx[keep], minlength=n * n
    ).reshape(n, n).astype(np.int64)

    per_class: dict[str, float] = {}
    for i, name in enumerate(names):
        row_sum = int(matrix[i].sum())
        per_class[name] = float("nan") if row_sum == 0 else float(matrix[i, i]) / row_sum

    # Overall hit rate (exclude 0/UNKNOWN)
    valid_mask = (t_flat > 0) & (m_flat > 0)
    if valid_mask.any():
        overall = float(np.sum(t_flat[valid_mask] == m_flat[valid_mask])) / valid_mask.sum()
    else:
        overall = float("nan")

    return {
        "matrix": matrix,
        "class_names": names,
        "per_class_hit_rate": per_class,
        "overall_hit_rate": overall,
    }


def ava_histogram(
    labels: np.ndarray,
    *,
    class_codes: dict[str, int] | None = None,
    normalize: bool = True,
) -> dict[str, float]:
    """Class-distribution histogram of a label array.

    Parameters
    ----------
    labels:
        Integer-coded AVO label array. 0 = non-closure / UNKNOWN.
    normalize:
        If True, fractions of the voxels with a code > 0 (sums to 1.0 when
        every non-zero code is in ``class_codes``); otherwise raw counts.
    """
    if class_codes is None:
        class_codes = AVO_CLASS_CODES

    hist: dict[str, float] = {}
    flat = np.asarray(labels).ravel()
    total = int(np.sum(flat > 0))
    for name, code in class_codes.items():
        count = int(np.sum(flat == code))
        hist[name] = (count / total if normalize and total > 0 else float(count))
    return hist


def check_hit_rate(
    confusion_result: dict[str, Any],
    *,
    min_hit_rate: float = 0.50,
    raise_on_fail: bool = False,
) -> dict[str, bool]:
    """Check that per-class hit rates meet ``min_hit_rate``.

    Classes without samples (NaN rate) pass vacuously. With
    ``raise_on_fail`` an ``AssertionError`` lists the failing classes.
    Returns class name -> bool (True = passes).
    """
    results: dict[str, bool] = {}
    for name, rate in confusion_result["per_class_hit_rate"].items():
        if np.isnan(rate):
            results[name] = True  # No samples — pass vacuously
        else:
            results[name] = rate >= min_hit_rate
    if raise_on_fail:
        failures = [n for n, ok in results.items() if not ok]
        if failures:
            rates = confusion_result["per_class_hit_rate"]
            raise AssertionError(
                f"AVO hit-rate gate failed for {failures}. "
                f"Rates: { {k: f'{v:.2%}' for k, v in rates.items()} }. "
                f"Minimum: {min_hit_rate:.0%}"
            )
    return results


def check_histogram_tolerance(
    target_hist: dict[str, float],
    measured_hist: dict[str, float],
    *,
    clean_tol_pct: float = 10.0,
    final_tol_pct: float = 15.0,
    which: str = "clean",
    raise_on_fail: bool = False,
) -> dict[str, bool]:
    """Check fractional class histograms agree within a tolerance.

    ``which="clean"`` uses ``clean_tol_pct`` (default +/-10 percentage points),
    anything else ``final_tol_pct`` (+/-15). Classes are those of
    ``target_hist``; a class missing from ``measured_hist`` counts as 0.
    """
    tol = (clean_tol_pct if which == "clean" else final_tol_pct) / 100.0
    results: dict[str, bool] = {}
    failures: list[str] = []
    for name in target_hist:
        t = target_hist.get(name, 0.0)
        m = measured_hist.get(name, 0.0)
        diff = abs(t - m)
        ok = diff <= tol
        results[name] = ok
        if not ok:
            failures.append(f"{name}: |{t:.1%} - {m:.1%}| = {diff:.1%} > {tol:.1%}")
    if raise_on_fail and failures:
        raise AssertionError(
            f"AVO histogram tolerance ({which}) failed: {failures}"
        )
    return results
