"""Normalised stacks keep amplitude ratios (AVO) unless the legacy histogram mapping is chosen."""
import numpy as np
import pytest

from datagenerator.Seismic import normalise_stacks


def _stacks():
    rng = np.random.default_rng(3)
    base = rng.standard_normal((8, 8, 64)) ** 3  # heavy-tailed like reflectivity
    return np.stack([base * 1.0, base * 1.6, base * 2.5])  # amplitude grows with angle


def test_default_is_linear_and_preserves_amplitude_ratios():
    data = _stacks()
    out = normalise_stacks(data.copy())
    assert out.mean() == pytest.approx(0, abs=1e-6) and out.std() == pytest.approx(1, rel=1e-5)
    ratios = [np.std(out[i]) / np.std(out[0]) for i in range(3)]
    assert ratios == pytest.approx([1.0, 1.6, 2.5], rel=1e-4)


def test_legacy_histogram_equalisation_distorts_ratios():
    data = _stacks()
    np.random.seed(0)
    out = normalise_stacks(data.copy(), legacy=True)
    ratio = np.std(out[2]) / np.std(out[0])
    assert abs(ratio - 2.5) > 0.2
