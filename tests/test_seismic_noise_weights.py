"""Hilterman noise weights used by the angle stacks (``Seismic.add_weighted_noise``)."""
import math

import numpy as np
import pytest

from datagenerator.Seismic import hilterman_noise_weights


@pytest.mark.parametrize("angle_deg", [0, 7, 15, 18, 24, 45])
def test_weights_use_the_angle_in_radians(angle_deg):
    near, far = hilterman_noise_weights(angle_deg)
    assert near == pytest.approx(np.cos(np.deg2rad(angle_deg)) ** 2, abs=1e-12)
    assert far == pytest.approx(np.sin(np.deg2rad(angle_deg)) ** 2, abs=1e-12)
    assert near + far == pytest.approx(1.0)


def test_weights_move_monotonically_from_near_to_far_noise():
    near = [hilterman_noise_weights(a)[0] for a in (0, 7, 15, 24, 45)]
    assert near == sorted(near, reverse=True)
    assert near[-1] == pytest.approx(0.5)


def test_legacy_reproduces_the_original_degree_bug():
    # The original code called math.cos/sin on the angle in degrees.
    for a in (7, 15, 24):
        assert hilterman_noise_weights(a, legacy=True) == (math.cos(a) ** 2, math.sin(a) ** 2)
    assert hilterman_noise_weights(18, legacy=True)[0] == pytest.approx(0.436, abs=1e-3)
    assert hilterman_noise_weights(18)[0] == pytest.approx(0.9045, abs=1e-3)


def _stack_noise_correlation(legacy, angles=(7, 15, 24), n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    n0, n45 = rng.standard_normal(n), rng.standard_normal(n)
    mixes = []
    for a in angles:
        w_near, w_far = hilterman_noise_weights(a, legacy=legacy)
        mixes.append(n0 * w_near + n45 * w_far)
    return np.corrcoef(mixes)


def test_noise_of_nearby_stacks_is_correlated_only_with_the_fix():
    fixed = _stack_noise_correlation(legacy=False)
    legacy = _stack_noise_correlation(legacy=True)
    assert fixed[0, 1] > 0.99 and fixed[0, 2] > 0.98  # 7-15, 7-24 degrees
    assert legacy[0, 2] < 0.8  # default angles: far noise drifts away from near/mid
    # Other angles are worse: 5 and 25 degrees get almost unrelated noise (Rust docs: 0.105).
    assert _stack_noise_correlation(legacy=False, angles=(5, 25))[0, 1] > 0.97
    assert abs(_stack_noise_correlation(legacy=True, angles=(5, 25))[0, 1]) < 0.2


def test_config_flag_is_validated(tmp_path):
    from datagenerator.Parameters import Parameters
    from tests.test_reproducibility import _base_config

    p = Parameters(_base_config(tmp_path, legacy_noise_angle_weights="yes"), test_mode=50)
    with pytest.raises(ValueError, match="legacy_noise_angle_weights"):
        p.setup_model(seed=1)


def test_noise_mask_starts_at_the_seabed():
    from datagenerator.Seismic import noise_mask_top

    seabed = np.array([[38.0, 50.0]])  # samples
    np.testing.assert_array_equal(noise_mask_top(seabed, 4), seabed)
    # Legacy: seabed / (digi + 15) * digi = 0.21 x the seabed sample at 4 ms (mostly water column).
    np.testing.assert_allclose(noise_mask_top(seabed, 4, legacy=True), seabed * 4 / 19)


def test_seabed_flag_is_validated(tmp_path):
    from datagenerator.Parameters import Parameters
    from tests.test_reproducibility import _base_config

    p = Parameters(_base_config(tmp_path, legacy_noise_seabed=1), test_mode=50)
    with pytest.raises(ValueError, match="legacy_noise_seabed"):
        p.setup_model(seed=1)
