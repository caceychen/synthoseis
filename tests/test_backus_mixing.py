"""Backus mixing uses the vertical P (C33) and shear (C44) moduli."""
import numpy as np
import pytest

from rockphysics.RockPropertyModels import EndMemberMixing, RockProperties


def test_backus_vertical_velocities():
    shale = RockProperties(np.array([2.4]), np.array([3000.0]), np.array([1000.0]))
    sand = RockProperties(np.array([2.2]), np.array([2000.0]), np.array([1300.0]))
    mix = EndMemberMixing(shale, sand, np.array([0.5]))
    mix.backus_moduli_mixing()
    m1, m2 = 2.4 * 3000.0**2, 2.2 * 2000.0**2  # P moduli (rho * Vp^2)
    s1, s2 = 2.4 * 1000.0**2, 2.2 * 1300.0**2
    rho = 2.3
    c33 = 1.0 / (0.5 / m1 + 0.5 / m2)
    c44 = 1.0 / (0.5 / s1 + 0.5 / s2)
    assert mix.vp[0] == pytest.approx(np.sqrt(c33 / rho), rel=1e-6)
    assert mix.vp[0] == pytest.approx(2331.75, abs=0.05)
    assert mix.vs[0] == pytest.approx(np.sqrt(c44 / rho), rel=1e-6)


def test_backus_end_members_are_unchanged():
    shale = RockProperties(np.array([2.4]), np.array([3000.0]), np.array([1000.0]))
    sand = RockProperties(np.array([2.2]), np.array([2000.0]), np.array([1300.0]))
    for ng, want in ((0.0, (3000.0, 1000.0)), (1.0, (2000.0, 1300.0))):
        mix = EndMemberMixing(shale, sand, np.array([ng]))
        mix.backus_moduli_mixing()
        assert (mix.vp[0], mix.vs[0]) == pytest.approx(want, rel=1e-6)
