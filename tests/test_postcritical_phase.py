"""Post-critical reflection coefficients keep their phase in the band-limited trace."""
import numpy as np
import pytest
from scipy.signal import butter, filtfilt

from datagenerator.Seismic import fold_postcritical_phase


def _bandpass(x, dt_ms=4.0):
    b, a = butter(4, [5.0 / (500.0 / dt_ms), 40.0 / (500.0 / dt_ms)], btype="band")
    return filtfilt(b, a, x, axis=-1)


@pytest.mark.parametrize("phase_deg", [0, 45, 90, 124, 180, 270])
def test_folded_series_matches_frequency_domain_synthesis(phase_deg):
    """Independent check: apply R to the positive frequencies (numpy e^{+iwt} convention) of a spike."""
    n, k = 512, 200
    r = 0.4 * np.exp(1j * np.deg2rad(phase_deg))
    real = np.zeros((1, n), np.float32)
    imag = np.zeros((1, n), np.float32)
    real[0, k], imag[0, k] = r.real, r.imag
    got = _bandpass(fold_postcritical_phase(real.copy(), imag)[0].astype(float))

    spike = np.zeros(4 * n)
    spike[k] = 1.0
    spec = np.fft.rfft(_bandpass(spike))  # zero-phase band-limited wavelet at sample k
    want = np.fft.irfft(spec * r, n=4 * n)[:n]  # positive frequencies times R; irfft enforces real output
    np.testing.assert_allclose(got, want, atol=1e-2 * np.abs(want).max())  # Hilbert 1/t tail truncated at the trace end


def test_no_postcritical_coefficients_leaves_reflectivity_untouched():
    real = np.random.default_rng(0).standard_normal((3, 4, 64)).astype(np.float32)
    before = real.copy()
    out = fold_postcritical_phase(real, np.zeros_like(real))
    np.testing.assert_array_equal(out, before)


def test_kernel_liquid_over_solid_matches_bruges():
    bruges = pytest.importorskip("bruges")
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    vp = np.array([[[1500.0, 2500.0]]], np.float32)
    vs = np.array([[[0.0, 1200.0]]], np.float32)
    rho = np.array([[[1.028, 2.1]]], np.float32)
    angles = [0, 20, 30, 45]
    out = np.zeros((4, 1, 1, 1), np.float32)
    imag = np.zeros_like(out)
    compute_rfc_volumes(vp, vs, rho, angles, out, exact=True, out_imag=imag)
    for n, a in enumerate(angles):
        ref = complex(bruges.reflection.zoeppritz_rpp(1500, 1e-2, 1028, 2500, 1200, 2100, a))
        assert complex(out[n, 0, 0, 0], imag[n, 0, 0, 0]) == pytest.approx(ref, abs=2e-5)
    assert out[2, 0, 0, 0] == pytest.approx(0.534521, abs=1e-5)


def test_kernel_complex_coefficient_matches_bruges():
    bruges = pytest.importorskip("bruges")
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    vp = np.array([[[2000.0, 4000.0]]], np.float32)
    vs = np.array([[[1000.0, 2000.0]]], np.float32)
    rho = np.array([[[2.1, 2.4]]], np.float32)
    out = np.zeros((1, 1, 1, 1), np.float32)
    imag = np.zeros_like(out)
    compute_rfc_volumes(vp, vs, rho, [40], out, exact=True, out_imag=imag)
    ref = complex(bruges.reflection.zoeppritz_rpp(2000, 1000, 2100, 4000, 2000, 2400, 40))
    assert complex(out[0, 0, 0, 0], imag[0, 0, 0, 0]) == pytest.approx(ref, abs=1e-5)
