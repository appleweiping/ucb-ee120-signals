"""Lab 1 tests: difference-equation LTI systems."""

import numpy as np
import pytest
from scipy.signal import lfilter as scipy_lfilter

from ee120 import lti


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def test_lfilter_matches_scipy_iir(rng):
    b, a = [0.2, 0.1], [1.0, -0.8, 0.15]
    x = rng.normal(size=100)
    assert np.allclose(lti.lfilter(b, a, x), scipy_lfilter(b, a, x))


def test_lfilter_matches_scipy_fir(rng):
    b, a = [0.25, 0.25, 0.25, 0.25], [1.0]
    x = rng.normal(size=50)
    assert np.allclose(lti.lfilter(b, a, x), scipy_lfilter(b, a, x))


def test_impulse_response_analytic():
    """First-order low-pass y[n]=a y[n-1]+(1-a)x[n] has h[n]=(1-a)a^n."""
    a_coef = 0.7
    h = lti.impulse_response([1 - a_coef], [1.0, -a_coef], 40)
    n = np.arange(40)
    assert np.allclose(h, (1 - a_coef) * a_coef ** n, atol=1e-12)


def test_step_response_final_value():
    a_coef = 0.9
    s = lti.step_response([1 - a_coef], [1.0, -a_coef], 200)
    assert abs(s[-1] - 1.0) < 1e-3


def test_stability_detection():
    assert lti.is_bibo_stable([1.0, -0.5])          # pole at 0.5, stable
    assert not lti.is_bibo_stable([1.0, -1.5])      # pole at 1.5, unstable
    assert lti.is_bibo_stable([1.0])                # pure FIR, always stable


def test_freq_response_lowpass_dc_gain():
    a_coef = 0.8
    w = np.array([0.0, np.pi])
    H = lti.freq_response([1 - a_coef], [1.0, -a_coef], w)
    assert abs(abs(H[0]) - 1.0) < 1e-9          # unity gain at DC
    assert abs(H[1]) < abs(H[0])                # attenuated at Nyquist


def test_freq_response_matches_fft_of_impulse():
    """H(e^{jw}) sampled on the DFT grid equals the FFT of the impulse response."""
    b, a = [0.2, 0.1], [1.0, -0.6]
    n = 256
    h = lti.impulse_response(b, a, n)
    w = 2 * np.pi * np.arange(n) / n
    H = lti.freq_response(b, a, w)
    assert np.allclose(H, np.fft.fft(h), atol=1e-3)
