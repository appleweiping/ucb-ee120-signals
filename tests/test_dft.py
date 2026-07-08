"""Lab 3 tests: our DFT/FFT must match numpy.fft to numerical precision."""

import numpy as np
import pytest

from ee120 import dft


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 64, 256])
def test_fft_matches_numpy(rng, n):
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    ref = np.fft.fft(x)
    assert np.allclose(dft.fft(x), ref, atol=1e-10)
    assert np.allclose(dft.fft_recursive(x), ref, atol=1e-10)


@pytest.mark.parametrize("n", [1, 3, 5, 7, 12, 100])
def test_dft_matches_numpy_any_length(rng, n):
    x = rng.normal(size=n)
    assert np.allclose(dft.dft(x), np.fft.fft(x), atol=1e-9)


def test_fft_rejects_non_power_of_two(rng):
    with pytest.raises(ValueError):
        dft.fft(rng.normal(size=6))


def test_ifft_roundtrip(rng):
    x = rng.normal(size=128) + 1j * rng.normal(size=128)
    assert np.allclose(dft.ifft(dft.fft(x)), x, atol=1e-10)


def test_idft_roundtrip(rng):
    x = rng.normal(size=17)
    assert np.allclose(dft.idft(dft.dft(x)), x, atol=1e-9)


def test_fft2_matches_numpy(rng):
    m = rng.normal(size=(16, 16))
    assert np.allclose(dft.fft2(m), np.fft.fft2(m), atol=1e-9)
    assert np.allclose(dft.ifft2(dft.fft2(m)), m, atol=1e-9)


def test_fftfreq_matches_numpy():
    for n in [8, 9, 16, 33]:
        assert np.allclose(dft.fftfreq(n, d=0.5), np.fft.fftfreq(n, d=0.5))


def test_linearity(rng):
    a, b = rng.normal(size=32), rng.normal(size=32)
    lhs = dft.fft(3 * a + 2 * b)
    rhs = 3 * dft.fft(a) + 2 * dft.fft(b)
    assert np.allclose(lhs, rhs, atol=1e-10)


def test_parseval(rng):
    """Energy is conserved: sum|x|^2 == (1/N) sum|X|^2."""
    x = rng.normal(size=64)
    X = dft.fft(x)
    assert np.isclose(np.sum(np.abs(x) ** 2),
                      np.sum(np.abs(X) ** 2) / len(x), rtol=1e-10)


def test_magnitude_spectrum_locates_tone():
    fs, n = 500.0, 500
    t = np.arange(n) / fs
    x = 2.0 * np.sin(2 * np.pi * 50 * t)
    freqs, mag = dft.magnitude_spectrum(x, fs)
    peak = freqs[np.argmax(mag)]
    assert abs(peak - 50) < 1.0
    # single-sided amplitude of a sine of amplitude 2 should be ~2
    assert abs(mag.max() - 2.0) < 0.05
