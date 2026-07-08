"""Lab 2 tests: aliasing formula and band-limited reconstruction."""

import numpy as np
import pytest

from ee120 import sampling as sp


@pytest.mark.parametrize("f,fs,expected", [
    (90, 100, 10),
    (30, 50, 20),
    (1200, 1000, 200),
    (60, 50, 10),
    (5, 20, 5),        # below Nyquist -> unchanged
])
def test_alias_frequency(f, fs, expected):
    assert np.isclose(sp.alias_frequency(f, fs), expected)


def test_alias_in_range():
    rng = np.random.default_rng(0)
    fs = 44100.0
    for f in rng.uniform(0, 1e5, size=50):
        fa = sp.alias_frequency(f, fs)
        assert 0 <= fa <= fs / 2 + 1e-9


def test_sinc_reconstruction_above_nyquist():
    f0, fs = 5.0, 60.0        # highest tone 10 Hz, fs=60 > 20
    sig = lambda t: np.cos(2 * np.pi * f0 * t) + 0.5 * np.cos(2 * np.pi * 2 * f0 * t)
    t_samp, x = sp.sample_signal(sig, fs, 2.0)
    tq = np.linspace(0.4, 1.6, 500)
    rec = sp.sinc_reconstruct(x, fs, tq)
    assert np.max(np.abs(rec - sig(tq))) < 0.05


def test_reconstruction_recovers_samples():
    """Reconstruction at the sample instants returns the samples themselves."""
    fs = 40.0
    sig = lambda t: np.sin(2 * np.pi * 3 * t)
    t_samp, x = sp.sample_signal(sig, fs, 1.0)
    rec = sp.sinc_reconstruct(x, fs, t_samp)
    assert np.allclose(rec, x, atol=1e-9)


def test_nyquist_predicate():
    assert sp.nyquist_ok(f_max=10, fs=30)
    assert not sp.nyquist_ok(f_max=10, fs=15)
