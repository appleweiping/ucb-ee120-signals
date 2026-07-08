"""Lab 5 tests: frequency-domain image denoising must improve SNR."""

import numpy as np
import pytest

from ee120 import denoise


@pytest.fixture
def scene():
    clean = denoise.make_starfield(size=128, n_stars=40, seed=0)
    # stripe_freq=10 places the interference peak INSIDE the low-pass passband
    # (radial freq ~0.11 < cutoff 0.15) so only the notch filter can remove it.
    noisy = denoise.corrupt(clean, gaussian_std=0.08, stripe_amp=0.4,
                            stripe_freq=10, seed=1)
    return clean, noisy


def test_denoising_improves_snr(scene):
    clean, noisy = scene
    restored = denoise.frequency_denoise(noisy, lowpass_cutoff=0.15)
    assert denoise.snr(clean, restored) > denoise.snr(clean, noisy) + 3.0


def test_denoising_improves_psnr(scene):
    clean, noisy = scene
    restored = denoise.frequency_denoise(noisy, lowpass_cutoff=0.15)
    assert denoise.psnr(clean, restored) > denoise.psnr(clean, noisy) + 3.0


def test_notch_helps_against_periodic_noise(scene):
    clean, noisy = scene
    with_notch = denoise.frequency_denoise(noisy, use_notch=True)
    without = denoise.frequency_denoise(noisy, use_notch=False)
    # the periodic stripes are what the notch targets
    assert denoise.snr(clean, with_notch) > denoise.snr(clean, without)


def test_snr_identity_is_infinite():
    x = denoise.make_starfield(32, 5, seed=2)
    assert np.isinf(denoise.snr(x, x))
    assert np.isinf(denoise.psnr(x, x))


def test_snr_monotonic():
    clean = denoise.make_starfield(64, 10, seed=3)
    a = clean + np.random.default_rng(0).normal(0, 0.05, clean.shape)
    b = clean + np.random.default_rng(0).normal(0, 0.20, clean.shape)
    assert denoise.snr(clean, a) > denoise.snr(clean, b)


def test_starfield_range():
    img = denoise.make_starfield(64, 20)
    assert img.min() >= 0.0 and img.max() <= 1.0
