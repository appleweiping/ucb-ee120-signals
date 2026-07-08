"""Shared signal-generation helpers used across the labs and tests."""

from __future__ import annotations

import numpy as np


def time_axis(fs: float, duration: float) -> np.ndarray:
    """Return a uniformly sampled time vector ``[0, duration)`` at rate ``fs``.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz.
    duration : float
        Length of the signal in seconds.
    """
    n = int(round(fs * duration))
    return np.arange(n) / fs


def sinusoid(f: float, fs: float, duration: float, amp: float = 1.0,
             phase: float = 0.0) -> np.ndarray:
    """A real sinusoid ``amp * cos(2*pi*f*t + phase)``."""
    t = time_axis(fs, duration)
    return amp * np.cos(2 * np.pi * f * t + phase)


def unit_impulse(n: int, k: int = 0) -> np.ndarray:
    """Discrete unit impulse ``delta[m - k]`` of length ``n``."""
    x = np.zeros(n)
    if 0 <= k < n:
        x[k] = 1.0
    return x


def unit_step(n: int, k: int = 0) -> np.ndarray:
    """Discrete unit step ``u[m - k]`` of length ``n``."""
    x = np.zeros(n)
    x[max(k, 0):] = 1.0
    return x


def square_wave(f: float, fs: float, duration: float, amp: float = 1.0,
                n_harmonics: int = 25) -> np.ndarray:
    """Band-limited square wave built from its odd-harmonic Fourier series.

    Using a finite harmonic sum keeps the signal band-limited, which is the
    honest way to sample it without aliasing artefacts.
    """
    t = time_axis(fs, duration)
    y = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        h = 2 * k - 1  # odd harmonics only
        y += np.sin(2 * np.pi * h * f * t) / h
    return amp * (4 / np.pi) * y


def add_noise(x: np.ndarray, snr_db: float, seed: int | None = None) -> np.ndarray:
    """Add white Gaussian noise to ``x`` at the requested SNR (in dB)."""
    rng = np.random.default_rng(seed)
    sig_power = np.mean(x ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape)
    return x + noise


def snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    """Signal-to-noise ratio in dB between a clean ``reference`` and ``test``.

    Defined as ``10 log10( ||reference||^2 / ||reference - test||^2 )``.
    """
    reference = np.asarray(reference, dtype=float)
    test = np.asarray(test, dtype=float)
    err = reference - test
    num = np.sum(reference ** 2)
    den = np.sum(err ** 2)
    if den == 0:
        return np.inf
    return 10.0 * np.log10(num / den)
