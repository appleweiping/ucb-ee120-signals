"""Lab 2: sampling, aliasing and band-limited (sinc) reconstruction.

Sampling a continuous sinusoid of frequency ``f`` at rate ``fs`` produces a
discrete sequence indistinguishable from one at the *aliased* frequency

    f_alias = |f - fs * round(f / fs)|   in  [0, fs/2].

If ``f < fs/2`` (Nyquist), no aliasing occurs and the original signal can be
recovered exactly by the Whittaker-Shannon interpolation formula

    x(t) = sum_n  x[n] * sinc( (t - n*T) / T ),   T = 1/fs.
"""

from __future__ import annotations

import numpy as np


def alias_frequency(f: float, fs: float) -> float:
    """Apparent (aliased) frequency of a tone ``f`` sampled at ``fs``.

    Returns a value in ``[0, fs/2]``.
    """
    f_mod = f - fs * round(f / fs)
    return abs(f_mod)


def sample_signal(func, fs: float, duration: float):
    """Sample a continuous-time function ``func(t)`` at rate ``fs``.

    Returns ``(t, x)`` where ``t`` is the sample-time vector.
    """
    n = int(round(fs * duration))
    t = np.arange(n) / fs
    return t, func(t)


def sinc_reconstruct(samples: np.ndarray, fs: float,
                     t_query: np.ndarray) -> np.ndarray:
    """Reconstruct the continuous signal at ``t_query`` from ``samples``.

    Implements the ideal band-limited interpolation (Whittaker-Shannon). This
    recovers the original waveform exactly when the Nyquist criterion holds.
    """
    samples = np.asarray(samples, dtype=float)
    t_query = np.asarray(t_query, dtype=float)
    T = 1.0 / fs
    n = np.arange(len(samples))
    # Matrix of sinc kernels: rows = query times, cols = sample indices.
    arg = (t_query[:, None] - n[None, :] * T) / T
    return (samples[None, :] * np.sinc(arg)).sum(axis=1)


def nyquist_ok(f_max: float, fs: float) -> bool:
    """True iff a signal band-limited to ``f_max`` is Nyquist-sampled at ``fs``."""
    return fs > 2 * f_max
