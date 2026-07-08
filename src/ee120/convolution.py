"""Lab 1 (part 1): linear convolution implemented from scratch.

The convolution sum

    y[n] = sum_k  x[k] h[n - k]

is the single most important operation in the course: it is exactly how an LTI
system transforms its input given the impulse response ``h``.  Here we build it
by hand (no ``numpy.convolve``) and expose the three standard output modes.
"""

from __future__ import annotations

import numpy as np


def convolve_full(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full linear convolution of ``x`` and ``h``.

    The output has length ``len(x) + len(h) - 1``.  Implemented directly from
    the convolution sum so it is a genuine from-scratch version, not a wrapper.
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    nx, nh = len(x), len(h)
    if nx == 0 or nh == 0:
        return np.zeros(0)
    y = np.zeros(nx + nh - 1)
    # Accumulate each input sample's scaled, shifted copy of h.
    for k in range(nx):
        y[k:k + nh] += x[k] * h
    return y


def convolve(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """Convolve with ``mode`` in {"full", "same", "valid"}.

    * ``full``  -- entire overlap, length ``N + M - 1``.
    * ``same``  -- centred output the same length as ``x``.
    * ``valid`` -- only positions with complete overlap, length ``|N - M| + 1``.
    """
    full = convolve_full(x, h)
    nx, nh = len(x), len(h)
    if mode == "full":
        return full
    if mode == "same":
        start = (nh - 1) // 2
        return full[start:start + nx]
    if mode == "valid":
        n = max(nx, nh) - min(nx, nh) + 1
        start = min(nx, nh) - 1
        return full[start:start + n]
    raise ValueError(f"unknown mode {mode!r}")


def cross_correlate(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full cross-correlation ``(x * flip(h))`` -- handy for the PPG lab."""
    return convolve_full(x, np.asarray(h, dtype=float)[::-1])
