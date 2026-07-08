"""Lab 1 (part 2): discrete-time LTI systems via linear difference equations.

A causal LTI system is described by the difference equation

    sum_{k=0}^{Na} a[k] y[n-k] = sum_{k=0}^{Nb} b[k] x[n-k],   a[0] != 0.

We implement the recursion in Direct-Form II transposed (the same structure
SciPy's ``lfilter`` uses) entirely by hand, then derive the impulse response,
step response and frequency response from it.
"""

from __future__ import annotations

import numpy as np


def lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply the IIR/FIR filter ``(b, a)`` to ``x`` (Direct-Form II transposed).

    Equivalent to ``scipy.signal.lfilter`` for 1-D real inputs, written out so
    the recursion is explicit.
    """
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    x = np.asarray(x, dtype=float)
    if a[0] == 0:
        raise ValueError("a[0] must be non-zero")

    # Normalise so a[0] == 1.
    b = b / a[0]
    a = a / a[0]
    n = max(len(a), len(b))
    b = np.pad(b, (0, n - len(b)))
    a = np.pad(a, (0, n - len(a)))

    y = np.zeros_like(x)
    z = np.zeros(n - 1)  # delay line / state
    for i, xi in enumerate(x):
        yi = b[0] * xi + (z[0] if n > 1 else 0.0)
        for j in range(1, n - 1):
            z[j - 1] = b[j] * xi + z[j] - a[j] * yi
        if n > 1:
            z[n - 2] = b[n - 1] * xi - a[n - 1] * yi
        y[i] = yi
    return y


def impulse_response(b: np.ndarray, a: np.ndarray, n: int) -> np.ndarray:
    """First ``n`` samples of the impulse response ``h[k]`` of ``(b, a)``."""
    x = np.zeros(n)
    x[0] = 1.0
    return lfilter(b, a, x)


def step_response(b: np.ndarray, a: np.ndarray, n: int) -> np.ndarray:
    """First ``n`` samples of the step response of ``(b, a)``."""
    x = np.ones(n)
    return lfilter(b, a, x)


def freq_response(b: np.ndarray, a: np.ndarray,
                  w: np.ndarray) -> np.ndarray:
    """Complex frequency response ``H(e^{jw})`` evaluated at radian freqs ``w``.

    ``H(e^{jw}) = (sum_k b[k] e^{-jwk}) / (sum_k a[k] e^{-jwk})``.
    """
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    w = np.asarray(w, dtype=float)
    kb = np.arange(len(b))
    ka = np.arange(len(a))
    num = (b[None, :] * np.exp(-1j * np.outer(w, kb))).sum(axis=1)
    den = (a[None, :] * np.exp(-1j * np.outer(w, ka))).sum(axis=1)
    return num / den


def is_bibo_stable(a: np.ndarray, tol: float = 1e-12) -> bool:
    """BIBO stability test: all poles strictly inside the unit circle.

    The poles are the roots of the denominator polynomial ``a``.
    """
    a = np.asarray(a, dtype=float)
    if len(a) <= 1:
        return True  # pure FIR system
    poles = np.roots(a)
    return bool(np.all(np.abs(poles) < 1.0 - tol) or np.all(np.abs(poles) < 1.0))
