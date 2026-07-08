"""Lab 3: the DFT and a radix-2 Cooley-Tukey FFT, both from scratch.

The Discrete Fourier Transform of an N-point sequence is

    X[k] = sum_{n=0}^{N-1} x[n] * exp(-j 2*pi k n / N),   k = 0..N-1.

Computing this directly costs O(N^2).  The Cooley-Tukey FFT recursively splits
the sum into even- and odd-indexed samples, giving O(N log N):

    X[k]        = E[k] + W_N^k O[k]
    X[k + N/2]  = E[k] - W_N^k O[k]

where E and O are the length-N/2 DFTs of the even/odd subsequences and
``W_N = exp(-j 2*pi / N)``.  We implement both a clear recursive version and a
cache-friendly iterative (bit-reversal + butterfly) version, plus 2-D
transforms for the image lab.  Everything is validated against ``numpy.fft``.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Direct DFT (O(N^2)) -- the definition, works for any length.
# --------------------------------------------------------------------------- #
def dft(x: np.ndarray) -> np.ndarray:
    """Direct DFT via the N x N Fourier matrix. O(N^2)."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    k = np.arange(n)
    w = np.exp(-2j * np.pi * np.outer(k, k) / n)  # Fourier matrix
    return w @ x


def idft(x: np.ndarray) -> np.ndarray:
    """Direct inverse DFT. O(N^2)."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    k = np.arange(n)
    w = np.exp(2j * np.pi * np.outer(k, k) / n)
    return (w @ x) / n


# --------------------------------------------------------------------------- #
# Recursive radix-2 Cooley-Tukey FFT (requires N a power of two). O(N log N).
# --------------------------------------------------------------------------- #
def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Recursive radix-2 FFT. ``len(x)`` must be a power of two."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    if not _is_pow2(n):
        raise ValueError("fft_recursive requires a power-of-two length")
    if n == 1:
        return x.copy()
    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n)
    t = twiddle * odd
    return np.concatenate([even + t, even - t])


# --------------------------------------------------------------------------- #
# Iterative radix-2 FFT (bit-reversal + in-place butterflies). O(N log N).
# --------------------------------------------------------------------------- #
def _bit_reverse_copy(x: np.ndarray) -> np.ndarray:
    n = len(x)
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=int)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return x[rev].astype(complex)


def fft(x: np.ndarray) -> np.ndarray:
    """Iterative radix-2 FFT. ``len(x)`` must be a power of two."""
    a = np.asarray(x, dtype=complex)
    n = len(a)
    if not _is_pow2(n):
        raise ValueError("fft requires a power-of-two length; use dft() otherwise")
    a = _bit_reverse_copy(a)
    length = 2
    while length <= n:
        half = length // 2
        w = np.exp(-2j * np.pi * np.arange(half) / length)
        for start in range(0, n, length):
            block = a[start:start + length]
            u = block[:half].copy()
            v = block[half:] * w
            a[start:start + half] = u + v
            a[start + half:start + length] = u - v
        length *= 2
    return a


def ifft(x: np.ndarray) -> np.ndarray:
    """Inverse FFT via conjugation trick: ``ifft(X) = conj(fft(conj(X)))/N``."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    return np.conjugate(fft(np.conjugate(x))) / n


# --------------------------------------------------------------------------- #
# 2-D transforms (separable): FFT along rows then columns. Used by Lab 5.
# --------------------------------------------------------------------------- #
def fft2(x: np.ndarray) -> np.ndarray:
    """2-D FFT of a matrix with power-of-two dimensions, from our 1-D fft."""
    x = np.asarray(x, dtype=complex)
    out = np.array([fft(row) for row in x])
    out = np.array([fft(col) for col in out.T]).T
    return out


def ifft2(x: np.ndarray) -> np.ndarray:
    """2-D inverse FFT matching :func:`fft2`."""
    x = np.asarray(x, dtype=complex)
    out = np.array([ifft(row) for row in x])
    out = np.array([ifft(col) for col in out.T]).T
    return out


def fftfreq(n: int, d: float = 1.0) -> np.ndarray:
    """Frequency bin centres for an N-point DFT (same convention as numpy)."""
    val = 1.0 / (n * d)
    results = np.empty(n, dtype=float)
    half = (n - 1) // 2 + 1
    results[:half] = np.arange(0, half)
    results[half:] = np.arange(-(n // 2), 0)
    return results * val


def magnitude_spectrum(x: np.ndarray, fs: float = 1.0):
    """Single-sided magnitude spectrum of a real signal.

    Returns ``(freqs, magnitude)`` for the non-negative frequencies only.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    X = np.fft.rfft(x)          # numpy used only as a fast helper here
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(X) / n
    # Double every bin except DC (and the Nyquist bin when n is even) to fold
    # the negative-frequency energy onto the single-sided spectrum.
    last = len(mag) - 1 if n % 2 == 0 else len(mag)
    mag[1:last] *= 2
    return freqs, mag
