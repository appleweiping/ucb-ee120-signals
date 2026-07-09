"""Lab 3 -- The FFT from scratch.

Demonstrates:
  * our DFT, recursive FFT and iterative FFT all match numpy.fft to ~1e-12,
  * the O(N log N) FFT is dramatically faster than the O(N^2) DFT,
  * spectral analysis: recover the frequencies of a multi-tone signal.

Run:  python labs/lab3_fft.py
Saves results/lab3_fft.png and results/lab3_timing.png.
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ee120 import dft  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)
    rng = np.random.default_rng(0)

    # --- 1. Correctness vs numpy ------------------------------------------- #
    r = rng.normal(size=256) + 1j * rng.normal(size=256)
    ref = np.fft.fft(r)
    errs = {
        "dft": np.max(np.abs(dft.dft(r) - ref)),
        "fft_recursive": np.max(np.abs(dft.fft_recursive(r) - ref)),
        "fft_iterative": np.max(np.abs(dft.fft(r) - ref)),
    }
    for name, e in errs.items():
        print(f"[correct] {name:14s} max abs error vs numpy = {e:.2e}")
    inv_err = np.max(np.abs(dft.ifft(dft.fft(r)) - r))
    print(f"[correct] ifft(fft(x)) round-trip error = {inv_err:.2e}")

    # --- 2. Timing: DFT vs FFT vs numpy (best-of-N to reduce OS jitter) ----- #
    def best_time(fn, x, repeats=5):
        best = float("inf")
        for _ in range(repeats):
            s = time.perf_counter()
            fn(x)
            best = min(best, time.perf_counter() - s)
        return best

    sizes = [64, 128, 256, 512, 1024]
    t_dft, t_fft, t_np = [], [], []
    for N in sizes:
        x = rng.normal(size=N)
        t_dft.append(best_time(dft.dft, x))
        t_fft.append(best_time(dft.fft, x))
        t_np.append(best_time(np.fft.fft, x))
    speedup = t_dft[-1] / t_fft[-1]
    print(f"[timing] N={sizes[-1]}: DFT {t_dft[-1]*1e3:.2f} ms, "
          f"our FFT {t_fft[-1]*1e3:.2f} ms, numpy {t_np[-1]*1e3:.3f} ms")
    print(f"[timing] our FFT is {speedup:.1f}x faster than our DFT at N={sizes[-1]}")

    # --- 3. Spectral analysis of a multi-tone signal ----------------------- #
    # fs == N gives 1 Hz bins so the tones land exactly on FFT bins.
    fs = 1000.0
    N = 1000
    t = np.arange(N) / fs
    tones = [(50, 1.0), (120, 0.5), (300, 0.8)]
    x = sum(a * np.sin(2 * np.pi * f * t) for f, a in tones)
    freqs, mag = dft.magnitude_spectrum(x, fs)
    # locate well-separated spectral peaks above a threshold
    peak_idx, _ = find_peaks(mag, height=0.1, distance=5)
    found = sorted(int(round(freqs[p])) for p in peak_idx)
    print(f"[spectrum] tones present:   {[f for f, _ in tones]}")
    print(f"[spectrum] tones recovered: {found}")

    # --- figures ----------------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(freqs, mag)
    for f, _ in tones:
        ax.axvline(f, ls="--", c="r", alpha=0.4)
    ax.set(title="Lab 3 — Single-sided magnitude spectrum (peaks = input tones)",
           xlabel="frequency (Hz)", ylabel="magnitude", xlim=(0, 400))
    fig.tight_layout()
    out1 = os.path.join(RESULTS, "lab3_fft.png")
    fig.savefig(out1, dpi=110); print(f"[fig] saved {out1}")

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.loglog(sizes, t_dft, "o-", label="our DFT  O(N^2)")
    ax2.loglog(sizes, t_fft, "s-", label="our FFT  O(N log N)")
    ax2.loglog(sizes, t_np, "^-", label="numpy.fft")
    ax2.set(title="Lab 3 — Runtime scaling: DFT vs FFT", xlabel="N",
            ylabel="time (s)"); ax2.legend(); ax2.grid(True, which="both", alpha=0.3)
    fig2.tight_layout()
    out2 = os.path.join(RESULTS, "lab3_timing.png")
    fig2.savefig(out2, dpi=110); print(f"[fig] saved {out2}")

    return {
        "max_err": {k: float(v) for k, v in errs.items()},
        "roundtrip_err": float(inv_err),
        "fft_vs_dft_speedup": float(speedup),
        "tones_recovered": found,
    }


if __name__ == "__main__":
    print(main())
