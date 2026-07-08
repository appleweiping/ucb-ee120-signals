"""Lab 4 -- Heart-rate estimation from a PPG signal.

Demonstrates that the frequency-domain estimator recovers a known heart rate
from a noisy, baseline-wandering PPG-style signal across a sweep of true rates.

Run:  python labs/lab4_heart_rate.py
Saves results/lab4_heart_rate.png.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ee120 import ppg  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)
    fs = 30.0          # typical phone-camera frame rate
    duration = 20.0    # seconds -> 0.05 Hz (=3 bpm) frequency resolution

    # --- Sweep true heart rates, measure estimation error ------------------ #
    true_bpms = [48, 60, 72, 84, 96, 120, 150]
    rows = []
    print("[hr] true bpm | estimated bpm | abs error")
    for bpm in true_bpms:
        sig = ppg.synthesize_ppg(bpm, fs=fs, duration=duration,
                                 noise_std=0.05, baseline_wander=0.3, seed=bpm)
        est = ppg.estimate_heart_rate(sig, fs)
        rows.append((bpm, est, abs(est - bpm)))
        print(f"[hr]   {bpm:6d}   |   {est:8.2f}    |  {abs(est-bpm):.2f}")
    max_err = max(r[2] for r in rows)
    mean_err = float(np.mean([r[2] for r in rows]))
    # frequency resolution sets the floor on accuracy: fs/N in bpm
    resolution_bpm = 60.0 * fs / int(fs * duration)
    print(f"[hr] max error {max_err:.2f} bpm, mean {mean_err:.2f} bpm "
          f"(FFT bin resolution = {resolution_bpm:.1f} bpm)")

    # --- Detailed view for one rate ---------------------------------------- #
    bpm = 72
    sig = ppg.synthesize_ppg(bpm, fs=fs, duration=duration, seed=bpm)
    filtered = ppg.bandpass_fft(sig, fs, 0.7, 3.0)
    n = len(sig)
    X = np.abs(np.fft.rfft(sig - sig.mean())) / n
    freqs = np.fft.rfftfreq(n, 1 / fs)
    est = ppg.estimate_heart_rate(sig, fs)

    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    t = np.arange(n) / fs
    ax[0].plot(t, sig, alpha=0.5, label="raw PPG (noisy + wander)")
    ax[0].plot(t, filtered + sig.mean(), lw=1.5, label="band-passed 0.7-3 Hz")
    ax[0].set(title=f"PPG signal (true {bpm} bpm)", xlabel="t (s)")
    ax[0].legend(loc="upper right")

    ax[1].plot(freqs * 60, X)
    ax[1].axvline(est, c="r", ls="--", label=f"detected {est:.1f} bpm")
    ax[1].axvline(bpm, c="g", ls=":", label=f"true {bpm} bpm")
    ax[1].set(title="Spectrum (x-axis in bpm)", xlabel="beats per minute",
              xlim=(0, 220)); ax[1].legend()
    fig.suptitle("Lab 4 — Heart-rate estimation from PPG")
    fig.tight_layout()
    out = os.path.join(RESULTS, "lab4_heart_rate.png")
    fig.savefig(out, dpi=110); print(f"[fig] saved {out}")

    return {
        "estimates": {int(b): float(e) for b, e, _ in rows},
        "max_abs_error_bpm": float(max_err),
        "mean_abs_error_bpm": mean_err,
        "fft_resolution_bpm": float(resolution_bpm),
    }


if __name__ == "__main__":
    print(main())
