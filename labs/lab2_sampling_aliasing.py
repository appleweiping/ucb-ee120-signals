"""Lab 2 -- Sampling and aliasing.

Demonstrates:
  * the aliasing formula: a 90 Hz tone sampled at 100 Hz masquerades as 10 Hz,
  * that a properly (Nyquist) sampled band-limited signal is recovered exactly
    by Whittaker-Shannon sinc interpolation,
  * that under-sampling below Nyquist destroys the signal.

Run:  python labs/lab2_sampling_aliasing.py
Saves results/lab2_sampling.png.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ee120 import sampling as sp  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)

    # --- 1. Aliasing formula ----------------------------------------------- #
    cases = [(90, 100), (30, 50), (1200, 1000), (60, 50)]
    print("[alias] f (Hz) | fs (Hz) | apparent f (Hz)")
    aliases = {}
    for f, fs in cases:
        fa = sp.alias_frequency(f, fs)
        aliases[f"{f}@{fs}"] = fa
        print(f"[alias]   {f:5d} |  {fs:5d} |  {fa:6.1f}")

    # --- 2. Perfect reconstruction above Nyquist --------------------------- #
    f0 = 5.0
    f_max = 2 * f0          # highest component is the 2nd tone at 10 Hz
    fs_ok = 60.0            # strictly > 2*f_max = 20, Nyquist satisfied
    duration = 2.0          # longer record -> less sinc-truncation at the edges
    sig = lambda t: np.cos(2 * np.pi * f0 * t) + 0.5 * np.cos(2 * np.pi * 2 * f0 * t)
    t_samp, x_samp = sp.sample_signal(sig, fs_ok, duration)
    t_dense = np.linspace(0, duration, 4000, endpoint=False)
    x_true = sig(t_dense)
    x_rec = sp.sinc_reconstruct(x_samp, fs_ok, t_dense)
    # ignore edges where the finite (truncated) interpolation sum is inaccurate
    m = (t_dense > 0.3) & (t_dense < duration - 0.3)
    rec_err = np.max(np.abs(x_rec[m] - x_true[m]))
    print(f"[recon] Nyquist OK ({fs_ok} Hz > 2*f_max={2*f_max}): "
          f"max reconstruction error = {rec_err:.2e}")

    # --- 3. Under-sampling breaks reconstruction --------------------------- #
    fs_bad = 12.0           # < 2*f_max=20, the 10 Hz component aliases
    t_bad, x_bad = sp.sample_signal(sig, fs_bad, duration)
    x_rec_bad = sp.sinc_reconstruct(x_bad, fs_bad, t_dense)
    bad_err = np.max(np.abs(x_rec_bad[m] - x_true[m]))
    print(f"[recon] Under-sampled ({fs_bad} Hz < 2*f_max=20): max error = "
          f"{bad_err:.3f} (reconstruction fails)")

    # --- figure ------------------------------------------------------------ #
    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    ax[0].plot(t_dense, x_true, "grey", label="true signal", lw=1)
    ax[0].plot(t_samp, x_samp, "ro", ms=4, label=f"samples @ {fs_ok:.0f} Hz")
    ax[0].plot(t_dense, x_rec, "b--", label="sinc reconstruction")
    ax[0].set(title=f"Nyquist OK: exact recovery (err {rec_err:.1e})",
              xlabel="t (s)"); ax[0].legend(loc="upper right")

    ax[1].plot(t_dense, x_true, "grey", label="true signal", lw=1)
    ax[1].plot(t_bad, x_bad, "ro", ms=4, label=f"samples @ {fs_bad:.0f} Hz")
    ax[1].plot(t_dense, x_rec_bad, "r--", label="reconstruction (aliased)")
    ax[1].set(title=f"Under-sampled: aliasing (err {bad_err:.2f})", xlabel="t (s)")
    ax[1].legend(loc="upper right")
    fig.suptitle("Lab 2 — Sampling & Aliasing")
    fig.tight_layout()
    out = os.path.join(RESULTS, "lab2_sampling.png")
    fig.savefig(out, dpi=110)
    print(f"[fig] saved {out}")

    return {
        "aliases": aliases,
        "nyquist_recon_err": float(rec_err),
        "undersampled_err": float(bad_err),
    }


if __name__ == "__main__":
    print(main())
