"""Lab 5 -- Image denoising in the frequency domain.

Builds a synthetic deep-space starfield (Hubble-style: bright point sources on
a dark sky), corrupts it with periodic stripe interference + white Gaussian
noise, and restores it with a notch filter + Gaussian low-pass applied in the
2-D Fourier domain.  Reports the SNR and PSNR gain.

Run:  python labs/lab5_image_denoise.py
Saves results/lab5_denoise.png.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ee120 import denoise  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)

    clean = denoise.make_starfield(size=256, n_stars=80, seed=0)
    noisy = denoise.corrupt(clean, gaussian_std=0.08, stripe_amp=0.4,
                            stripe_freq=40, seed=1)
    restored = denoise.frequency_denoise(noisy, lowpass_cutoff=0.15,
                                          use_notch=True)

    snr_noisy = denoise.snr(clean, noisy)
    snr_rest = denoise.snr(clean, restored)
    psnr_noisy = denoise.psnr(clean, noisy)
    psnr_rest = denoise.psnr(clean, restored)
    print(f"[snr]  noisy   SNR = {snr_noisy:6.2f} dB   PSNR = {psnr_noisy:6.2f} dB")
    print(f"[snr]  restored SNR = {snr_rest:6.2f} dB   PSNR = {psnr_rest:6.2f} dB")
    print(f"[snr]  improvement: dSNR = {snr_rest - snr_noisy:+.2f} dB, "
          f"dPSNR = {psnr_rest - psnr_noisy:+.2f} dB")

    # spectra for the figure
    spec_noisy = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(noisy))))

    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    ax[0, 0].imshow(clean, cmap="gray"); ax[0, 0].set_title("Clean starfield")
    ax[0, 1].imshow(noisy, cmap="gray")
    ax[0, 1].set_title(f"Corrupted (SNR {snr_noisy:.1f} dB)")
    ax[1, 0].imshow(spec_noisy, cmap="magma")
    ax[1, 0].set_title("log |FFT| of corrupted (bright peaks = stripes)")
    ax[1, 1].imshow(restored, cmap="gray")
    ax[1, 1].set_title(f"Restored (SNR {snr_rest:.1f} dB)")
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Lab 5 — Frequency-domain image denoising")
    fig.tight_layout()
    out = os.path.join(RESULTS, "lab5_denoise.png")
    fig.savefig(out, dpi=110); print(f"[fig] saved {out}")

    return {
        "snr_noisy_db": float(snr_noisy),
        "snr_restored_db": float(snr_rest),
        "snr_gain_db": float(snr_rest - snr_noisy),
        "psnr_noisy_db": float(psnr_noisy),
        "psnr_restored_db": float(psnr_rest),
        "psnr_gain_db": float(psnr_rest - psnr_noisy),
    }


if __name__ == "__main__":
    print(main())
