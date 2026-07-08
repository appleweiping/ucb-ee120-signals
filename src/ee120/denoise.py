"""Lab 5: image denoising in the frequency domain.

Astronomical images (the lab uses Hubble frames) are often corrupted by two
kinds of noise that live in very different parts of the 2-D spectrum:

* **Periodic interference** (readout stripes, sensor patterns) -> sharp,
  isolated peaks away from the DC term.  Killed with *notch* filters.
* **Broadband sensor noise** -> spread across high spatial frequencies.
  Attenuated with a smooth low-pass (Gaussian) filter.

We build a synthetic "starfield" (bright Gaussian point sources on a dark sky,
exactly the structure of a real deep-space frame), corrupt it, and recover it
with a notch + Gaussian low-pass filter in the frequency domain.  Quality is
measured with SNR and PSNR before vs. after.
"""

from __future__ import annotations

import numpy as np


def make_starfield(size: int = 256, n_stars: int = 60, seed: int = 0) -> np.ndarray:
    """Synthetic deep-space image: Gaussian point sources on a dark background.

    Returns a float image in ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), dtype=float)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(n_stars):
        cy, cx = rng.integers(0, size, size=2)
        bright = rng.uniform(0.5, 1.0)
        sigma = rng.uniform(1.0, 3.0)
        img += bright * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    # faint diffuse nebulosity
    img += 0.05 * np.exp(-((xx - size / 2) ** 2 + (yy - size / 2) ** 2)
                         / (2 * (size / 4) ** 2))
    return np.clip(img, 0.0, 1.0)


def corrupt(image: np.ndarray, gaussian_std: float = 0.08,
            stripe_amp: float = 0.4, stripe_freq: int = 40,
            seed: int = 1) -> np.ndarray:
    """Add periodic stripe interference + white Gaussian noise to ``image``."""
    rng = np.random.default_rng(seed)
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # Diagonal sinusoidal interference -> isolated spectral peaks.
    stripes = stripe_amp * np.sin(2 * np.pi * stripe_freq * (xx + yy) / w)
    noise = rng.normal(0.0, gaussian_std, size=image.shape)
    return image + stripes + noise


def _gaussian_lowpass(shape, cutoff: float) -> np.ndarray:
    """Gaussian low-pass mask in centred-spectrum coordinates.

    ``cutoff`` is the standard deviation in cycles-relative units (0..0.5).
    """
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r2 = fy ** 2 + fx ** 2
    return np.exp(-r2 / (2 * cutoff ** 2))


def _notch_mask(spectrum: np.ndarray, keep_radius: int = 6,
                n_notches: int = 8, radius: int = 3) -> np.ndarray:
    """Build a mask that zeroes the strongest off-centre spectral peaks.

    The periodic interference shows up as a few bright symmetric peaks; we
    locate them automatically (ignoring the low-frequency disk we want to keep)
    and null a small neighbourhood around each.
    """
    h, w = spectrum.shape
    mag = np.abs(np.fft.fftshift(spectrum))
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    mask = np.ones((h, w), dtype=float)
    work = mag.copy()
    work[dist <= keep_radius] = 0.0  # protect the signal's low-frequency core
    for _ in range(n_notches):
        idx = np.unravel_index(np.argmax(work), work.shape)
        py, px = idx
        near = (yy - py) ** 2 + (xx - px) ** 2 <= radius ** 2
        mask[near] = 0.0
        # suppress this peak so the next argmax finds a different one
        work[(yy - py) ** 2 + (xx - px) ** 2 <= (radius + 2) ** 2] = 0.0
    return np.fft.ifftshift(mask)


def frequency_denoise(noisy: np.ndarray, lowpass_cutoff: float = 0.15,
                      use_notch: bool = True) -> np.ndarray:
    """Denoise ``noisy`` with a notch filter + Gaussian low-pass in frequency.

    Returns the real-valued restored image.
    """
    noisy = np.asarray(noisy, dtype=float)
    F = np.fft.fft2(noisy)
    if use_notch:
        F = F * _notch_mask(F)
    F = F * _gaussian_lowpass(noisy.shape, lowpass_cutoff)
    return np.real(np.fft.ifft2(F))


def snr(clean: np.ndarray, test: np.ndarray) -> float:
    """Signal-to-noise ratio in dB: 10 log10(||clean||^2 / ||clean-test||^2)."""
    clean = np.asarray(clean, dtype=float)
    test = np.asarray(test, dtype=float)
    err = clean - test
    den = np.sum(err ** 2)
    if den == 0:
        return np.inf
    return 10.0 * np.log10(np.sum(clean ** 2) / den)


def psnr(clean: np.ndarray, test: np.ndarray, peak: float = 1.0) -> float:
    """Peak SNR in dB relative to ``peak`` (max possible pixel value)."""
    clean = np.asarray(clean, dtype=float)
    test = np.asarray(test, dtype=float)
    mse = np.mean((clean - test) ** 2)
    if mse == 0:
        return np.inf
    return 10.0 * np.log10(peak ** 2 / mse)
