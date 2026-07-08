"""Lab 4: heart-rate estimation from a PPG-style (finger-video) signal.

In the real lab, a phone camera records a fingertip pressed on the lens.  Each
video frame's mean brightness rises and falls with the blood volume pulse
(photoplethysmography, PPG), so the per-frame average is a 1-D signal sampled at
the video frame rate (~30 fps).  The heart rate is the dominant frequency of
that signal inside the plausible human band (~40-180 bpm, i.e. 0.7-3 Hz).

We cannot record a real finger on this headless CPU box, so we *synthesise* a
physiologically-shaped PPG signal with a KNOWN heart rate (documented, not
faked), corrupt it with baseline wander + white noise, and show the estimator
recovers the ground-truth rate.  The estimator itself is exactly what you would
run on a real recording.
"""

from __future__ import annotations

import numpy as np


def synthesize_ppg(bpm: float, fs: float = 30.0, duration: float = 20.0,
                   noise_std: float = 0.05, baseline_wander: float = 0.3,
                   seed: int | None = 0) -> np.ndarray:
    """Generate a realistic PPG waveform at a known heart rate.

    The pulse has a fundamental at ``bpm/60`` Hz plus two harmonics (giving the
    characteristic asymmetric systolic/diastolic shape), slow baseline wander
    from breathing, and additive white noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(fs * duration))) / fs
    f0 = bpm / 60.0
    pulse = (1.0 * np.sin(2 * np.pi * f0 * t)
             + 0.35 * np.sin(2 * np.pi * 2 * f0 * t + 0.5)
             + 0.15 * np.sin(2 * np.pi * 3 * f0 * t + 1.0))
    wander = baseline_wander * np.sin(2 * np.pi * 0.25 * t)   # ~15 breaths/min
    noise = rng.normal(0.0, noise_std, size=t.shape)
    return pulse + wander + noise


def bandpass_fft(x: np.ndarray, fs: float, f_lo: float, f_hi: float) -> np.ndarray:
    """Ideal band-pass filter implemented by zeroing FFT bins outside the band.

    This is the frequency-domain filtering the course emphasises: transform,
    mask the unwanted bins, transform back.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    X_filtered = X * mask
    return np.fft.irfft(X_filtered, n=n)


def estimate_heart_rate(x: np.ndarray, fs: float, f_lo: float = 0.7,
                        f_hi: float = 3.0) -> float:
    """Estimate heart rate in beats-per-minute from a PPG signal.

    Removes the DC/mean, restricts attention to the physiological band
    ``[f_lo, f_hi]`` Hz, and returns ``60 *`` the dominant spectral peak.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(band):
        raise ValueError("no FFT bins fall inside the requested band")
    power = np.abs(X) ** 2
    power[~band] = 0.0
    peak = np.argmax(power)
    return float(freqs[peak] * 60.0)


def frame_means_to_ppg(frames: np.ndarray) -> np.ndarray:
    """Collapse a stack of video frames ``(T, H, W[, C])`` into a 1-D PPG signal.

    Uses the mean of the (green channel of the) frame, which is what a real
    finger-video pipeline does.  Provided so the same estimator works on real
    footage if a user supplies it.
    """
    frames = np.asarray(frames, dtype=float)
    if frames.ndim == 4:  # (T, H, W, C) -> take green channel
        frames = frames[..., 1]
    return frames.reshape(frames.shape[0], -1).mean(axis=1)
