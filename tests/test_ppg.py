"""Lab 4 tests: PPG heart-rate estimation and frequency-domain band-pass."""

import numpy as np
import pytest

from ee120 import ppg


@pytest.mark.parametrize("bpm", [48, 60, 72, 90, 120, 150])
def test_estimate_recovers_true_bpm(bpm):
    fs, dur = 30.0, 20.0
    sig = ppg.synthesize_ppg(bpm, fs=fs, duration=dur, seed=bpm)
    est = ppg.estimate_heart_rate(sig, fs)
    # accuracy is bounded by the FFT bin width (fs/N in bpm = 3 bpm here)
    resolution = 60.0 * fs / int(fs * dur)
    assert abs(est - bpm) <= resolution + 1e-6


def test_estimate_robust_to_noise():
    sig = ppg.synthesize_ppg(75, fs=30, duration=25, noise_std=0.25,
                             baseline_wander=0.6, seed=5)
    est = ppg.estimate_heart_rate(sig, 30)
    assert abs(est - 75) <= 6.0


def test_bandpass_removes_out_of_band_tone():
    fs, n = 30.0, 600
    t = np.arange(n) / fs
    hr = np.sin(2 * np.pi * 1.2 * t)         # 72 bpm, in band
    wander = np.sin(2 * np.pi * 0.1 * t)     # 6 bpm, below band
    out = ppg.bandpass_fft(hr + wander, fs, 0.7, 3.0)
    # the low-frequency wander should be strongly attenuated
    assert np.corrcoef(out, hr)[0, 1] > 0.98


def test_frame_means_to_ppg_shape():
    frames = np.random.default_rng(0).random((40, 8, 8, 3))
    sig = ppg.frame_means_to_ppg(frames)
    assert sig.shape == (40,)


def test_bandpass_rejects_empty_band():
    # band lies entirely above Nyquist (15 Hz), so no FFT bins qualify
    with pytest.raises(ValueError):
        ppg.estimate_heart_rate(np.zeros(100), fs=30, f_lo=20.0, f_hi=25.0)
