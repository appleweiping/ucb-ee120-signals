# EE120 — Signals and Systems (from-scratch labs & solutions)

> A from-scratch Python implementation of the six programming labs and five
> written problem sets of **EE120 — Signals and Systems** (UC Berkeley), part of
> a [csdiy.wiki](https://csdiy.wiki/) full-catalog build.

![status](https://img.shields.io/badge/status-complete-brightgreen)
![language](https://img.shields.io/badge/python-3.11-informational)
![tests](https://img.shields.io/badge/pytest-74%20passing-brightgreen)
![license](https://img.shields.io/badge/license-MIT-blue)

## Overview

EE120 teaches the core theory of signals and linear systems: convolution and LTI
systems, the Fourier series/transform family, sampling, the z-/Laplace
transforms, and feedback. This repo re-implements the course's six programming
labs **entirely from scratch in NumPy/SciPy** (no `numpy.convolve`, no
`numpy.fft` in the algorithms themselves — those are used only as ground-truth
oracles in the tests), and provides complete written solutions to five
analytical problem sets, each backed by runnable numerical verification.

Everything runs on CPU in a few seconds. Correctness is machine-checked by a
74-test pytest suite.

## Results (measured on Windows, CPU-only, Python 3.11)

| Lab | What it does | Result (measured) |
|---|---|---|
| **1 · Convolution & LTI** | linear convolution + difference-equation filter | matches `numpy`/`scipy` to **0** / **2e-16**; impulse response vs analytic `(1-a)aⁿ` err **7e-18**; DC gain **1.000** |
| **2 · Sampling & aliasing** | aliasing formula + sinc reconstruction | 90 Hz@100→**10 Hz**, 1200@1000→**200 Hz**; Nyquist recon err **1.6e-2** vs under-sampled **0.99** |
| **3 · FFT from scratch** | DFT + radix-2 Cooley-Tukey FFT | matches `numpy.fft` to **3e-14**; round-trip **1e-15**; FFT **~15× faster** than the O(N²) DFT at N=1024; tones {50,120,300} Hz recovered exactly |
| **4 · Heart-rate (PPG)** | frequency-domain HR estimation | recovers 48–150 bpm with **0.00 bpm** error (at the 3 bpm FFT bin limit) |
| **5 · Image denoising** | 2-D notch + Gaussian low-pass | SNR **−8.4 → +7.7 dB** (**+16.0 dB**), PSNR **10.6 → 26.7 dB** |
| **6 · Cart-pole feedback** | LQR stabilisation of an inverted pendulum | open-loop pole **+4.65** (unstable) → closed-loop **−1.24** (stable); balances a 0.2 rad tilt, settling **1.12 s** |

![Lab 5 — frequency-domain image denoising](results/lab5_denoise.png)

*Lab 5: a synthetic Hubble-style starfield corrupted by diagonal stripe
interference + white noise (top-right) is restored (bottom-right) by nulling the
stripe peaks and low-pass filtering in the 2-D Fourier domain — a +16 dB SNR
gain.*

![Lab 6 — cart-pole LQR stabilisation](results/lab6_control.png)

*Lab 6: the LQR controller catches the falling pole (blue) where the open-loop
system diverges (red), driving all closed-loop poles into the left-half plane.*

All numbers above are reproduced into [`results/metrics.json`](results/metrics.json)
by `labs/run_all.py`; other figures are in [`results/`](results/).

## Implemented assignments

**Programming labs** (`labs/`, algorithms in `src/ee120/`):

- [x] **Lab 1 — Convolution & LTI systems** — from-scratch linear convolution
  (full/same/valid) and a Direct-Form-II difference-equation filter; impulse,
  step and frequency response; the convolution-equals-filtering identity.
- [x] **Lab 2 — Sampling & aliasing** — the aliasing formula and Whittaker–Shannon
  (sinc) reconstruction, showing exact recovery above Nyquist and failure below.
- [x] **Lab 3 — FFT from scratch** — direct DFT, recursive and iterative radix-2
  Cooley–Tukey FFT, 2-D transforms, verified against `numpy.fft` with an
  O(N²)-vs-O(N log N) timing study.
- [x] **Lab 4 — Heart-rate estimation** — recovers heart rate from a noisy,
  baseline-wandering PPG-style (finger-video) signal via band-pass + spectral
  peak-picking.
- [x] **Lab 5 — Image denoising in the frequency domain** — notch + Gaussian
  low-pass on the 2-D FFT of a corrupted starfield, measuring SNR/PSNR gain.
- [x] **Lab 6 — Feedback control** — linearises the cart-pole, designs an LQR
  state-feedback law, and stabilises the full nonlinear dynamics (RK4).

**Written problem sets** (`homework/`, verified by `homework/verify_homework.py`):

- [x] **HW1** — energy/power, even–odd decomposition, discrete periodicity,
  system properties.
- [x] **HW2** — convolution, difference equations, the eigenfunction property.
- [x] **HW3** — Fourier series of a square wave, CTFT, Parseval's theorem.
- [x] **HW4** — DTFT, the Dirichlet kernel, sampling/aliasing, DFT of a sinusoid.
- [x] **HW5** — Laplace/z-transforms, poles & ROC, feedback stability (ties into
  Lab 6).

## Project structure

```
ucb-ee120-signals/
├── src/ee120/          # from-scratch algorithms (one module per lab)
│   ├── convolution.py  lti.py  sampling.py  dft.py
│   └── ppg.py  denoise.py  control.py  signals.py
├── labs/               # runnable lab scripts + run_all.py driver
├── homework/           # HW1–HW5 write-ups (.md) + verify_homework.py
├── tests/              # 74 pytest cases
├── results/            # figures, metrics.json, run/test logs (measured)
├── requirements.txt  LICENSE  README.md
```

## How to run

```bash
# Python 3.11. Use the shared csdiy venv or your own:
#   D:\Project\_csdiy\.venv-ml\Scripts\python.exe
python -m pip install -r requirements.txt

# Run every lab end-to-end (prints measured numbers, writes results/):
set PYTHONPATH=src   &&  python labs/run_all.py        # Windows
PYTHONPATH=src        python labs/run_all.py           # bash

# Or a single lab, e.g. the FFT:
PYTHONPATH=src python labs/lab3_fft.py

# Numerically verify the written homework:
python homework/verify_homework.py

# Run the full test suite (FFT==numpy, filtering, SNR gain, stability, HW):
python -m pytest -q
```

## Verification

- **`pytest` — 74 passing** (`results/test_report.txt`). The suite asserts our
  FFT/DFT match `numpy.fft` to ~1e-13, convolution obeys its algebraic laws and
  matches `numpy`, the LTI filter matches `scipy.signal.lfilter`, aliasing and
  sinc reconstruction behave, PPG estimation hits the true bpm within the bin
  limit, denoising improves SNR by >3 dB, the cart-pole open loop is unstable and
  the closed loop is stable, and every boxed HW answer matches its numerical
  recomputation.
- **`labs/run_all.py`** executes all six labs and writes the measured metrics to
  `results/metrics.json` and the console log to `results/lab_run_output.txt`.
- **`homework/verify_homework.py`** recomputes each analytic result
  (`results/homework_verification.txt`): e.g. the square-wave Parseval identity
  gives 0.5 = 0.5, and the cart-pole open-loop eigenvalue
  `+4.6456` matches the closed-form `√((M+m)g/(Ml))` exactly.

## Tech stack

Python 3.11 · NumPy · SciPy (`solve_continuous_are`, `lfilter`/`find_peaks` as
oracles) · Matplotlib · pytest. CPU-only, no GPU.

## Key ideas / what I learned

- **Convolution *is* an LTI system.** Filtering a signal and convolving it with
  the impulse response give bit-identical results (err 2e-16) — the core theorem
  made concrete.
- **The FFT is a divide-and-conquer DFT.** Splitting even/odd indices turns
  O(N²) into O(N log N); the from-scratch radix-2 FFT is ~15× faster than the
  matrix DFT at N=1024 while matching `numpy` to 1e-13.
- **Sampling is exact — until it isn't.** Above Nyquist, sinc interpolation
  recovers the waveform; one factor of two below and aliasing destroys it.
- **Frequency-domain filtering separates signal from structured noise.**
  Periodic interference is a few sharp spectral peaks you can simply null — a
  +16 dB image restoration with three lines of FFT.
- **Feedback turns an unstable plant stable.** State feedback relocates the
  cart-pole's right-half-plane pole into the left half-plane; the same linear
  algebra that HW5 does by hand is what balances the nonlinear pendulum in Lab 6.

## Credits & license

Based on the assignments of **EE120 — Signals and Systems** by the EECS
department at **UC Berkeley** (Fall 2019 offering,
<https://inst.eecs.berkeley.edu/~ee120/fa19/>). This repository is an independent
educational reimplementation; all course materials and specifications belong to
their original authors. No copyrighted course files or datasets are
redistributed — every signal and image used here is generated by the code.
Original code in this repo is released under the [MIT License](LICENSE).
