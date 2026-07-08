"""EE120 — Signals and Systems.

A from-scratch implementation of the core algorithms taught in UC Berkeley's
EE120 (Signals and Systems), organised as one module per programming lab:

    convolution  -- Lab 1: linear convolution from scratch
    lti          -- Lab 1: LTI systems via difference equations
    sampling     -- Lab 2: sampling, aliasing and sinc reconstruction
    dft          -- Lab 3: DFT and a radix-2 Cooley-Tukey FFT from scratch
    ppg          -- Lab 4: heart-rate estimation from a PPG-style signal
    denoise      -- Lab 5: image denoising in the frequency domain
    control      -- Lab 6: cart-pole feedback stabilisation

Everything is pure NumPy/SciPy and runs on CPU.
"""

from . import convolution, lti, sampling, dft, ppg, denoise, control, signals

__all__ = [
    "convolution",
    "lti",
    "sampling",
    "dft",
    "ppg",
    "denoise",
    "control",
    "signals",
]

__version__ = "1.0.0"
