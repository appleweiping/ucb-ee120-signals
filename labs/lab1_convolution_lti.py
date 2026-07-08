"""Lab 1 -- Convolution and LTI systems.

Demonstrates:
  * from-scratch linear convolution matching numpy.convolve,
  * an LTI system (a first-order IIR low-pass) characterised by its impulse
    response, step response and frequency response,
  * the convolution-is-filtering identity: filtering a signal equals convolving
    it with the impulse response.

Run:  python labs/lab1_convolution_lti.py
Saves results/lab1_lti.png and prints measured numbers.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ee120 import convolution as cv, lti, signals  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)

    # --- 1. Convolution correctness ---------------------------------------- #
    x = np.array([1.0, 2.0, 3.0, 4.0])
    h = np.array([1.0, -1.0, 2.0])
    y = cv.convolve_full(x, h)
    max_err = np.max(np.abs(y - np.convolve(x, h)))
    print(f"[conv] full convolution vs numpy: max abs error = {max_err:.2e}")

    # --- 2. LTI system: first-order low-pass  y[n] = a y[n-1] + (1-a) x[n] -- #
    a_coef = 0.85
    b = [1 - a_coef]
    a = [1.0, -a_coef]
    N = 60
    imp = lti.impulse_response(b, a, N)
    step = lti.step_response(b, a, N)
    stable = lti.is_bibo_stable(a)
    # analytic impulse response is (1-a)*a^n; check it
    n = np.arange(N)
    imp_analytic = (1 - a_coef) * a_coef ** n
    imp_err = np.max(np.abs(imp - imp_analytic))
    print(f"[lti] impulse response vs analytic (1-a)a^n: max err = {imp_err:.2e}")
    print(f"[lti] BIBO stable (pole at {a_coef}): {stable}")
    print(f"[lti] step response final value = {step[-1]:.4f} (expect 1.0)")

    # --- 3. Convolution == filtering --------------------------------------- #
    sig = (signals.sinusoid(2, 200, 1.0) + 0.4 * signals.sinusoid(40, 200, 1.0))
    via_filter = lti.lfilter(b, a, sig)
    via_conv = cv.convolve(sig, lti.impulse_response(b, a, len(sig)), mode="full")[:len(sig)]
    conv_filter_err = np.max(np.abs(via_filter - via_conv))
    print(f"[lti] filtering vs convolving with h: max err = {conv_filter_err:.2e}")

    # --- 4. Frequency response --------------------------------------------- #
    w = np.linspace(0, np.pi, 512)
    H = lti.freq_response(b, a, w)
    dc_gain = np.abs(H[0])
    print(f"[lti] DC gain |H(1)| = {dc_gain:.4f} (expect 1.0 for this low-pass)")

    # --- figure ------------------------------------------------------------ #
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].stem(n, imp, basefmt=" ")
    ax[0, 0].set(title="Impulse response h[n]", xlabel="n", ylabel="h[n]")
    ax[0, 1].plot(n, step)
    ax[0, 1].axhline(1.0, ls="--", c="grey")
    ax[0, 1].set(title="Step response", xlabel="n", ylabel="s[n]")
    ax[1, 0].plot(w / np.pi, 20 * np.log10(np.abs(H) + 1e-12))
    ax[1, 0].set(title="Magnitude response", xlabel="freq (x pi rad/sample)",
                 ylabel="|H| (dB)")
    ax[1, 1].plot(sig[:120], label="input", alpha=0.6)
    ax[1, 1].plot(via_filter[:120], label="low-pass output", lw=2)
    ax[1, 1].legend(); ax[1, 1].set(title="LTI low-pass filtering", xlabel="n")
    fig.suptitle("Lab 1 — Convolution & LTI systems")
    fig.tight_layout()
    out = os.path.join(RESULTS, "lab1_lti.png")
    fig.savefig(out, dpi=110)
    print(f"[fig] saved {out}")

    return {
        "conv_max_err": float(max_err),
        "impulse_analytic_err": float(imp_err),
        "step_final_value": float(step[-1]),
        "conv_equals_filter_err": float(conv_filter_err),
        "dc_gain": float(dc_gain),
        "bibo_stable": bool(stable),
    }


if __name__ == "__main__":
    print(main())
