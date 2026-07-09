"""Numerical verification of the analytic results in the HW1-HW5 write-ups.

Each ``hwN()`` returns a dict of quantities that the markdown solutions claim,
computed independently (numerical integration, direct summation, root finding,
the actual `ee120` modules).  ``test_homework.py`` asserts these match the
boxed answers, so the written maths is machine-checkable.

Run:  python homework/verify_homework.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ee120 import lti, convolution as cv, control as ctl, sampling as sp  # noqa: E402


def hw1() -> dict:
    # 1.1 energy of e^{-2t}u(t) by numerical integration
    t = np.linspace(0, 40, 4_000_00)
    energy = np.trapezoid(np.exp(-2 * t) ** 2, t)
    # power of cos over an integer number of periods
    tt = np.linspace(0, 2 * np.pi, 100_000, endpoint=False)
    power_cos = np.mean(np.cos(tt) ** 2)

    # 1.2 even/odd decomposition on n in [-3,3]
    n = np.arange(-3, 4)
    x = np.array([0, 0, 0, 2, 3, 1, -1], dtype=float)   # x[0]=2,...
    xr = x[::-1]                                         # x[-n]
    xe = 0.5 * (x + xr)
    xo = 0.5 * (x - xr)
    recon_ok = np.allclose(xe + xo, x)
    even_ok = np.allclose(xe, xe[::-1])
    odd_ok = np.allclose(xo, -xo[::-1])

    # 1.3 linearity tests
    rng = np.random.default_rng(0)
    x1, x2 = rng.normal(size=20), rng.normal(size=20)
    a, b = 1.7, -0.9

    def sys_a(x):                        # y[n]=x[n]x[n-1] -- nonlinear
        xm1 = np.concatenate([[0], x[:-1]])
        return x * xm1

    lhs = sys_a(a * x1 + b * x2)
    rhs = a * sys_a(x1) + b * sys_a(x2)
    sys_a_linear = np.allclose(lhs, rhs)

    tvec = np.linspace(0, 5, 50)

    def sys_b(x):                        # y(t)=t x(t) -- linear
        return tvec * x

    xb1, xb2 = rng.normal(size=50), rng.normal(size=50)
    sys_b_linear = np.allclose(sys_b(a * xb1 + b * xb2),
                               a * sys_b(xb1) + b * sys_b(xb2))

    # 1.4 fundamental period of cos(3*pi*n/8)
    def period(w):
        for N in range(1, 1000):
            if np.allclose(np.cos(w * (np.arange(5) + N)),
                           np.cos(w * np.arange(5)), atol=1e-9):
                return N
        return None

    N_period = period(3 * np.pi / 8)

    return {
        "energy_exp": float(energy),          # -> 0.25
        "power_cos": float(power_cos),        # -> 0.5
        "eo_reconstruct": bool(recon_ok and even_ok and odd_ok),
        "sys_a_linear": bool(sys_a_linear),   # -> False
        "sys_b_linear": bool(sys_b_linear),   # -> True
        "period": int(N_period),              # -> 16
    }


def hw2() -> dict:
    # 2.1 discrete convolution
    y = cv.convolve_full([1, 2, 3], [1, 1, 1])

    # 2.2 continuous convolution e^{-t}u * u at t=3 -> 1-e^{-3}
    tau = np.linspace(0, 3, 200000)
    y_cont_3 = np.trapezoid(np.exp(-tau), tau)   # int_0^3 e^{-tau} dtau

    # 2.3 difference equation y[n]-0.5 y[n-1]=x[n]
    b, a = [1.0], [1.0, -0.5]
    h = lti.impulse_response(b, a, 40)
    h_analytic = 0.5 ** np.arange(40)
    s = lti.step_response(b, a, 200)

    # 2.4 eigenfunction: e^{jwn} -> H(e^{jw}) e^{jwn} in steady state
    w = 0.7
    n = np.arange(200)
    x = np.exp(1j * w * n)
    # run the real/imag parts through the real filter and recombine
    yout = lti.lfilter(b, a, x.real) + 1j * lti.lfilter(b, a, x.imag)
    H = lti.freq_response(b, a, np.array([w]))[0]
    eig_ratio = yout[-1] / x[-1]                 # ~ H(e^{jw})

    return {
        "conv": y.tolist(),                                  # [1,3,6,5,3]
        "conv_area": float(y.sum()),                         # 15
        "y_cont_t3": float(y_cont_3),                        # 1-e^-3=0.9502
        "impulse_matches_analytic": bool(np.allclose(h, h_analytic)),
        "step_final": float(s[-1]),                          # 2
        "eig_ratio_err": float(abs(eig_ratio - H)),          # ~0
        "H_dc": float(abs(lti.freq_response(b, a, np.array([0.0]))[0])),  # 2
    }


def hw3() -> dict:
    # 3.1 Fourier series coefficients of the 0/1 square wave, T=2
    T = 2.0
    w0 = 2 * np.pi / T
    t = np.linspace(0, T, 400000, endpoint=False)
    x = (t < 1.0).astype(float)

    def a_k(k):
        return np.mean(x * np.exp(-1j * k * w0 * t))

    a0 = a_k(0)
    a1 = a_k(1)
    a2 = a_k(2)

    # 3.2 CTFT of e^{-2t}u(t) at omega=0 -> 1/a = 0.5
    tt = np.linspace(0, 60, 600000)
    X0 = np.trapezoid(np.exp(-2 * tt), tt)

    # 3.3 rectangular pulse area X(0)=Tp
    Tp = 2.0
    tp = np.linspace(-Tp / 2, Tp / 2, 100000)
    Xrect0 = np.trapezoid(np.ones_like(tp), tp)

    # 3.4 Parseval for the square wave (truncated harmonic sum)
    lhs = np.mean(x ** 2)                     # (1/T) int |x|^2
    ks = np.arange(-9999, 10000)
    rhs = sum(abs(a_k_val) ** 2 for a_k_val in
              [a0] + [1 / (1j * k * np.pi) for k in ks if k != 0 and k % 2 != 0])

    return {
        "a0": float(a0.real),                 # 0.5
        "a1_imag": float(a1.imag),            # -1/pi = -0.3183
        "a2_abs": float(abs(a2)),             # 0 (even harmonic)
        "ctft_exp_dc": float(X0),             # 0.5
        "rect_area": float(Xrect0),           # 2.0 = Tp
        "parseval_lhs": float(lhs),           # 0.5
        "parseval_rhs": float(rhs),           # ->0.5
    }


def hw4() -> dict:
    # 4.1 DTFT of 0.5^n u[n] at w=0 and w=pi (truncated sum)
    n = np.arange(200)
    h = 0.5 ** n
    X_dc = np.sum(h * np.exp(-1j * 0 * n)).real        # 1/(1-0.5)=2
    X_pi = np.sum(h * np.exp(-1j * np.pi * n)).real    # 1/(1.5)=0.667

    # 4.2 Dirichlet kernel N=8: peak at w=0 is N, first null at 2pi/N
    N = 8
    def dirichlet(w):
        nn = np.arange(N)
        return np.abs(np.sum(np.exp(-1j * w * nn)))
    peak = dirichlet(1e-9)
    null = dirichlet(2 * np.pi / N)

    # 4.3 aliasing 100 Hz @ 150 Hz
    alias = sp.alias_frequency(100, 150)

    # 4.4 DFT of cos(2*pi*k0 n/N), N=16, k0=3
    N2, k0 = 16, 3
    nn = np.arange(N2)
    x = np.cos(2 * np.pi * k0 * nn / N2)
    X = np.fft.fft(x)
    Xmag = np.abs(X)

    return {
        "dtft_dc": float(X_dc),               # 2
        "dtft_pi": float(X_pi),               # 0.6667
        "dirichlet_peak": float(peak),        # 8
        "dirichlet_null": float(null),        # ~0
        "alias": float(alias),                # 50
        "dft_peak_k0": float(Xmag[k0]),       # 8
        "dft_peak_Nmk0": float(Xmag[N2 - k0]),# 8
        "dft_offpeak": float(np.max(np.delete(Xmag, [k0, N2 - k0]))),  # ~0
    }


def hw5() -> dict:
    # 5.1 Laplace: int_0^inf e^{-at}e^{-st}dt = 1/(s+a); a=2,s=1 -> 1/3
    t = np.linspace(0, 60, 600000)
    laplace_val = np.trapezoid(np.exp(-2 * t) * np.exp(-1 * t), t)

    # 5.2 z-transform pole of a^n u[n] is z=a
    a = 0.5
    pole = np.roots([1.0, -a])[0]             # denominator z - 0.5

    # 5.3 discrete feedback stability range: |0.5-K|<1  <=> -0.5<K<1.5
    Ks = np.linspace(-1.5, 2.5, 4001)
    stable = np.array([abs(0.5 - K) < 1.0 for K in Ks])
    k_lo = Ks[stable].min()
    k_hi = Ks[stable].max()

    # 5.4 cart-pole eigenvalues (same module Lab 6 uses)
    plant = ctl.CartPole(M=1.0, m=0.1, l=0.5, g=9.81)
    A, B = plant.linearize()
    ol_max = float(np.max(np.linalg.eigvals(A).real))
    lam_formula = np.sqrt((plant.M + plant.m) * plant.g / (plant.M * plant.l))
    Q = np.diag([1.0, 1.0, 10.0, 1.0]); R = np.array([[0.1]])
    K = ctl.lqr(A, B, Q, R)
    cl_max = float(np.max(ctl.closed_loop_eigenvalues(A, B, K).real))

    return {
        "laplace_a2_s1": float(laplace_val),          # 0.3333
        "z_pole": float(pole.real),                   # 0.5
        "feedback_k_lo": float(k_lo),                 # ~ -0.5
        "feedback_k_hi": float(k_hi),                 # ~ 1.5
        "cartpole_ol_max_re": ol_max,                 # +4.646
        "cartpole_lambda_formula": float(lam_formula),# +4.646
        "cartpole_cl_max_re": cl_max,                 # <0
    }


ALL = {"hw1": hw1, "hw2": hw2, "hw3": hw3, "hw4": hw4, "hw5": hw5}


def main() -> None:
    for name, fn in ALL.items():
        print(f"\n===== {name} =====")
        for k, v in fn().items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
