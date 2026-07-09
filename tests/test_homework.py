"""Assert the analytic HW1-HW5 answers against their numerical verification.

Imports ``homework/verify_homework.py`` and checks each boxed result.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "homework"))
import verify_homework as vh  # noqa: E402


@pytest.fixture(scope="module")
def r():
    return {name: fn() for name, fn in vh.ALL.items()}


def test_hw1(r):
    h = r["hw1"]
    assert abs(h["energy_exp"] - 0.25) < 1e-4        # E{e^-2t u} = 1/4
    assert abs(h["power_cos"] - 0.5) < 1e-6          # P{cos} = 1/2
    assert h["eo_reconstruct"]                       # even+odd = x
    assert h["sys_a_linear"] is False                # x[n]x[n-1] nonlinear
    assert h["sys_b_linear"] is True                 # t x(t) linear
    assert h["period"] == 16                         # cos(3pi n/8)


def test_hw2(r):
    h = r["hw2"]
    assert h["conv"] == [1, 3, 6, 5, 3]
    assert abs(h["conv_area"] - 18.0) < 1e-9         # (sum x)(sum h)=6*3
    assert abs(h["y_cont_t3"] - (1 - np.exp(-3))) < 1e-4
    assert h["impulse_matches_analytic"]             # h[n]=(1/2)^n
    assert abs(h["step_final"] - 2.0) < 1e-3
    assert h["eig_ratio_err"] < 1e-9                 # eigenfunction property
    assert abs(h["H_dc"] - 2.0) < 1e-9


def test_hw3(r):
    h = r["hw3"]
    assert abs(h["a0"] - 0.5) < 1e-6                 # DC term
    assert abs(h["a1_imag"] - (-1 / np.pi)) < 1e-4   # a1 = 1/(j pi)
    assert h["a2_abs"] < 1e-6                        # even harmonics vanish
    assert abs(h["ctft_exp_dc"] - 0.5) < 1e-4        # 1/a, a=2
    assert abs(h["rect_area"] - 2.0) < 1e-6          # X(0)=Tp
    assert abs(h["parseval_lhs"] - 0.5) < 1e-6
    assert abs(h["parseval_rhs"] - 0.5) < 1e-3       # power conserved


def test_hw4(r):
    h = r["hw4"]
    assert abs(h["dtft_dc"] - 2.0) < 1e-6            # 1/(1-0.5)
    assert abs(h["dtft_pi"] - 2 / 3) < 1e-6          # 1/(1+0.5)
    assert abs(h["dirichlet_peak"] - 8.0) < 1e-6     # main lobe = N
    assert h["dirichlet_null"] < 1e-9                # null at 2pi/N
    assert abs(h["alias"] - 50.0) < 1e-9             # 100 Hz @ 150 Hz
    assert abs(h["dft_peak_k0"] - 8.0) < 1e-6        # N/2 line
    assert abs(h["dft_peak_Nmk0"] - 8.0) < 1e-6
    assert h["dft_offpeak"] < 1e-9                   # only two lines


def test_hw5(r):
    h = r["hw5"]
    assert abs(h["laplace_a2_s1"] - 1 / 3) < 1e-4    # 1/(s+a), a=2,s=1
    assert abs(h["z_pole"] - 0.5) < 1e-9             # pole at z=a
    assert abs(h["feedback_k_lo"] - (-0.5)) < 1e-2   # stability lower edge
    assert abs(h["feedback_k_hi"] - 1.5) < 1e-2      # stability upper edge
    assert h["cartpole_ol_max_re"] > 0               # open-loop unstable
    assert abs(h["cartpole_ol_max_re"]
               - h["cartpole_lambda_formula"]) < 1e-6  # matches sqrt formula
    assert h["cartpole_cl_max_re"] < 0               # LQR stabilises
