"""Lab 6 -- Feedback control: balancing an inverted pendulum on a cart.

Shows the open-loop cart-pole is unstable (a right-half-plane pole), designs an
LQR state-feedback law that makes the closed loop Hurwitz, and integrates the
full nonlinear dynamics to show the controller catches the falling pole.

Run:  python labs/lab6_feedback_control.py
Saves results/lab6_control.png.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ee120 import control as ctl  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)

    plant = ctl.CartPole(M=1.0, m=0.1, l=0.5)
    A, B = plant.linearize()

    ol_eig = np.linalg.eigvals(A)
    ol_max_re = float(np.max(ol_eig.real))
    print(f"[open]  open-loop eigenvalues = {np.round(ol_eig, 3)}")
    print(f"[open]  max Re(eig) = {ol_max_re:+.3f}  -> UNSTABLE (pole falls)")

    # LQR design: penalise angle heavily, modest control effort.
    Q = np.diag([1.0, 1.0, 10.0, 1.0])
    R = np.array([[0.1]])
    K = ctl.lqr(A, B, Q, R)
    cl_eig = ctl.closed_loop_eigenvalues(A, B, K)
    cl_max_re = float(np.max(cl_eig.real))
    print(f"[gain]  LQR gain K = {np.round(K.ravel(), 3)}")
    print(f"[closed] closed-loop eigenvalues = {np.round(cl_eig, 3)}")
    print(f"[closed] max Re(eig) = {cl_max_re:+.3f}  -> STABLE" if cl_max_re < 0
          else "[closed] NOT stable")

    # Simulate nonlinear dynamics from a 0.2 rad (~11.5 deg) initial tilt.
    z0 = [0.0, 0.0, 0.2, 0.0]
    t, Zc, Uc = ctl.simulate(plant, K, z0, dt=0.02, t_end=8.0, closed_loop=True)
    _, Zo, _ = ctl.simulate(plant, K, z0, dt=0.02, t_end=8.0, closed_loop=False)

    ts = ctl.settling_time(t, Zc[:, 2], tol=0.02)
    final_angle = float(Zc[-1, 2])
    max_force = float(np.max(np.abs(Uc)))
    ol_final = float(Zo[-1, 2])
    print(f"[sim]   closed-loop: settling time {ts:.2f}s, final angle "
          f"{final_angle:+.4f} rad, peak force {max_force:.2f} N")
    print(f"[sim]   open-loop final angle {ol_final:+.3f} rad (pole has fallen)")

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(t, np.degrees(Zc[:, 2]), label="closed loop")
    ax[0, 0].plot(t, np.degrees(np.clip(Zo[:, 2], -np.pi, np.pi)), "r",
                  label="open loop", alpha=0.7)
    ax[0, 0].axhline(0, c="grey", ls=":")
    ax[0, 0].set(title="Pole angle", xlabel="t (s)", ylabel="angle (deg)")
    ax[0, 0].legend()
    ax[0, 1].plot(t, Zc[:, 0])
    ax[0, 1].set(title="Cart position (closed loop)", xlabel="t (s)", ylabel="x (m)")
    ax[1, 0].plot(t, Uc)
    ax[1, 0].set(title="Control force u = -Kz", xlabel="t (s)", ylabel="u (N)")
    ax[1, 1].scatter(cl_eig.real, cl_eig.imag, c="b", label="closed loop")
    ax[1, 1].scatter(ol_eig.real, ol_eig.imag, c="r", marker="x", label="open loop")
    ax[1, 1].axvline(0, c="grey", ls=":")
    ax[1, 1].set(title="Pole locations (s-plane)", xlabel="Re", ylabel="Im")
    ax[1, 1].legend()
    fig.suptitle("Lab 6 — Cart-pole feedback stabilisation (LQR)")
    fig.tight_layout()
    out = os.path.join(RESULTS, "lab6_control.png")
    fig.savefig(out, dpi=110); print(f"[fig] saved {out}")

    return {
        "open_loop_max_re": ol_max_re,
        "closed_loop_max_re": cl_max_re,
        "settling_time_s": float(ts),
        "closed_final_angle_rad": final_angle,
        "open_final_angle_rad": ol_final,
        "peak_force_n": max_force,
        "lqr_gain": [float(v) for v in K.ravel()],
    }


if __name__ == "__main__":
    print(main())
