"""Lab 6: feedback control to stabilise an inverted pendulum on a cart.

The cart-pole is the canonical unstable feedback plant.  With state

    z = [x, x_dot, theta, theta_dot]   (cart position, velocity; pole angle,
                                         angular velocity; theta=0 is upright)

and control input ``u`` (horizontal force on the cart), the *nonlinear*
dynamics are the standard equations of motion.  Linearising about the upright
equilibrium gives ``z_dot = A z + B u``.  The open-loop A has an eigenvalue in
the right-half plane (the pole falls over), so the system is unstable.

We design a full-state-feedback law ``u = -K z`` by LQR (solving the continuous
algebraic Riccati equation) so that ``A - B K`` is Hurwitz, then integrate the
*true nonlinear* dynamics with RK4 to show the controller catches and balances
the pole from a tilted start.  This is exactly the feedback-systems content of
the final EE120 lab.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_continuous_are


@dataclass
class CartPole:
    """Physical parameters of the cart-pole plant (SI units)."""
    M: float = 1.0      # cart mass (kg)
    m: float = 0.1      # pole mass (kg)
    l: float = 0.5      # pole half-length (m)
    g: float = 9.81     # gravity (m/s^2)

    def linearize(self):
        """Continuous-time (A, B) linearised about the upright equilibrium."""
        M, m, l, g = self.M, self.m, self.l, self.g
        denom = M + m
        # Standard small-angle linearisation of the cart-pole about theta=0.
        A = np.array([
            [0, 1, 0, 0],
            [0, 0, -m * g / M, 0],
            [0, 0, 0, 1],
            [0, 0, (M + m) * g / (M * l), 0],
        ], dtype=float)
        B = np.array([
            [0],
            [1.0 / M],
            [0],
            [-1.0 / (M * l)],
        ], dtype=float)
        return A, B

    def nonlinear_deriv(self, z: np.ndarray, u: float) -> np.ndarray:
        """Full nonlinear state derivative ``z_dot`` given force ``u``."""
        M, m, l, g = self.M, self.m, self.l, self.g
        x, xd, th, thd = z
        s, c = np.sin(th), np.cos(th)
        # Equations of motion for a pole hinged on a cart.
        total = M + m
        theta_acc = ((g * s - c * (u + m * l * thd ** 2 * s) / total)
                     / (l * (4.0 / 3.0 - m * c ** 2 / total)))
        x_acc = (u + m * l * (thd ** 2 * s - theta_acc * c)) / total
        return np.array([xd, x_acc, thd, theta_acc])


def lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """LQR gain ``K`` minimising the quadratic cost, via the Riccati equation."""
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K


def closed_loop_eigenvalues(A, B, K):
    """Eigenvalues of the closed-loop matrix ``A - B K``."""
    return np.linalg.eigvals(A - B @ K)


def simulate(plant: CartPole, K: np.ndarray, z0: np.ndarray,
             dt: float = 0.02, t_end: float = 8.0,
             closed_loop: bool = True):
    """Integrate the nonlinear cart-pole with RK4.

    If ``closed_loop`` apply ``u = -K z`` at every step, else ``u = 0``.
    Returns ``(t, Z, U)`` with ``Z`` of shape ``(steps, 4)``.
    """
    K = np.asarray(K, dtype=float).reshape(1, -1)
    n = int(round(t_end / dt))
    t = np.arange(n) * dt
    Z = np.zeros((n, 4))
    U = np.zeros(n)
    z = np.asarray(z0, dtype=float).copy()
    for i in range(n):
        Z[i] = z
        u = float((-K @ z)[0]) if closed_loop else 0.0
        U[i] = u

        def f(state):
            return plant.nonlinear_deriv(state, u)

        k1 = f(z)
        k2 = f(z + 0.5 * dt * k1)
        k3 = f(z + 0.5 * dt * k2)
        k4 = f(z + dt * k3)
        z = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Z, U


def settling_time(t: np.ndarray, theta: np.ndarray, tol: float = 0.02) -> float:
    """Time after which ``|theta|`` stays below ``tol`` rad for good.

    Returns ``inf`` if it never settles.
    """
    theta = np.abs(np.asarray(theta))
    settled = theta < tol
    # find the last index where it is NOT settled; it settles just after.
    not_settled = np.where(~settled)[0]
    if len(not_settled) == 0:
        return float(t[0])
    last = not_settled[-1]
    if last + 1 >= len(t):
        return float("inf")
    return float(t[last + 1])
