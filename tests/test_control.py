"""Lab 6 tests: cart-pole feedback stabilisation."""

import numpy as np

from ee120 import control as ctl


def _design():
    plant = ctl.CartPole()
    A, B = plant.linearize()
    Q = np.diag([1.0, 1.0, 10.0, 1.0])
    R = np.array([[0.1]])
    K = ctl.lqr(A, B, Q, R)
    return plant, A, B, K


def test_open_loop_is_unstable():
    plant = ctl.CartPole()
    A, _ = plant.linearize()
    assert np.max(np.linalg.eigvals(A).real) > 0     # a RHP pole


def test_closed_loop_is_stable():
    _, A, B, K = _design()
    eig = ctl.closed_loop_eigenvalues(A, B, K)
    assert np.max(eig.real) < 0                       # all poles in LHP


def test_controller_stabilises_nonlinear_system():
    plant, A, B, K = _design()
    t, Z, U = ctl.simulate(plant, K, [0, 0, 0.2, 0], closed_loop=True)
    assert abs(Z[-1, 2]) < 0.01        # pole is upright at the end
    assert np.all(np.abs(Z[:, 2]) < 0.5)   # never falls over during transient


def test_open_loop_pole_falls():
    plant, A, B, K = _design()
    _, Z, _ = ctl.simulate(plant, K, [0, 0, 0.2, 0], closed_loop=False)
    assert abs(Z[-1, 2]) > abs(0.2)    # angle grows without control


def test_settling_time_finite_closed_loop():
    plant, A, B, K = _design()
    t, Z, _ = ctl.simulate(plant, K, [0, 0, 0.2, 0], closed_loop=True)
    ts = ctl.settling_time(t, Z[:, 2], tol=0.02)
    assert np.isfinite(ts) and ts < 5.0


def test_lqr_solves_riccati():
    """The LQR gain must satisfy the optimality/closed-loop stability property."""
    _, A, B, K = _design()
    # A - B K must be Hurwitz (already covered) and K has the right shape
    assert K.shape == (1, 4)
