"""Lab 1 tests: from-scratch convolution vs numpy, and its algebraic laws."""

import numpy as np
import pytest

from ee120 import convolution as cv


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def test_full_matches_numpy(rng):
    x, h = rng.normal(size=20), rng.normal(size=7)
    assert np.allclose(cv.convolve_full(x, h), np.convolve(x, h))


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_modes_match_numpy(rng, mode):
    x, h = rng.normal(size=25), rng.normal(size=8)
    assert np.allclose(cv.convolve(x, h, mode), np.convolve(x, h, mode))


def test_commutative(rng):
    x, h = rng.normal(size=15), rng.normal(size=9)
    assert np.allclose(cv.convolve_full(x, h), cv.convolve_full(h, x))


def test_identity_impulse():
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    delta = np.array([1.0])
    assert np.allclose(cv.convolve_full(x, delta), x)


def test_shifting_impulse():
    """Convolving with delta[n-2] shifts the signal right by 2."""
    x = np.array([1.0, 2.0, 3.0])
    shift = np.array([0.0, 0.0, 1.0])
    y = cv.convolve_full(x, shift)
    assert np.allclose(y[:5], [0, 0, 1, 2, 3])


def test_output_length(rng):
    x, h = rng.normal(size=30), rng.normal(size=11)
    assert len(cv.convolve_full(x, h)) == 30 + 11 - 1


def test_empty_input():
    assert cv.convolve_full(np.array([]), np.array([1.0])).size == 0


def test_cross_correlation(rng):
    x, h = rng.normal(size=12), rng.normal(size=5)
    assert np.allclose(cv.cross_correlate(x, h), np.correlate(x, h, mode="full"))
