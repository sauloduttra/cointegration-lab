"""Tests for ADF, Engle-Granger, half-life."""
from __future__ import annotations

import math

import numpy as np

from coint import adf, engle_granger, half_life


# ----- ADF: stationary series should reject unit root ------------------

def test_adf_rejects_unit_root_on_stationary_ar1():
    """A stationary AR(1) with |phi| < 1 should give a SIGNIFICANT
    test stat (rejection of unit root)."""
    np.random.seed(0)
    n = 500
    phi = 0.5
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + np.random.randn() * 0.1
    res = adf(y, max_lag=1, regression="c")
    assert res.reject_at_5pct, f"got stat {res.test_stat}"


def test_adf_fails_to_reject_unit_root_on_random_walk():
    """A pure random walk should NOT reject the unit root."""
    np.random.seed(1)
    n = 500
    y = np.cumsum(np.random.randn(n))
    res = adf(y, max_lag=1, regression="c")
    assert not res.reject_at_5pct


def test_adf_with_no_constant_runs():
    """Just smoke-test the no-constant branch."""
    np.random.seed(2)
    y = np.cumsum(np.random.randn(200))
    res = adf(y, max_lag=1, regression="nc")
    assert isinstance(res.test_stat, float)


def test_adf_with_trend_runs():
    """Smoke-test the trend branch."""
    np.random.seed(3)
    y = np.cumsum(np.random.randn(200))
    res = adf(y, max_lag=1, regression="ct")
    assert isinstance(res.test_stat, float)


# ----- Engle-Granger: cointegrated pair test --------------------------

def test_engle_granger_detects_cointegration():
    """Generate two I(1) series that share a stationary linear combination
    (cointegrated by construction).  EG should detect it."""
    np.random.seed(10)
    n = 500
    common = np.cumsum(np.random.randn(n))     # I(1) common factor
    x = common + np.random.randn(n) * 0.1       # x = common + noise
    y = 2.0 * common + np.random.randn(n) * 0.1 # y = 2*common + noise
    # Spread y - 2*x is stationary noise
    res = engle_granger(y, x, max_lag=1)
    assert res.is_cointegrated
    # And the estimated beta should be near 2.0
    assert abs(res.beta - 2.0) < 0.05


def test_engle_granger_rejects_two_independent_walks_on_average():
    """Two independent random walks are NOT cointegrated on average.
    Test that across many seeds, EG correctly fails most of the time.
    (Spurious cointegration happens at the test's nominal 5% rate;
    we allow for that statistical noise.)"""
    n = 500
    n_trials = 30
    detected = 0
    for seed in range(n_trials):
        rng = np.random.default_rng(seed)
        x = np.cumsum(rng.standard_normal(n))
        y = np.cumsum(rng.standard_normal(n))
        if engle_granger(y, x, max_lag=1).is_cointegrated:
            detected += 1
    # Expected ~5% false positives, allow up to 20%
    assert detected / n_trials < 0.20


# ----- Half-life of mean reversion ------------------------------------

def test_half_life_finite_for_mean_reverting_series():
    """An OU-like series should yield a positive finite half-life."""
    np.random.seed(30)
    n = 1000
    k_true = 0.05
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = (1 - k_true) * s[t - 1] + np.random.randn() * 0.5
    hl = half_life(s)
    assert hl > 0 and hl < float("inf")
    # Theoretical: ln(2) / k = ln(2) / 0.05 ~= 13.86
    assert abs(hl - math.log(2) / k_true) < 5


def test_half_life_much_larger_for_random_walk_than_mean_reverter():
    """A random walk's estimated half-life should be much longer than
    that of a fast mean-reverter.  Direct apples-to-apples comparison
    is more robust than a fixed threshold."""
    np.random.seed(40)
    n = 1000

    # Fast mean-reverter (k=0.2 -> half-life ~3.5)
    s_mr = np.zeros(n)
    for t in range(1, n):
        s_mr[t] = 0.8 * s_mr[t - 1] + np.random.randn() * 0.5
    hl_mr = half_life(s_mr)

    # Random walk
    y_rw = np.cumsum(np.random.randn(n))
    hl_rw = half_life(y_rw)

    # The RW's half-life should be at least an order of magnitude longer
    assert hl_rw > 10 * hl_mr or hl_rw == float("inf")
