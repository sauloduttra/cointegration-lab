"""Augmented Dickey-Fuller test for unit root.

Tests H_0: series has a unit root (non-stationary, I(1))
       H_1: series is stationary (I(0)).

Regression form:

    delta y_t  =  alpha  +  beta * t  +  gamma * y_{t-1}
                + sum_{i=1..p}  phi_i * delta y_{t-i}  +  e_t

The test statistic is the t-stat on gamma.  Under H_0 (unit root),
gamma = 0 and the OLS t-stat does NOT follow a standard t-distribution
— it follows the Dickey-Fuller distribution.  We use the standard
MacKinnon critical values:

    Significance:  1%      5%     10%
    No intercept: -2.58  -1.95  -1.62
    Intercept:    -3.43  -2.86  -2.57
    Trend:        -3.96  -3.41  -3.13

Reject H_0 if test_stat < critical_value (more negative).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

ADFRegression = Literal["nc", "c", "ct"]   # no-constant, constant, constant+trend


@dataclass(frozen=True)
class ADFResult:
    test_stat:        float
    n_observations:   int
    n_lags:           int
    regression:       ADFRegression
    crit_1pct:        float
    crit_5pct:        float
    crit_10pct:       float
    reject_at_5pct:   bool


_CRIT = {
    "nc": (-2.58, -1.95, -1.62),
    "c":  (-3.43, -2.86, -2.57),
    "ct": (-3.96, -3.41, -3.13),
}


def adf(y: np.ndarray, max_lag: int = 1,
        regression: ADFRegression = "c") -> ADFResult:
    """Augmented Dickey-Fuller test.

    `max_lag` lagged-difference terms are included.  `regression`
    controls whether intercept and trend are in the test equation.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    dy = np.diff(y)

    # Build regressors
    cols = [y[max_lag:-1]]   # y_{t-1} -- main regressor (the gamma coefficient)
    # Lagged differences
    for i in range(1, max_lag + 1):
        cols.append(dy[max_lag - i:-i])
    X = np.column_stack(cols)

    # Add intercept / trend
    if regression in ("c", "ct"):
        X = np.column_stack([np.ones(X.shape[0]), X])
    if regression == "ct":
        trend = np.arange(max_lag + 1, n).reshape(-1, 1)
        X = np.column_stack([X, trend])

    yreg = dy[max_lag:]
    beta, _, _, _ = np.linalg.lstsq(X, yreg, rcond=None)

    # Residuals + SE of gamma
    resid = yreg - X @ beta
    sse = (resid ** 2).sum()
    df  = X.shape[0] - X.shape[1]
    sigma2 = sse / df if df > 0 else float("inf")
    xtx_inv = np.linalg.inv(X.T @ X)
    # gamma is the coefficient on y_{t-1}; it's the FIRST regressor after intercept
    gamma_idx = 1 if regression in ("c", "ct") else 0
    se_gamma = np.sqrt(sigma2 * xtx_inv[gamma_idx, gamma_idx])
    test_stat = beta[gamma_idx] / se_gamma

    c1, c5, c10 = _CRIT[regression]
    return ADFResult(
        test_stat=float(test_stat),
        n_observations=n,
        n_lags=max_lag,
        regression=regression,
        crit_1pct=c1, crit_5pct=c5, crit_10pct=c10,
        reject_at_5pct=test_stat < c5,
    )
