"""Engle-Granger two-step cointegration test (1987).

Step 1: OLS regression  y_t = alpha + beta * x_t + e_t
Step 2: ADF test on the residuals e_t

If both y and x are I(1) and the residuals are stationary, then y and
x are cointegrated.  The estimated beta is the cointegration vector.

CFA-typical use: equity pairs trading. Cointegration -> the spread
y - beta*x mean-reverts, so you can fade extreme moves.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coint.adf import ADFResult, adf


@dataclass(frozen=True)
class EngleGrangerResult:
    alpha:        float                # intercept
    beta:         float                # cointegration coefficient
    residuals:    np.ndarray
    adf_result:   ADFResult            # ADF test on residuals
    is_cointegrated: bool              # True if ADF rejects unit root in residuals


def engle_granger(y: np.ndarray, x: np.ndarray,
                  max_lag: int = 1) -> EngleGrangerResult:
    """Engle-Granger two-step test."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.shape != x.shape:
        raise ValueError("y and x must have the same shape")

    # Step 1: cointegrating regression
    X = np.column_stack([np.ones(len(x)), x])
    coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = coefs
    resid = y - (alpha + beta * x)

    # Step 2: ADF test on residuals (no intercept since residuals are
    # mean-zero by construction)
    adf_res = adf(resid, max_lag=max_lag, regression="nc")

    # Engle-Granger critical values are MORE STRINGENT than plain ADF,
    # because the residuals are estimated (not the true errors).
    # MacKinnon (2010) values for 2-variable cointegration:
    #   1%: -3.96   5%: -3.37   10%: -3.07
    EG_CRIT_5PCT = -3.37
    is_coint = adf_res.test_stat < EG_CRIT_5PCT

    return EngleGrangerResult(
        alpha=float(alpha), beta=float(beta),
        residuals=resid, adf_result=adf_res,
        is_cointegrated=is_coint,
    )


# ---------------------------------------------------------------------------
#  Half-life of mean reversion (Ornstein-Uhlenbeck fit on spread)
# ---------------------------------------------------------------------------

def half_life(spread: np.ndarray) -> float:
    """Estimate the OU half-life from a (assumed mean-reverting) series.

    Model:  delta s_t = -k * s_{t-1} + e_t  (no intercept; centered series)
    Half-life = ln(2) / k

    The k is the OLS estimate of -slope when regressing delta s on lag s.
    """
    s = np.asarray(spread, dtype=float)
    s_centered = s - s.mean()
    delta = np.diff(s_centered)
    lag   = s_centered[:-1]
    # OLS slope = -k
    slope = (delta * lag).sum() / (lag * lag).sum()
    k = -slope
    if k <= 0:
        return float("inf")     # no mean reversion
    return float(np.log(2) / k)
