"""Synthetic pairs-trading screener.

Generate two I(1) series that share a common factor.  Test for
cointegration, estimate the spread half-life, and decide if the pair
is tradeable."""
from __future__ import annotations

import numpy as np

from coint import engle_granger, half_life

np.random.seed(42)
n = 500
common = np.cumsum(np.random.randn(n))
x = common + np.random.randn(n) * 0.1
y = 1.5 * common + np.random.randn(n) * 0.1

print("=" * 60)
print("  Synthetic pair: y = 1.5 * x + noise (cointegrated)")
print("=" * 60)
res = engle_granger(y, x, max_lag=1)
print(f"  Cointegration regression: y = {res.alpha:+.4f} + {res.beta:+.4f} * x")
print(f"  ADF on residuals stat:    {res.adf_result.test_stat:+.4f}")
print(f"  EG critical (5%):         -3.3700")
print(f"  Cointegrated:             {res.is_cointegrated}")

hl = half_life(res.residuals)
print(f"  Spread half-life:         {hl:.2f} periods")
print()
if res.is_cointegrated and hl < 50:
    print("  -> TRADEABLE: spread mean-reverts within a reasonable window.")
else:
    print("  -> NOT tradeable as-is.")
