# cointegration-lab

Cointegration testing for pairs trading, from first principles in
Python + NumPy.  ADF (Dickey-Fuller 1979), Engle-Granger two-step
(1987), and OU half-life estimation.

8/8 tests passing in 0.11s.

```python
from coint import engle_granger, half_life

res = engle_granger(y, x, max_lag=1)
if res.is_cointegrated:
    hl = half_life(res.residuals)
    if hl < 30:
        print(f"Pair tradeable, half-life {hl:.1f} days")
```

## What's in here

| Module | Topic | Headline |
|---|---|---|
| `adf.py` | Augmented Dickey-Fuller unit-root test | Standard MacKinnon critical values |
| `engle_granger.py` | 2-step cointegration test + OU half-life | EG-specific critical values (more conservative than ADF) |

## Algebraic identities tested

- ADF rejects unit root on a stationary AR(1) (φ < 1)
- ADF fails to reject on a pure random walk
- EG detects cointegration on `y ≈ β·x + noise` with `β ≈ 1.5` → recovers β within 0.05
- EG correctly *fails* on two independent random walks (false-positive rate < 20% across seeds)
- OU half-life is *finite and accurate* on a mean-reverting series, *much larger* on a random walk

## Related repos

- [`tinystat`](https://github.com/sauloduttra/tinystat) — OLS that powers the EG step-1 regression
- [`kalman-lab`](https://github.com/sauloduttra/kalman-lab) — once cointegration is detected, a Kalman filter tracks the time-varying hedge ratio
- [`port-lab`](https://github.com/sauloduttra/port-lab) — turn the pair into a position with proper sizing

## References

- Dickey, D. A. & Fuller, W. A. (1979). *Distribution of the Estimators for Autoregressive Time Series with a Unit Root.*
- Engle, R. F. & Granger, C. W. J. (1987). *Co-integration and Error Correction: Representation, Estimation, and Testing.*
- MacKinnon, J. G. (2010). *Critical Values for Cointegration Tests.* Queen's Economics Department.

## License
MIT.
