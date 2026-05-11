# Risk Calculation System - Test Results

**Environment:** Windows 11, Python 3.13.5, pytest 9.0.3

---

## 1. Summary

| Metric | Value |
|---|---|
| Total tests | 39 |
| Passed | **39** |
| Failed | 0 |
| Runtime | 2.71 s |

| Module | Tests | Passed |
|---|---:|---:|
| `test_risk.py` | 16 | 16 |
| `test_backtest.py` | 5 | 5 |
| `test_portfolio.py` | 18 | 18 |

Reproduce: `python -m pytest tests/ -v` from the repo root.

---

## 2. End-to-End Run

Running the system on the sample portfolio:

```
$ python main.py data/sample_portfolio.csv

Portfolio mark-to-market on 2026-02-11:
  stocks   $   6,931,589.50
  options  $           0.00
  total    $   6,931,589.50

Risk metrics on $10,000 notional, 5-day horizon:
Method                       VaR (99%)        ES (97.5%)         Backtest (n, exc, rate)
Historical                     914.89         978.61    n=9632, exc=112, rate=0.0116
Parametric GBM                 830.09          (n/a)    n=9632, exc=162, rate=0.0168
Monte Carlo GBM                824.79         828.81    n=9632, exc=161, rate=0.0167
```

The portfolio is AAPL (24,679 shares) + CAT (171 shares); price history runs
from 1982-11-15 to 2026-02-11 (10,897 daily observations).

The backtest sample size of $n = 9{,}632$ comes out as $10{,}897 - 1260 - 5$
 the lookback window eats 1,260 days of warmup, and the last 5 days have no
forward 5-day return to compare against.

---

## 3. Observations

- All three VaR methods produce a number; Historical and Monte Carlo also
  produce ES.
- Historical's exceedance rate is 1.16%, close to the 1% target.
- Parametric and Monte Carlo GBM produce nearly identical VaR (\$830 vs \$825)
  since they implement the same model; the small gap is Monte Carlo noise.
- Both GBM methods over-shoot the target exceedance rate (~1.67% vs 1%),
  consistent with real returns having fatter tails than the normal
  distribution assumes.
