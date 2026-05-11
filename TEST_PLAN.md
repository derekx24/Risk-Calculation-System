# Risk Calculation System - Test Plan

## 1. Scope

The test suite verifies two things:

1. **Math correctness**: each model implements the right formula, checked
   against closed-form properties (put-call parity, ES ≥ VaR, monotonicity).
2. **API contract** - index alignment, NaN warmup, sign conventions, and
   reproducibility hold so refactors don't silently break the pipeline.

Tests use **synthetic data** (numpy with a fixed seed and no dependency on
the Bloomberg CSVs).

---

## 2. Coverage

| Module | Tests | Covers |
|---|---:|---|
| `test_risk.py` | 16 | Log returns, annualization, VaR/ES warmup, sign, monotonicity, short flag, MC↔parametric agreement, ES ≥ VaR, seed reproducibility |
| `test_portfolio.py` | 17 | Black-Scholes intrinsic/parity/monotonicity, `get_price` fallback, schema validation, multi-ticker load, BS option valuation |
| `test_backtest.py` | 5 | Forward $h$-day PnL formula, breach counts, $n$ alignment, Kupiec NaN at boundaries |
| **Total** | **38** | |

---

## 3. Notable Properties Asserted

- **Put-call parity** holds at 1e-10 (`bs_call − bs_put = S − Ke^{−rτ}`).
- **Monotonicity** in $S$ and $\sigma$ for both option types.
- **Constant returns produce zero VaR/ES** for historical and parametric.
- **Higher confidence → larger VaR** (catches sign-of-confidence bugs).
- **Parametric and MC agree** on GBM-generated data within 5% relative.
- **MC outputs are byte-identical** under a fixed seed.
- **Short flag flips the tail** for positive-drift data, short VaR > long VaR.
- **ES ≥ VaR** at the same confidence level (historical and MC).

---

## 4. Gaps & Out of Scope

| Gap | Why deferred |
|---|---|
| Direct `mc_var_corr` test | Same code path as `mc_var` plus one Cholesky line |
| Parametric ES | Not in the public API |
| Option-bearing portfolio VaR | Pipeline currently runs on stock-only returns |
| End-to-end CLI test | Manual smoke via `python main.py data/sample_portfolio.csv` |

Out of scope: bonds, futures, exotics, American exercise, vol surface
fitting, multi-currency.

---

## 5. Running

```bash
python -m pytest tests/         # all 38 tests, ~3 s
python -m pytest tests/ -v      # one line per test
python -m pytest tests/ -k es   # by name pattern
```

`tests/conftest.py` adds the repo root to `sys.path`.
