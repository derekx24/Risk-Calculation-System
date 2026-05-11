# Risk Calculation System - Software Design

## 1. Architecture

Four Python modules, layered so each imports only from layers below it.

| Module | Purpose |
|---|---|
| `risk.py` | Log returns, annualization, and all VaR/ES methods (`historical_var`, `parametric_var`, `mc_var`, `historical_es`, `mc_es`) |
| `portfolio.py` | Load positions and prices; aggregate stock returns; mark-to-market; Black-Scholes (`bs_put`, `bs_call`) |
| `backtest.py` | `realized_h_day_loss`, `backtest_var` (Kupiec POF) |
| `main.py` | CLI entry point |

`main.py` calls `portfolio`, `risk`, and `backtest`. `portfolio` calls `risk`
for `log_returns`. No other dependencies between modules.

---

## 2. Pipeline Invariants

1. Every VaR/ES function takes a `pd.Series` of log returns and returns a
   `pd.Series` of the same length and index.
2. The first `window` entries of every VaR/ES output are `NaN`. Downstream
   consumers use `dropna()`, not index arithmetic.

---

## 3. Design Choices

- **Functions, not classes.** Each model is a pure function; tests are simple.
- **Rolling Python loops over the input series.** ~1–2 s per method on
  11k observations; vectorizing would only help at much larger scale.
- **Fixed seed for Monte Carlo** (42 by default), so backtests are
  deterministic.
- **VaR and ES are positive dollar losses** throughout.
- **Errors raised only at I/O.** `load_positions` raises on a bad schema;
  the math layer never raises (constant returns produce 0, not an exception).

---

## 4. File Layout

```
Risk-Calculation-System/
├── main.py                     (CLI; the only module at repo root)
├── risk_system/                (the package)
│   ├── __init__.py
│   ├── risk.py
│   ├── portfolio.py
│   └── backtest.py
├── data/
│   ├── sample_portfolio.csv
│   ├── AAPL-bloomberg.csv
│   └── CAT-bloomberg.csv
└── tests/
    ├── conftest.py
    ├── test_risk.py
    ├── test_backtest.py
    └── test_portfolio.py
```

`main.py` imports from `risk_system.<module>`. Within the package, modules
use relative imports (`from .risk import log_returns`).

---

## 5. Input File Formats

### Positions CSV (passed to `main.py`)

| Column | Notes |
|---|---|
| `ticker` | Stock or option ticker |
| `position_type` | `stock`, `put`, or `call` |
| `quantity` | Shares or contracts |
| `strike` | Option strike; blank for stocks |
| `expiry` | `YYYY-MM-DD`; blank for stocks |
| `option_type` | `put` or `call`; blank for stocks |
| `underlying` | Underlying ticker; blank for stocks |

Missing columns raise `ValueError`. See `data/sample_portfolio.csv`.

### Price CSV (per ticker)

Files in `--data-dir` named `<TICKER>-bloomberg.csv`, with a `Dates` column
(parsed as index) and a `PX_LAST` column (falls back to `Close`,
`Adj Close`, or the first non-Dates column). The system intersects dates
across tickers.

---

## 6. Running

```bash
python main.py data/sample_portfolio.csv      # full pipeline
python -m pytest tests/                       # test suite (~3 s)
```

CLI flags: `--data-dir`, `--invest`, `--conf-var`, `--conf-es`, `--h`.
