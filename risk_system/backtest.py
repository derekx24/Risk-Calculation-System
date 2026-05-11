"""VaR backtesting: count exceedances of realized h-day losses against
the predicted VaR series, and report Kupiec coverage statistics.
"""
import numpy as np
import pandas as pd


def realized_h_day_loss(log_returns: pd.Series, invest: float, h: int) -> pd.Series:
    """Realized h-day PnL (negative = loss) computed from non-overlapping
    forward log returns. Aligned to the start of each h-day window so the
    value at index t is the PnL realized over [t, t+h]."""
    forward_logret = log_returns.rolling(h).sum().shift(-h)
    return invest * (np.exp(forward_logret) - 1)


def backtest_var(
    log_returns: pd.Series,
    var_series: pd.Series,
    invest: float,
    conf: float = 0.99,
    h: int = 5,
) -> dict:
    """Compare predicted VaR to realized h-day losses.

    Returns:
        n            — number of valid (VaR, realized) pairs
        exceedances  — count where realized loss > VaR
        rate         — exceedances / n
        expected     — (1 - conf) * n  (Kupiec null)
        kupiec_pof   — Kupiec proportion-of-failures LR statistic (chi^2_1)
    """
    pnl = realized_h_day_loss(log_returns, invest, h)
    df = pd.concat({"var": var_series, "pnl": pnl}, axis=1).dropna()
    losses = -df["pnl"]
    breaches = losses > df["var"]
    n = len(df)
    x = int(breaches.sum())
    p = 1 - conf
    if 0 < x < n:
        lr = -2 * (
            (n - x) * np.log(1 - p) + x * np.log(p)
            - (n - x) * np.log(1 - x / n) - x * np.log(x / n)
        )
    else:
        lr = float("nan")
    return {
        "n": n,
        "exceedances": x,
        "rate": x / n if n else float("nan"),
        "expected_rate": p,
        "expected_count": p * n,
        "kupiec_pof": lr,
        "breaches": breaches,
    }
