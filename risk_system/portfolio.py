"""Portfolio input layer: load positions and prices, compute portfolio
log returns and current value.

Stocks are valued at last price. Options are valued via Black-Scholes
using a constant per-option implied vol passed in (or a flat default).
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import norm

from .risk import log_returns


REQUIRED_COLS = ["ticker", "position_type", "quantity", "strike", "expiry", "option_type", "underlying"]


# -------------------------------------------------- Black-Scholes pricing --

def bs_put(S: float, K: float, r: float, sigma: float, tau: float) -> float:
    """European put price under Black-Scholes (constant r, sigma; no dividends)."""
    if tau <= 0:
        return max(K - S, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_call(S: float, K: float, r: float, sigma: float, tau: float) -> float:
    """European call price under Black-Scholes (constant r, sigma; no dividends)."""
    if tau <= 0:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


# ---------------------------------------------------- portfolio I/O / MTM --

def get_price(df: pd.DataFrame) -> pd.Series:
    """Pick the price column from a Bloomberg-style frame."""
    for col in ("PX_LAST", "Close", "close", "Adj Close"):
        if col in df.columns:
            return df[col]
    return df.iloc[:, 0]


def load_positions(csv_path: str | Path) -> pd.DataFrame:
    """Read the positions CSV. Returns frame with columns in REQUIRED_COLS."""
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"positions CSV missing columns: {missing}")
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce")
    return df


def load_prices(data_dir: str | Path, tickers: list[str]) -> pd.DataFrame:
    """Load price history for each ticker from `<data_dir>/<TICKER>-bloomberg.csv`.

    Returns a wide frame indexed by date with one column per ticker.
    """
    data_dir = Path(data_dir)
    series = {}
    for t in tickers:
        path = data_dir / f"{t}-bloomberg.csv"
        if not path.exists():
            raise FileNotFoundError(f"price file for {t} not found: {path}")
        df = pd.read_csv(path, parse_dates=["Dates"], index_col="Dates")
        series[t] = get_price(df).dropna()
    return pd.DataFrame(series).dropna().sort_index()


def stock_portfolio_returns(positions: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
    """Log returns of the stock-only sub-portfolio (share-weighted aggregate)."""
    stocks = positions[positions["position_type"] == "stock"]
    if stocks.empty:
        raise ValueError("no stock positions found")
    cols = [t for t in stocks["ticker"] if t in prices.columns]
    if not cols:
        raise ValueError("no price data matching stock tickers")
    qty = stocks.set_index("ticker")["quantity"]
    port_val = (prices[cols] * qty.loc[cols]).sum(axis=1)
    return log_returns(port_val).dropna()


def portfolio_value(
    positions: pd.DataFrame,
    prices: pd.DataFrame,
    valuation_date: pd.Timestamp | str,
    r: float = 0.005,
    sigma_default: float = 0.20,
) -> dict:
    """Mark-to-market the portfolio on `valuation_date`.

    Stocks → quantity * spot. Options → quantity * Black-Scholes price using
    `sigma_default` as the per-option implied vol (flat-surface assumption).
    Returns a dict with 'stock_value', 'option_value', 'total'.
    """
    valuation_date = pd.Timestamp(valuation_date)
    if valuation_date not in prices.index:
        valuation_date = prices.index[prices.index <= valuation_date].max()

    stock_val = 0.0
    option_val = 0.0
    for _, row in positions.iterrows():
        if row["position_type"] == "stock":
            stock_val += row["quantity"] * prices.at[valuation_date, row["ticker"]]
        elif row["position_type"] in ("put", "call", "option"):
            S = prices.at[valuation_date, row["underlying"]]
            K = float(row["strike"])
            tau = max((row["expiry"] - valuation_date).days / 365.0, 0.0)
            kind = row["option_type"]
            price = bs_put(S, K, r, sigma_default, tau) if kind == "put" else bs_call(S, K, r, sigma_default, tau)
            option_val += row["quantity"] * price
    return {
        "stock_value": stock_val,
        "option_value": option_val,
        "total": stock_val + option_val,
        "valuation_date": valuation_date,
    }
