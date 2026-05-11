"""Risk calculation core: log returns, annualization helpers, and the
historical / parametric / Monte Carlo families of VaR and ES.

All VaR/ES functions take a pd.Series of daily log returns and return a
pd.Series indexed identically; the first `window` rows are NaN. VaR and ES
are reported as positive dollar losses.

Conventions:
- Log returns: r_t = ln(P_t / P_{t-1})
- Trading year: 252 days
- Rolling window: 5 * 252 = 1260 days
- Horizon: h = 5 trading days
"""
import numpy as np
import pandas as pd
from scipy.stats import norm


TRAD = 252
WINDOW = 5 * TRAD
HORIZON = 5


# ---------------------------------------------------------------- helpers --

def log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns of a price series. First observation is NaN."""
    return np.log(prices / prices.shift(1))


def annualize_mean(mu_daily: float) -> float:
    return mu_daily * TRAD


def annualize_vol(sigma_daily: float) -> float:
    return sigma_daily * np.sqrt(TRAD)


# ------------------------------------------------------------------- VaR --

def historical_var(
    log_returns: pd.Series,
    invest: float,
    conf: float = 0.99,
    h: int = HORIZON,
    window: int = WINDOW,
) -> pd.Series:
    """Rolling historical VaR (log-return method, sqrt-h scaling)."""
    n, ret = len(log_returns), log_returns.values
    out = np.full(n, np.nan)
    for t in range(window, n):
        pnl = invest * (np.exp(ret[t - window : t] * np.sqrt(h)) - 1)
        out[t] = -np.percentile(pnl, (1 - conf) * 100)
    return pd.Series(out, index=log_returns.index)


def parametric_var(
    log_returns: pd.Series,
    invest: float,
    conf: float = 0.99,
    h: int = HORIZON,
    window: int = WINDOW,
    short: bool = False,
) -> pd.Series:
    """Rolling parametric GBM VaR. `short=True` flips to the upper tail."""
    dt = 1 / TRAD
    n, ret = len(log_returns), log_returns.values
    out = np.full(n, np.nan)
    for t in range(window, n):
        hist = ret[t - window : t]
        sig = hist.std() * np.sqrt(TRAD)
        mu = hist.mean() * TRAD + 0.5 * sig**2
        mu_h = (mu - 0.5 * sig**2) * h * dt
        sig_h = sig * np.sqrt(h * dt)
        if not short:
            z = norm.ppf(1 - conf)
            out[t] = invest * (1 - np.exp(mu_h + sig_h * z))
        else:
            z = norm.ppf(conf)
            out[t] = invest * (np.exp(mu_h + sig_h * z) - 1)
    return pd.Series(out, index=log_returns.index)


def mc_var(
    log_returns: pd.Series,
    invest: float,
    conf: float = 0.99,
    h: int = HORIZON,
    window: int = WINDOW,
    n_sims: int = 10_000,
    seed: int = 42,
) -> pd.Series:
    """Rolling Monte Carlo GBM VaR."""
    dt = 1 / TRAD
    rng = np.random.default_rng(seed)
    n, ret = len(log_returns), log_returns.values
    out = np.full(n, np.nan)
    for t in range(window, n):
        hist = ret[t - window : t]
        mu_ann = hist.mean() * TRAD + 0.5 * hist.var() * TRAD
        sig_ann = hist.std() * np.sqrt(TRAD)
        x_h = (mu_ann - 0.5 * sig_ann**2) * h * dt + sig_ann * np.sqrt(h * dt) * rng.standard_normal(n_sims)
        pnl = invest * (np.exp(x_h) - 1)
        out[t] = -np.percentile(pnl, (1 - conf) * 100)
    return pd.Series(out, index=log_returns.index)


def mc_var_corr(
    lr_a: pd.Series,
    lr_c: pd.Series,
    prices_a: pd.Series,
    prices_c: pd.Series,
    sh_a: float,
    sh_c: float,
    invest: float,
    conf: float = 0.99,
    h: int = HORIZON,
    window: int = WINDOW,
    n_sims: int = 10_000,
    seed: int = 42,
) -> pd.Series:
    """Rolling MC VaR for a two-asset portfolio with correlated GBM (Cholesky)."""
    dt = 1 / TRAD
    rng = np.random.default_rng(seed)
    n = len(lr_a)
    ra, rc = lr_a.values, lr_c.values
    pa, pc = prices_a.values, prices_c.values
    out = np.full(n, np.nan)
    for t in range(window, n):
        ha, hc = ra[t - window : t], rc[t - window : t]
        mu_a = ha.mean() * TRAD + 0.5 * ha.var() * TRAD
        sig_a = ha.std() * np.sqrt(TRAD)
        mu_c = hc.mean() * TRAD + 0.5 * hc.var() * TRAD
        sig_c = hc.std() * np.sqrt(TRAD)
        rho = np.corrcoef(ha, hc)[0, 1]
        L = np.linalg.cholesky([[1.0, rho], [rho, 1.0]])
        Z = rng.standard_normal((2, n_sims))
        W = L @ Z
        dt_h = h * dt
        x_a = (mu_a - 0.5 * sig_a**2) * dt_h + sig_a * np.sqrt(dt_h) * W[0]
        x_c = (mu_c - 0.5 * sig_c**2) * dt_h + sig_c * np.sqrt(dt_h) * W[1]
        port_now = sh_a * pa[t] + sh_c * pc[t]
        pnl = (sh_a * pa[t] * (np.exp(x_a) - 1) + sh_c * pc[t] * (np.exp(x_c) - 1)) * (invest / port_now)
        out[t] = -np.percentile(pnl, (1 - conf) * 100)
    return pd.Series(out, index=lr_a.index)


# -------------------------------------------------------------------- ES --

def historical_es(
    log_returns: pd.Series,
    invest: float,
    conf: float = 0.975,
    h: int = HORIZON,
    window: int = WINDOW,
) -> pd.Series:
    """Rolling historical ES (log-return method, sqrt-h scaling)."""
    n, ret = len(log_returns), log_returns.values
    out = np.full(n, np.nan)
    for t in range(window, n):
        pnl = invest * (np.exp(ret[t - window : t] * np.sqrt(h)) - 1)
        cutoff = np.percentile(pnl, (1 - conf) * 100)
        tail = pnl[pnl <= cutoff]
        out[t] = -tail.mean() if len(tail) > 0 else np.nan
    return pd.Series(out, index=log_returns.index)


def mc_es(
    log_returns: pd.Series,
    invest: float,
    conf: float = 0.975,
    h: int = HORIZON,
    window: int = WINDOW,
    n_sims: int = 10_000,
    seed: int = 42,
) -> pd.Series:
    """Rolling Monte Carlo GBM ES."""
    dt = 1 / TRAD
    rng = np.random.default_rng(seed)
    n, ret = len(log_returns), log_returns.values
    out = np.full(n, np.nan)
    for t in range(window, n):
        hist = ret[t - window : t]
        mu_ann = hist.mean() * TRAD + 0.5 * hist.var() * TRAD
        sig_ann = hist.std() * np.sqrt(TRAD)
        x_h = (mu_ann - 0.5 * sig_ann**2) * h * dt + sig_ann * np.sqrt(h * dt) * rng.standard_normal(n_sims)
        pnl = invest * (np.exp(x_h) - 1)
        cutoff = np.percentile(pnl, (1 - conf) * 100)
        tail = pnl[pnl <= cutoff]
        out[t] = -tail.mean() if len(tail) > 0 else np.nan
    return pd.Series(out, index=log_returns.index)
