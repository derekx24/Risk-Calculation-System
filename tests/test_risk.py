import numpy as np
import pandas as pd
import pytest

from risk_system.risk import (
    log_returns, annualize_mean, annualize_vol, TRAD,
    historical_var, parametric_var, mc_var,
    historical_es, mc_es,
)


# --------------------------------------------------------------- helpers --

def test_log_returns_first_is_nan_then_log_ratio():
    s = pd.Series([100.0, 110.0, 99.0])
    out = log_returns(s)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(np.log(110 / 100))
    assert out.iloc[2] == pytest.approx(np.log(99 / 110))


def test_log_returns_constant_prices_are_zero():
    s = pd.Series([50.0] * 10)
    out = log_returns(s).dropna()
    assert (out == 0).all()


def test_annualize_helpers():
    assert annualize_mean(0.01) == pytest.approx(0.01 * TRAD)
    assert annualize_vol(0.02) == pytest.approx(0.02 * np.sqrt(TRAD))


# ------------------------------------------------------------------- VaR --

WINDOW = 200  # smaller window for fast tests


def _gbm_returns(n: int, mu_daily: float, sigma_daily: float, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu_daily, sigma_daily, n))


def test_historical_var_warmup_is_nan():
    s = _gbm_returns(WINDOW + 50, 0.0005, 0.01)
    out = historical_var(s, 10_000, window=WINDOW)
    assert out.iloc[:WINDOW].isna().all()
    assert out.iloc[WINDOW:].notna().all()


def test_historical_var_zero_on_constant_returns():
    s = pd.Series([0.0] * (WINDOW + 50))
    out = historical_var(s, 10_000, window=WINDOW).dropna()
    assert (out.abs() < 1e-9).all()


def test_parametric_var_zero_on_constant_returns():
    s = pd.Series([0.0] * (WINDOW + 50))
    out = parametric_var(s, 10_000, window=WINDOW).dropna()
    assert (out.abs() < 1e-9).all()


def test_var_is_nonnegative():
    s = _gbm_returns(WINDOW + 100, 0.0005, 0.015)
    for fn in (historical_var, parametric_var, mc_var):
        out = fn(s, 10_000, window=WINDOW).dropna()
        assert (out >= 0).all()


def test_mc_var_is_reproducible_with_seed():
    s = _gbm_returns(WINDOW + 50, 0.0005, 0.015)
    a = mc_var(s, 10_000, window=WINDOW, n_sims=2_000, seed=7)
    b = mc_var(s, 10_000, window=WINDOW, n_sims=2_000, seed=7)
    pd.testing.assert_series_equal(a, b)


def test_parametric_and_mc_agree_on_gbm_data():
    """On data drawn from the model, parametric and MC should be close."""
    s = _gbm_returns(WINDOW + 500, 0.0003, 0.012, seed=1)
    p = parametric_var(s, 10_000, window=WINDOW).dropna().iloc[-1]
    m = mc_var(s, 10_000, window=WINDOW, n_sims=20_000, seed=1).dropna().iloc[-1]
    assert m == pytest.approx(p, rel=0.05)


def test_short_flag_flips_tail():
    """For positive-drift data, short VaR ≠ long VaR."""
    s = _gbm_returns(WINDOW + 100, 0.001, 0.01, seed=2)
    long_v = parametric_var(s, 10_000, window=WINDOW, short=False).dropna().iloc[-1]
    short_v = parametric_var(s, 10_000, window=WINDOW, short=True).dropna().iloc[-1]
    assert long_v != pytest.approx(short_v)
    assert short_v > long_v


def test_higher_confidence_gives_larger_var():
    s = _gbm_returns(WINDOW + 100, 0.0, 0.01, seed=3)
    v95 = historical_var(s, 10_000, conf=0.95, window=WINDOW).dropna().iloc[-1]
    v99 = historical_var(s, 10_000, conf=0.99, window=WINDOW).dropna().iloc[-1]
    assert v99 > v95


# -------------------------------------------------------------------- ES --

def test_es_warmup_is_nan():
    s = _gbm_returns(WINDOW + 50, 0.0, 0.01)
    out = historical_es(s, 10_000, window=WINDOW)
    assert out.iloc[:WINDOW].isna().all()
    assert out.iloc[WINDOW:].notna().all()


def test_historical_es_geq_var_at_same_confidence():
    """ES is the average tail loss beyond VaR, so ES >= VaR at the same conf."""
    s = _gbm_returns(WINDOW + 200, 0.0, 0.015, seed=4)
    conf = 0.95
    v = historical_var(s, 10_000, conf=conf, window=WINDOW).dropna()
    e = historical_es(s, 10_000, conf=conf, window=WINDOW).dropna()
    assert (e >= v - 1e-9).all()


def test_mc_es_geq_mc_var_at_same_confidence():
    s = _gbm_returns(WINDOW + 200, 0.0, 0.015, seed=5)
    conf = 0.95
    v = mc_var(s, 10_000, conf=conf, window=WINDOW, n_sims=5_000, seed=11).dropna()
    e = mc_es(s, 10_000, conf=conf, window=WINDOW, n_sims=5_000, seed=11).dropna()
    assert (e >= v - 1e-9).all()


def test_es_zero_on_constant_returns():
    s = pd.Series([0.0] * (WINDOW + 50))
    out = historical_es(s, 10_000, window=WINDOW).dropna()
    assert (out.abs() < 1e-9).all()


def test_mc_es_reproducible():
    s = _gbm_returns(WINDOW + 50, 0.0, 0.012)
    a = mc_es(s, 10_000, window=WINDOW, n_sims=2_000, seed=9)
    b = mc_es(s, 10_000, window=WINDOW, n_sims=2_000, seed=9)
    pd.testing.assert_series_equal(a, b)
