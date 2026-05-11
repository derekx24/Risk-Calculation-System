import numpy as np
import pandas as pd
import pytest

from risk_system.backtest import realized_h_day_loss, backtest_var


def test_realized_h_day_loss_matches_formula():
    s = pd.Series([0.01] * 10)
    out = realized_h_day_loss(s, invest=10_000, h=5)
    expected = 10_000 * (np.exp(0.05) - 1)
    assert out.iloc[0] == pytest.approx(expected)
    assert out.iloc[4] == pytest.approx(expected)
    assert out.iloc[5:].isna().all()


def test_backtest_no_breaches_when_var_is_huge():
    s = pd.Series([0.001] * 50)
    var_s = pd.Series([1e9] * 50, index=s.index)
    bt = backtest_var(s, var_s, invest=10_000, conf=0.99, h=5)
    assert bt["exceedances"] == 0
    assert bt["rate"] == 0.0


def test_backtest_all_breaches_when_var_is_zero_and_losses_occur():
    s = pd.Series([-0.02] * 50)  # consistent losses
    var_s = pd.Series([0.0] * 50, index=s.index)
    bt = backtest_var(s, var_s, invest=10_000, conf=0.99, h=5)
    assert bt["exceedances"] == bt["n"]
    assert bt["rate"] == 1.0


def test_backtest_counts_n_correctly():
    s = pd.Series([0.001] * 100)
    var_s = pd.Series([100.0] * 100, index=s.index)
    bt = backtest_var(s, var_s, invest=10_000, conf=0.99, h=5)
    # 100 returns; last 5 forward-windows are NaN, so n = 95
    assert bt["n"] == 95


def test_backtest_kupiec_nan_when_zero_or_full_breaches():
    s = pd.Series([0.001] * 50)
    var_s = pd.Series([1e9] * 50, index=s.index)
    bt = backtest_var(s, var_s, invest=10_000, conf=0.99, h=5)
    assert np.isnan(bt["kupiec_pof"])
