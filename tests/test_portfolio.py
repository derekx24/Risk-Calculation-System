import numpy as np
import pandas as pd
import pytest

from risk_system.portfolio import (
    load_positions, load_prices, stock_portfolio_returns, portfolio_value,
    get_price, bs_put, bs_call,
)


def _write_positions(tmp_path, rows):
    cols = ["ticker", "position_type", "quantity", "strike", "expiry", "option_type", "underlying"]
    df = pd.DataFrame(rows, columns=cols)
    path = tmp_path / "pos.csv"
    df.to_csv(path, index=False)
    return path


def _write_price_csv(tmp_path, ticker, dates, prices):
    path = tmp_path / f"{ticker}-bloomberg.csv"
    pd.DataFrame({"Dates": dates, "PX_LAST": prices}).to_csv(path, index=False)


def test_bs_put_at_expiry_is_intrinsic():
    assert bs_put(90, 100, 0.05, 0.2, 0.0) == pytest.approx(10.0)
    assert bs_put(110, 100, 0.05, 0.2, 0.0) == pytest.approx(0.0)


def test_bs_call_at_expiry_is_intrinsic():
    assert bs_call(110, 100, 0.05, 0.2, 0.0) == pytest.approx(10.0)
    assert bs_call(90, 100, 0.05, 0.2, 0.0) == pytest.approx(0.0)


def test_put_call_parity():
    """C - P = S - K * exp(-r * tau) for European options."""
    S, K, r, sigma, tau = 100.0, 95.0, 0.04, 0.25, 0.75
    lhs = bs_call(S, K, r, sigma, tau) - bs_put(S, K, r, sigma, tau)
    rhs = S - K * np.exp(-r * tau)
    assert lhs == pytest.approx(rhs, abs=1e-10)


def test_bs_put_decreases_with_underlying():
    prices = [bs_put(s, 100, 0.05, 0.2, 0.5) for s in [80, 90, 100, 110, 120]]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))


def test_bs_call_increases_with_underlying():
    prices = [bs_call(s, 100, 0.05, 0.2, 0.5) for s in [80, 90, 100, 110, 120]]
    assert all(prices[i] < prices[i + 1] for i in range(len(prices) - 1))


def test_options_increase_with_volatility():
    p_lo = bs_put(100, 100, 0.05, 0.10, 0.5)
    p_hi = bs_put(100, 100, 0.05, 0.30, 0.5)
    c_lo = bs_call(100, 100, 0.05, 0.10, 0.5)
    c_hi = bs_call(100, 100, 0.05, 0.30, 0.5)
    assert p_hi > p_lo
    assert c_hi > c_lo


def test_get_price_prefers_px_last():
    df = pd.DataFrame({"PX_LAST": [1, 2], "Close": [10, 20]})
    assert (get_price(df).values == [1, 2]).all()


def test_get_price_falls_back_to_close():
    df = pd.DataFrame({"Close": [3, 4]})
    assert (get_price(df).values == [3, 4]).all()


def test_get_price_final_fallback_first_column():
    df = pd.DataFrame({"weird_col": [7, 8]})
    assert (get_price(df).values == [7, 8]).all()


def test_load_positions_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"ticker": ["A"], "quantity": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_positions(path)


def test_load_positions_parses_expiry(tmp_path):
    path = _write_positions(tmp_path, [
        ["AAPL", "stock", 100, "", "", "", ""],
        ["SPX", "put", 5, 2000, "2030-12-31", "put", "SPX"],
    ])
    df = load_positions(path)
    assert df.loc[0, "ticker"] == "AAPL"
    assert df.loc[1, "expiry"] == pd.Timestamp("2030-12-31")
    assert pd.isna(df.loc[0, "expiry"])


def test_load_prices_reads_multiple_tickers(tmp_path):
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    _write_price_csv(tmp_path, "FOO", dates, [10, 11, 12, 13, 14])
    _write_price_csv(tmp_path, "BAR", dates, [20, 21, 22, 23, 24])
    px = load_prices(tmp_path, ["FOO", "BAR"])
    assert list(px.columns) == ["FOO", "BAR"]
    assert len(px) == 5


def test_load_prices_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prices(tmp_path, ["MISSING"])


def test_stock_portfolio_returns_matches_aggregate(tmp_path):
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    prices = pd.DataFrame({
        "AAPL": np.linspace(100, 110, 10),
        "CAT": np.linspace(50, 55, 10),
    }, index=dates)
    pos = pd.DataFrame([
        {"ticker": "AAPL", "position_type": "stock", "quantity": 10, "strike": np.nan, "expiry": pd.NaT, "option_type": np.nan, "underlying": np.nan},
        {"ticker": "CAT",  "position_type": "stock", "quantity": 20, "strike": np.nan, "expiry": pd.NaT, "option_type": np.nan, "underlying": np.nan},
    ])
    out = stock_portfolio_returns(pos, prices)
    expected_val = 10 * prices["AAPL"] + 20 * prices["CAT"]
    expected_lr = np.log(expected_val / expected_val.shift(1)).dropna()
    pd.testing.assert_series_equal(out, expected_lr, check_names=False)


def test_portfolio_value_stock_only():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0]}, index=dates)
    pos = pd.DataFrame([{
        "ticker": "AAPL", "position_type": "stock", "quantity": 5,
        "strike": np.nan, "expiry": pd.NaT, "option_type": np.nan, "underlying": np.nan,
    }])
    mtm = portfolio_value(pos, prices, dates[-1])
    assert mtm["stock_value"] == pytest.approx(5 * 102.0)
    assert mtm["option_value"] == 0.0
    assert mtm["total"] == pytest.approx(510.0)


def test_portfolio_value_with_put_option():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"SPX": [2000.0, 2001.0, 2002.0]}, index=dates)
    pos = pd.DataFrame([{
        "ticker": "SPX", "position_type": "put", "quantity": 10,
        "strike": 2000.0, "expiry": pd.Timestamp("2024-01-03"),
        "option_type": "put", "underlying": "SPX",
    }])
    # expiry == valuation date → tau = 0 → put = max(K-S, 0) = max(2000-2002, 0) = 0
    mtm = portfolio_value(pos, prices, dates[-1])
    assert mtm["option_value"] == pytest.approx(0.0)


def test_portfolio_value_falls_back_to_prior_date():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0]}, index=dates)
    pos = pd.DataFrame([{
        "ticker": "AAPL", "position_type": "stock", "quantity": 1,
        "strike": np.nan, "expiry": pd.NaT, "option_type": np.nan, "underlying": np.nan,
    }])
    mtm = portfolio_value(pos, prices, "2024-01-05")  # after last date
    assert mtm["valuation_date"] == dates[-1]
    assert mtm["stock_value"] == pytest.approx(102.0)
