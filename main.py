"""CLI entry point.

Usage:
    python main.py data/sample_portfolio.csv
    python main.py data/sample_portfolio.csv --data-dir data --invest 10000
"""
import argparse
from pathlib import Path

import pandas as pd

from risk_system.portfolio import load_positions, load_prices, stock_portfolio_returns, portfolio_value
from risk_system.risk import historical_var, parametric_var, mc_var, historical_es, mc_es
from risk_system.backtest import backtest_var


def run(portfolio_csv: str, data_dir: str, invest: float, conf_var: float, conf_es: float, h: int) -> None:
    positions = load_positions(portfolio_csv)
    tickers = sorted(set(positions["ticker"]) | set(positions["underlying"].dropna()))
    prices = load_prices(data_dir, tickers)

    mtm = portfolio_value(positions, prices, prices.index[-1])
    print(f"Portfolio mark-to-market on {mtm['valuation_date'].date()}:")
    print(f"  stocks   ${mtm['stock_value']:>15,.2f}")
    print(f"  options  ${mtm['option_value']:>15,.2f}")
    print(f"  total    ${mtm['total']:>15,.2f}\n")

    lr = stock_portfolio_returns(positions, prices)

    print(f"Risk metrics on $%s notional, %d-day horizon:" % (f"{invest:,.0f}", h))
    print(f"{'Method':<22}{'VaR (' + str(int(conf_var*100)) + '%)':>16}{'ES (' + str(conf_es*100) + '%)':>18}{'Backtest (n, exc, rate)':>32}")

    for label, var_fn, es_fn in [
        ("Historical",       lambda s: historical_var(s, invest, conf_var, h),
                              lambda s: historical_es(s, invest, conf_es, h)),
        ("Parametric GBM",   lambda s: parametric_var(s, invest, conf_var, h),
                              None),
        ("Monte Carlo GBM",  lambda s: mc_var(s, invest, conf_var, h),
                              lambda s: mc_es(s, invest, conf_es, h)),
    ]:
        vs = var_fn(lr)
        bt = backtest_var(lr, vs, invest, conf_var, h)
        es_val = es_fn(lr).dropna().iloc[-1] if es_fn else float("nan")
        var_latest = vs.dropna().iloc[-1]
        es_str = f"{es_val:>14,.2f}" if es_fn else f"{'(n/a)':>14}"
        print(f"{label:<22}{var_latest:>15,.2f} {es_str}    n={bt['n']:>4}, exc={bt['exceedances']:>3}, rate={bt['rate']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Risk Calculation System")
    ap.add_argument("portfolio_csv", help="path to positions CSV")
    ap.add_argument("--data-dir", default="data", help="directory of <TICKER>-bloomberg.csv files")
    ap.add_argument("--invest", type=float, default=10_000.0, help="notional per VaR estimate")
    ap.add_argument("--conf-var", type=float, default=0.99)
    ap.add_argument("--conf-es", type=float, default=0.975)
    ap.add_argument("--h", type=int, default=5, help="horizon in trading days")
    args = ap.parse_args()
    run(args.portfolio_csv, args.data_dir, args.invest, args.conf_var, args.conf_es, args.h)


if __name__ == "__main__":
    main()
