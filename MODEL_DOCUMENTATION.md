# Risk Calculation System - Model Documentation

## 1. Overview

The system computes VaR, ES, and backtest statistics for a stock portfolio.
Three VaR methods are implemented:

1. **Historical** : empirical quantile of past log returns.
2. **Parametric GBM** : closed-form quantile under geometric Brownian motion.
3. **Monte Carlo GBM** : empirical quantile of simulated GBM paths.

All methods take a `pd.Series` of daily log returns and return a `pd.Series`
of VaR (or ES) values, reported as positive dollar losses.

**Defaults:** window $W = 1260$ days (5 years), horizon $h = 5$ days,
$\alpha = 0.99$ for VaR, $\alpha = 0.975$ for ES, 252 trading days/year.

## 2. Risk Measures

**VaR** is the $(1-\alpha)$ quantile of the loss distribution or the loss
threshold breached only $(1-\alpha)$ of the time.

**ES** is the average loss conditional on exceeding VaR. By construction
$\mathrm{ES}_\alpha \ge \mathrm{VaR}_\alpha$.

## 3. Models

### 3.1 Historical (`risk.historical_var`, `risk.historical_es`)

Take the last $W$ daily log returns, scale by $\sqrt{h}$ to approximate
$h$-day returns, convert to PnL, take the $(1-\alpha)$ percentile:

$$
\mathrm{PnL}_i = V \cdot (e^{r_i \sqrt{h}} - 1),
\quad \mathrm{VaR}_\alpha = -\mathrm{Percentile}_{1-\alpha}(\mathrm{PnL}).
$$

ES is the mean of PnLs at or below the cutoff. Non-parametric captures
whatever fat tails are in the window.

### 3.2 Parametric GBM (`risk.parametric_var`)

Assume $\frac{dS}{S} = \mu \, dt + \sigma \, dW$. The $h$-day log return is
normal with mean $m_h = (\mu - \tfrac{1}{2}\sigma^2) h/252$ and standard
deviation $s_h = \sigma \sqrt{h/252}$. Fit $\hat\sigma$ and $\hat\mu$ from
the rolling window, then

$$
\mathrm{VaR}_\alpha = V \cdot \big(1 - \exp(m_h + s_h \Phi^{-1}(1-\alpha))\big).
$$

For a **short** position (`short=True`), losses occur on the upper tail and
invert at $\Phi^{-1}(\alpha)$ instead.

### 3.3 Monte Carlo GBM (`risk.mc_var`, `risk.mc_es`)

Same model as §3.2; the tail is estimated by simulation. Draw $N = 10{,}000$
shocks, form $X_i = m_h + s_h Z_i$ with $Z_i \sim \mathcal{N}(0,1)$, convert
to PnL, take the empirical tail. Fixed seed (42) for reproducibility.

## 4. Black-Scholes Pricing

`portfolio.bs_put` and `portfolio.bs_call` price European options under
constant $r$, $\sigma$, no dividends:

$$
P = K e^{-r\tau} \Phi(-d_2) - S \Phi(-d_1), \qquad
C = S \Phi(d_1) - K e^{-r\tau} \Phi(d_2),
$$

with $d_1 = \frac{\ln(S/K) + (r + \sigma^2/2)\tau}{\sigma\sqrt\tau}$ and
$d_2 = d_1 - \sigma\sqrt\tau$. At $\tau \le 0$ both return intrinsic value.
A flat vol surface is assumed.

## 5. Backtesting (`backtest.backtest_var`)

Realized $h$-day PnL at date $t$:
$\mathrm{PnL}_t = V \cdot (\exp(\sum_{k=1}^{h} r_{t+k}) - 1)$.

A **breach** occurs when $-\mathrm{PnL}_t > \mathrm{VaR}_t$. The breach rate
is compared to the target $1-\alpha$ using the Kupiec proportion-of-failures
likelihood ratio (rejects calibration if $\mathrm{LR} > 3.84$ at the 5% level
under $\chi^2_1$).

---

## 6. Results

Portfolio: AAPL (24,679 shares) + CAT (171 shares), 1982-11-15 to 2026-02-11
(10,897 daily observations). Notional \$10,000, $h = 5$, $W = 1260$.

| Method | 99% VaR | 97.5% ES | $n$ | Breaches | Rate | Kupiec POF |
|---|---:|---:|---:|---:|---:|---:|
| Historical | \$914.89 | \$978.61 | 9,632 | 112 | 1.16% | 2.45 |
| Parametric GBM | \$830.09 | - | 9,632 | 162 | 1.68% | 37.55 |
| Monte Carlo GBM | \$824.79 | \$828.81 | 9,632 | 161 | 1.67% | 36.50 |

Historical is well-calibrated (1.16% breach rate vs 1% target; Kupiec does
not reject). Both GBM methods over-shoot to ~1.67% (Kupiec rejects) -
consistent with real returns having fatter tails than the normal model
assumes. Parametric and Monte Carlo agree on VaR up to simulation noise
(\$830 vs \$825), since they implement the same model.

## 7. Assumptions & Limitations

- Returns within the lookback window are treated as i.i.d. with no volatility
  clustering or regime changes.
- $\sqrt{h}$-scaling is exact only for i.i.d. normal returns.
- Historical tail is bounded by the worst observation in the window.
- GBM assumes log-normal returns; empirically this under-states 99% tail loss.
- Black-Scholes assumes flat vol, constant rate, no dividends, European exercise.
- Stock portfolios only in the current pipeline.
