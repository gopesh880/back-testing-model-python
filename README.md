# Trading Strategy Backtester

A Python backtesting project that tests a pullback-into-uptrend strategy on historical stock data, with calibration analysis, Monte Carlo validation, and regime-based performance breakdown.

---

## Strategy Logic

### Buy Conditions

The strategy enters a long trade when all four conditions are true:

- Price is above the 200-day SMA and EMA50 is above 200 SMA (confirmed uptrend)
- RSI is between 40 and 55 (healthy pullback — not overbought, not collapsing)
- Price is above EMA20 (short-term momentum resuming)
- Volume is above the 20-day average volume (real buying interest)

### Exit Conditions

The trade closes when any of the following happen:

- RSI rises above 70 (overbought)
- Price drops below EMA20 (momentum lost)
- Stop loss hit (default 2% below entry)
- Take profit hit (default 6% above entry)

### Transaction Costs

Each trade applies 0.1% commission and 0.01% slippage (buy at ask, sell at bid).

---

## Files

```
├── main.py          # runs the full backtest pipeline
├── config.py        # all settings in one place
├── strategy.py      # indicators and signal generation
├── portfolio.py     # simulates trades, tracks equity curve
├── metrics.py       # sharpe, drawdown, win rate etc.
├── calibration.py   # brier score, signal strength buckets
├── analysis.py      # monte carlo, parameter sensitivity, regime, decomposition
├── plotting.py      # saves charts to results/
├── loader.py        # downloads data from Yahoo Finance
└── results/         # output charts saved here
```

---

## Analysis Features

- **Train/test split** — calibration compared across two time periods
- **Signal strength** — each trade scored 0–1, bucketed into low/medium/high
- **Brier score** — measures if signal strength actually predicts outcomes
- **Monte Carlo** — shuffles daily returns 1000x to check if Sharpe is luck
- **Parameter sensitivity** — tests RSI ranges (35-50, 40-55, 45-60)
- **Regime performance** — win rate broken down by bull / sideways / bear market
- **Signal decomposition** — removes RSI, volume, or EMA one at a time to find what matters

---

## Key Findings

- Strategy works well on stable trending stocks (e.g. AAPL) — staircase holds out-of-sample
- Strategy breaks on high-volatility momentum stocks (e.g. NVDA 2021-2026) — regime change inverts the signal
- Volume filter hurts performance — removing it raises Sharpe significantly
- RSI filter is the most important condition — removing it collapses the edge

---

## Installation

```bash
pip install -r requirements.txt
```

Run the backtest:

```bash
python main.py
```

---

## Output

Charts saved to `results/`:

- `equity_curve.png` — strategy vs SPY benchmark
- `calibration_curve.png` — train vs test win rates by bucket
- `monte_carlo.png` — real Sharpe vs 1000 simulated Sharpes
- `regime_performance.png` — win rate by market regime

---

## Tech Stack

- Python, Pandas, NumPy, Matplotlib, yfinance

---

## Disclaimer

For educational purposes only. Not financial advice.
