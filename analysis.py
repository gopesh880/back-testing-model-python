# analysis.py - monte carlo, parameter sensitivity, regime performance, signal decomposition

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config
from strategy import compute_indicators, generate_signals
from portfolio import run_backtest
from metrics import sharpe_ratio, total_return, win_rate


# ─── 1. MONTE CARLO ───────────────────────────────────────────────────────────

def monte_carlo(equity_curve, n_simulations=1000):
    """
    Shuffles daily returns 1000 times and recomputes Sharpe each time.
    If our real Sharpe beats most shuffles, the edge is not just luck.
    """

    daily_returns = equity_curve.pct_change().dropna().values
    real_sharpe = sharpe_ratio(equity_curve)

    simulated_sharpes = []

    for _ in range(n_simulations):
        shuffled = np.random.permutation(daily_returns)

        # rebuild equity curve from shuffled daily returns
        sim_curve = [equity_curve.iloc[0]]
        for r in shuffled:
            sim_curve.append(sim_curve[-1] * (1 + r))

        sim_series = pd.Series(sim_curve)
        simulated_sharpes.append(sharpe_ratio(sim_series))

    # p-value = fraction of simulations that beat our real sharpe
    p_value = sum(s >= real_sharpe for s in simulated_sharpes) / n_simulations

    print("\nMONTE CARLO VALIDATION (1000 shuffles)")
    print("=" * 60)
    print(f"Real Sharpe Ratio:      {real_sharpe:.3f}")
    print(f"Simulated mean Sharpe:  {np.mean(simulated_sharpes):.3f}")
    print(f"Simulated 95th pct:     {np.percentile(simulated_sharpes, 95):.3f}")
    print(f"p-value:                {p_value:.3f}")

    if p_value < 0.05:
        print("Result: Edge is statistically significant (p < 0.05)")
    else:
        print("Result: Edge could be luck (p >= 0.05)")

    print("=" * 60)

    # plot histogram
    plt.figure(figsize=(10, 5))
    plt.hist(simulated_sharpes, bins=50, color="steelblue", edgecolor="white", label="Simulated Sharpe")
    plt.axvline(real_sharpe, color="red", linewidth=2, label=f"Real Sharpe = {real_sharpe:.3f}")
    plt.xlabel("Sharpe Ratio")
    plt.ylabel("Count")
    plt.title("Monte Carlo: Real Sharpe vs 1000 Shuffled Simulations")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/monte_carlo.png", dpi=150, bbox_inches="tight")
    plt.close()

    return real_sharpe, simulated_sharpes, p_value


# ─── 2. PARAMETER SENSITIVITY ─────────────────────────────────────────────────

def parameter_sensitivity(data, spy_prices):
    """
    Tests different RSI buy ranges to see which is most robust.
    If only one range works, the strategy is brittle.
    If all ranges work, the strategy is robust.
    """

    rsi_ranges = [
        (35, 50),
        (40, 55),
        (45, 60),
    ]

    print("\nPARAMETER SENSITIVITY: RSI Buy Range")
    print("=" * 60)
    print(f"{'RSI Range':<15} {'Trades':<10} {'Win Rate':<12} {'Sharpe':<10} {'Total Return'}")
    print("-" * 60)

    rows = []

    for (rsi_low, rsi_high) in rsi_ranges:

        indicators = compute_indicators(data)
        signals = generate_signals(indicators, rsi_buy_low=rsi_low, rsi_buy_high=rsi_high)
        prices = data["Close"].squeeze()

        results = run_backtest(
            prices, signals, indicators,
            initial_balance=config.INITIAL_BALANCE,
            stop_loss=config.STOP_LOSS_PCT,
            take_profit=config.TAKE_PROFIT_PCT,
            commission_pct=config.COMMISSION_PCT,
            slippage_pct=config.SLIPPAGE_PCT,
            benchmark_prices=spy_prices
        )

        trades = results["trades"]
        n_trades = len(trades)
        wr = win_rate(trades) if n_trades > 0 else 0
        sr = sharpe_ratio(results["equity_curve"])
        tr = total_return(results["equity_curve"])

        label = f"RSI {rsi_low}-{rsi_high}"
        print(f"{label:<15} {n_trades:<10} {wr:<12.1%} {sr:<10.2f} {tr:.2%}")

        rows.append({
            "rsi_range": label,
            "trades": n_trades,
            "win_rate": wr,
            "sharpe": sr,
            "total_return": tr,
        })

    print("=" * 60)
    return rows


# ─── 3. REGIME PERFORMANCE ────────────────────────────────────────────────────

def regime_performance(trades, indicators):
    """
    Tags each trade as bull, bear, or sideways based on where price was
    relative to SMA200 at the time of entry. Shows win rate per regime.
    """

    if len(trades) == 0:
        print("No trades to analyse.")
        return

    trades = trades.copy()

    def get_regime(entry_date):
        try:
            if entry_date not in indicators.index:
                return "unknown"
            close = indicators.loc[entry_date, "close"]
            sma200 = indicators.loc[entry_date, "sma_200"]
            if pd.isna(sma200) or pd.isna(close):
                return "unknown"
            if close > sma200 * 1.05:
                return "bull"
            elif close < sma200 * 0.95:
                return "bear"
            else:
                return "sideways"
        except KeyError:
            return "unknown"

    trades["regime"] = trades["entry_date"].apply(get_regime)

    print("\nREGIME-BASED PERFORMANCE")
    print("=" * 60)
    print(f"{'Regime':<12} {'Trades':<10} {'Win Rate':<12} {'Avg PnL'}")
    print("-" * 60)

    for regime in ["bull", "sideways", "bear"]:
        subset = trades[trades["regime"] == regime]
        if len(subset) == 0:
            print(f"{regime:<12} {'0':<10} {'N/A':<12} N/A")
            continue
        wr = len(subset[subset["pnl"] > 0]) / len(subset)
        avg_pnl = subset["pnl"].mean()
        print(f"{regime:<12} {len(subset):<10} {wr:<12.1%} ${avg_pnl:,.0f}")

    print("=" * 60)

    # bar chart
    regime_data = trades.groupby("regime")["outcome"].mean().reindex(["bull", "sideways", "bear"])
    regime_data = regime_data.dropna()

    plt.figure(figsize=(7, 5))
    plt.bar(regime_data.index, regime_data.values, color=["green", "gray", "red"])
    plt.axhline(0.5, linestyle="--", color="black", label="50% baseline")
    plt.ylabel("Win Rate")
    plt.title("Win Rate by Market Regime")
    plt.ylim([0, 1])
    plt.legend()
    plt.grid(True, axis="y")
    plt.savefig("results/regime_performance.png", dpi=150, bbox_inches="tight")
    plt.close()

    return trades


# ─── 4. SIGNAL DECOMPOSITION ──────────────────────────────────────────────────

def signal_decomposition(data, spy_prices):
    """
    Removes one signal condition at a time and checks if performance holds.
    If removing RSI breaks everything, RSI is critical.
    If removing volume changes nothing, volume is not helping.
    """

    configs = [
        ("All signals",         True,  True,  True),
        ("No RSI filter",       False, True,  True),
        ("No volume filter",    True,  False, True),
        ("No EMA confirmation", True,  True,  False),
    ]

    print("\nSIGNAL DECOMPOSITION")
    print("=" * 60)
    print(f"{'Config':<25} {'Trades':<10} {'Win Rate':<12} {'Sharpe':<10} {'Total Return'}")
    print("-" * 60)

    rows = []
    prices = data["Close"].squeeze()

    for (label, use_rsi, use_vol, use_ema) in configs:

        indicators = compute_indicators(data)
        signals = generate_signals(indicators, use_rsi=use_rsi, use_volume=use_vol, use_ema_confirm=use_ema)

        results = run_backtest(
            prices, signals, indicators,
            initial_balance=config.INITIAL_BALANCE,
            stop_loss=config.STOP_LOSS_PCT,
            take_profit=config.TAKE_PROFIT_PCT,
            commission_pct=config.COMMISSION_PCT,
            slippage_pct=config.SLIPPAGE_PCT,
            benchmark_prices=spy_prices
        )

        trades = results["trades"]
        n_trades = len(trades)
        wr = win_rate(trades) if n_trades > 0 else 0
        sr = sharpe_ratio(results["equity_curve"])
        tr = total_return(results["equity_curve"])

        print(f"{label:<25} {n_trades:<10} {wr:<12.1%} {sr:<10.2f} {tr:.2%}")

        rows.append({
            "config": label,
            "trades": n_trades,
            "win_rate": wr,
            "sharpe": sr,
            "total_return": tr,
        })

    print("=" * 60)
    return rows
