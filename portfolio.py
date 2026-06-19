# portfolio.py - simulates buying and selling based on signals

import pandas as pd
from strategy import compute_signal_strength


def run_backtest(prices, signals, indicators, initial_balance=100000,
                 stop_loss=0.02, take_profit=0.06,
                 commission_pct=0.001, slippage_pct=0.0001,
                 benchmark_prices=None):

    balance = initial_balance
    position = 0
    raw_entry_price = 0   # actual market price at entry (used for stop/take triggers)
    entry_fill_price = 0  # what we actually paid including costs (used for pnl)
    shares = 0
    signal_strength = 0

    equity_curve = []
    trades = []

    for i in range(len(prices)):

        price = float(prices.iloc[i])
        signal = int(signals.iloc[i])

        # BUY
        if signal == 1 and position == 0:

            # buying at ask price (slippage) + commission
            entry_fill_price = price * (1 + slippage_pct + commission_pct)
            raw_entry_price = price  # keep raw price for stop/take profit triggers
            shares = balance // entry_fill_price
            entry_date = prices.index[i]
            balance -= shares * entry_fill_price

            # use indicators from i-1 because the signal was generated from yesterday's data
            # (generate_signals shifts by 1, so signal[i]=1 means conditions were true at i-1)
            prev = max(i - 1, 0)
            rsi = indicators["rsi"].iloc[prev]
            ema_20 = indicators["ema_20"].iloc[prev]
            close = indicators["close"].iloc[prev]
            signal_strength = compute_signal_strength(rsi, ema_20, close)

            position = 1

        # SELL
        elif position == 1:

            # stop/take profit are measured from the raw market price, not the fill price
            stop_loss_hit = (price <= raw_entry_price * (1 - stop_loss))
            take_profit_hit = (price >= raw_entry_price * (1 + take_profit))
            exit_signal = (signal == 0)

            if stop_loss_hit or take_profit_hit or exit_signal:

                # selling at bid price (slippage) + commission
                exit_fill_price = price * (1 - slippage_pct - commission_pct)
                balance += shares * exit_fill_price

                pnl = (exit_fill_price - entry_fill_price) * shares

                trades.append({
                    "entry_date": entry_date,
                    "entry_price": entry_fill_price,
                    "exit_price": exit_fill_price,
                    "pnl": pnl,
                    "outcome": True if pnl > 0 else False,
                    "signal_strength": signal_strength,
                })

                position = 0
                shares = 0

        # track portfolio value each day
        current_value = balance
        if position == 1:
            current_value += shares * price

        equity_curve.append(current_value)

    equity_curve = pd.Series(equity_curve, index=prices.index)
    trades_df = pd.DataFrame(trades)

    # use SPY as benchmark if provided, otherwise fall back to same stock
    if benchmark_prices is not None:
        bm = benchmark_prices.reindex(prices.index, method="ffill").dropna()
        benchmark_curve = (bm / bm.iloc[0]) * initial_balance
    else:
        benchmark_curve = (prices / prices.iloc[0]) * initial_balance

    results = {
        "equity_curve": equity_curve,
        "trades": trades_df,
        "benchmark": benchmark_curve,
    }

    return results
