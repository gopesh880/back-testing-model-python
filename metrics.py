# metrics.py - calculates performance statistics

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def calculate_returns(equity_curve):
    return equity_curve.pct_change().dropna()


def total_return(equity_curve):
    return (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1


def annual_return(equity_curve):
    years = len(equity_curve) / TRADING_DAYS
    if years == 0:
        return 0
    return (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / years) - 1


def volatility(equity_curve):
    returns = calculate_returns(equity_curve)
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(equity_curve, risk_free_rate=0.02):
    vol = volatility(equity_curve)
    if vol == 0:
        return 0
    return (annual_return(equity_curve) - risk_free_rate) / vol


def max_drawdown(equity_curve):
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    return drawdown.min()


def win_rate(trades):
    if len(trades) == 0:
        return 0
    wins = trades[trades["pnl"] > 0]
    return len(wins) / len(trades)


def summarise(results):

    equity_curve = results["equity_curve"]
    trades = results["trades"]

    summary = {
        "Total Return": f"{total_return(equity_curve):.2%}",
        "Annual Return": f"{annual_return(equity_curve):.2%}",
        "Volatility": f"{volatility(equity_curve):.2%}",
        "Sharpe Ratio": f"{sharpe_ratio(equity_curve):.2f}",
        "Max Drawdown": f"{max_drawdown(equity_curve):.2%}",
        "Win Rate": f"{win_rate(trades):.2%}",
        "Number of Trades": len(trades),
    }

    return pd.Series(summary)
