# main.py - runs the full backtest pipeline

import os
import pandas as pd

import config
from loader import load_data
from strategy import compute_indicators, generate_signals
from portfolio import run_backtest
from metrics import summarise, sharpe_ratio
from plotting import plot_equity_curve
from calibration import brier_score, bucket_win_rates, calibration_metrics, compare_calibrations, plot_calibration_curve
from analysis import monte_carlo, parameter_sensitivity, regime_performance, signal_decomposition

os.makedirs("results", exist_ok=True)


def run(ticker=None, start_date=None, end_date=None):

    if ticker is None:
        ticker = input("Enter stock/asset ticker: ").upper()

    if start_date is None:
        start_date = input("Enter start date (YYYY-MM-DD): ")

    if end_date is None:
        end_date = input("Enter end date (YYYY-MM-DD): ")

    print(f"\nDownloading data for {ticker}...")
    data = load_data(ticker, start_date, end_date)

    print(f"Downloading SPY benchmark data...")
    spy_data = load_data(config.BENCHMARK, start_date, end_date)
    spy_prices = spy_data["Close"].squeeze()

    print(f"\nRunning backtest for {ticker}...\n")

    indicators = compute_indicators(
        data,
        short_ema=config.SHORT_EMA,
        medium_ema=config.MEDIUM_EMA,
        long_sma=config.LONG_SMA,
        rsi_window=config.RSI_WINDOW,
        atr_window=config.ATR_WINDOW,
        volume_window=config.VOLUME_WINDOW
    )

    signals = generate_signals(indicators)

    prices = data["Close"].squeeze()

    results = run_backtest(
        prices,
        signals,
        indicators,
        initial_balance=config.INITIAL_BALANCE,
        stop_loss=config.STOP_LOSS_PCT,
        take_profit=config.TAKE_PROFIT_PCT,
        commission_pct=config.COMMISSION_PCT,
        slippage_pct=config.SLIPPAGE_PCT,
        benchmark_prices=spy_prices
    )

    # print summary stats
    summary = summarise(results)
    print(summary)

    # compare strategy sharpe to SPY sharpe
    strategy_sharpe = sharpe_ratio(results["equity_curve"])
    spy_sharpe = sharpe_ratio(results["benchmark"])
    print(f"\nSPY Sharpe Ratio:       {spy_sharpe:.2f}")
    print(f"Strategy Sharpe vs SPY: {strategy_sharpe - spy_sharpe:+.2f}")

    # save equity curve chart
    plot_equity_curve(results)

    # print calibration stats
    trades = results["trades"]
    if len(trades) > 0:
        score = brier_score(trades)
        print(f"\nBrier Score: {score:.4f}  (random baseline = 0.25)")

        rates = bucket_win_rates(trades)
        print("\nWin rates by signal strength bucket:")
        print(rates)

        metrics = calibration_metrics(trades)
        print("\nCalibration metrics:")
        print(metrics)

    # monte carlo: is the edge real or just luck?
    monte_carlo(results["equity_curve"])

    # parameter sensitivity: does it hold across RSI ranges?
    param_results = parameter_sensitivity(data, spy_prices)

    # regime performance: bull / bear / sideways breakdown
    regime_trades = regime_performance(results["trades"], indicators)

    # signal decomposition: which conditions actually matter?
    decomp_results = signal_decomposition(data, spy_prices)

    print("\nBacktest complete.\n")

    return results


def train_test_split(ticker, train_start, train_end, test_start, test_end):
    # runs the backtest on two separate time periods and compares them

    print("\n" + "=" * 60)
    print(f"TRAIN/TEST VALIDATION FOR {ticker}")
    print("=" * 60)

    print(f"\n--- TRAIN PERIOD ({train_start} to {train_end}) ---")
    train_results = run(ticker=ticker, start_date=train_start, end_date=train_end)

    print(f"\n--- TEST PERIOD ({test_start} to {test_end}) ---")
    test_results = run(ticker=ticker, start_date=test_start, end_date=test_end)

    compare_calibrations(train_results, test_results)
    plot_calibration_curve(train_results, test_results)

    print("\n" + "=" * 60)
    print("COMPARISON: Train vs Test")
    print("=" * 60)

    print("\nTrain win rates by bucket:")
    print(bucket_win_rates(train_results["trades"]))

    print("\nTest win rates by bucket:")
    print(bucket_win_rates(test_results["trades"]))

    return train_results, test_results


if __name__ == "__main__":
    train_test_split(
        ticker="NVDA",
        train_start="2015-01-01",
        train_end="2020-12-31",
        test_start="2021-01-01",
        test_end="2026-06-18"
    )
