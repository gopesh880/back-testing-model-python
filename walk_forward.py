import pandas as pd

from strategy import TradingStrategy
from portfolio import Portfolio
from metrics import summarise


class WalkForwardTester:

    def __init__(self, config):

        self.config = config

        self.strategy = TradingStrategy(
            bb_window=config.bb_window,
            bb_std=config.bb_std,
            rsi_window=config.rsi_window
        )

    def run(self, prices):

        n_splits = 5

        split_size = len(prices) // n_splits

        results = []

        for i in range(n_splits):

            start = i * split_size

            end = (
                start + split_size
                if i < n_splits - 1
                else len(prices)
            )

            split_data = prices.iloc[start:end]

            train_size = int(len(split_data) * 0.7)

            train_data = split_data.iloc[:train_size]

            test_data = split_data.iloc[train_size:]

            # use previous training bars so indicators work properly
            warmup_data = split_data.iloc[
                max(0, train_size - self.config.bb_window):
                len(split_data)
            ]

            indicators = self.strategy.compute_indicators(warmup_data)

            test_indicators = indicators.loc[test_data.index]

            signals = self.strategy.generate_signals(test_indicators)

            portfolio = Portfolio(
                initial_balance=self.config.initial_balance,
                stop_loss=self.config.stop_loss_pct,
                take_profit=self.config.take_profit_pct
            )

            backtest_results = portfolio.run_backtest(
                test_data,
                signals
            )

            summary = summarise(backtest_results)

            results.append({
                "fold": i + 1,
                "train_start": train_data.index[0],
                "train_end": train_data.index[-1],
                "test_start": test_data.index[0],
                "test_end": test_data.index[-1],
                "summary": summary,
                "results": backtest_results
            })

            print(f"Finished fold {i + 1}")

        return results