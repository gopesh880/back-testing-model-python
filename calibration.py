# calibration.py - checks if signal_strength actually predicts trade outcomes

import pandas as pd
import matplotlib.pyplot as plt


def brier_score(trades):
    # measures how well signal_strength predicts win/loss
    # lower is better, random guessing gives 0.25
    errors = (trades["signal_strength"] - trades["outcome"]) ** 2
    return errors.mean()


def bucket_win_rates(trades):
    # split trades into low/medium/high signal strength and check win rate in each
    trades = trades.copy()
    trades["bucket"] = pd.cut(
        trades["signal_strength"],
        bins=[-0.01, 0.33, 0.66, 1.0],
        labels=["low", "medium", "high"]
    )
    win_rates = trades.groupby("bucket")["outcome"].mean()
    return win_rates


def calibration_metrics(trades):
    trades = trades.copy()
    trades["bucket"] = pd.cut(
        trades["signal_strength"],
        bins=[-0.01, 0.33, 0.66, 1.0],
        labels=["low", "medium", "high"]
    )
    metrics = trades.groupby("bucket").agg({"outcome": ["count", "mean"]})
    return metrics


def compare_calibrations(train_results, test_results):

    train_rates = bucket_win_rates(train_results["trades"])
    test_rates = bucket_win_rates(test_results["trades"])

    print("\nROBUSTNESS CHECK:")
    print("=" * 60)

    for bucket in ["low", "medium", "high"]:
        if bucket in train_rates.index and bucket in test_rates.index:
            train_val = train_rates[bucket]
            test_val = test_rates[bucket]
            drift = test_val - train_val
            print(f"{bucket.upper():7} bucket drift: {train_val:.1%} -> {test_val:.1%} ({drift:+.1%})")

    # check if high bucket has better win rate than low bucket (the staircase)
    if "high" in train_rates.index and "low" in train_rates.index:
        train_staircase = train_rates["high"] > train_rates["low"]
        test_staircase = test_rates["high"] > test_rates["low"]

        if train_staircase and test_staircase:
            print("\nEdge persistence: YES (high > low in both periods)")
        else:
            print("\nEdge persistence: NO (staircase broken in train or test)")

    print("=" * 60)


def plot_calibration_curve(train_results, test_results):

    train_rates = bucket_win_rates(train_results["trades"])
    test_rates = bucket_win_rates(test_results["trades"])

    # make sure both have all 3 buckets, fill missing ones with NaN so lengths match
    all_buckets = ["low", "medium", "high"]
    train_rates = train_rates.reindex(all_buckets)
    test_rates = test_rates.reindex(all_buckets)

    train_values = train_rates.values
    test_values = test_rates.values

    plt.figure()
    plt.plot(all_buckets, train_values, label="Train", marker="o")
    plt.plot(all_buckets, test_values, label="Test", marker="s")
    plt.xlabel("Signal Strength Bucket")
    plt.ylabel("Win Rate")
    plt.title("Calibration Curve: Train vs Test")
    plt.legend()
    plt.ylim([0, 1])
    plt.grid(True)
    plt.savefig("results/calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
