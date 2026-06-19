# plotting.py - saves charts to the results folder

import matplotlib.pyplot as plt


def plot_equity_curve(results):

    equity_curve = results["equity_curve"]
    benchmark = results["benchmark"]

    plt.figure(figsize=(12, 6))
    plt.plot(equity_curve.index, equity_curve.values, label="Strategy")
    plt.plot(benchmark.index, benchmark.values, linestyle="--", label="SPY")
    plt.title("Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/equity_curve.png")
    plt.close()
