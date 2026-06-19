# strategy.py - calculates indicators and generates buy/sell signals

import pandas as pd


def calculate_rsi(prices, window=14):

    delta = prices.diff()

    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    return rsi


def calculate_atr(high, low, close, window=14):

    high_low = high - low
    high_close = (high - close.shift()).abs()
    low_close = (low - close.shift()).abs()

    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    atr = tr.rolling(window).mean()

    return atr


def compute_indicators(data, short_ema=20, medium_ema=50, long_sma=200,
                       rsi_window=14, atr_window=14, volume_window=20):

    df = pd.DataFrame(index=data.index)

    df["close"] = data["Close"]
    df["high"] = data["High"]
    df["low"] = data["Low"]
    df["volume"] = data["Volume"]

    # trend indicators
    df["ema_20"] = df["close"].ewm(span=short_ema).mean()
    df["ema_50"] = df["close"].ewm(span=medium_ema).mean()
    df["sma_200"] = df["close"].rolling(long_sma).mean()

    df["rsi"] = calculate_rsi(df["close"], rsi_window)
    df["atr"] = calculate_atr(df["high"], df["low"], df["close"], atr_window)

    df["volume_ma"] = df["volume"].rolling(volume_window).mean()

    return df


def generate_signals(df, rsi_buy_low=40, rsi_buy_high=55, rsi_sell=70,
                     use_rsi=True, use_volume=True, use_ema_confirm=True):

    signals = pd.Series(0, index=df.index)

    position = 0

    for i in range(len(df)):

        row = df.iloc[i]

        # price is above both moving averages = uptrend
        bullish_trend = (row["close"] > row["sma_200"] and row["ema_50"] > row["sma_200"])

        # rsi between rsi_buy_low and rsi_buy_high = healthy pullback
        healthy_pullback = (row["rsi"] > rsi_buy_low and row["rsi"] < rsi_buy_high)

        # price above short ema = momentum picking back up
        momentum_confirmation = (row["close"] > row["ema_20"])

        # more volume than average = real buying interest
        strong_volume = (row["volume"] > row["volume_ma"])

        # allow toggling each condition off for signal decomposition analysis
        if not use_rsi:
            healthy_pullback = True
        if not use_volume:
            strong_volume = True
        if not use_ema_confirm:
            momentum_confirmation = True

        # BUY if all active conditions are met and not already in a trade
        if bullish_trend and healthy_pullback and momentum_confirmation and strong_volume and position == 0:
            position = 1

        # SELL if rsi is overbought or price dropped below short ema
        elif position == 1:
            exit_trade = (row["rsi"] > rsi_sell or row["close"] < row["ema_20"])
            if exit_trade:
                position = 0

        signals.iloc[i] = position

    # shift by 1 to avoid lookahead bias (we act on next day's open)
    signals = signals.shift(1).fillna(0)

    return signals


def compute_signal_strength(rsi, ema_20, close):

    # RSI score: lower RSI within 40-55 = deeper pullback = stronger entry
    # RSI 40 gives score 1.0, RSI 55 gives score 0.0
    rsi_score = max(min(1 - ((rsi - 40) / (55 - 40)), 1), 0)

    # EMA score: price just crossed above ema_20 = fresh breakout = stronger signal
    # 0% above ema_20 gives score 1.0, 5%+ above gives score 0.0
    ema_pct = (close - ema_20) / ema_20
    ema_score = max(min(1 - (ema_pct / 0.05), 1.0), 0)

    signal_strength = 0.5 * rsi_score + 0.5 * ema_score

    return signal_strength
