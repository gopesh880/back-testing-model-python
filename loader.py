# loader.py - downloads stock data from yahoo finance

import yfinance as yf
import pandas as pd


def load_data(ticker, start_date, end_date):

    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)

    # yfinance sometimes returns multi-level columns, flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]]

    # make sure all columns are numbers
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()

    return df
