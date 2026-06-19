# config.py - all settings in one place

TICKER = "AAPL"
BENCHMARK = "SPY"

START_DATE = "2015-01-01"
END_DATE = "2024-01-01"

# strategy settings
SHORT_EMA = 20
MEDIUM_EMA = 50
LONG_SMA = 200
RSI_WINDOW = 14
ATR_WINDOW = 14
VOLUME_WINDOW = 20

# portfolio settings
INITIAL_BALANCE = 100000
STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.06

# transaction costs
COMMISSION_PCT = 0.001   # 0.1% per trade
SLIPPAGE_PCT = 0.0001    # 0.01% per trade

# output folder
OUTPUT_DIR = "results"
