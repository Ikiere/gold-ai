import numpy as np
import pandas as pd

def add_indicators(df, atr_period=14, ema_fast=20, ema_mid=50, ema_slow=200, rsi_period=14):
    if "atr" in df.columns and "ema_slow" in df.columns and "rsi" in df.columns and "adx" in df.columns:
        return df
    x = df.copy()
    prev_close = x["close"].shift(1)

    # True Range & ATR
    tr = pd.concat([
        x["high"] - x["low"],
        (x["high"] - prev_close).abs(),
        (x["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    x["atr"] = tr.rolling(atr_period).mean()

    # Exponential Moving Averages
    x["ema_fast"] = x["close"].ewm(span=ema_fast, adjust=False).mean()
    x["ema_mid"] = x["close"].ewm(span=ema_mid, adjust=False).mean()
    x["ema_slow"] = x["close"].ewm(span=ema_slow, adjust=False).mean()

    # Relative Strength Index (RSI)
    delta = x["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta.clip(upper=0))

    avg_gain = gain.ewm(alpha=1/rsi_period, min_periods=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/rsi_period, min_periods=rsi_period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    x["rsi"] = x["rsi"].fillna(50.0)

    # Directional Movement & ADX (Average Directional Index)
    up_move = x["high"] - x["high"].shift(1)
    down_move = x["low"].shift(1) - x["low"]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    smooth_tr = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    smooth_plus_dm = pd.Series(plus_dm, index=x.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    smooth_minus_dm = pd.Series(minus_dm, index=x.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    plus_di = 100.0 * (smooth_plus_dm / smooth_tr.replace(0, np.nan))
    minus_di = 100.0 * (smooth_minus_dm / smooth_tr.replace(0, np.nan))
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    x["adx"] = dx.ewm(alpha=1/14, min_periods=14, adjust=False).mean().fillna(20.0)
    x["plus_di"] = plus_di.fillna(0.0)
    x["minus_di"] = minus_di.fillna(0.0)

    # Bollinger Bands & Bandwidth
    x["bb_mid"] = x["close"].rolling(20).mean()
    bb_std = x["close"].rolling(20).std()
    x["bb_upper"] = x["bb_mid"] + (2.0 * bb_std)
    x["bb_lower"] = x["bb_mid"] - (2.0 * bb_std)
    x["bb_width"] = ((x["bb_upper"] - x["bb_lower"]) / x["bb_mid"].replace(0, np.nan)).fillna(0.0)

    # Candlestick Anatomy
    body = (x["close"] - x["open"]).abs()
    candle_range = (x["high"] - x["low"]).replace(0, np.nan)
    upper_wick = x["high"] - x[["open", "close"]].max(axis=1)
    lower_wick = x[["open", "close"]].min(axis=1) - x["low"]

    x["body"] = body
    x["candle_range"] = candle_range
    x["upper_wick"] = upper_wick
    x["lower_wick"] = lower_wick
    x["upper_wick_ratio"] = (upper_wick / candle_range).fillna(0.0)
    x["lower_wick_ratio"] = (lower_wick / candle_range).fillna(0.0)
    x["body_ratio"] = (body / candle_range).fillna(0.0)
    x["is_bullish"] = x["close"] > x["open"]
    x["is_bearish"] = x["close"] < x["open"]

    # True Institutional Rejection Pin Bars (Shooting Star / Hammer):
    # 1. Meaningful candle size (candle_range >= 0.35 * ATR) to filter micro-noise bars
    # 2. Rejection wick is >= 1.8x the body and >= 50% of the entire candle range
    # 3. Opposite wick is small (<= 25% of candle range) confirming distinct one-sided rejection
    min_pin_range = 0.35 * x["atr"]
    x["rejection_bull"] = (
        (candle_range >= min_pin_range)
        & (lower_wick >= 1.8 * body)
        & (x["lower_wick_ratio"] >= 0.50)
        & (x["upper_wick_ratio"] <= 0.25)
    )
    x["rejection_bear"] = (
        (candle_range >= min_pin_range)
        & (upper_wick >= 1.8 * body)
        & (x["upper_wick_ratio"] >= 0.50)
        & (x["lower_wick_ratio"] <= 0.25)
    )

    # Engulfing patterns
    prev_body = body.shift(1)
    prev_bullish = x["is_bullish"].shift(1)
    prev_bearish = x["is_bearish"].shift(1)

    x["engulfing_bull"] = (
        x["is_bullish"] & prev_bearish & 
        (body > prev_body) & 
        (x["close"] >= x["open"].shift(1))
    )
    x["engulfing_bear"] = (
        x["is_bearish"] & prev_bullish & 
        (body > prev_body) & 
        (x["close"] <= x["open"].shift(1))
    )

    # Tick Volume Moving Average (Institutional volume surge confirmation)
    if "tick_volume" in x.columns:
        x["volume_ma"] = x["tick_volume"].rolling(20).mean()
        x["volume_surge"] = x["tick_volume"] > (1.2 * x["volume_ma"])
    else:
        x["volume_ma"] = np.nan
        x["volume_surge"] = False

    return x
