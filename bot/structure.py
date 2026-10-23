import pandas as pd

import numpy as np

def swing_points(df, lookback=3):
    if len(df) < (lookback * 2 + 1):
        return [], []

    highs_arr = df["high"].values
    lows_arr = df["low"].values
    n = len(highs_arr)
    highs, lows = [], []

    for i in range(lookback, n - lookback):
        h = highs_arr[i]
        l = lows_arr[i]

        if h == highs_arr[i - lookback : i + lookback + 1].max():
            highs.append((i, float(h)))
        if l == lows_arr[i - lookback : i + lookback + 1].min():
            lows.append((i, float(l)))

    return highs, lows

def market_bias(df, lookback=3):
    """
    Determines market trend on closed candles using swing structure and EMA confluence.
    df is assumed to contain closed candles.
    """
    if len(df) < 25:
        return "NEUTRAL"

    highs, lows = swing_points(df, lookback)
    swing_bias = "NEUTRAL"

    if len(highs) >= 2 and len(lows) >= 2:
        hh = highs[-1][1] > highs[-2][1]
        hl = lows[-1][1] > lows[-2][1]
        lh = highs[-1][1] < highs[-2][1]
        ll = lows[-1][1] < lows[-2][1]

        if hh and hl:
            swing_bias = "BULLISH"
        elif lh and ll:
            swing_bias = "BEARISH"

    # Confluence with EMA50 / EMA200 if present
    last = df.iloc[-1]
    if "ema_mid" in df.columns and "ema_slow" in df.columns:
        ema_bullish = last["close"] > last["ema_mid"] > last["ema_slow"]
        ema_bearish = last["close"] < last["ema_mid"] < last["ema_slow"]

        if swing_bias == "BULLISH" or (swing_bias == "NEUTRAL" and ema_bullish):
            return "BULLISH"
        if swing_bias == "BEARISH" or (swing_bias == "NEUTRAL" and ema_bearish):
            return "BEARISH"

    return swing_bias

def liquidity_sweep(df, lookback=15, check_bars=3):
    """
    Scans the last check_bars closed candles to detect if price swept
    liquidity beyond a prior range high/low and closed back inside.
    """
    if len(df) < lookback + check_bars + 1:
        return None

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    n = len(df)

    # Reference window before the recent candles
    ref_high = float(highs[-(lookback + check_bars) : -check_bars].max())
    ref_low = float(lows[-(lookback + check_bars) : -check_bars].min())

    for idx in range(check_bars):
        candle_idx = n - check_bars + idx
        c_high = float(highs[candle_idx])
        c_low = float(lows[candle_idx])
        c_close = float(closes[candle_idx])

        # High sweep: pierced above reference high but closed back below it
        if c_high > ref_high and c_close < ref_high:
            return {"type": "HIGH_SWEEP", "level": ref_high, "bars_ago": check_bars - idx}

        # Low sweep: pierced below reference low but closed back above it
        if c_low < ref_low and c_close > ref_low:
            return {"type": "LOW_SWEEP", "level": ref_low, "bars_ago": check_bars - idx}

    return None

def structure_shift(df, check_bars=3):
    """
    Detects a true Market Structure Shift (MSS) on recent closed candles.
    A Bullish MSS requires a recent candle close above the most recent confirmed swing high.
    A Bearish MSS requires a recent candle close below the most recent confirmed swing low.
    """
    if len(df) < 15:
        return None

    highs, lows = swing_points(df, lookback=2)
    recent_closes = df["close"].values[-check_bars:]

    if highs:
        last_swing_high = highs[-1][1]
        last_high_idx = highs[-1][0]
        if last_high_idx < (len(df) - 1):
            if any(c > last_swing_high for c in recent_closes):
                return "BULLISH_MSS"

    if lows:
        last_swing_low = lows[-1][1]
        last_low_idx = lows[-1][0]
        if last_low_idx < (len(df) - 1):
            if any(c < last_swing_low for c in recent_closes):
                return "BEARISH_MSS"

    return None

def detect_fvg(df, lookback=12):
    """
    Scans recent closed candles for active, unmitigated 3-candle Fair Value Gaps (FVG imbalances).
    Checks if the latest closed candle is currently testing or inside an active, valid FVG zone.
    Returns dict with FVG details or None.
    """
    if len(df) < lookback + 3:
        return None

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    n = len(df)

    curr_low = float(lows[-1])
    curr_high = float(highs[-1])
    curr_close = float(closes[-1])

    # Scan from 2 bars ago back to lookback
    for i in range(2, min(lookback, n - 3)):
        c1_idx = n - (i + 2)
        c2_idx = n - (i + 1)
        c3_idx = n - i

        c1_high = float(highs[c1_idx])
        c1_low = float(lows[c1_idx])
        c3_high = float(highs[c3_idx])
        c3_low = float(lows[c3_idx])

        # Bullish FVG: c3 low > c1 high
        if c3_low > c1_high:
            # Check mitigation: intervening candles between c3 and latest bar
            intervening_closes = closes[c3_idx + 1 : -1]
            if len(intervening_closes) > 0 and (intervening_closes < c1_high).any():
                continue
            intervening_lows = lows[c3_idx + 1 : -1]
            if len(intervening_lows) > 0 and (intervening_lows <= c1_high).any():
                continue

            # Check if recent price tested into this gap
            if curr_low <= c3_low and curr_close >= c1_high:
                return {
                    "type": "BULLISH_FVG",
                    "top": c3_low,
                    "bottom": c1_high,
                    "gap_size": round(c3_low - c1_high, 4),
                    "bars_ago": i
                }

        # Bearish FVG: c3 high < c1 low
        if c3_high < c1_low:
            # Check mitigation: intervening candles between c3 and latest bar
            intervening_closes = closes[c3_idx + 1 : -1]
            if len(intervening_closes) > 0 and (intervening_closes > c1_low).any():
                continue
            intervening_highs = highs[c3_idx + 1 : -1]
            if len(intervening_highs) > 0 and (intervening_highs >= c1_low).any():
                continue

            # Check if recent price tested into this gap
            if curr_high >= c3_high and curr_close <= c1_low:
                return {
                    "type": "BEARISH_FVG",
                    "top": c1_low,
                    "bottom": c3_high,
                    "gap_size": round(c1_low - c3_high, 4),
                    "bars_ago": i
                }

    return None

def detect_order_blocks(htf_df, current_price: float, lookback=25, tf_name="H1"):
    """
    Pillar 3: Institutional Order Block (OB) Detection
    Identifies high-probability institutional supply and demand zones on higher timeframes (H1/H4).
    """
    if len(htf_df) < lookback + 3:
        return None

    closes = htf_df["close"].values
    opens = htf_df["open"].values
    highs = htf_df["high"].values
    lows = htf_df["low"].values
    n = len(htf_df)

    bodies = np.abs(closes - opens)
    avg_body = float(bodies[-lookback:].mean()) if len(bodies) > 0 else 0.001

    for i in range(2, min(lookback, n - 3)):
        c_idx = n - (i + 1)
        next_idx = n - i

        c_close = closes[c_idx]
        c_open = opens[c_idx]
        c_high = highs[c_idx]
        c_low = lows[c_idx]

        next_close = closes[next_idx]
        next_open = opens[next_idx]
        next_body = abs(next_close - next_open)

        # Bullish OB: Bearish candle followed by strong bullish displacement
        if c_close < c_open and next_close > next_open:
            if next_body >= 1.2 * avg_body and next_close > c_high:
                ob_top = float(c_high)
                ob_bottom = float(c_low)
                tolerance = 0.1 * (ob_top - ob_bottom)
                if (ob_bottom - tolerance) <= current_price <= (ob_top + tolerance):
                    return {
                        "type": "BULLISH_OB",
                        "top": ob_top,
                        "bottom": ob_bottom,
                        "tf": tf_name,
                        "bars_ago": i
                    }

        # Bearish OB: Bullish candle followed by strong bearish displacement
        if c_close > c_open and next_close < next_open:
            if next_body >= 1.2 * avg_body and next_close < c_low:
                ob_top = float(c_high)
                ob_bottom = float(c_low)
                tolerance = 0.1 * (ob_top - ob_bottom)
                if (ob_bottom - tolerance) <= current_price <= (ob_top + tolerance):
                    return {
                        "type": "BEARISH_OB",
                        "top": ob_top,
                        "bottom": ob_bottom,
                        "tf": tf_name,
                        "bars_ago": i
                    }

    return None

def detect_liquidity_pools(h1_df, m15_df, lookback=40):
    """
    Pillar 2: Institutional Liquidity Pool Detection
    Locates key resistance pools (buy-side liquidity above market) and
    support pools (sell-side liquidity below market).
    """
    pools_above = []
    pools_below = []

    # 1. H1 Swing points
    h1_highs, h1_lows = swing_points(h1_df, lookback=3)
    for _, h in h1_highs[-10:]:
        pools_above.append(h)
    for _, l in h1_lows[-10:]:
        pools_below.append(l)

    # 2. Equal Highs (EQH) and Equal Lows (EQL) on M15
    m15_highs, m15_lows = swing_points(m15_df, lookback=2)
    for i in range(len(m15_highs) - 1):
        h1, h2 = m15_highs[i][1], m15_highs[i+1][1]
        if abs(h1 - h2) / max(h1, h2) < 0.0006:
            pools_above.append(max(h1, h2))

    for i in range(len(m15_lows) - 1):
        l1, l2 = m15_lows[i][1], m15_lows[i+1][1]
        if abs(l1 - l2) / max(l1, l2) < 0.0006:
            pools_below.append(min(l1, l2))

    pools_above = sorted(list(set(pools_above)))
    pools_below = sorted(list(set(pools_below)), reverse=True)

    return {"above": pools_above, "below": pools_below}

def calculate_liquidity_tp(action: str, entry: float, sl_dist: float, min_rr: float, max_rr: float, pools: dict) -> tuple[float, float, str]:
    """
    Calculates dynamic Take-Profit targeting the nearest institutional liquidity pool
    bounded between min_rr and max_rr.
    Returns (tp_price, tp_dist, target_description).
    """
    default_tp_dist = sl_dist * min_rr
    min_tp_dist = sl_dist * min_rr
    max_tp_dist = sl_dist * max_rr

    if action == "BUY":
        for pool in pools.get("above", []):
            dist = pool - entry
            if min_tp_dist <= dist <= max_tp_dist:
                rr = round(dist / sl_dist, 2)
                return pool, dist, f"Institutional Liquidity Pool @ {pool:.3f} ({rr:.2f}:1 RR)"
        return entry + default_tp_dist, default_tp_dist, f"Standard Target ({min_rr:.2f}:1 RR)"

    elif action == "SELL":
        for pool in pools.get("below", []):
            dist = entry - pool
            if min_tp_dist <= dist <= max_tp_dist:
                rr = round(dist / sl_dist, 2)
                return pool, dist, f"Institutional Liquidity Pool @ {pool:.3f} ({rr:.2f}:1 RR)"
        return entry - default_tp_dist, default_tp_dist, f"Standard Target ({min_rr:.2f}:1 RR)"

    return entry, default_tp_dist, "Standard Target"

def calculate_equilibrium(top: float, bottom: float) -> float:
    """
    Pillar 4: Calculates the 50% Equilibrium level of a Fair Value Gap or Order Block.
    """
    return round((top + bottom) / 2.0, 4)
