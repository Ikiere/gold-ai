import pandas as pd

def swing_points(df, lookback=3):
    x = df.copy()
    highs, lows = [], []

    for i in range(lookback, len(x) - lookback):
        h = x["high"].iloc[i]
        l = x["low"].iloc[i]

        if h == x["high"].iloc[i - lookback : i + lookback + 1].max():
            highs.append((i, float(h)))
        if l == x["low"].iloc[i - lookback : i + lookback + 1].min():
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

    # Reference window before the recent candles
    ref_window = df.iloc[-(lookback + check_bars) : -check_bars]
    ref_high = float(ref_window["high"].max())
    ref_low = float(ref_window["low"].min())

    recent_candles = df.iloc[-check_bars:]

    for idx, (_, candle) in enumerate(recent_candles.iterrows()):
        # High sweep: pierced above reference high but closed back below it
        if candle["high"] > ref_high and candle["close"] < ref_high:
            return {"type": "HIGH_SWEEP", "level": ref_high, "bars_ago": check_bars - idx}

        # Low sweep: pierced below reference low but closed back above it
        if candle["low"] < ref_low and candle["close"] > ref_low:
            return {"type": "LOW_SWEEP", "level": ref_low, "bars_ago": check_bars - idx}

    return None

def structure_shift(df, check_bars=3):
    """
    Detects a Market Structure Shift (MSS) on recent closed candles.
    """
    if len(df) < check_bars + 3:
        return None

    for i in range(1, check_bars + 1):
        c = df.iloc[-i]
        a = df.iloc[-(i + 2)]
        b = df.iloc[-(i + 1)]

        if c["close"] > max(a["high"], b["high"]):
            return "BULLISH_MSS"
        if c["close"] < min(a["low"], b["low"]):
            return "BEARISH_MSS"

    return None

def detect_fvg(df, lookback=12):
    """
    Scans recent closed candles for active 3-candle Fair Value Gaps (FVG imbalances).
    Checks if the latest closed candle is testing or inside an active FVG zone.
    Returns dict with FVG details or None.
    """
    if len(df) < lookback + 3:
        return None

    last_candle = df.iloc[-1]
    curr_low = float(last_candle["low"])
    curr_high = float(last_candle["high"])
    curr_close = float(last_candle["close"])

    # Scan from 2 bars ago back to lookback
    for i in range(2, min(lookback, len(df) - 3)):
        c1 = df.iloc[-(i + 2)]
        c2 = df.iloc[-(i + 1)]
        c3 = df.iloc[-i]

        # Bullish FVG: c3 low > c1 high
        c1_high = float(c1["high"])
        c3_low = float(c3["low"])
        if c3_low > c1_high:
            # Bullish gap zone is between c1_high and c3_low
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
        c1_low = float(c1["low"])
        c3_high = float(c3["high"])
        if c3_high < c1_low:
            # Bearish gap zone is between c3_high and c1_low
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

    bodies = (htf_df["close"] - htf_df["open"]).abs()
    avg_body = float(bodies.iloc[-lookback:].mean()) if len(bodies) > 0 else 0.001

    for i in range(2, min(lookback, len(htf_df) - 3)):
        candle = htf_df.iloc[-(i + 1)]
        next_candle = htf_df.iloc[-i]

        next_body = abs(float(next_candle["close"]) - float(next_candle["open"]))

        # Bullish OB: Bearish candle followed by strong bullish displacement
        if candle["close"] < candle["open"] and next_candle["close"] > next_candle["open"]:
            if next_body >= 1.2 * avg_body and next_candle["close"] > candle["high"]:
                ob_top = float(candle["high"])
                ob_bottom = float(candle["low"])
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
        if candle["close"] > candle["open"] and next_candle["close"] < next_candle["open"]:
            if next_body >= 1.2 * avg_body and next_candle["close"] < candle["low"]:
                ob_top = float(candle["high"])
                ob_bottom = float(candle["low"])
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
