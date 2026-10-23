from dataclasses import dataclass, field
from .indicators import add_indicators
from .structure import (
    market_bias, liquidity_sweep, structure_shift, detect_fvg,
    detect_order_blocks, detect_liquidity_pools, calculate_liquidity_tp, calculate_equilibrium
)
from .regime import MarketRegimeDetector

@dataclass
class Signal:
    action: str
    score: int
    reason: list
    steps: list[str] = field(default_factory=list)
    entry: float | None = None
    stop: float | None = None
    target: float | None = None
    rr: float | None = None
    sl_points: float | None = None
    tp_points: float | None = None
    target_desc: str = ""
    score_buy: int = 0
    score_sell: int = 0
    pools: dict = field(default_factory=dict)

def analyze(frames, cfg, profile=None):
    # 1. Compute indicators across timeframes
    h4 = add_indicators(frames["H4"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)
    h1 = add_indicators(frames["H1"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)
    m15 = add_indicators(frames["M15"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)
    m5 = add_indicators(frames["M5"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)

    # 2. Extract closed candles to avoid repainting
    h4_closed = h4.iloc[:-1]
    h1_closed = h1.iloc[:-1]
    m15_closed = m15.iloc[:-1]
    m5_closed = m5.iloc[:-1]

    if len(m5_closed) < 30 or len(m15_closed) < 30:
        return Signal(
            action="WAIT",
            score=0,
            reason=["Insufficient candle history"],
            steps=["Insufficient historical candle data to perform multi-timeframe analysis"]
        )

    last_m5 = m5_closed.iloc[-1]
    last_m15 = m15_closed.iloc[-1]
    last_h4 = h4_closed.iloc[-1]
    current_price = float(frames["M5"]["close"].iloc[-1])

    atr_val = last_m5["atr"]
    atr = float(atr_val) if (atr_val == atr_val and float(atr_val) > 0) else (float(last_m5["close"]) * 0.0008)
    rsi = float(last_m5["rsi"])

    # ── PILLAR 1: Market Regime Detection (ADX + Volatility) ──
    regime_detector = MarketRegimeDetector(
        adx_threshold=getattr(cfg, "adx_threshold", 20.0),
        enabled=getattr(cfg, "use_regime_filter", True)
    )
    regime_info = regime_detector.detect_regime(m15_closed, h1_closed)
    is_regime_favorable = regime_info["is_favorable"]

    # 3. Market Bias & Higher Timeframe Trend
    h1_trend = market_bias(h1_closed, cfg.swing_lookback)
    h4_trend = market_bias(h4_closed, cfg.swing_lookback)

    # HTF Trend Alignment Veto (Never trade counter to strong H4 trend)
    h4_strong_bear = (last_h4["close"] < last_h4["ema_mid"]) and (last_h4["ema_mid"] < last_h4["ema_slow"])
    h4_strong_bull = (last_h4["close"] > last_h4["ema_mid"]) and (last_h4["ema_mid"] > last_h4["ema_slow"])

    # M15 Trend Confluence
    m15_bullish = last_m15["close"] > last_m15["ema_mid"] and last_m15["ema_mid"] > last_m15["ema_slow"]
    m15_bearish = last_m15["close"] < last_m15["ema_mid"] and last_m15["ema_mid"] < last_m15["ema_slow"]

    is_strong_bull_trend = (regime_info.get("regime") == "TRENDING_BULL") or (h1_trend == "BULLISH" and (h4_strong_bull or m15_bullish))
    is_strong_bear_trend = (regime_info.get("regime") == "TRENDING_BEAR") or (h1_trend == "BEARISH" and (h4_strong_bear or m15_bearish))

    # Liquidity sweeps & Structure shift on closed candles
    sweep_m15 = liquidity_sweep(m15_closed, lookback=15, check_bars=3)
    sweep_m5 = liquidity_sweep(m5_closed, lookback=15, check_bars=3)
    shift_m5 = structure_shift(m5_closed, check_bars=3)

    # Fair Value Gap (FVG) Imbalance Detection
    fvg_m5 = detect_fvg(m5_closed, lookback=12)
    fvg_m15 = detect_fvg(m15_closed, lookback=12)

    # ── PILLAR 3: Institutional Order Blocks (H1/H4) ──
    ob_h1 = detect_order_blocks(h1_closed, current_price, lookback=25, tf_name="H1")
    ob_h4 = detect_order_blocks(h4_closed, current_price, lookback=20, tf_name="H4")
    active_ob = ob_h1 or ob_h4

    # ── STEP 1: Higher Timeframe Trend, Bias & Regime (Max 25 pts) ──
    step1_buy_pts, step1_buy_notes = 0, []
    if not is_regime_favorable:
        step1_buy_notes.append(f"REGIME: {regime_info['details']}")
    elif h4_strong_bear:
        step1_buy_notes.append("HTF VETO: H4 in strong downtrend (Close < EMA50 < EMA200)")
    else:
        if m15_bullish:
            step1_buy_pts += 10
            step1_buy_notes.append("M15 EMA50 > EMA200 (+10)")
        elif last_m15["close"] > last_m15["ema_mid"]:
            step1_buy_pts += 5
            step1_buy_notes.append("M15 Close > EMA50 (+5)")
        if h1_trend == "BULLISH":
            step1_buy_pts += 5
            step1_buy_notes.append("H1 Bias BULLISH (+5)")
        if h4_trend == "BULLISH":
            step1_buy_pts += 10
            step1_buy_notes.append("H4 Bias BULLISH (+10)")

    step1_sell_pts, step1_sell_notes = 0, []
    if not is_regime_favorable:
        step1_sell_notes.append(f"REGIME: {regime_info['details']}")
    elif h4_strong_bull:
        step1_sell_notes.append("HTF VETO: H4 in strong uptrend (Close > EMA50 > EMA200)")
    else:
        if m15_bearish:
            step1_sell_pts += 10
            step1_sell_notes.append("M15 EMA50 < EMA200 (+10)")
        elif last_m15["close"] < last_m15["ema_mid"]:
            step1_sell_pts += 5
            step1_sell_notes.append("M15 Close < EMA50 (+5)")
        if h1_trend == "BEARISH":
            step1_sell_pts += 5
            step1_sell_notes.append("H1 Bias BEARISH (+5)")
        if h4_trend == "BEARISH":
            step1_sell_pts += 10
            step1_sell_notes.append("H4 Bias BEARISH (+10)")

    STEP1_MAX = 25
    STEP2_MAX = 20
    STEP3_MAX = 35
    STEP4_MAX = 20

    raw_step1_buy = step1_buy_pts
    raw_step1_sell = step1_sell_pts
    step1_buy_pts = max(0, min(STEP1_MAX, raw_step1_buy))
    step1_sell_pts = max(0, min(STEP1_MAX, raw_step1_sell))

    # ── STEP 2: M5 Value Zone Pullback & RSI (Max 20 pts) ──
    recent_m5_lows = m5_closed["low"].iloc[-3:].min()
    # Pullback check: ensure price touched the EMA pocket and close is holding, but not overextended
    tested_value_zone_buy = (
        recent_m5_lows <= max(last_m5["ema_fast"], last_m5["ema_mid"])
        and last_m5["close"] >= last_m5["ema_mid"]
        and (last_m5["close"] - last_m5["ema_fast"]) <= (1.8 * atr)
    )

    step2_buy_pts, step2_buy_notes = 0, []
    if tested_value_zone_buy:
        step2_buy_pts += 10
        step2_buy_notes.append("M5 pulled into EMA20/50 value pocket (+10)")

    # Directional RSI Evaluation for BUY
    if is_strong_bull_trend:
        if 35 <= rsi <= 72:
            step2_buy_pts += 10
            step2_buy_notes.append(f"RSI={rsi:.1f} trend momentum zone (+10)")
        elif rsi >= 80:
            step2_buy_pts -= 10
            step2_buy_notes.append(f"Contra: RSI={rsi:.1f} deeply overbought (-10)")
    else:
        if 30 <= rsi <= 60:
            step2_buy_pts += 10
            step2_buy_notes.append(f"RSI={rsi:.1f} prime recovery zone (+10)")
        elif rsi >= 75:
            step2_buy_pts -= 10
            step2_buy_notes.append(f"Contra: RSI={rsi:.1f} deeply overbought (buying into exhaustion) (-10)")
        elif rsi >= 70:
            step2_buy_pts -= 5
            step2_buy_notes.append(f"Contra: RSI={rsi:.1f} overbought (-5)")

    recent_m5_highs = m5_closed["high"].iloc[-3:].max()
    tested_value_zone_sell = (
        recent_m5_highs >= min(last_m5["ema_fast"], last_m5["ema_mid"])
        and last_m5["close"] <= last_m5["ema_mid"]
        and (last_m5["ema_fast"] - last_m5["close"]) <= (1.8 * atr)
    )

    step2_sell_pts, step2_sell_notes = 0, []
    if tested_value_zone_sell:
        step2_sell_pts += 10
        step2_sell_notes.append("M5 pulled into EMA20/50 value pocket (+10)")

    # Directional RSI Evaluation for SELL
    if is_strong_bear_trend:
        if 28 <= rsi <= 65:
            step2_sell_pts += 10
            step2_sell_notes.append(f"RSI={rsi:.1f} trend momentum continuation (+10)")
        elif rsi <= 20:
            step2_sell_pts -= 10
            step2_sell_notes.append(f"Contra: RSI={rsi:.1f} deeply oversold (-10)")
    else:
        if 40 <= rsi <= 70:
            step2_sell_pts += 10
            step2_sell_notes.append(f"RSI={rsi:.1f} prime short zone (+10)")
        if rsi <= 25:
            step2_sell_pts -= 10
            step2_sell_notes.append(f"Contra: RSI={rsi:.1f} deeply oversold (selling into exhaustion) (-10)")
        elif rsi <= 30:
            step2_sell_pts -= 5
            step2_sell_notes.append(f"Contra: RSI={rsi:.1f} oversold (-5)")

    # Clamp Step 2 points strictly within [0, 20]
    raw_step2_buy = step2_buy_pts
    raw_step2_sell = step2_sell_pts
    step2_buy_pts = max(0, min(STEP2_MAX, raw_step2_buy))
    step2_sell_pts = max(0, min(STEP2_MAX, raw_step2_sell))

    # ── STEP 3: Triggers, Order Blocks, Equilibrium & Smart-Money Confluence (Max 35 pts) ──
    # Active Bullish Zone (OB or FVG) & Pillar 4 Equilibrium Retracement
    active_bull_zone = None
    if active_ob and active_ob["type"] == "BULLISH_OB":
        active_bull_zone = active_ob
    elif fvg_m5 and fvg_m5["type"] == "BULLISH_FVG":
        active_bull_zone = fvg_m5
    elif fvg_m15 and fvg_m15["type"] == "BULLISH_FVG":
        active_bull_zone = fvg_m15

    bull_eq = None
    if active_bull_zone:
        bull_eq = calculate_equilibrium(active_bull_zone["top"], active_bull_zone["bottom"])

    step3_buy_pts, step3_buy_notes = 0, []

    # Pin Bar / Rejection Wick with explicit measurements
    if bool(last_m5.get("rejection_bull", False)):
        l_wick = float(last_m5.get("lower_wick", 0))
        l_ratio = float(last_m5.get("lower_wick_ratio", 0)) * 100
        b_val = float(last_m5.get("body", 0))
        c_rng = float(last_m5.get("candle_range", 0))
        step3_buy_pts += 10
        step3_buy_notes.append(
            f"Bullish pin bar (Lower wick: {l_wick:.3f} [{l_ratio:.0f}% range], Body: {b_val:.3f}, Range: {c_rng:.3f}) (+10)"
        )
    elif bool(last_m5.get("engulfing_bull", False)):
        step3_buy_pts += 10
        step3_buy_notes.append("Bullish engulfing candle (+10)")

    # Liquidity Sweep verification (prioritize M5, then M15)
    if sweep_m5 and sweep_m5["type"] == "LOW_SWEEP":
        step3_buy_pts += 10
        step3_buy_notes.append(f"M5 Low liquidity sweep beyond {sweep_m5['level']:.3f} (+10)")
    elif sweep_m15 and sweep_m15["type"] == "LOW_SWEEP":
        step3_buy_pts += 5
        step3_buy_notes.append(f"M15 Low liquidity sweep beyond {sweep_m15['level']:.3f} (+5)")

    mss_bonus = getattr(cfg, "mss_bonus", 5)
    mss_penalty = getattr(cfg, "mss_penalty", 15)

    if shift_m5 == "BULLISH_MSS":
        step3_buy_pts += mss_bonus
        step3_buy_notes.append(f"M5 bullish structure shift (+{mss_bonus})")

    # Structural Zone: Order Block has priority; if no OB, Fair Value Gap is checked (no double counting)
    if active_ob and active_ob["type"] == "BULLISH_OB":
        step3_buy_pts += 15
        step3_buy_notes.append(f"Reacting from {active_ob['tf']} Bullish Order Block (+15)")
    elif (fvg_m5 and fvg_m5["type"] == "BULLISH_FVG") or (fvg_m15 and fvg_m15["type"] == "BULLISH_FVG"):
        step3_buy_pts += 10
        step3_buy_notes.append("Testing Bullish Fair Value Gap (+10)")

    # Pillar 4: Equilibrium 50% Retracement / Discount Fill
    if bull_eq is not None and current_price <= bull_eq:
        step3_buy_pts += 5
        step3_buy_notes.append(f"50% Equilibrium Discount Fill (Eq={bull_eq:.3f}) (+5)")
    elif bull_eq is not None and current_price > bull_eq:
        if not is_strong_bull_trend:
            step3_buy_pts -= 10
            step3_buy_notes.append(f"Contra: Buying in Premium (Eq={bull_eq:.3f}) (-10)")

    # Anti-Confluence Penalties for BUY
    if active_ob and active_ob["type"] == "BEARISH_OB":
        step3_buy_pts -= 20
        step3_buy_notes.append(f"Contra: Testing {active_ob['tf']} Bearish Order Block supply (-20)")
    elif fvg_m15 and fvg_m15["type"] == "BEARISH_FVG":
        step3_buy_pts -= 10
        step3_buy_notes.append("Contra: Testing M15 Bearish FVG resistance (-10)")
    elif not is_strong_bull_trend and fvg_m5 and fvg_m5["type"] == "BEARISH_FVG":
        step3_buy_pts -= 10
        step3_buy_notes.append("Contra: Testing Bearish FVG resistance (-10)")

    if shift_m5 == "BEARISH_MSS":
        step3_buy_pts -= mss_penalty
        step3_buy_notes.append(f"Contra: M5 bearish structure shift (-{mss_penalty})")

    # High sweep penalty only applies when an explicit bearish rejection condition occurred
    has_high_sweep = (sweep_m5 and sweep_m5["type"] == "HIGH_SWEEP") or (sweep_m15 and sweep_m15["type"] == "HIGH_SWEEP")
    if has_high_sweep:
        bear_rejection_detected = (
            shift_m5 == "BEARISH_MSS"
            or bool(last_m5.get("rejection_bear", False))
            or bool(last_m5.get("engulfing_bear", False))
        )
        if bear_rejection_detected:
            step3_buy_pts -= 15
            step3_buy_notes.append("Contra: High liquidity sweep with confirmed bearish rejection (-15)")

    # Active Bearish Zone (OB or FVG) & Pillar 4 Equilibrium Retracement
    active_bear_zone = None
    if active_ob and active_ob["type"] == "BEARISH_OB":
        active_bear_zone = active_ob
    elif fvg_m5 and fvg_m5["type"] == "BEARISH_FVG":
        active_bear_zone = fvg_m5
    elif fvg_m15 and fvg_m15["type"] == "BEARISH_FVG":
        active_bear_zone = fvg_m15

    bear_eq = None
    if active_bear_zone:
        bear_eq = calculate_equilibrium(active_bear_zone["top"], active_bear_zone["bottom"])

    step3_sell_pts, step3_sell_notes = 0, []

    # Pin Bar / Rejection Wick with explicit measurements
    if bool(last_m5.get("rejection_bear", False)):
        u_wick = float(last_m5.get("upper_wick", 0))
        u_ratio = float(last_m5.get("upper_wick_ratio", 0)) * 100
        b_val = float(last_m5.get("body", 0))
        c_rng = float(last_m5.get("candle_range", 0))
        step3_sell_pts += 10
        step3_sell_notes.append(
            f"Bearish pin bar (Upper wick: {u_wick:.3f} [{u_ratio:.0f}% range], Body: {b_val:.3f}, Range: {c_rng:.3f}) (+10)"
        )
    elif bool(last_m5.get("engulfing_bear", False)):
        step3_sell_pts += 10
        step3_sell_notes.append("Bearish engulfing candle (+10)")

    # Liquidity Sweep verification (prioritize M5, then M15)
    if sweep_m5 and sweep_m5["type"] == "HIGH_SWEEP":
        step3_sell_pts += 10
        step3_sell_notes.append(f"M5 High liquidity sweep beyond {sweep_m5['level']:.3f} (+10)")
    elif sweep_m15 and sweep_m15["type"] == "HIGH_SWEEP":
        step3_sell_pts += 5
        step3_sell_notes.append(f"M15 High liquidity sweep beyond {sweep_m15['level']:.3f} (+5)")

    if shift_m5 == "BEARISH_MSS":
        step3_sell_pts += mss_bonus
        step3_sell_notes.append(f"M5 bearish structure shift (+{mss_bonus})")

    # Structural Zone: Order Block has priority; if no OB, Fair Value Gap is checked (no double counting)
    if active_ob and active_ob["type"] == "BEARISH_OB":
        step3_sell_pts += 15
        step3_sell_notes.append(f"Reacting from {active_ob['tf']} Bearish Order Block (+15)")
    elif (fvg_m5 and fvg_m5["type"] == "BEARISH_FVG") or (fvg_m15 and fvg_m15["type"] == "BEARISH_FVG"):
        step3_sell_pts += 10
        step3_sell_notes.append("Testing Bearish Fair Value Gap (+10)")

    # Pillar 4: Equilibrium 50% Retracement / Premium Fill
    if bear_eq is not None and current_price >= bear_eq:
        step3_sell_pts += 5
        step3_sell_notes.append(f"50% Equilibrium Premium Fill (Eq={bear_eq:.3f}) (+5)")
    elif bear_eq is not None and current_price < bear_eq:
        if not is_strong_bear_trend:
            step3_sell_pts -= 10
            step3_sell_notes.append(f"Contra: Selling in Discount (Eq={bear_eq:.3f}) (-10)")

    # Anti-Confluence Penalties for SELL
    if active_ob and active_ob["type"] == "BULLISH_OB":
        step3_sell_pts -= 20
        step3_sell_notes.append(f"Contra: Testing {active_ob['tf']} Bullish Order Block demand (-20)")
    elif fvg_m15 and fvg_m15["type"] == "BULLISH_FVG":
        step3_sell_pts -= 10
        step3_sell_notes.append("Contra: Testing M15 Bullish FVG demand (-10)")
    elif not is_strong_bear_trend and fvg_m5 and fvg_m5["type"] == "BULLISH_FVG":
        step3_sell_pts -= 10
        step3_sell_notes.append("Contra: Testing Bullish FVG demand (-10)")

    if shift_m5 == "BULLISH_MSS":
        step3_sell_pts -= mss_penalty
        step3_sell_notes.append(f"Contra: M5 bullish structure shift (-{mss_penalty})")

    # Low sweep penalty only applies when an explicit bullish rejection condition occurred
    has_low_sweep = (sweep_m5 and sweep_m5["type"] == "LOW_SWEEP") or (sweep_m15 and sweep_m15["type"] == "LOW_SWEEP")
    if has_low_sweep:
        bull_rejection_detected = (
            shift_m5 == "BULLISH_MSS"
            or bool(last_m5.get("rejection_bull", False))
            or bool(last_m5.get("engulfing_bull", False))
        )
        if bull_rejection_detected:
            step3_sell_pts -= 15
            step3_sell_notes.append("Contra: Low liquidity sweep with confirmed bullish rejection (-15)")

    # Clamp Step 3 points strictly within [0, 35]
    raw_step3_buy = step3_buy_pts
    raw_step3_sell = step3_sell_pts
    step3_buy_pts = max(0, min(STEP3_MAX, raw_step3_buy))
    step3_sell_pts = max(0, min(STEP3_MAX, raw_step3_sell))

    # ── STEP 4: M5 Fast Momentum & Directional Volume Surge (Max 20 pts) ──
    step4_buy_pts, step4_buy_notes = 0, []
    if last_m5["ema_fast"] > last_m5["ema_mid"]:
        step4_buy_pts += 10
        step4_buy_notes.append("M5 EMA20 > EMA50 fast momentum (+10)")

    step4_sell_pts, step4_sell_notes = 0, []
    if last_m5["ema_fast"] < last_m5["ema_mid"]:
        step4_sell_pts += 10
        step4_sell_notes.append("M5 EMA20 < EMA50 fast momentum (+10)")

    vol_surge = bool(last_m5.get("volume_surge", False))
    is_bullish_bar = float(last_m5["close"]) > float(last_m5["open"])
    is_bearish_bar = float(last_m5["close"]) < float(last_m5["open"])

    if vol_surge and is_bullish_bar:
        step4_buy_pts += 10
        step4_buy_notes.append("Bullish tick volume surge > 1.2x MA20 (+10)")
        step4_sell_pts -= 10
        step4_sell_notes.append("Contra: Bullish volume surge (-10)")
    elif vol_surge and is_bearish_bar:
        step4_sell_pts += 10
        step4_sell_notes.append("Bearish tick volume surge > 1.2x MA20 (+10)")
        step4_buy_pts -= 10
        step4_buy_notes.append("Contra: Bearish volume surge (-10)")

    # Clamp Step 4 points strictly within [0, 20]
    raw_step4_buy = step4_buy_pts
    raw_step4_sell = step4_sell_pts
    step4_buy_pts = max(0, min(STEP4_MAX, raw_step4_buy))
    step4_sell_pts = max(0, min(STEP4_MAX, raw_step4_sell))

    # Helper for signed points formatting (+15, -10, 0)
    def fmt_pts(pts: int) -> str:
        return f"+{pts}" if pts > 0 else str(pts)

    # Unclamped raw score subtotals across all 4 steps before clamping
    unclamped_raw_buy = raw_step1_buy + raw_step2_buy + raw_step3_buy + raw_step4_buy
    unclamped_raw_sell = raw_step1_sell + raw_step2_sell + raw_step3_sell + raw_step4_sell

    # Category-clamped score subtotals before vetos (clamped between 0 and 100)
    max_scale = getattr(cfg, "max_score", 100)
    raw_score_buy = max(0, min(max_scale, step1_buy_pts + step2_buy_pts + step3_buy_pts + step4_buy_pts))
    raw_score_sell = max(0, min(max_scale, step1_sell_pts + step2_sell_pts + step3_sell_pts + step4_sell_pts))

    # Veto evaluations
    buy_veto_reason = None
    if not is_regime_favorable:
        buy_veto_reason = f"Market Regime ({regime_info['regime']}) unfavorable"
    elif h4_strong_bear:
        buy_veto_reason = "HTF Macro Veto: H4 in strong downtrend (Close < EMA50 < EMA200)"

    sell_veto_reason = None
    if not is_regime_favorable:
        sell_veto_reason = f"Market Regime ({regime_info['regime']}) unfavorable"
    elif h4_strong_bull:
        sell_veto_reason = "HTF Macro Veto: H4 in strong uptrend (Close > EMA50 > EMA200)"

    # Final scores
    score_buy = 0 if buy_veto_reason else raw_score_buy
    score_sell = 0 if sell_veto_reason else raw_score_sell

    buy_reasons = step1_buy_notes + step2_buy_notes + step3_buy_notes + step4_buy_notes
    sell_reasons = step1_sell_notes + step2_sell_notes + step3_sell_notes + step4_sell_notes

    # Format sweep summary label to match active sweeps exactly
    sweep_labels = []
    if sweep_m5:
        sweep_labels.append(f"M5_{sweep_m5['type']}(@{sweep_m5['level']:.3f})")
    if sweep_m15:
        sweep_labels.append(f"M15_{sweep_m15['type']}(@{sweep_m15['level']:.3f})")
    sweep_str = ", ".join(sweep_labels) if sweep_labels else "None"

    # Format candle trigger pattern label
    candle_label_buy = "None"
    if bool(last_m5.get("rejection_bull", False)):
        candle_label_buy = f"BullishPinBar(Wick={last_m5.get('lower_wick_ratio', 0)*100:.0f}%, Body={last_m5.get('body_ratio', 0)*100:.0f}%)"
    elif bool(last_m5.get("engulfing_bull", False)):
        candle_label_buy = "BullishEngulfing"

    candle_label_sell = "None"
    if bool(last_m5.get("rejection_bear", False)):
        candle_label_sell = f"BearishPinBar(Wick={last_m5.get('upper_wick_ratio', 0)*100:.0f}%, Body={last_m5.get('body_ratio', 0)*100:.0f}%)"
    elif bool(last_m5.get("engulfing_bear", False)):
        candle_label_sell = "BearishEngulfing"

    fvg_detected = fvg_m5 or fvg_m15
    fvg_str = fvg_detected["type"] if fvg_detected else "None"
    ob_str = f"{active_ob['tf']}_{active_ob['type']}" if active_ob else "None"
    m15_trend_label = "Bullish (EMA50 > EMA200)" if m15_bullish else ("Bearish (EMA50 < EMA200)" if m15_bearish else "Mixed")

    bull_eq_desc = "None"
    if bull_eq is not None:
        bull_eq_desc = f"{bull_eq:.3f} ({'Discount' if current_price <= bull_eq else 'Premium'})"
    bear_eq_desc = "None"
    if bear_eq is not None:
        bear_eq_desc = f"{bear_eq:.3f} ({'Premium' if current_price >= bear_eq else 'Discount'})"

    def _side_notes(notes: list[str], raw_pts: int, capped_pts: int, max_pts: int) -> str:
        # Always show the raw (unclamped) value for full audit trail
        if raw_pts < 0:
            status_str = f"raw={fmt_pts(raw_pts)} -> clamped=0/{max_pts} pts"
        elif raw_pts > max_pts:
            status_str = f"raw={fmt_pts(raw_pts)} -> clamped={max_pts}/{max_pts} pts"
        else:
            status_str = f"raw={fmt_pts(raw_pts)}/{max_pts} pts"

        if notes:
            return f"{', '.join(notes)} [{status_str}]"
        return f"(none) [{status_str}]"

    steps = [
        (
            f"Step 1 (Regime & Macro - Max 25): Regime={regime_info['regime']} (M15 ADX={regime_info['m15_adx']}, H1 ADX={regime_info['h1_adx']}), "
            f"H4={h4_trend}, H1={h1_trend}, M15={m15_trend_label}"
            f" || BUY: {_side_notes(step1_buy_notes, raw_step1_buy, step1_buy_pts, STEP1_MAX)}"
            f" || SELL: {_side_notes(step1_sell_notes, raw_step1_sell, step1_sell_pts, STEP1_MAX)}"
        ),
        (
            f"Step 2 (Value Zone & RSI - Max 20): RSI={rsi:.1f}, "
            f"BuyPullback={'Tested' if tested_value_zone_buy else 'No'}, "
            f"SellPullback={'Tested' if tested_value_zone_sell else 'No'}"
            f" || BUY: {_side_notes(step2_buy_notes, raw_step2_buy, step2_buy_pts, STEP2_MAX)}"
            f" || SELL: {_side_notes(step2_sell_notes, raw_step2_sell, step2_sell_pts, STEP2_MAX)}"
        ),
        (
            f"Step 3 (SMC Confluence - Max 35): Sweep={sweep_str}, MSS={shift_m5 or 'None'}, "
            f"Candle(Buy={candle_label_buy}, Sell={candle_label_sell}), "
            f"FVG={fvg_str}, OB={ob_str}, BullEq={bull_eq_desc}, BearEq={bear_eq_desc}"
            f" || BUY: {_side_notes(step3_buy_notes, raw_step3_buy, step3_buy_pts, STEP3_MAX)}"
            f" || SELL: {_side_notes(step3_sell_notes, raw_step3_sell, step3_sell_pts, STEP3_MAX)}"
        ),
        (
            f"Step 4 (Momentum & Vol - Max 20): VolSurge={'YES' if vol_surge else 'NO'}"
            f" || BUY: {_side_notes(step4_buy_notes, raw_step4_buy, step4_buy_pts, STEP4_MAX)}"
            f" || SELL: {_side_notes(step4_sell_notes, raw_step4_sell, step4_sell_pts, STEP4_MAX)}"
        ),
    ]

    # Step 5 displays both sides with per-category raw->capped breakdown and separate unclamped sum
    buy_arith = (
        f"Step1(raw={fmt_pts(raw_step1_buy)}->{step1_buy_pts}/25) + "
        f"Step2(raw={fmt_pts(raw_step2_buy)}->{step2_buy_pts}/20) + "
        f"Step3(raw={fmt_pts(raw_step3_buy)}->{step3_buy_pts}/35) + "
        f"Step4(raw={fmt_pts(raw_step4_buy)}->{step4_buy_pts}/20) = "
        f"capped={raw_score_buy}/{max_scale} (unclamped={fmt_pts(unclamped_raw_buy)})"
    )
    sell_arith = (
        f"Step1(raw={fmt_pts(raw_step1_sell)}->{step1_sell_pts}/25) + "
        f"Step2(raw={fmt_pts(raw_step2_sell)}->{step2_sell_pts}/20) + "
        f"Step3(raw={fmt_pts(raw_step3_sell)}->{step3_sell_pts}/35) + "
        f"Step4(raw={fmt_pts(raw_step4_sell)}->{step4_sell_pts}/20) = "
        f"capped={raw_score_sell}/{max_scale} (unclamped={fmt_pts(unclamped_raw_sell)})"
    )

    if buy_veto_reason:
        buy_verdict = f"BUY pre_veto={raw_score_buy} VETOED({buy_veto_reason}) -> final=0"
    else:
        buy_verdict = f"BUY pre_veto={raw_score_buy} -> final={score_buy}"

    if sell_veto_reason:
        sell_verdict = f"SELL pre_veto={raw_score_sell} VETOED({sell_veto_reason}) -> final=0"
    else:
        sell_verdict = f"SELL pre_veto={raw_score_sell} -> final={score_sell}"

    atr_buffer = atr * 0.20

    # ── PILLAR 2: Institutional Liquidity Pools Mapping ──
    pools = detect_liquidity_pools(h1_closed, m15_closed, lookback=40)
    max_rr = getattr(cfg, "max_rr", 3.0)

    # BUY Signal Check
    if score_buy >= cfg.min_score and score_buy > score_sell and unclamped_raw_buy >= cfg.min_score:
        entry = current_price
        lookback = max(6, getattr(cfg, "swing_lookback", 6))
        local_low = float(m5_closed["low"].iloc[-lookback:].min())
        structural_low = min(local_low, float(active_bull_zone["bottom"])) if active_bull_zone else local_low
        raw_sl_dist = max(entry - (structural_low - atr_buffer), atr * 0.75)
        if profile:
            sl_dist = max(profile.min_sl_points, min(profile.max_sl_points, raw_sl_dist))
        else:
            sl_dist = raw_sl_dist

        tp_price, tp_dist, target_desc = calculate_liquidity_tp("BUY", entry, sl_dist, cfg.min_rr, max_rr, pools)
        effective_rr = round(tp_dist / sl_dist, 2)
        unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0

        steps.append(
            f"Step 5 (Verdict): QUALIFIED BUY | {buy_arith} | {buy_verdict} >= {cfg.min_score}/{max_scale} threshold | "
            f"({sell_verdict}) | Entry: {entry:.3f}, SL: {sl_dist:.3f} pts, TP: {tp_dist:.3f} pts (RR: {effective_rr:.2f}:1, unrounded: {unrounded_rr:.4f}:1) -> {target_desc}"
        )
        return Signal(
            action="BUY",
            score=score_buy,
            reason=buy_reasons,
            steps=steps,
            entry=entry,
            stop=round(entry - sl_dist, 3),
            target=round(tp_price, 3),
            rr=effective_rr,
            sl_points=round(sl_dist, 4),
            tp_points=round(tp_dist, 4),
            target_desc=target_desc,
            score_buy=score_buy,
            score_sell=score_sell,
            pools=pools,
        )

    # SELL Signal Check
    if score_sell >= cfg.min_score and score_sell > score_buy and unclamped_raw_sell >= cfg.min_score:
        entry = current_price
        lookback = max(6, getattr(cfg, "swing_lookback", 6))
        local_high = float(m5_closed["high"].iloc[-lookback:].max())
        structural_high = max(local_high, float(active_bear_zone["top"])) if active_bear_zone else local_high
        raw_sl_dist = max((structural_high + atr_buffer) - entry, atr * 0.75)
        if profile:
            sl_dist = max(profile.min_sl_points, min(profile.max_sl_points, raw_sl_dist))
        else:
            sl_dist = raw_sl_dist

        tp_price, tp_dist, target_desc = calculate_liquidity_tp("SELL", entry, sl_dist, cfg.min_rr, max_rr, pools)
        effective_rr = round(tp_dist / sl_dist, 2)
        unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0

        steps.append(
            f"Step 5 (Verdict): QUALIFIED SELL | {sell_arith} | {sell_verdict} >= {cfg.min_score}/{max_scale} threshold | "
            f"({buy_verdict}) | Entry: {entry:.3f}, SL: {sl_dist:.3f} pts, TP: {tp_dist:.3f} pts (RR: {effective_rr:.2f}:1, unrounded: {unrounded_rr:.4f}:1) -> {target_desc}"
        )
        return Signal(
            action="SELL",
            score=score_sell,
            reason=sell_reasons,
            steps=steps,
            entry=entry,
            stop=round(entry + sl_dist, 3),
            target=round(tp_price, 3),
            rr=effective_rr,
            sl_points=round(sl_dist, 4),
            tp_points=round(tp_dist, 4),
            target_desc=target_desc,
            score_buy=score_buy,
            score_sell=score_sell,
            pools=pools,
        )

    # WAIT Signal — always show both sides' full audit
    highest_score = max(score_buy, score_sell)
    if score_buy != score_sell:
        dominant_side = "BUY" if score_buy > score_sell else "SELL"
    else:
        dominant_side = "BUY" if raw_score_buy >= raw_score_sell else "SELL"

    shortfall = cfg.min_score - highest_score
    active_reasons = buy_reasons if dominant_side == "BUY" else sell_reasons
    unclamped_highest = unclamped_raw_buy if dominant_side == "BUY" else unclamped_raw_sell

    if highest_score >= cfg.min_score and unclamped_highest < cfg.min_score:
        steps.append(
            f"Step 5 (Verdict): WAIT | {buy_arith} | {buy_verdict} | {sell_arith} | {sell_verdict} | "
            f"Best={dominant_side} capped={highest_score}/{max_scale} meets threshold but unclamped={unclamped_highest}/{max_scale} failed due to contra penalties"
        )
        wait_summary = [
            f"{dominant_side} capped {highest_score}/{max_scale} meets threshold, but unclamped net score ({unclamped_highest}/{max_scale}) failed due to contra penalties"
        ]
    else:
        steps.append(
            f"Step 5 (Verdict): WAIT | {buy_arith} | {buy_verdict} | {sell_arith} | {sell_verdict} | "
            f"Best={dominant_side} {highest_score}/{max_scale} (short by {shortfall} pts from {cfg.min_score}/{max_scale} threshold)"
        )
        wait_summary = [f"{dominant_side} score {highest_score}/{max_scale} (Threshold: {cfg.min_score}/{max_scale})"]
    if buy_veto_reason:
        wait_summary.append(f"BUY Veto: {buy_veto_reason}")
    if sell_veto_reason:
        wait_summary.append(f"SELL Veto: {sell_veto_reason}")
    if not buy_veto_reason and not sell_veto_reason:
        if active_reasons:
            wait_summary.append("Matched: " + ", ".join(active_reasons))
        else:
            wait_summary.append("Consolidation / waiting for pullback into value zone")

    return Signal(
        action="WAIT",
        score=highest_score,
        reason=wait_summary,
        steps=steps,
        score_buy=score_buy,
        score_sell=score_sell,
        pools=pools,
    )
