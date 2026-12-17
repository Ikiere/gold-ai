from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import pandas as pd

from config import ModeSettings, MODE_SETTINGS
from .indicators import add_indicators
from .structure import (
    market_bias, liquidity_sweep, structure_shift, detect_fvg,
    detect_order_blocks, detect_liquidity_pools, calculate_liquidity_tp, calculate_equilibrium
)
from .regime import MarketRegimeDetector
from .diagnostics import DIAGNOSTICS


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
    mode: str = "INTRADAY"
    veto_type: str | None = None
    unclamped_score: int = 0
    net_rr: float | None = None
    cost_to_target_ratio: float | None = None
    min_score: int = 60
    setup_family: str = "CONTINUATION"
    setup_id: str | None = None
    candle_time: str | None = None


def analyze(
    frames: dict[str, pd.DataFrame],
    cfg: Any,
    profile: Any = None,
    closed_frames: bool = False,
    mode_settings: ModeSettings | None = None,
    mode: str | None = None,
    spread: float = 0.0,
) -> Signal:
    """
    Multi-Mode Smart Money Concepts (SMC) + Momentum Strategy Analyzer.
    Supports SCALPING, INTRADAY, and DAY_TRADING with mode-tailored weights,
    selective filters, transaction cost friction validation, and audit tracking.
    """
    # 0. Resolve active mode settings
    if mode_settings is not None:
        mode_cfg = mode_settings
    elif hasattr(cfg, "get_mode_settings"):
        mode_cfg = cfg.get_mode_settings(mode)
    else:
        req_mode = (mode or getattr(cfg, "trading_mode", "INTRADAY")).upper().strip()
        mode_cfg = MODE_SETTINGS.get(req_mode, MODE_SETTINGS["INTRADAY"])

    active_mode = mode_cfg.name
    if mode_settings is not None:
        min_score = mode_settings.minimum_score
    elif hasattr(cfg, "get_effective_threshold"):
        min_score = cfg.get_effective_threshold(symbol=profile.name if profile else None, mode_name=active_mode)
    elif profile and getattr(profile, "min_score", None) is not None:
        min_score = profile.min_score
    elif hasattr(cfg, "min_score"):
        min_score = cfg.min_score
    else:
        min_score = mode_cfg.minimum_score
    max_scale = getattr(cfg, "max_score", 100)

    # 1. Compute indicators across timeframes
    h4 = add_indicators(frames["H4"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)
    h1 = add_indicators(frames["H1"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)
    m15 = add_indicators(frames["M15"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)
    m5 = add_indicators(frames["M5"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)

    # M1 support for SCALPING if provided
    has_m1 = "M1" in frames and len(frames["M1"]) >= 30
    if has_m1:
        m1 = add_indicators(frames["M1"], cfg.atr_period, cfg.ema_fast, cfg.ema_mid, cfg.ema_slow, cfg.rsi_period)
    else:
        m1 = None

    # 2. Extract closed candles to avoid repainting
    if closed_frames:
        h4_closed = h4
        h1_closed = h1
        m15_closed = m15
        m5_closed = m5
        m1_closed = m1 if has_m1 else None
    else:
        h4_closed = h4.iloc[:-1]
        h1_closed = h1.iloc[:-1]
        m15_closed = m15.iloc[:-1]
        m5_closed = m5.iloc[:-1]
        m1_closed = m1.iloc[:-1] if (has_m1 and m1 is not None) else None

    symbol_name = getattr(profile, "name", "SYMBOL") if profile else "SYMBOL"

    if len(m5_closed) < 30 or len(m15_closed) < 30:
        DIAGNOSTICS.record_veto("DATA_QUALITY_VETO", active_mode, symbol_name)
        return Signal(
            action="WAIT",
            score=0,
            reason=["Insufficient candle history"],
            steps=["Insufficient historical candle data to perform multi-timeframe analysis"],
            mode=active_mode,
            veto_type="DATA_QUALITY_VETO",
            min_score=min_score,
            setup_family="CONTINUATION",
        )

    last_m5 = m5_closed.iloc[-1]
    candle_time = str(last_m5["time"]) if "time" in last_m5 else ""
    last_m15 = m15_closed.iloc[-1]
    last_h1 = h1_closed.iloc[-1]
    last_h4 = h4_closed.iloc[-1]
    last_m1 = m1_closed.iloc[-1] if (m1_closed is not None and not m1_closed.empty) else None
    current_price = float(frames["M5"]["close"].iloc[-1])

    atr_val = last_m5["atr"]
    atr = float(atr_val) if (atr_val == atr_val and float(atr_val) > 0) else (float(last_m5["close"]) * 0.0008)
    rsi = float(last_m5["rsi"])
    if active_mode == "SCALPING" and last_m1 is not None and "rsi" in last_m1:
        m1_rsi = float(last_m1["rsi"])
    else:
        m1_rsi = rsi

    # ── PILLAR 1: Market Regime Detection (ADX + Volatility) ──
    # Adjust ADX threshold per mode: Day Trading (20.0), Intraday (18.0), Scalping (15.0)
    mode_adx_threshold = getattr(cfg, "adx_threshold", 20.0)
    if active_mode == "INTRADAY":
        mode_adx_threshold = min(mode_adx_threshold, 18.0)
    elif active_mode == "SCALPING":
        mode_adx_threshold = min(mode_adx_threshold, 15.0)

    regime_detector = MarketRegimeDetector(
        adx_threshold=mode_adx_threshold,
        enabled=mode_cfg.use_regime_filter
    )
    regime_info = regime_detector.detect_regime(m15_closed, h1_closed)
    is_regime_favorable = regime_info["is_favorable"]

    # 3. Market Bias & Higher Timeframe Trend
    h1_trend = market_bias(h1_closed, cfg.swing_lookback)
    h4_trend = market_bias(h4_closed, cfg.swing_lookback)

    # HTF Trend Alignment definitions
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
    sweep_m1 = liquidity_sweep(m1_closed, lookback=15, check_bars=3) if (active_mode == "SCALPING" and m1_closed is not None) else None

    shift_m5 = structure_shift(m5_closed, check_bars=3)
    shift_m1 = structure_shift(m1_closed, check_bars=3) if (active_mode == "SCALPING" and m1_closed is not None) else None

    # Fair Value Gap (FVG) Imbalance Detection
    fvg_m5 = detect_fvg(m5_closed, lookback=12)
    fvg_m15 = detect_fvg(m15_closed, lookback=12)
    fvg_m1 = detect_fvg(m1_closed, lookback=12) if (active_mode == "SCALPING" and m1_closed is not None) else None

    # ── PILLAR 3: Institutional Order Blocks ──
    ob_h1 = detect_order_blocks(h1_closed, current_price, lookback=25, tf_name="H1")
    ob_h4 = detect_order_blocks(h4_closed, current_price, lookback=20, tf_name="H4")
    ob_m15 = detect_order_blocks(m15_closed, current_price, lookback=25, tf_name="M15")
    active_ob = ob_h1 or ob_h4 or (ob_m15 if active_mode == "SCALPING" else None)

    # Has structural trigger on M5/M1
    has_bull_trigger = (
        bool(last_m5.get("rejection_bull", False))
        or bool(last_m5.get("engulfing_bull", False))
        or (sweep_m5 and sweep_m5["type"] == "LOW_SWEEP")
        or (sweep_m1 and sweep_m1["type"] == "LOW_SWEEP")
        or shift_m5 == "BULLISH_MSS"
        or shift_m1 == "BULLISH_MSS"
    )
    has_bear_trigger = (
        bool(last_m5.get("rejection_bear", False))
        or bool(last_m5.get("engulfing_bear", False))
        or (sweep_m5 and sweep_m5["type"] == "HIGH_SWEEP")
        or (sweep_m1 and sweep_m1["type"] == "HIGH_SWEEP")
        or shift_m5 == "BEARISH_MSS"
        or shift_m1 == "BEARISH_MSS"
    )

    # Dynamic Step Maximum Weights per Mode
    STEP1_MAX = mode_cfg.step1_weight
    STEP2_MAX = mode_cfg.step2_weight
    STEP3_MAX = mode_cfg.step3_weight
    STEP4_MAX = mode_cfg.step4_weight

    # ── STEP 1: Higher Timeframe Trend, Bias & Regime ──
    step1_buy_pts, step1_buy_notes = 0, []
    step1_sell_pts, step1_sell_notes = 0, []

    buy_veto_reason: str | None = None
    buy_veto_type: str | None = None
    sell_veto_reason: str | None = None
    sell_veto_type: str | None = None

    if active_mode == "DAY_TRADING":
        # Strict DAY_TRADING mode: Rigid H4 and Regime gating
        if not is_regime_favorable:
            buy_veto_reason = f"Market Regime ({regime_info['regime']}) unfavorable"
            buy_veto_type = "REGIME_VETO"
            step1_buy_notes.append(f"REGIME VETO: {regime_info['details']}")
        elif h4_strong_bear:
            buy_veto_reason = "HTF Macro Veto: H4 in strong downtrend (Close < EMA50 < EMA200)"
            buy_veto_type = "DIRECTIONAL_CONFLICT"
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

        if not is_regime_favorable:
            sell_veto_reason = f"Market Regime ({regime_info['regime']}) unfavorable"
            sell_veto_type = "REGIME_VETO"
            step1_sell_notes.append(f"REGIME VETO: {regime_info['details']}")
        elif h4_strong_bull:
            sell_veto_reason = "HTF Macro Veto: H4 in strong uptrend (Close > EMA50 > EMA200)"
            sell_veto_type = "DIRECTIONAL_CONFLICT"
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

    elif active_mode == "INTRADAY":
        # INTRADAY Mode: Balanced M5/M15 momentum with soft HTF and soft regime penalties
        # Buy Evaluation
        if not is_regime_favorable:
            # Soft regime filter: if M5 momentum trigger exists and ADX >= 12, apply soft penalty instead of hard zeroing
            m15_adx = regime_info.get("m15_adx", 0.0)
            if has_bull_trigger and m15_adx >= 12.0:
                step1_buy_pts -= 10
                step1_buy_notes.append(f"Contra: Low ADX / Consolidation ({regime_info['regime']}, ADX={m15_adx:.1f}) (-10)")
                DIAGNOSTICS.record_penalty("REGIME_PENALTY", 10, active_mode, symbol_name)
            else:
                buy_veto_reason = f"Market Regime ({regime_info['regime']}) unfavorable with no momentum trigger"
                buy_veto_type = "REGIME_VETO"
                step1_buy_notes.append(f"REGIME VETO: {regime_info['details']}")

        if not buy_veto_reason:
            if h4_strong_bear:
                # Soft HTF filter: If direct opposing Order Block exists, hard veto; otherwise soft penalty
                if active_ob and active_ob["type"] == "BEARISH_OB" and active_ob.get("tf") in ("H4", "H1"):
                    buy_veto_reason = f"OPPOSITE_OB_VETO: Direct conflict with opposing {active_ob['tf']} Bearish OB"
                    buy_veto_type = "OPPOSITE_OB_VETO"
                    step1_buy_notes.append(f"OPPOSITE OB VETO: Testing {active_ob['tf']} Bearish OB supply")
                else:
                    step1_buy_pts -= 15
                    step1_buy_notes.append("Contra: Counter to strong H4 downtrend (-15)")
                    DIAGNOSTICS.record_penalty("COUNTER_TREND_PENALTY", 15, active_mode, symbol_name)
            elif h4_trend == "BULLISH":
                step1_buy_pts += 5
                step1_buy_notes.append("H4 Bias BULLISH (+5)")

            if m15_bullish:
                step1_buy_pts += 10
                step1_buy_notes.append("M15 EMA50 > EMA200 (+10)")
            elif last_m15["close"] > last_m15["ema_mid"]:
                step1_buy_pts += 5
                step1_buy_notes.append("M15 Close > EMA50 (+5)")
            if h1_trend == "BULLISH":
                step1_buy_pts += 10
                step1_buy_notes.append("H1 Bias BULLISH (+10)")

        # Sell Evaluation
        if not is_regime_favorable:
            m15_adx = regime_info.get("m15_adx", 0.0)
            if has_bear_trigger and m15_adx >= 12.0:
                step1_sell_pts -= 10
                step1_sell_notes.append(f"Contra: Low ADX / Consolidation ({regime_info['regime']}, ADX={m15_adx:.1f}) (-10)")
                DIAGNOSTICS.record_penalty("REGIME_PENALTY", 10, active_mode, symbol_name)
            else:
                sell_veto_reason = f"Market Regime ({regime_info['regime']}) unfavorable with no momentum trigger"
                sell_veto_type = "REGIME_VETO"
                step1_sell_notes.append(f"REGIME VETO: {regime_info['details']}")

        if not sell_veto_reason:
            if h4_strong_bull:
                if active_ob and active_ob["type"] == "BULLISH_OB" and active_ob.get("tf") in ("H4", "H1"):
                    sell_veto_reason = f"OPPOSITE_OB_VETO: Direct conflict with opposing {active_ob['tf']} Bullish OB"
                    sell_veto_type = "OPPOSITE_OB_VETO"
                    step1_sell_notes.append(f"OPPOSITE OB VETO: Testing {active_ob['tf']} Bullish OB demand")
                else:
                    step1_sell_pts -= 15
                    step1_sell_notes.append("Contra: Counter to strong H4 uptrend (-15)")
                    DIAGNOSTICS.record_penalty("COUNTER_TREND_PENALTY", 15, active_mode, symbol_name)
            elif h4_trend == "BEARISH":
                step1_sell_pts += 5
                step1_sell_notes.append("H4 Bias BEARISH (+5)")

            if m15_bearish:
                step1_sell_pts += 10
                step1_sell_notes.append("M15 EMA50 < EMA200 (+10)")
            elif last_m15["close"] < last_m15["ema_mid"]:
                step1_sell_pts += 5
                step1_sell_notes.append("M15 Close < EMA50 (+5)")
            if h1_trend == "BEARISH":
                step1_sell_pts += 10
                step1_sell_notes.append("H1 Bias BEARISH (+10)")

    else:
        # SCALPING Mode: Fast momentum, M1/M5 focused, no H4 requirement
        # Volatility check: Ensure minimum ATR exists for scalping
        # Determine threshold from symbol profile or economic floor: max(2x spread, 0.20x min_sl)
        if profile and getattr(profile, "scalp_min_atr", None) is not None:
            min_atr = profile.scalp_min_atr
            atr_source = f"ProfileMinATR({min_atr:.4f})"
        elif profile:
            min_atr = max(profile.max_spread * 2.0, profile.min_sl_points * 0.20)
            atr_source = f"EconomicFriction(Spread={profile.max_spread:.4f}, SL={profile.min_sl_points:.4f})"
        else:
            min_atr = 0.040
            atr_source = "DefaultFloor(0.040)"

        atr_ratio = (atr / min_atr) if min_atr > 0 else 1.0
        atr_tf = "M5"
        atr_period = getattr(cfg, "atr_period", 14)

        if atr < min_atr:
            buy_veto_reason = f"SCALPING Regime Veto: Low Volatility (ATR={atr:.4f} < Threshold={min_atr:.4f}, Ratio={atr_ratio:.2f}, Timeframe={atr_tf}, Period={atr_period}, Source={atr_source})"
            buy_veto_type = "REGIME_VETO"
            sell_veto_reason = f"SCALPING Regime Veto: Low Volatility (ATR={atr:.4f} < Threshold={min_atr:.4f}, Ratio={atr_ratio:.2f}, Timeframe={atr_tf}, Period={atr_period}, Source={atr_source})"
            sell_veto_type = "REGIME_VETO"
            step1_buy_notes.append(f"SCALP VETO: ATR={atr:.4f} < {min_atr:.4f} (Ratio={atr_ratio:.2f}, TF={atr_tf}, P={atr_period}, Src={atr_source})")
            step1_sell_notes.append(f"SCALP VETO: ATR={atr:.4f} < {min_atr:.4f} (Ratio={atr_ratio:.2f}, TF={atr_tf}, P={atr_period}, Src={atr_source})")
        else:
            step1_buy_notes.append(f"Scalp Volatility OK (ATR={atr:.4f} >= {min_atr:.4f}, Ratio={atr_ratio:.2f}, TF={atr_tf}, P={atr_period}, Src={atr_source})")
            step1_sell_notes.append(f"Scalp Volatility OK (ATR={atr:.4f} >= {min_atr:.4f}, Ratio={atr_ratio:.2f}, TF={atr_tf}, P={atr_period}, Src={atr_source})")

        # Scalping Buy Scoring (Max 20 pts)
        if m15_bullish:
            step1_buy_pts += 10
            step1_buy_notes.append("M15 EMA50 > EMA200 (+10)")
        elif last_m15["close"] > last_m15["ema_mid"]:
            step1_buy_pts += 5
            step1_buy_notes.append("M15 Close > EMA50 (+5)")
        elif m15_bearish:
            step1_buy_pts -= 10
            step1_buy_notes.append("Contra: Counter to M15 downtrend (-10)")

        if h1_trend == "BULLISH":
            step1_buy_pts += 5
            step1_buy_notes.append("H1 Bias BULLISH (+5)")

        if last_m5["close"] > last_m5["ema_slow"]:
            step1_buy_pts += 5
            step1_buy_notes.append("M5 Close > EMA200 (+5)")

        # Scalping Sell Scoring (Max 20 pts)
        if m15_bearish:
            step1_sell_pts += 10
            step1_sell_notes.append("M15 EMA50 < EMA200 (+10)")
        elif last_m15["close"] < last_m15["ema_mid"]:
            step1_sell_pts += 5
            step1_sell_notes.append("M15 Close < EMA50 (+5)")
        elif m15_bullish:
            step1_sell_pts -= 10
            step1_sell_notes.append("Contra: Counter to M15 uptrend (-10)")

        if h1_trend == "BEARISH":
            step1_sell_pts += 5
            step1_sell_notes.append("H1 Bias BEARISH (+5)")

        if last_m5["close"] < last_m5["ema_slow"]:
            step1_sell_pts += 5
            step1_sell_notes.append("M5 Close < EMA200 (+5)")

    raw_step1_buy = step1_buy_pts
    raw_step1_sell = step1_sell_pts
    step1_buy_pts = max(0, min(STEP1_MAX, raw_step1_buy))
    step1_sell_pts = max(0, min(STEP1_MAX, raw_step1_sell))

    # ── STEP 2: Value Zone Pullback & RSI ──
    recent_m5_lows = m5_closed["low"].iloc[-3:].min()
    tested_value_zone_buy = (
        recent_m5_lows <= max(last_m5["ema_fast"], last_m5["ema_mid"])
        and last_m5["close"] >= last_m5["ema_mid"]
        and (last_m5["close"] - last_m5["ema_fast"]) <= (1.8 * atr)
    )

    # In SCALPING, also check M1 value pocket if M1 is active
    if active_mode == "SCALPING" and last_m1 is not None and not tested_value_zone_buy:
        recent_m1_lows = m1_closed["low"].iloc[-3:].min()
        tested_value_zone_buy = (
            recent_m1_lows <= max(last_m1["ema_fast"], last_m1["ema_mid"])
            and last_m1["close"] >= last_m1["ema_mid"]
        )

    step2_buy_pts, step2_buy_notes = 0, []
    if tested_value_zone_buy:
        step2_buy_pts += 10
        step2_buy_notes.append("Pulled into EMA20/50 value pocket (+10)")

    # Directional RSI Evaluation for BUY
    eval_rsi = m1_rsi if (active_mode == "SCALPING" and last_m1 is not None) else rsi
    if is_strong_bull_trend or active_mode == "SCALPING":
        if 35 <= eval_rsi <= 72:
            step2_buy_pts += 10
            step2_buy_notes.append(f"RSI={eval_rsi:.1f} momentum zone (+10)")
        elif eval_rsi >= 80:
            step2_buy_pts -= 10
            step2_buy_notes.append(f"Contra: RSI={eval_rsi:.1f} deeply overbought (-10)")
    else:
        if 30 <= eval_rsi <= 60:
            step2_buy_pts += 10
            step2_buy_notes.append(f"RSI={eval_rsi:.1f} prime recovery zone (+10)")
        elif eval_rsi >= 75:
            step2_buy_pts -= 10
            step2_buy_notes.append(f"Contra: RSI={eval_rsi:.1f} deeply overbought (-10)")
        elif eval_rsi >= 70:
            step2_buy_pts -= 5
            step2_buy_notes.append(f"Contra: RSI={eval_rsi:.1f} overbought (-5)")

    recent_m5_highs = m5_closed["high"].iloc[-3:].max()
    tested_value_zone_sell = (
        recent_m5_highs >= min(last_m5["ema_fast"], last_m5["ema_mid"])
        and last_m5["close"] <= last_m5["ema_mid"]
        and (last_m5["ema_fast"] - last_m5["close"]) <= (1.8 * atr)
    )

    if active_mode == "SCALPING" and last_m1 is not None and not tested_value_zone_sell:
        recent_m1_highs = m1_closed["high"].iloc[-3:].max()
        tested_value_zone_sell = (
            recent_m1_highs >= min(last_m1["ema_fast"], last_m1["ema_mid"])
            and last_m1["close"] <= last_m1["ema_mid"]
        )

    step2_sell_pts, step2_sell_notes = 0, []
    if tested_value_zone_sell:
        step2_sell_pts += 10
        step2_sell_notes.append("Pulled into EMA20/50 value pocket (+10)")

    if is_strong_bear_trend or active_mode == "SCALPING":
        if 28 <= eval_rsi <= 65:
            step2_sell_pts += 10
            step2_sell_notes.append(f"RSI={eval_rsi:.1f} momentum continuation (+10)")
        elif eval_rsi <= 20:
            step2_sell_pts -= 10
            step2_sell_notes.append(f"Contra: RSI={eval_rsi:.1f} deeply oversold (-10)")
    else:
        if 40 <= eval_rsi <= 70:
            step2_sell_pts += 10
            step2_sell_notes.append(f"RSI={eval_rsi:.1f} prime short zone (+10)")
        if eval_rsi <= 25:
            step2_sell_pts -= 10
            step2_sell_notes.append(f"Contra: RSI={eval_rsi:.1f} deeply oversold (-10)")
        elif eval_rsi <= 30:
            step2_sell_pts -= 5
            step2_sell_notes.append(f"Contra: RSI={eval_rsi:.1f} oversold (-5)")

    raw_step2_buy = step2_buy_pts
    raw_step2_sell = step2_sell_pts
    step2_buy_pts = max(0, min(STEP2_MAX, raw_step2_buy))
    step2_sell_pts = max(0, min(STEP2_MAX, raw_step2_sell))

    # ── STEP 3: Triggers, Order Blocks, Equilibrium & SMC Confluence ──
    active_bull_zone = None
    if active_ob and active_ob["type"] == "BULLISH_OB":
        active_bull_zone = active_ob
    elif fvg_m5 and fvg_m5["type"] == "BULLISH_FVG":
        active_bull_zone = fvg_m5
    elif fvg_m15 and fvg_m15["type"] == "BULLISH_FVG":
        active_bull_zone = fvg_m15
    elif fvg_m1 and fvg_m1["type"] == "BULLISH_FVG":
        active_bull_zone = fvg_m1

    bull_eq = None
    if active_bull_zone:
        bull_eq = calculate_equilibrium(active_bull_zone["top"], active_bull_zone["bottom"])

    step3_buy_pts, step3_buy_notes = 0, []

    # Pin Bar / Rejection Wick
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

    # Liquidity Sweep verification
    if sweep_m5 and sweep_m5["type"] == "LOW_SWEEP":
        step3_buy_pts += 10
        step3_buy_notes.append(f"M5 Low liquidity sweep beyond {sweep_m5['level']:.3f} (+10)")
    elif sweep_m15 and sweep_m15["type"] == "LOW_SWEEP":
        step3_buy_pts += 5
        step3_buy_notes.append(f"M15 Low liquidity sweep beyond {sweep_m15['level']:.3f} (+5)")
    elif sweep_m1 and sweep_m1["type"] == "LOW_SWEEP":
        step3_buy_pts += 8
        step3_buy_notes.append(f"M1 Low liquidity sweep beyond {sweep_m1['level']:.3f} (+8)")

    mss_bonus = getattr(cfg, "mss_bonus", 5)
    mss_penalty = getattr(cfg, "mss_penalty", 15)

    if shift_m5 == "BULLISH_MSS" or (active_mode == "SCALPING" and shift_m1 == "BULLISH_MSS"):
        step3_buy_pts += mss_bonus
        step3_buy_notes.append(f"Bullish structure shift (+{mss_bonus})")

    # Structural Zone: Order Block has priority; if no OB, Fair Value Gap
    if active_ob and active_ob["type"] == "BULLISH_OB":
        step3_buy_pts += 15
        step3_buy_notes.append(f"Reacting from {active_ob['tf']} Bullish Order Block (+15)")
    elif (fvg_m5 and fvg_m5["type"] == "BULLISH_FVG") or (fvg_m15 and fvg_m15["type"] == "BULLISH_FVG") or (fvg_m1 and fvg_m1["type"] == "BULLISH_FVG"):
        step3_buy_pts += 10
        step3_buy_notes.append("Testing Bullish Fair Value Gap (+10)")

    # Pillar 4: Equilibrium 50% Retracement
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

    # Active Bearish Zone
    is_reversal_buy = bool(active_ob and active_ob["type"] == "BULLISH_OB") and bool(
        (sweep_m1 and sweep_m1["type"] == "LOW_SWEEP")
        or (sweep_m5 and sweep_m5["type"] == "LOW_SWEEP")
        or bool(last_m5.get("rejection_bull", False))
    )
    setup_family_buy = "REVERSAL" if is_reversal_buy else "CONTINUATION"

    if shift_m5 == "BEARISH_MSS":
        step3_buy_pts -= mss_penalty
        step3_buy_notes.append(f"Contra: M5 bearish structure shift (-{mss_penalty})")
    elif active_mode == "SCALPING" and shift_m1 == "BEARISH_MSS":
        if is_reversal_buy:
            step3_buy_notes.append("Reversal Context: Prior M1 bearish leg absorbed at demand")
        else:
            step3_buy_pts -= 5
            step3_buy_notes.append("Contra: M1 bearish structure shift (-5)")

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

    # Active Bearish Zone
    active_bear_zone = None
    if active_ob and active_ob["type"] == "BEARISH_OB":
        active_bear_zone = active_ob
    elif fvg_m5 and fvg_m5["type"] == "BEARISH_FVG":
        active_bear_zone = fvg_m5
    elif fvg_m15 and fvg_m15["type"] == "BEARISH_FVG":
        active_bear_zone = fvg_m15
    elif fvg_m1 and fvg_m1["type"] == "BEARISH_FVG":
        active_bear_zone = fvg_m1

    bear_eq = None
    if active_bear_zone:
        bear_eq = calculate_equilibrium(active_bear_zone["top"], active_bear_zone["bottom"])

    step3_sell_pts, step3_sell_notes = 0, []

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

    if sweep_m5 and sweep_m5["type"] == "HIGH_SWEEP":
        step3_sell_pts += 10
        step3_sell_notes.append(f"M5 High liquidity sweep beyond {sweep_m5['level']:.3f} (+10)")
    elif sweep_m15 and sweep_m15["type"] == "HIGH_SWEEP":
        step3_sell_pts += 5
        step3_sell_notes.append(f"M15 High liquidity sweep beyond {sweep_m15['level']:.3f} (+5)")
    elif sweep_m1 and sweep_m1["type"] == "HIGH_SWEEP":
        step3_sell_pts += 8
        step3_sell_notes.append(f"M1 High liquidity sweep beyond {sweep_m1['level']:.3f} (+8)")

    if shift_m5 == "BEARISH_MSS" or (active_mode == "SCALPING" and shift_m1 == "BEARISH_MSS"):
        step3_sell_pts += mss_bonus
        step3_sell_notes.append(f"Bearish structure shift (+{mss_bonus})")

    if active_ob and active_ob["type"] == "BEARISH_OB":
        step3_sell_pts += 15
        step3_sell_notes.append(f"Reacting from {active_ob['tf']} Bearish Order Block (+15)")
    elif (fvg_m5 and fvg_m5["type"] == "BEARISH_FVG") or (fvg_m15 and fvg_m15["type"] == "BEARISH_FVG") or (fvg_m1 and fvg_m1["type"] == "BEARISH_FVG"):
        step3_sell_pts += 10
        step3_sell_notes.append("Testing Bearish Fair Value Gap (+10)")

    if bear_eq is not None and current_price >= bear_eq:
        step3_sell_pts += 5
        step3_sell_notes.append(f"50% Equilibrium Premium Fill (Eq={bear_eq:.3f}) (+5)")
    elif bear_eq is not None and current_price < bear_eq:
        if not is_strong_bear_trend:
            step3_sell_pts -= 10
            step3_sell_notes.append(f"Contra: Selling in Discount (Eq={bear_eq:.3f}) (-10)")

    # Anti-Confluence Penalties for SELL
    is_reversal_sell = bool(active_ob and active_ob["type"] == "BEARISH_OB") and bool(
        (sweep_m1 and sweep_m1["type"] == "HIGH_SWEEP")
        or (sweep_m5 and sweep_m5["type"] == "HIGH_SWEEP")
        or bool(last_m5.get("rejection_bear", False))
    )
    setup_family_sell = "REVERSAL" if is_reversal_sell else "CONTINUATION"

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
    elif active_mode == "SCALPING" and shift_m1 == "BULLISH_MSS":
        if is_reversal_sell:
            step3_sell_notes.append("Reversal Context: Prior M1 bullish leg absorbed at supply")
        else:
            step3_sell_pts -= 5
            step3_sell_notes.append("Contra: M1 bullish structure shift (-5)")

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

    raw_step3_buy = step3_buy_pts
    raw_step3_sell = step3_sell_pts
    step3_buy_pts = max(0, min(STEP3_MAX, raw_step3_buy))
    step3_sell_pts = max(0, min(STEP3_MAX, raw_step3_sell))

    # ── STEP 4: Momentum & Directional Volume Surge ──
    step4_buy_pts, step4_buy_notes = 0, []
    step4_sell_pts, step4_sell_notes = 0, []

    if last_m5["ema_fast"] > last_m5["ema_mid"]:
        step4_buy_pts += 10
        step4_buy_notes.append("M5 EMA20 > EMA50 fast momentum (+10)")
    if last_m5["ema_fast"] < last_m5["ema_mid"]:
        step4_sell_pts += 10
        step4_sell_notes.append("M5 EMA20 < EMA50 fast momentum (+10)")

    vol_surge = bool(last_m5.get("volume_surge", False))
    if active_mode == "SCALPING" and last_m1 is not None:
        vol_surge = vol_surge or bool(last_m1.get("volume_surge", False))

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

    raw_step4_buy = step4_buy_pts
    raw_step4_sell = step4_sell_pts
    step4_buy_pts = max(0, min(STEP4_MAX, raw_step4_buy))
    step4_sell_pts = max(0, min(STEP4_MAX, raw_step4_sell))

    # Helper for points formatting
    def fmt_pts(pts: int) -> str:
        return f"+{pts}" if pts > 0 else str(pts)

    # Unclamped raw score subtotals
    unclamped_raw_buy = raw_step1_buy + raw_step2_buy + raw_step3_buy + raw_step4_buy
    unclamped_raw_sell = raw_step1_sell + raw_step2_sell + raw_step3_sell + raw_step4_sell

    # Category-clamped score subtotals before vetos
    raw_score_buy = max(0, min(max_scale, step1_buy_pts + step2_buy_pts + step3_buy_pts + step4_buy_pts))
    raw_score_sell = max(0, min(max_scale, step1_sell_pts + step2_sell_pts + step3_sell_pts + step4_sell_pts))

    # Record candidate opportunities in diagnostics
    if raw_score_buy >= 25:
        DIAGNOSTICS.record_candidate(symbol_name, "BUY", active_mode)
    if raw_score_sell >= 25:
        DIAGNOSTICS.record_candidate(symbol_name, "SELL", active_mode)

    # Final scores before transaction cost checks
    score_buy = 0 if buy_veto_reason else raw_score_buy
    score_sell = 0 if sell_veto_reason else raw_score_sell

    buy_reasons = step1_buy_notes + step2_buy_notes + step3_buy_notes + step4_buy_notes
    sell_reasons = step1_sell_notes + step2_sell_notes + step3_sell_notes + step4_sell_notes

    # Format sweep summary label
    sweep_labels = []
    if sweep_m5:
        sweep_labels.append(f"M5_{sweep_m5['type']}(@{sweep_m5['level']:.3f})")
    if sweep_m15:
        sweep_labels.append(f"M15_{sweep_m15['type']}(@{sweep_m15['level']:.3f})")
    if sweep_m1:
        sweep_labels.append(f"M1_{sweep_m1['type']}(@{sweep_m1['level']:.3f})")
    sweep_str = ", ".join(sweep_labels) if sweep_labels else "None"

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

    fvg_detected = fvg_m5 or fvg_m15 or fvg_m1
    fvg_str = fvg_detected["type"] if fvg_detected else "None"
    ob_str = f"{active_ob['tf']}_{active_ob['type']}" if active_ob else "None"
    m15_trend_label = "Bullish (EMA50 > EMA200)" if m15_bullish else ("Bearish (EMA50 < EMA200)" if m15_bearish else "Mixed")

    bull_eq_desc = f"{bull_eq:.3f} ({'Discount' if current_price <= bull_eq else 'Premium'})" if bull_eq is not None else "None"
    bear_eq_desc = f"{bear_eq:.3f} ({'Premium' if current_price >= bear_eq else 'Discount'})" if bear_eq is not None else "None"

    def _side_notes(notes: list[str], raw_pts: int, capped_pts: int, max_pts: int) -> str:
        if raw_pts < 0:
            status_str = f"raw={fmt_pts(raw_pts)} -> clamped=0/{max_pts} pts"
        elif raw_pts > max_pts:
            status_str = f"raw={fmt_pts(raw_pts)} -> clamped={max_pts}/{max_pts} pts"
        else:
            status_str = f"raw={fmt_pts(raw_pts)}/{max_pts} pts"
        return f"{', '.join(notes)} [{status_str}]" if notes else f"(none) [{status_str}]"

    steps = [
        (
            f"Step 1 (Regime & Macro - Mode={active_mode}, Max {STEP1_MAX}): Regime={regime_info['regime']} "
            f"(M15 ADX={regime_info['m15_adx']}, H1 ADX={regime_info['h1_adx']}), H4={h4_trend}, H1={h1_trend}, M15={m15_trend_label}"
            f" || BUY: {_side_notes(step1_buy_notes, raw_step1_buy, step1_buy_pts, STEP1_MAX)}"
            f" || SELL: {_side_notes(step1_sell_notes, raw_step1_sell, step1_sell_pts, STEP1_MAX)}"
        ),
        (
            f"Step 2 (Value Zone & RSI - Max {STEP2_MAX}): RSI={eval_rsi:.1f}, "
            f"BuyPullback={'Tested' if tested_value_zone_buy else 'No'}, "
            f"SellPullback={'Tested' if tested_value_zone_sell else 'No'}"
            f" || BUY: {_side_notes(step2_buy_notes, raw_step2_buy, step2_buy_pts, STEP2_MAX)}"
            f" || SELL: {_side_notes(step2_sell_notes, raw_step2_sell, step2_sell_pts, STEP2_MAX)}"
        ),
        (
            f"Step 3 (SMC Confluence - Max {STEP3_MAX}): Sweep={sweep_str}, MSS=(M5:{shift_m5 or 'None'}, M1:{shift_m1 or 'None'}), "
            f"Candle(Buy={candle_label_buy}, Sell={candle_label_sell}), "
            f"FVG={fvg_str}, OB={ob_str}, BullEq={bull_eq_desc}, BearEq={bear_eq_desc}"
            f" || BUY: {_side_notes(step3_buy_notes, raw_step3_buy, step3_buy_pts, STEP3_MAX)}"
            f" || SELL: {_side_notes(step3_sell_notes, raw_step3_sell, step3_sell_pts, STEP3_MAX)}"
        ),
        (
            f"Step 4 (Momentum & Vol - Max {STEP4_MAX}): VolSurge={'YES' if vol_surge else 'NO'}"
            f" || BUY: {_side_notes(step4_buy_notes, raw_step4_buy, step4_buy_pts, STEP4_MAX)}"
            f" || SELL: {_side_notes(step4_sell_notes, raw_step4_sell, step4_sell_pts, STEP4_MAX)}"
        ),
    ]

    buy_arith = (
        f"Step1(raw={raw_step1_buy}->{step1_buy_pts}/{STEP1_MAX}) + "
        f"Step2(raw={raw_step2_buy}->{step2_buy_pts}/{STEP2_MAX}) + "
        f"Step3(raw={raw_step3_buy}->{step3_buy_pts}/{STEP3_MAX}) + "
        f"Step4(raw={raw_step4_buy}->{step4_buy_pts}/{STEP4_MAX}) = "
        f"capped={raw_score_buy}/{max_scale} (unclamped={fmt_pts(unclamped_raw_buy)})"
    )
    sell_arith = (
        f"Step1(raw={raw_step1_sell}->{step1_sell_pts}/{STEP1_MAX}) + "
        f"Step2(raw={raw_step2_sell}->{step2_sell_pts}/{STEP2_MAX}) + "
        f"Step3(raw={raw_step3_sell}->{step3_sell_pts}/{STEP3_MAX}) + "
        f"Step4(raw={raw_step4_sell}->{step4_sell_pts}/{STEP4_MAX}) = "
        f"capped={raw_score_sell}/{max_scale} (unclamped={fmt_pts(unclamped_raw_sell)})"
    )

    buy_verdict = f"BUY pre_veto={raw_score_buy} VETOED({buy_veto_reason}) -> final=0" if buy_veto_reason else f"BUY pre_veto={raw_score_buy} -> final={score_buy}"
    sell_verdict = f"SELL pre_veto={raw_score_sell} VETOED({sell_veto_reason}) -> final=0" if sell_veto_reason else f"SELL pre_veto={raw_score_sell} -> final={score_sell}"

    # Record Step Passes in diagnostics
    if step1_buy_pts >= (STEP1_MAX * 0.5) or step1_sell_pts >= (STEP1_MAX * 0.5):
        DIAGNOSTICS.record_step_pass(1)
    if step2_buy_pts >= (STEP2_MAX * 0.5) or step2_sell_pts >= (STEP2_MAX * 0.5):
        DIAGNOSTICS.record_step_pass(2)
    if step3_buy_pts >= (STEP3_MAX * 0.5) or step3_sell_pts >= (STEP3_MAX * 0.5):
        DIAGNOSTICS.record_step_pass(3)
    if step4_buy_pts >= (STEP4_MAX * 0.5) or step4_sell_pts >= (STEP4_MAX * 0.5):
        DIAGNOSTICS.record_step_pass(4)

    atr_buffer = atr * 0.20

    # ── PILLAR 2: Institutional Liquidity Pools Mapping ──
    pools = detect_liquidity_pools(h1_closed, m15_closed, lookback=40)
    effective_min_rr = mode_cfg.minimum_rr
    effective_max_rr = mode_cfg.maximum_rr

    # Estimated transaction costs for friction validation
    spread_pts = spread if spread > 0.0 else (profile.max_spread * 0.5 if profile else 0.20)
    slippage_pts = getattr(cfg, "slippage_allowance_points", 0.0)
    total_friction_pts = spread_pts + slippage_pts

    # ── BUY Signal Evaluation ──
    if score_buy >= min_score and score_buy > score_sell and unclamped_raw_buy >= min_score:
        entry = current_price
        lookback = max(4 if active_mode == "SCALPING" else 6, getattr(cfg, "swing_lookback", 6))
        local_low = float(m5_closed["low"].iloc[-lookback:].min())
        structural_low = min(local_low, float(active_bull_zone["bottom"])) if active_bull_zone else local_low
        raw_sl_dist = max(entry - (structural_low - atr_buffer), atr * (0.50 if active_mode == "SCALPING" else 0.75))
        if profile:
            sl_dist = max(profile.min_sl_points, min(profile.max_sl_points, raw_sl_dist))
        else:
            sl_dist = raw_sl_dist

        tp_price, tp_dist, target_desc = calculate_liquidity_tp("BUY", entry, sl_dist, effective_min_rr, effective_max_rr, pools)
        effective_rr = round(tp_dist / sl_dist, 2)
        unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0

        # Net RR and Transaction Cost Friction Validation
        cost_to_target = total_friction_pts / tp_dist if tp_dist > 0 else 1.0
        net_tp = max(0.0, tp_dist - total_friction_pts)
        net_sl = sl_dist + total_friction_pts
        net_rr = round(net_tp / net_sl, 2) if net_sl > 0 else 0.0

        # Check Transaction Cost Veto
        if cost_to_target > mode_cfg.max_cost_to_target_ratio:
            veto_msg = f"TRANSACTION_COST_VETO: Cost/Target ratio {cost_to_target:.1%} > {mode_cfg.max_cost_to_target_ratio:.1%}"
            DIAGNOSTICS.record_veto("TRANSACTION_COST_VETO", active_mode, symbol_name)
            steps.append(f"Step 5 (Verdict): VETOED BUY | {veto_msg}")
            return Signal(
                action="WAIT",
                score=0,
                reason=[veto_msg],
                steps=steps,
                mode=active_mode,
                veto_type="TRANSACTION_COST_VETO",
                cost_to_target_ratio=cost_to_target,
                net_rr=net_rr,
                min_score=min_score,
                setup_family=setup_family_buy,
                setup_id=f"{symbol_name}_BUY_{setup_family_buy}_{candle_time}",
                candle_time=candle_time,
            )

        if net_rr < mode_cfg.min_net_rr:
            veto_msg = f"TRANSACTION_COST_VETO: Net RR {net_rr:.2f} < minimum required {mode_cfg.min_net_rr:.2f}"
            DIAGNOSTICS.record_veto("TRANSACTION_COST_VETO", active_mode, symbol_name)
            steps.append(f"Step 5 (Verdict): VETOED BUY | {veto_msg}")
            return Signal(
                action="WAIT",
                score=0,
                reason=[veto_msg],
                steps=steps,
                mode=active_mode,
                veto_type="TRANSACTION_COST_VETO",
                cost_to_target_ratio=cost_to_target,
                net_rr=net_rr,
                min_score=min_score,
                setup_family=setup_family_buy,
                setup_id=f"{symbol_name}_BUY_{setup_family_buy}_{candle_time}",
                candle_time=candle_time,
            )

        DIAGNOSTICS.record_step_pass(5)
        DIAGNOSTICS.record_signal()
        steps.append(
            f"Step 5 (Verdict): QUALIFIED BUY ({active_mode}) | {buy_arith} | {buy_verdict} >= {min_score}/{max_scale} threshold | "
            f"({sell_verdict}) | Entry: {entry:.3f}, SL: {sl_dist:.3f} pts, TP: {tp_dist:.3f} pts "
            f"(Gross RR: {effective_rr:.2f}:1, Net RR: {net_rr:.2f}:1, Friction: {total_friction_pts:.3f} pts) -> {target_desc}"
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
            mode=active_mode,
            unclamped_score=unclamped_raw_buy,
            net_rr=net_rr,
            cost_to_target_ratio=round(cost_to_target, 3),
            min_score=min_score,
            setup_family=setup_family_buy,
            setup_id=f"{symbol_name}_BUY_{setup_family_buy}_{candle_time}",
            candle_time=candle_time,
        )

    # ── SELL Signal Evaluation ──
    if score_sell >= min_score and score_sell > score_buy and unclamped_raw_sell >= min_score:
        entry = current_price
        lookback = max(4 if active_mode == "SCALPING" else 6, getattr(cfg, "swing_lookback", 6))
        local_high = float(m5_closed["high"].iloc[-lookback:].max())
        structural_high = max(local_high, float(active_bear_zone["top"])) if active_bear_zone else local_high
        raw_sl_dist = max((structural_high + atr_buffer) - entry, atr * (0.50 if active_mode == "SCALPING" else 0.75))
        if profile:
            sl_dist = max(profile.min_sl_points, min(profile.max_sl_points, raw_sl_dist))
        else:
            sl_dist = raw_sl_dist

        tp_price, tp_dist, target_desc = calculate_liquidity_tp("SELL", entry, sl_dist, effective_min_rr, effective_max_rr, pools)
        effective_rr = round(tp_dist / sl_dist, 2)
        unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0

        # Net RR and Transaction Cost Friction Validation
        cost_to_target = total_friction_pts / tp_dist if tp_dist > 0 else 1.0
        net_tp = max(0.0, tp_dist - total_friction_pts)
        net_sl = sl_dist + total_friction_pts
        net_rr = round(net_tp / net_sl, 2) if net_sl > 0 else 0.0

        if cost_to_target > mode_cfg.max_cost_to_target_ratio:
            veto_msg = f"TRANSACTION_COST_VETO: Cost/Target ratio {cost_to_target:.1%} > {mode_cfg.max_cost_to_target_ratio:.1%}"
            DIAGNOSTICS.record_veto("TRANSACTION_COST_VETO", active_mode, symbol_name)
            steps.append(f"Step 5 (Verdict): VETOED SELL | {veto_msg}")
            return Signal(
                action="WAIT",
                score=0,
                reason=[veto_msg],
                steps=steps,
                mode=active_mode,
                veto_type="TRANSACTION_COST_VETO",
                cost_to_target_ratio=cost_to_target,
                net_rr=net_rr,
                min_score=min_score,
                setup_family=setup_family_sell,
                setup_id=f"{symbol_name}_SELL_{setup_family_sell}_{candle_time}",
                candle_time=candle_time,
            )

        if net_rr < mode_cfg.min_net_rr:
            veto_msg = f"TRANSACTION_COST_VETO: Net RR {net_rr:.2f} < minimum required {mode_cfg.min_net_rr:.2f}"
            DIAGNOSTICS.record_veto("TRANSACTION_COST_VETO", active_mode, symbol_name)
            steps.append(f"Step 5 (Verdict): VETOED SELL | {veto_msg}")
            return Signal(
                action="WAIT",
                score=0,
                reason=[veto_msg],
                steps=steps,
                mode=active_mode,
                veto_type="TRANSACTION_COST_VETO",
                cost_to_target_ratio=cost_to_target,
                net_rr=net_rr,
                min_score=min_score,
                setup_family=setup_family_sell,
                setup_id=f"{symbol_name}_SELL_{setup_family_sell}_{candle_time}",
                candle_time=candle_time,
            )

        DIAGNOSTICS.record_step_pass(5)
        DIAGNOSTICS.record_signal()
        steps.append(
            f"Step 5 (Verdict): QUALIFIED SELL ({active_mode}) | {sell_arith} | {sell_verdict} >= {min_score}/{max_scale} threshold | "
            f"({buy_verdict}) | Entry: {entry:.3f}, SL: {sl_dist:.3f} pts, TP: {tp_dist:.3f} pts "
            f"(Gross RR: {effective_rr:.2f}:1, Net RR: {net_rr:.2f}:1, Friction: {total_friction_pts:.3f} pts) -> {target_desc}"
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
            mode=active_mode,
            unclamped_score=unclamped_raw_sell,
            net_rr=net_rr,
            cost_to_target_ratio=round(cost_to_target, 3),
            min_score=min_score,
            setup_family=setup_family_sell,
            setup_id=f"{symbol_name}_SELL_{setup_family_sell}_{candle_time}",
            candle_time=candle_time,
        )

    # ── WAIT Signal Handling ──
    highest_score = max(score_buy, score_sell)
    if score_buy != score_sell:
        dominant_side = "BUY" if score_buy > score_sell else "SELL"
    else:
        dominant_side = "BUY" if raw_score_buy >= raw_score_sell else "SELL"

    shortfall = min_score - highest_score
    active_reasons = buy_reasons if dominant_side == "BUY" else sell_reasons
    unclamped_highest = unclamped_raw_buy if dominant_side == "BUY" else unclamped_raw_sell

    dominant_veto = buy_veto_reason if dominant_side == "BUY" else sell_veto_reason
    dominant_veto_type = buy_veto_type if dominant_side == "BUY" else sell_veto_type

    if dominant_veto_type:
        DIAGNOSTICS.record_veto(dominant_veto_type, active_mode, symbol_name)
    elif highest_score < min_score:
        DIAGNOSTICS.record_veto("SCORE_TOO_LOW", active_mode, symbol_name)

    if highest_score >= min_score and unclamped_highest < min_score:
        steps.append(
            f"Step 5 (Verdict): WAIT ({active_mode}) | {buy_arith} | {buy_verdict} | {sell_arith} | {sell_verdict} | "
            f"Best={dominant_side} capped={highest_score}/{max_scale} meets threshold but unclamped={unclamped_highest}/{max_scale} failed due to contra penalties"
        )
        wait_summary = [
            f"{dominant_side} capped {highest_score}/{max_scale} meets threshold, but unclamped net score ({unclamped_highest}/{max_scale}) failed due to contra penalties"
        ]
    else:
        steps.append(
            f"Step 5 (Verdict): WAIT ({active_mode}) | {buy_arith} | {buy_verdict} | {sell_arith} | {sell_verdict} | "
            f"Best={dominant_side} {highest_score}/{max_scale} (short by {shortfall} pts from {min_score}/{max_scale} threshold)"
        )
        wait_summary = [f"{dominant_side} score {highest_score}/{max_scale} (Threshold: {min_score}/{max_scale})"]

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
        mode=active_mode,
        veto_type=dominant_veto_type or ("SCORE_TOO_LOW" if highest_score < min_score else None),
        unclamped_score=unclamped_highest,
        min_score=min_score,
        setup_family=setup_family_buy if dominant_side == "BUY" else setup_family_sell,
        setup_id=f"{symbol_name}_WAIT_{dominant_side}_{candle_time}",
        candle_time=candle_time,
    )
