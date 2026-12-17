import math
from datetime import datetime, timezone, timedelta
import logging
import pandas as pd


def normalize_to_utc_dt(val) -> datetime | None:
    """
    Normalizes any timestamp format (epoch int/float/numpy.number, ISO string, pd.Timestamp,
    datetime naive or aware) into an aware UTC datetime object.
    """
    if val is None:
        return None
    if isinstance(val, pd.Timestamp):
        if val.tzinfo is None:
            return val.tz_localize(timezone.utc).to_pydatetime()
        return val.tz_convert(timezone.utc).to_pydatetime()
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    if isinstance(val, str):
        try:
            ts = pd.to_datetime(val, utc=True)
            return ts.to_pydatetime()
        except Exception:
            return None
    try:
        epoch = float(val)
        if epoch <= 0 or math.isnan(epoch) or math.isinf(epoch):
            return None
        return datetime.fromtimestamp(epoch, timezone.utc)
    except Exception:
        return None


def check_market_session(symbol: str, dt_utc: datetime | None = None) -> tuple[str, str]:
    """
    Determines whether the broker market is legitimately open or closed for a Forex/Gold symbol.
    Global standard schedule (UTC):
    - Forex & Gold close on Friday at 21:00 UTC and reopen on Sunday at 22:00 UTC.
    - Daily rollover maintenance: 21:00 - 22:05 UTC Mon-Thu.

    Returns: (session_state, reason)
        session_state in {"MARKET_OPEN", "MARKET_CLOSED", "UNKNOWN"}
    """
    if dt_utc is None:
        dt_utc = datetime.now(timezone.utc)
    elif dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    weekday = dt_utc.weekday()  # Monday=0, ..., Friday=4, Saturday=5, Sunday=6
    hour = dt_utc.hour
    minute = dt_utc.minute

    # 1. Weekend Closure
    if weekday == 5:  # Saturday
        return "MARKET_CLOSED", "Weekend closure: Markets are closed on Saturday"
    if weekday == 6:  # Sunday
        if hour < 22:
            rem_h = 22 - hour
            return "MARKET_CLOSED", f"Weekend closure: Markets closed until Sunday 22:00 UTC ({rem_h}h remaining)"
    if weekday == 4:  # Friday
        if hour >= 21:
            return "MARKET_CLOSED", "Weekend closure: Markets closed Friday at 21:00 UTC"

    # 2. Daily Rollover Maintenance (Mon - Thu 21:00 - 22:05 UTC)
    if weekday in (0, 1, 2, 3):
        if hour == 21 or (hour == 22 and minute < 5):
            return "MARKET_CLOSED", "Daily rollover maintenance window (21:00 - 22:05 UTC)"

    return "MARKET_OPEN", "Within scheduled broker trading hours"


def validate_symbol_market_data(
    symbol: str,
    tick,
    frames: dict | None = None,
    m5_df: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
    stale_threshold_sec: int = 600,
    tf_seconds: int = 300,
    time_source: str = "PC_SYSTEM_CLOCK_UTC",
    max_clock_drift_sec: float = 15.0,
) -> tuple[bool, str, dict]:
    """
    Validates market data freshness, timestamps, clock synchronization, and session status.
    Never reuses freshness status across instruments.
    Never silently clamps negative ages or relabels future candles as current.

    Records:
    - Current PC UTC time and its source
    - Raw broker tick timestamp and normalized UTC timestamp
    - Explicitly measured clock offset / drift
    - Raw tick age (never clamped) and synchronized tick age
    - Bid, ask, and spread
    - Multi-timeframe completed and forming candle timestamps
    - Market session state (MARKET_OPEN, MARKET_CLOSED, DATA_UNSAFE)
    - Time-to-close countdown based on verified timeframe boundaries

    Returns:
        (is_tradeable, reason, diagnostics_dict)
    """
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    # 1. Validate tick presence and timestamp
    tick_raw = getattr(tick, "time", None) if tick else None
    tick_time_utc = normalize_to_utc_dt(tick_raw)
    bid = float(getattr(tick, "bid", 0.0) or 0.0)
    ask = float(getattr(tick, "ask", 0.0) or 0.0)
    spread = round(ask - bid, 5) if (ask > 0 and bid > 0) else 0.0

    if tick_time_utc is not None:
        clock_offset_sec = (tick_time_utc - now_utc).total_seconds()
        raw_tick_age_sec = (now_utc - tick_time_utc).total_seconds()
    else:
        clock_offset_sec = None
        raw_tick_age_sec = 999999.0

    # 2. Extract multi-timeframe candle timestamps
    frames = frames or {}
    primary_df = frames.get("M5", m5_df)

    tf_diagnostics = {}
    for tf_name in ["M5", "M15", "H1", "H4"]:
        frame_df = frames.get(tf_name, primary_df if tf_name == "M5" else None)
        if frame_df is not None and not frame_df.empty and "time" in frame_df.columns:
            f_open = normalize_to_utc_dt(frame_df["time"].iloc[-1])
            c_open = normalize_to_utc_dt(frame_df["time"].iloc[-2]) if len(frame_df) >= 2 else f_open
            tf_sec = 300 if tf_name == "M5" else (900 if tf_name == "M15" else (3600 if tf_name == "H1" else 14400))
            c_close = c_open + timedelta(seconds=tf_sec) if c_open else None
            c_age = (now_utc - c_close).total_seconds() if c_close else 999999.0
            tf_diagnostics[tf_name] = {
                "forming_open_utc": f_open.strftime("%Y-%m-%d %H:%M:%S") if f_open else "None",
                "completed_open_utc": c_open.strftime("%Y-%m-%d %H:%M:%S") if c_open else "None",
                "completed_close_utc": c_close.strftime("%Y-%m-%d %H:%M:%S") if c_close else "None",
                "completed_age_sec": round(c_age, 1),
            }

    forming_dt = normalize_to_utc_dt(primary_df["time"].iloc[-1]) if (primary_df is not None and not primary_df.empty and "time" in primary_df.columns) else None
    closed_dt = normalize_to_utc_dt(primary_df["time"].iloc[-2]) if (primary_df is not None and len(primary_df) >= 2 and "time" in primary_df.columns) else forming_dt

    forming_age_sec = (now_utc - forming_dt).total_seconds() if forming_dt else 999999.0
    closed_completion_dt = closed_dt + timedelta(seconds=tf_seconds) if closed_dt else None
    closed_age_sec = (now_utc - closed_completion_dt).total_seconds() if closed_completion_dt else 999999.0
    candle_tick_lag_sec = (tick_time_utc - forming_dt).total_seconds() if (tick_time_utc and forming_dt) else 0.0

    # Candle completion countdown using verified timeframe boundaries
    countdown_ref_time = now_utc
    reconciled_tick_age_sec = 0.0 if (tick_time_utc is not None and clock_offset_sec is not None and abs(clock_offset_sec) <= max_clock_drift_sec) else raw_tick_age_sec

    if forming_dt:
        candle_close_dt = forming_dt + timedelta(seconds=tf_seconds)
        time_until_close_sec = int((candle_close_dt - countdown_ref_time).total_seconds())
        if 0 <= time_until_close_sec <= tf_seconds:
            bar_rem_str = f"{time_until_close_sec // 60}m {time_until_close_sec % 60:02d}s"
        elif time_until_close_sec < 0:
            bar_rem_str = f"OVERDUE ({abs(time_until_close_sec)}s ago)"
        else:
            bar_rem_str = f"FUTURE ({time_until_close_sec}s)"
    else:
        candle_close_dt = None
        time_until_close_sec = -999999
        bar_rem_str = "NO FORMING BAR"

    # 3. Market session state
    session_state, session_desc = check_market_session(symbol, now_utc)

    diag = {
        "symbol": symbol,
        "time_source": time_source,
        "now_utc": now_utc,
        "now_utc_str": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_tick_time": tick_raw,
        "tick_time_utc": tick_time_utc,
        "tick_utc_str": tick_time_utc.strftime("%Y-%m-%d %H:%M:%S") if tick_time_utc else "None",
        "tick_age_sec": round(raw_tick_age_sec, 1),
        "raw_tick_age_sec": round(raw_tick_age_sec, 1),
        "clock_offset_sec": round(clock_offset_sec, 1) if clock_offset_sec is not None else None,
        "reconciled_tick_age_sec": round(reconciled_tick_age_sec, 1),
        "bid": bid,
        "ask": ask,
        "spread": spread,
        "forming_dt": forming_dt,
        "forming_utc_str": forming_dt.strftime("%Y-%m-%d %H:%M:%S") if forming_dt else "None",
        "closed_dt": closed_dt,
        "closed_utc_str": closed_dt.strftime("%Y-%m-%d %H:%M:%S") if closed_dt else "None",
        "forming_age_sec": round(forming_age_sec, 1),
        "closed_age_sec": round(closed_age_sec, 1),
        "candle_tick_lag_sec": round(candle_tick_lag_sec, 1),
        "time_until_close_sec": time_until_close_sec,
        "bar_rem_str": bar_rem_str,
        "stale_threshold_sec": stale_threshold_sec,
        "max_clock_drift_sec": max_clock_drift_sec,
        "market_session_state": session_state,
        "market_session_desc": session_desc,
        "timeframe_diagnostics": tf_diagnostics,
        "market_state": "UNKNOWN",
        "valid": False,
        "reason": "",
    }

    # 4. Independent Validation Decision Logic
    if tick_time_utc is None:
        diag["market_state"] = "DATA_UNSAFE"
        diag["reason"] = f"[{symbol}] Missing or invalid broker tick timestamp"
        return False, diag["reason"], diag

    # Check clock drift tolerance: Future clock desync
    if clock_offset_sec is not None and clock_offset_sec > max_clock_drift_sec:
        diag["market_state"] = "DATA_UNSAFE"
        reason = (
            f"[{symbol}] Clock desynchronization: Broker tick ({diag['tick_utc_str']} UTC) is "
            f"{clock_offset_sec:.0f}s ahead of reference clock ({diag['now_utc_str']} UTC), "
            f"exceeding tolerance (+/-{max_clock_drift_sec:.0f}s)."
        )
        diag["reason"] = reason
        return False, reason, diag

    # Log documented time offset when within tolerance
    if clock_offset_sec is not None and abs(clock_offset_sec) <= max_clock_drift_sec:
        logging.info(
            "[CLOCK SYNC %s]: Offset=%+.1fs within tolerance (+/-%.1fs) | PC=%s UTC, Broker Tick=%s UTC",
            symbol, clock_offset_sec, max_clock_drift_sec,
            now_utc.strftime("%H:%M:%S"), tick_time_utc.strftime("%H:%M:%S")
        )

    # Check Legitimate Market Closure (Weekend / Rollover)
    if session_state == "MARKET_CLOSED":
        diag["market_state"] = "MARKET_CLOSED"
        diag["reason"] = (
            f"MARKET_CLOSED: {session_desc}. Last tick at {diag['tick_utc_str']} UTC "
            f"({raw_tick_age_sec:.0f}s ago). Trading paused until broker session reopens."
        )
        return False, diag["reason"], diag

    # Check Unexpected Stale Feed During Scheduled Open Market
    if raw_tick_age_sec > stale_threshold_sec:
        diag["market_state"] = "DATA_UNSAFE"
        reason = (
            f"DATA_UNSAFE: Market is scheduled open, but {symbol} tick feed is stale: "
            f"{raw_tick_age_sec:.0f}s old (last tick at {diag['tick_utc_str']} UTC, "
            f"threshold={stale_threshold_sec}s). Feed stalled or interrupted."
        )
        diag["reason"] = reason
        return False, reason, diag

    # 5. Candle timeframe boundary and future candle validation
    if forming_dt is not None:
        f_epoch = int(forming_dt.timestamp())
        if (f_epoch % tf_seconds) != 0:
            diag["market_state"] = "DATA_UNSAFE"
            reason = (
                f"DATA_UNSAFE: Forming candle open time ({diag['forming_utc_str']} UTC) is not aligned "
                f"with {tf_seconds}s timeframe boundary."
            )
            diag["reason"] = reason
            return False, reason, diag

        if tick_time_utc is not None and forming_dt > tick_time_utc and (forming_dt - tick_time_utc).total_seconds() > 1.0:
            diag["market_state"] = "DATA_UNSAFE"
            reason = (
                f"DATA_UNSAFE: Forming candle open time ({diag['forming_utc_str']} UTC) is in the future "
                f"relative to broker tick ({diag['tick_utc_str']} UTC)."
            )
            diag["reason"] = reason
            return False, reason, diag

    if closed_dt is not None and closed_completion_dt is not None:
        c_epoch = int(closed_dt.timestamp())
        if (c_epoch % tf_seconds) != 0:
            diag["market_state"] = "DATA_UNSAFE"
            reason = (
                f"DATA_UNSAFE: Completed candle open time ({diag['closed_utc_str']} UTC) is not aligned "
                f"with {tf_seconds}s timeframe boundary."
            )
            diag["reason"] = reason
            return False, reason, diag

        if tick_time_utc is not None and closed_completion_dt > tick_time_utc and (closed_completion_dt - tick_time_utc).total_seconds() > 1.0:
            diag["market_state"] = "DATA_UNSAFE"
            reason = (
                f"DATA_UNSAFE: Completed candle claims close time ({closed_completion_dt.strftime('%Y-%m-%d %H:%M:%S')} UTC) "
                f"in the future relative to broker tick ({diag['tick_utc_str']} UTC)."
            )
            diag["reason"] = reason
            return False, reason, diag

    # Check Candle Feed Staleness during open market
    max_candle_age = tf_seconds + stale_threshold_sec
    if forming_age_sec > max_candle_age:
        diag["market_state"] = "DATA_UNSAFE"
        reason = (
            f"DATA_UNSAFE: Newest M5 candle on {symbol} is stale: opened {forming_age_sec:.0f}s ago at "
            f"{diag['forming_utc_str']} UTC (threshold={max_candle_age}s)."
        )
        diag["reason"] = reason
        return False, reason, diag

    # Check Terminal History Cache Desync
    if candle_tick_lag_sec > (tf_seconds * 2):
        diag["market_state"] = "DATA_UNSAFE"
        reason = (
            f"DATA_UNSAFE: Newest candle on {symbol} lags broker tick by {candle_tick_lag_sec:.0f}s "
            f"(> {tf_seconds * 2}s). Terminal history cache syncing."
        )
        diag["reason"] = reason
        return False, reason, diag

    diag["market_state"] = "MARKET_OPEN"
    diag["valid"] = True
    diag["reason"] = "OK"
    return True, "OK", diag


def validate_market_data_freshness(
    symbol: str,
    tick,
    m5_df: pd.DataFrame,
    now_utc: datetime | None = None,
    stale_threshold_sec: int = 600,
    tf_seconds: int = 300,
) -> tuple[bool, str, dict]:
    """
    Backward-compatible wrapper for validate_symbol_market_data.
    """
    return validate_symbol_market_data(
        symbol=symbol,
        tick=tick,
        m5_df=m5_df,
        now_utc=now_utc,
        stale_threshold_sec=stale_threshold_sec,
        tf_seconds=tf_seconds,
    )
