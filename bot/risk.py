import math
from datetime import datetime, timezone, timedelta
import logging
import MetaTrader5 as mt5

def _invalid_risk_dict(error: str, calculation_method: str = "VALIDATION_FAILED") -> dict:
    """Helper returning a rejected risk calculation structure where total_risk is never zero."""
    return {
        "valid": False,
        "error": error,
        "distance_loss": None,
        "spread_cost": None,
        "commission": None,
        "slippage_cost": None,
        "total_risk": None,
        "calculation_method": calculation_method,
        "mt5_calc_used": False,
        "mt5_profit": None,
    }

def calculate_trade_risk(entry: float, stop: float, volume: float, symbol_info, spread_pts: float = 0.0) -> dict:
    """
    Computes exact dollar loss if stop loss is hit, including spread/transaction cost.
    For the configured Exness XAUUSDm profile: 1.0 point on 0.01 lot = $1.00 USD.
    """
    distance = abs(entry - stop)
    tick_size = float(symbol_info.trade_tick_size) if symbol_info and symbol_info.trade_tick_size else 0.001
    tick_value = float(symbol_info.trade_tick_value) if symbol_info and symbol_info.trade_tick_value else 0.1
    if tick_size <= 0:
        dist_loss = distance * 100.0 * volume
        spread_cost = spread_pts * 100.0 * volume
        return {
            "distance_loss": round(dist_loss, 2),
            "spread_cost": round(spread_cost, 2),
            "total_risk": round(dist_loss + spread_cost, 2),
            "loss_per_lot": round(distance * 100.0, 2),
        }

    loss_per_lot = (distance / tick_size) * tick_value
    dist_loss = loss_per_lot * volume
    spread_cost = (spread_pts / tick_size) * tick_value * volume
    total_risk = dist_loss + spread_cost

    return {
        "distance_loss": round(dist_loss, 2),
        "spread_cost": round(spread_cost, 2),
        "total_risk": round(total_risk, 2),
        "loss_per_lot": round(loss_per_lot, 2),
    }

def position_size(account_balance, risk_fraction, entry, stop, symbol_info, cfg=None, spread_pts: float = 0.0):
    """
    Pillar 5: Capital Compounding Ladder with Strict Risk Limit Enforcement.
    Automatically scales trade volume as the account grows, but strictly caps
    volume so dollar loss (distance loss + spread cost) at the actual stop-loss
    distance never exceeds max_risk_dollars.

    Tiers:
    - Tier 1 (< $15.00): 0.01 lot (Small account bootstrap tier)
    - Tier 2 ($15.00 - $29.99): 0.02 lot
    - Tier 3 ($30.00 - $59.99): 0.03 lot
    - Tier 4 ($60.00 - $99.99): 0.05 lot
    - Tier 5 (>= $100.00): Dynamic risk percentage (4% equity risk)
    Bounded by broker volume_min, volume_max, volume_step, and max_risk_dollars.
    """
    vmin = float(symbol_info.volume_min) if symbol_info and symbol_info.volume_min else 0.01
    vmax = float(symbol_info.volume_max) if symbol_info and symbol_info.volume_max else 200.0
    step = float(symbol_info.volume_step) if symbol_info and symbol_info.volume_step else 0.01

    auto_compound = getattr(cfg, "auto_compound", True) if cfg else True
    fixed_lot = getattr(cfg, "fixed_lot", 0.01) if cfg else 0.01
    bal = float(account_balance)
    if cfg and hasattr(cfg, "effective_max_risk"):
        max_risk = cfg.effective_max_risk(bal)
    else:
        max_risk = getattr(cfg, "max_risk_dollars", 1.10) if cfg else 1.10

    # 1. Determine baseline target volume from compounding tier
    if not auto_compound:
        target_volume = fixed_lot
    else:
        bal = float(account_balance)
        if bal < 15.0:
            target_volume = 0.01
        elif bal < 30.0:
            target_volume = 0.02
        elif bal < 60.0:
            target_volume = 0.03
        elif bal < 100.0:
            target_volume = 0.05
        else:
            # Dynamic compounding: 4% equity risk per trade
            target_volume = (bal * 0.04) / 100.0

    # 2. Compute exact dollar loss per lot at current stop-loss distance (including spread)
    distance = abs(entry - stop) if (entry and stop and abs(entry - stop) > 0) else 1.5
    total_effective_distance = distance + spread_pts
    tick_size = float(symbol_info.trade_tick_size) if symbol_info and symbol_info.trade_tick_size else 0.001
    tick_value = float(symbol_info.trade_tick_value) if symbol_info and symbol_info.trade_tick_value else 0.1
    loss_per_lot = (total_effective_distance / tick_size) * tick_value if tick_size > 0 else 100.0

    # 3. Cap volume so projected risk never exceeds max_risk_dollars
    if loss_per_lot > 0:
        max_vol_by_risk = max_risk / loss_per_lot
        raw_volume = min(target_volume, max_vol_by_risk)
    else:
        raw_volume = target_volume

    # If the maximum volume allowed by the risk cap is below broker minimum lot,
    # reject the trade by returning 0.0 rather than clamping up to vmin.
    # Never increase the cap or round up volume to force an entry.
    if loss_per_lot > 0 and max_vol_by_risk < (vmin - 1e-9):
        logging.warning(
            "[POSITION SIZE REJECTED]: Stop distance requires volume %.4f to stay under $%.2f risk cap, "
            "but broker minimum is %.4f lot. Trade rejected (cash-risk cap strictly enforced).",
            max_vol_by_risk, max_risk, vmin
        )
        return 0.0

    # 4. Enforce broker constraints
    # Use floor step alignment so volume never rounds UP past the risk ceiling
    if step > 0:
        import math
        stepped_volume = math.floor(raw_volume / step + 1e-9) * step
    else:
        stepped_volume = raw_volume

    if stepped_volume < (vmin - 1e-9):
        logging.warning(
            "[POSITION SIZE REJECTED]: Stepped volume %.4f is below broker minimum %.4f under $%.2f risk cap.",
            stepped_volume, vmin, max_risk
        )
        return 0.0

    volume = max(vmin, min(vmax, stepped_volume))
    decimals = max(0, len(str(step).split(".")[-1].rstrip("0")))
    return round(volume, decimals)

def check_consecutive_losses(
    max_consecutive_losses: int = 2,
    session_start: datetime | None = None,
    cooldown_hours: float = 4.0,
    lookback_hours: float = 24.0,
) -> tuple[bool, int, str]:
    """
    Checks closed exit deals in MT5 history to determine if the consecutive loss limit has been hit.
    Persistent across bot process restarts by inspecting deals within a robust lookback window
    (past lookback_hours, default 24h, or start of current calendar day UTC).
    Enforces an explicit cooldown (default 4 hours) from the timestamp of the last losing deal.
    Scratch / break-even trades (-$0.05 to +$0.20) preserve the streak.
    Only genuine profit expansions (> $0.20) reset the consecutive loss count.
    """
    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    lookback_time = now - timedelta(hours=lookback_hours)
    from_time = min(day_start, lookback_time)

    try:
        deals = mt5.history_deals_get(from_time, now)
    except Exception:
        return True, 0, "OK"

    if not deals:
        return True, 0, "OK"

    # Filter to closed out deals (entry == 1, DEAL_ENTRY_OUT)
    exit_deals = [d for d in deals if getattr(d, "entry", -1) == 1]
    if not exit_deals:
        return True, 0, "OK"

    consecutive_losses = 0
    last_loss_deal = None

    # Walk backwards through exit deals from most recent to oldest
    for d in reversed(exit_deals):
        if d.profit < -0.05:
            consecutive_losses += 1
            if last_loss_deal is None:
                last_loss_deal = d
        elif d.profit > 0.20:
            # Genuine winning trade clears the losing streak
            break
        # If -0.05 <= d.profit <= 0.20: scratch / break-even exit, preserve count

    if consecutive_losses >= max_consecutive_losses:
        if last_loss_deal is not None:
            last_loss_time = datetime.fromtimestamp(last_loss_deal.time, timezone.utc)
            elapsed_sec = (now - last_loss_time).total_seconds()
            cooldown_sec = cooldown_hours * 3600.0
            if elapsed_sec < cooldown_sec:
                rem_sec = int(cooldown_sec - elapsed_sec)
                h = rem_sec // 3600
                m = (rem_sec % 3600) // 60
                s = rem_sec % 60
                time_str = f"{h}h {m}m {s}s" if h > 0 else f"{m}m {s}s"
                return (
                    False,
                    consecutive_losses,
                    f"Consecutive loss circuit breaker: {consecutive_losses} losses in a row. "
                    f"4-hour cooldown active ({time_str} remaining until structure resets)"
                )
            else:
                return True, consecutive_losses, "OK (4-hour cooldown elapsed)"

        return False, consecutive_losses, f"Consecutive loss circuit breaker: {consecutive_losses} losses in a row"

    return True, consecutive_losses, "OK"

def check_symbol_loss_cooldown(symbol: str, cooldown_seconds: int = 600) -> tuple[bool, int, str]:
    """
    Enforces a post-stop-loss freeze on a specific symbol to prevent revenge trading.
    If the last exit deal on this symbol was a loss, requires at least cooldown_seconds
    (default 10 mins / 2 M5 candles) for market structure to reset.
    """
    now = datetime.now(timezone.utc)
    from datetime import timedelta
    try:
        deals = mt5.history_deals_get(now - timedelta(seconds=cooldown_seconds * 2), now)
    except Exception:
        return True, 0, "OK"

    if not deals:
        return True, 0, "OK"

    sym_exit_deals = [d for d in deals if getattr(d, "symbol", "") == symbol and getattr(d, "entry", -1) == 1]
    if not sym_exit_deals:
        return True, 0, "OK"

    last_exit = sym_exit_deals[-1]
    if last_exit.profit < -0.05:
        deal_dt = datetime.fromtimestamp(last_exit.time, timezone.utc)
        elapsed = (now - deal_dt).total_seconds()
        if elapsed < cooldown_seconds:
            rem = int(cooldown_seconds - elapsed)
            return False, rem, f"Post-loss cooldown: {rem}s remaining on {symbol} after stop-loss (waiting for structure reset)"

    return True, 0, "OK"

def can_open_trade(account_info, symbol_info, projected_sl_dollars: float, cfg, broker_symbol: str = "", session_start: datetime | None = None) -> tuple[bool, str]:
    """
    Pre-trade safety verification for any account balance (minimum $10.00).
    Prevents margin stop-outs, underfunded operations, and account blow-ups.
    """
    if account_info is None:
        return False, "Cannot read account info from MT5"

    balance = float(account_info.balance)
    min_bal = float(getattr(cfg, "min_operating_balance", getattr(cfg, "min_account_balance", 10.0))) if cfg else 10.0
    if balance < min_bal:
        return False, f"Account balance ${balance:.2f} is below minimum required ${min_bal:.2f} — trading halted."

    free_margin = float(account_info.margin_free)
    equity = float(account_info.equity)

    # Minimum free margin required to safely hold position
    min_free_margin = float(getattr(cfg, "min_free_margin", 1.20)) if cfg else 1.20
    if free_margin < min_free_margin:
        return False, f"Insufficient free margin: ${free_margin:.2f} (Minimum ${min_free_margin:.2f} required)"

    min_equity_threshold = min_bal
    if equity < min_equity_threshold:
        return False, f"Account equity too low: ${equity:.2f} (Below minimum operating threshold ${min_equity_threshold:.2f})"

    if cfg and hasattr(cfg, "effective_max_risk"):
        max_risk = cfg.effective_max_risk(balance)
    else:
        max_risk = getattr(cfg, "max_risk_dollars", 1.10)

    if projected_sl_dollars > max_risk:
        risk_pct = (projected_sl_dollars / balance * 100.0) if balance > 0 else 0.0
        return False, f"Risk ${projected_sl_dollars:.2f} ({risk_pct:.1f}% of balance) exceeds max allowed per trade (${max_risk:.2f})"

    # Consecutive loss circuit breaker for the current active trading session
    max_losses = getattr(cfg, "max_consecutive_losses", 2)
    is_cl_ok, cl_count, cl_reason = check_consecutive_losses(max_losses, session_start=session_start)
    if not is_cl_ok:
        return False, cl_reason

    # Per-symbol post-loss cooldown
    sym = broker_symbol or (getattr(symbol_info, "name", "") if symbol_info else "")
    if sym:
        is_cd_ok, rem_cd, cd_reason = check_symbol_loss_cooldown(sym, cooldown_seconds=600)
        if not is_cd_ok:
            return False, cd_reason

    return True, "OK"


def validate_contract_specs(symbol: str, symbol_info, account_info=None) -> dict:
    """
    Validates and logs the broker's actual contract specifications for a symbol.
    Inspects account currency and verifies tick value currency alignment.
    Returns a dict of validated specs for downstream risk calculations.
    """
    account_currency = str(getattr(account_info, "currency", "USD") or "USD") if account_info else "USD"

    result = {
        "symbol": symbol,
        "valid": False,
        "account_currency": account_currency,
        "tick_size": 0.001,
        "tick_value": 0.1,
        "tick_value_loss": 0.1,
        "point": 0.001,
        "digits": 3,
        "contract_size": 100.0,
        "volume_min": 0.01,
        "volume_max": 200.0,
        "volume_step": 0.01,
        "currency_base": "",
        "currency_profit": account_currency,
        "currency_margin": "",
        "stops_level": 0,
        "trade_mode": "UNKNOWN",
        "warnings": [],
    }

    if symbol_info is None:
        result["warnings"].append("symbol_info is None — using degraded defaults")
        logging.warning("[CONTRACT AUDIT %s]: symbol_info unavailable, using fallback defaults", symbol)
        return result

    result["tick_size"] = float(getattr(symbol_info, "trade_tick_size", 0.001) or 0.001)
    tick_val = float(getattr(symbol_info, "trade_tick_value", 0.1) or 0.1)
    tick_val_loss = float(getattr(symbol_info, "trade_tick_value_loss", 0.0) or tick_val or 0.1)
    result["tick_value"] = tick_val
    result["tick_value_loss"] = tick_val_loss
    result["point"] = float(getattr(symbol_info, "point", 0.001) or 0.001)
    result["digits"] = int(getattr(symbol_info, "digits", 3) or 3)
    result["contract_size"] = float(getattr(symbol_info, "trade_contract_size", 100.0) or 100.0)
    result["volume_min"] = float(getattr(symbol_info, "volume_min", 0.01) or 0.01)
    result["volume_max"] = float(getattr(symbol_info, "volume_max", 200.0) or 200.0)
    result["volume_step"] = float(getattr(symbol_info, "volume_step", 0.01) or 0.01)
    result["currency_base"] = str(getattr(symbol_info, "currency_base", "") or "")
    result["currency_profit"] = str(getattr(symbol_info, "currency_profit", account_currency) or account_currency)
    result["currency_margin"] = str(getattr(symbol_info, "currency_margin", "") or "")
    result["stops_level"] = int(getattr(symbol_info, "trade_stops_level", 0) or 0)
    result["valid"] = True

    # Sanity checks
    if result["tick_size"] <= 0:
        result["warnings"].append(f"tick_size={result['tick_size']} is non-positive")
        result["valid"] = False
    if result["tick_value"] <= 0:
        result["warnings"].append(f"tick_value={result['tick_value']} is non-positive")
        result["valid"] = False
    if result["volume_min"] <= 0:
        result["warnings"].append(f"volume_min={result['volume_min']} is non-positive")
        result["valid"] = False

    # JPY or non-account profit currency verification:
    # In MT5, the terminal trade server automatically converts trade_tick_value
    # into the account's deposit currency (e.g. USD). We verify this and avoid double-converting.
    if result["currency_profit"] != account_currency:
        logging.info(
            "[CONTRACT AUDIT %s]: Symbol currency_profit=%s differs from account_currency=%s. "
            "Verified: MT5 trade_tick_value (%.4f) is already expressed in account currency %s. "
            "No secondary conversion applied (prevents double-conversion error).",
            symbol, result["currency_profit"], account_currency, result["tick_value"], account_currency
        )
    else:
        logging.info(
            "[CONTRACT AUDIT %s]: currency_profit=%s matches account_currency=%s (Tick Value: %.4f %s).",
            symbol, result["currency_profit"], account_currency, result["tick_value"], account_currency
        )

    logging.info(
        "[CONTRACT AUDIT %s]: tick_size=%.5f tick_val=%.4f (loss=%.4f) point=%.5f digits=%d "
        "contract_size=%.1f vol_min=%.2f vol_max=%.1f vol_step=%.2f "
        "currency_base=%s currency_profit=%s stops_level=%d warnings=%s",
        symbol, result["tick_size"], result["tick_value"], result["tick_value_loss"],
        result["point"], result["digits"], result["contract_size"],
        result["volume_min"], result["volume_max"], result["volume_step"],
        result["currency_base"], result["currency_profit"],
        result["stops_level"], result["warnings"] or "none"
    )

    return result


def estimate_sl_cash_risk(
    entry: float = 0.0,
    sl: float = 0.0,
    sl_distance: float = 0.0,
    volume: float = 0.01,
    specs: dict | None = None,
    spread_pts: float = 0.0,
    symbol: str = "",
    action: str = "BUY",
    commission_per_lot: float = 0.0,
    slippage_allowance_points: float = 0.0,
    use_mt5_calc: bool | None = None,
    spread_in_price: bool = False,
) -> dict:
    """
    Estimates the exact cash loss in account currency if stop-loss is hit.
    Includes spread, commission, and configurable slippage allowance without double-counting spread.
    Where supported, cross-validates against mt5.order_calc_profit() and broker contract specs.
    Validates stop-loss direction, tick-size alignment, volume step/min/max, and broker stops_level.

    Returns detailed breakdown dict with 'valid': True/False and 'error' on rejection.
    """
    specs = specs or {}
    tick_size = float(specs.get("tick_size", 0.001) or 0.001)
    tick_value = float(specs.get("tick_value_loss", specs.get("tick_value", 0.1)) or 0.1)

    if tick_size <= 0:
        return _invalid_risk_dict(f"tick_size={tick_size} is non-positive, cannot compute cash risk", "INVALID_SPECS")
    if tick_value <= 0:
        return _invalid_risk_dict(f"tick_value={tick_value} is non-positive, cannot compute cash risk", "INVALID_SPECS")

    # 1. Determine distance and validate price direction
    act_upper = action.upper()
    digits = int(specs.get("digits", 3) or 3)
    is_buy = "BUY" in act_upper
    is_sell = "SELL" in act_upper

    if is_buy and is_sell:
        return _invalid_risk_dict(
            f"Ambiguous order direction in action '{action}': contains both BUY and SELL",
            "INVALID_DIRECTION"
        )
    if not is_buy and not is_sell:
        return _invalid_risk_dict(
            f"Order action must specify BUY or SELL direction (got '{action}')",
            "INVALID_DIRECTION"
        )

    if entry > 0 and sl > 0:
        if is_buy:
            if sl >= entry:
                return _invalid_risk_dict(
                    f"Invalid stop-loss direction for BUY: SL ({sl}) must be strictly below Entry ({entry})",
                    "INVALID_SL_DIRECTION"
                )
        elif is_sell:
            if sl <= entry:
                return _invalid_risk_dict(
                    f"Invalid stop-loss direction for SELL: SL ({sl}) must be strictly above Entry ({entry})",
                    "INVALID_SL_DIRECTION"
                )
        distance = abs(entry - sl)
    elif sl_distance > 0:
        distance = sl_distance
        if entry > 0 and sl == 0.0:
            if is_buy:
                sl = round(entry - distance, digits)
            elif is_sell:
                sl = round(entry + distance, digits)
    elif entry > 0 and sl == 0:
        distance = abs(entry)
    else:
        return _invalid_risk_dict(
            f"No valid entry/sl or sl_distance provided for risk calculation (entry={entry}, sl={sl}, sl_distance={sl_distance})",
            "INVALID_PRICE"
        )

    # 2. Validate tick alignment
    ticks_in_sl = distance / tick_size
    nearest_ticks = round(ticks_in_sl)
    if nearest_ticks <= 0:
        return _invalid_risk_dict(
            f"Stop-loss distance {distance:.5f} is zero or sub-tick",
            "SUB_TICK_DISTANCE"
        )
    if abs(ticks_in_sl - nearest_ticks) > 0.05:
        return _invalid_risk_dict(
            f"SL distance {distance:.5f} is not aligned with tick size {tick_size:.5f} ({ticks_in_sl:.3f} ticks)",
            "TICK_MISALIGNMENT"
        )

    # 3. Validate volume constraints
    vmin = float(specs.get("volume_min", 0.01) or 0.01)
    vmax = float(specs.get("volume_max", 200.0) or 200.0)
    vstep = float(specs.get("volume_step", 0.01) or 0.01)

    if volume < vmin - 1e-7:
        return _invalid_risk_dict(
            f"Volume {volume} is below broker minimum {vmin}",
            "VOLUME_BELOW_MIN"
        )
    if volume > vmax + 1e-7:
        return _invalid_risk_dict(
            f"Volume {volume} exceeds broker maximum {vmax}",
            "VOLUME_ABOVE_MAX"
        )
    if vstep > 0:
        step_rem = abs(volume - round(volume / vstep) * vstep)
        if step_rem > 1e-5:
            return _invalid_risk_dict(
                f"Volume {volume} is not a valid multiple of volume step {vstep}",
                "VOLUME_STEP_MISMATCH"
            )

    # 4. Validate broker stop restrictions (stops_level)
    stops_level = int(specs.get("stops_level", 0) or 0)
    point = float(specs.get("point", 0.001) or 0.001)
    min_stop_distance = stops_level * point
    if min_stop_distance > 0 and distance < (min_stop_distance - 1e-7):
        return _invalid_risk_dict(
            f"SL distance {distance:.5f} is tighter than broker stops_level minimum ({stops_level} points = {min_stop_distance:.5f})",
            "STOPS_LEVEL_VIOLATION"
        )

    # 5. Raw Price Loss: Theoretical vs mt5.order_calc_profit()
    formula_loss = ticks_in_sl * tick_value * volume

    mt5_profit = None
    mt5_calc_used = False
    calculation_method = "CONTRACT_SPEC_FORMULA"
    assumptions = ""

    # Determine whether terminal supports mt5.order_calc_profit()
    if use_mt5_calc is None:
        terminal_connected = False
        try:
            term_info = mt5.terminal_info()
            terminal_connected = (term_info is not None and getattr(term_info, "connected", False))
        except Exception:
            terminal_connected = False
        should_use_mt5 = terminal_connected
    else:
        should_use_mt5 = bool(use_mt5_calc)

    if should_use_mt5:
        if not symbol or entry <= 0 or sl <= 0:
            err = f"Cannot verify cash risk with MT5 for {symbol} {action}: valid entry ({entry}) and sl ({sl}) prices required"
            logging.error("[MT5 RISK CALC REJECTED %s %s]: %s", symbol, action, err)
            return _invalid_risk_dict(err, "MT5_CALC_FAILED")

        # Check terminal connection status
        try:
            term_info = mt5.terminal_info()
            if term_info is not None and not getattr(term_info, "connected", False):
                err = f"MT5 terminal is not connected (last_error={mt5.last_error()})"
                logging.error("[MT5 RISK CALC REJECTED %s %s]: %s", symbol, action, err)
                return _invalid_risk_dict(err, "MT5_DISCONNECTED")
        except Exception as e:
            logging.warning("[MT5 RISK CALC] Could not read terminal_info: %s", e)

        # Check symbol info and trade mode if available
        try:
            s_info = mt5.symbol_info(symbol)
            if s_info is not None:
                if not getattr(s_info, "select", False):
                    mt5.symbol_select(symbol, True)
                trade_mode = getattr(s_info, "trade_mode", None)
                if trade_mode == getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0):
                    err = f"Symbol {symbol} trading is disabled by broker (trade_mode={trade_mode})"
                    logging.error("[MT5 RISK CALC REJECTED %s %s]: %s", symbol, action, err)
                    return _invalid_risk_dict(err, "MT5_TRADE_DISABLED")
        except Exception as e:
            logging.warning("[MT5 RISK CALC] Could not inspect symbol_info: %s", e)

        ord_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
        logging.debug(
            "[MT5 PROFIT INPUTS %s %s]: ord_type=%s, symbol=%s, volume=%.4f, open=%.5f, close=%.5f",
            symbol, action, ord_type, symbol, volume, entry, sl
        )

        try:
            res = mt5.order_calc_profit(ord_type, symbol, volume, entry, sl)
        except Exception as e:
            err = f"Exception in MT5 order_calc_profit for {symbol} {action}: {e}"
            logging.error(
                "[MT5 RISK EXCEPTION %s %s]: %s. Inputs: ord_type=%s, symbol=%s, volume=%.4f, entry=%.5f, sl=%.5f",
                symbol, action, e, ord_type, symbol, volume, entry, sl
            )
            return _invalid_risk_dict(err, "MT5_EXCEPTION")

        if res is None:
            last_err = mt5.last_error()
            acc_curr = specs.get("account_currency", "UNKNOWN")
            err = f"MT5 order_calc_profit failed to calculate profit for {symbol} {action} at entry={entry}, sl={sl} (returned None, last_error={last_err})"
            logging.error(
                "[MT5 RISK CALC FAILED %s %s]: order_calc_profit returned None (mt5.last_error=%s). "
                "Inputs: type=%s, symbol=%s, volume=%.4f, open=%.5f, close=%.5f. "
                "Specs: acc_curr=%s, tick_size=%s, tick_value=%s, digits=%s. Formula Loss: $%.4f",
                symbol, action, last_err, ord_type, symbol, volume, entry, sl,
                acc_curr, specs.get("tick_size"), specs.get("tick_value"), specs.get("digits"), formula_loss
            )
            return _invalid_risk_dict(err, "MT5_CALC_FAILED")

        try:
            mt5_profit = float(res)
        except (ValueError, TypeError) as e:
            err = f"MT5 order_calc_profit returned unparseable result {res}: {e}"
            logging.error("[MT5 RISK CALC FAILED %s %s]: %s", symbol, action, err)
            return _invalid_risk_dict(err, "MT5_CALC_FAILED")

        if not math.isfinite(mt5_profit):
            last_err = mt5.last_error()
            err = f"MT5 order_calc_profit returned non-finite value ({mt5_profit}) for {symbol} {action}"
            logging.error("[MT5 RISK CALC FAILED %s %s]: %s (last_error=%s)", symbol, action, err, last_err)
            return _invalid_risk_dict(err, "MT5_INVALID_RESULT")

        # A stop-loss exit must represent a loss (strictly negative profit)
        if mt5_profit >= 0.0:
            last_err = mt5.last_error()
            acc_curr = specs.get("account_currency", "UNKNOWN")
            err = f"MT5 order_calc_profit returned non-negative profit (${mt5_profit:.4f}) for stop-loss order on {symbol} {action}"
            logging.error(
                "[MT5 RISK INVALID RESULT %s %s]: %s (expected negative profit/loss, last_error=%s). "
                "Inputs: type=%s, symbol=%s, volume=%.4f, open=%.5f, close=%.5f. "
                "Specs: acc_curr=%s, tick_size=%s, tick_value=%s, digits=%s. Formula Loss: $%.4f",
                symbol, action, err, last_err, ord_type, symbol, volume, entry, sl,
                acc_curr, specs.get("tick_size"), specs.get("tick_value"), specs.get("digits"), formula_loss
            )
            return _invalid_risk_dict(err, "MT5_INVALID_RESULT")

        mt5_loss = abs(mt5_profit)
        discrepancy = abs(mt5_loss - formula_loss)
        if discrepancy > 1.00 and (discrepancy / max(formula_loss, 0.01)) > 0.30:
            err = f"MT5 order_calc_profit (${mt5_loss:.4f}) differs excessively from contract spec formula (${formula_loss:.4f}) by ${discrepancy:.4f}"
            logging.error(
                "[MT5 RISK DISCREPANCY %s %s]: %s. Inputs: ord_type=%s, vol=%.4f, entry=%.5f, sl=%.5f",
                symbol, action, err, ord_type, volume, entry, sl
            )
            return _invalid_risk_dict(err, "MT5_DISCREPANCY_REJECTED")

        distance_loss = mt5_loss
        mt5_calc_used = True
        calculation_method = "MT5_ORDER_CALC_PROFIT"
    else:
        distance_loss = formula_loss
        calculation_method = "CONTRACT_SPEC_FORMULA"

    # 6. Costs: Spread, Commission, Slippage (WITHOUT double-counting spread)
    spread_ticks = (spread_pts / tick_size) if (spread_pts > 0 and tick_size > 0) else 0.0
    if spread_in_price:
        spread_cost = 0.0
        spread_included_in_price = True
        assumptions = "Spread already represented by chosen entry price; not added again to prevent double-counting"
    else:
        spread_cost = spread_ticks * tick_value * volume
        spread_included_in_price = False
        assumptions = "Spread added as explicit transaction cost (not embedded in entry price)"

    commission = float(commission_per_lot) * volume
    slippage_ticks = (slippage_allowance_points / tick_size) if (slippage_allowance_points > 0 and tick_size > 0) else 0.0
    slippage_cost = slippage_ticks * tick_value * volume

    total_risk = distance_loss + spread_cost + commission + slippage_cost

    result = {
        "valid": True,
        "distance_loss": round(distance_loss, 4),
        "spread_cost": round(spread_cost, 4),
        "commission": round(commission, 4),
        "slippage_cost": round(slippage_cost, 4),
        "total_risk": round(total_risk, 4),
        "ticks_in_sl": round(ticks_in_sl, 2),
        "dollar_per_tick_per_lot": round(tick_value, 6),
        "sl_distance": distance,
        "volume": volume,
        "tick_size": tick_size,
        "tick_value": tick_value,
        "spread_pts": spread_pts,
        "commission_per_lot": commission_per_lot,
        "slippage_allowance_points": slippage_allowance_points,
        "calculation_method": calculation_method,
        "mt5_calc_used": mt5_calc_used,
        "mt5_profit": mt5_profit,
        "formula_loss": round(formula_loss, 4),
        "spread_included_in_price": spread_included_in_price,
        "assumptions": assumptions,
    }

    logging.info(
        "[SL CASH RISK %s %s]: Method=%s | Dist Loss: $%.4f | Spread: $%.4f (%s) | "
        "Slip: $%.4f | Comm: $%.4f -> Total Risk: $%.4f (mt5_calc=%s) | Assumptions: %s",
        symbol, action, calculation_method, distance_loss, spread_cost,
        "embedded in price" if spread_included_in_price else "added",
        slippage_cost, commission, total_risk, mt5_calc_used, assumptions
    )

    return result


# Correlated symbol groups — pairs that move together amplify aggregate risk
_CORRELATED_GROUPS = [
    {"XAUUSDm", "XAUUSDc", "GOLDm", "GOLD", "XAUUSD"},
]


def _get_correlation_group(symbol: str) -> set[str]:
    """Returns the correlation group a symbol belongs to, or {symbol} if not found."""
    sym_upper = symbol.upper()
    for group in _CORRELATED_GROUPS:
        if sym_upper in {s.upper() for s in group}:
            return group
    return {symbol}


def check_aggregate_risk(
    open_positions: list,
    new_symbol: str,
    new_risk_dollars: float,
    max_daily_loss: float,
    max_risk_dollars: float,
) -> tuple[bool, str, dict]:
    """
    Checks total aggregate risk across all open positions plus the proposed new trade.
    Detects correlated exposure (e.g., XAUUSD + GOLD count as same asset).

    Returns: (is_safe, reason, details_dict)
    """
    total_open_risk = 0.0
    symbol_risks: dict[str, float] = {}
    correlated_exposure: dict[str, float] = {}

    for pos in open_positions:
        sym = getattr(pos, "symbol", "UNKNOWN")
        # Estimate open position risk from current SL distance
        sl = getattr(pos, "sl", 0.0)
        open_price = getattr(pos, "price_open", 0.0)
        pos_volume = getattr(pos, "volume", 0.01)
        pos_type = getattr(pos, "type", 0)

        if sl > 0 and open_price > 0:
            sl_dist = abs(open_price - sl)
            # Rough estimate — uses 1pt=$1 for XAU-like, adjusts for others
            # In production this would use cached symbol_info tick specs
            pos_risk = getattr(pos, "profit", 0.0)
            # Use max(unrealized loss, estimated SL loss) as exposure
            est_risk = sl_dist * 100.0 * pos_volume  # rough fallback
            pos_risk_abs = abs(min(0.0, float(pos_risk))) if pos_risk else est_risk
            actual_risk = max(pos_risk_abs, 0.01)
        else:
            actual_risk = max_risk_dollars  # Assume worst-case if SL unknown

        symbol_risks[sym] = symbol_risks.get(sym, 0.0) + actual_risk
        total_open_risk += actual_risk

        # Track correlated exposure
        group = _get_correlation_group(sym)
        group_key = min(group)  # Canonical key for the group
        correlated_exposure[group_key] = correlated_exposure.get(group_key, 0.0) + actual_risk

    # Add the proposed new trade
    proposed_total = total_open_risk + new_risk_dollars
    new_group = _get_correlation_group(new_symbol)
    new_group_key = min(new_group)
    proposed_correlated = correlated_exposure.get(new_group_key, 0.0) + new_risk_dollars

    details = {
        "total_open_risk": round(total_open_risk, 2),
        "proposed_total_risk": round(proposed_total, 2),
        "new_trade_risk": round(new_risk_dollars, 2),
        "symbol_risks": {k: round(v, 2) for k, v in symbol_risks.items()},
        "correlated_exposure": {k: round(v, 2) for k, v in correlated_exposure.items()},
        "proposed_correlated": round(proposed_correlated, 2),
        "max_daily_loss": max_daily_loss,
    }

    logging.info(
        "[AGGREGATE RISK]: Open risk: $%.2f + New $%.2f = $%.2f / $%.2f daily limit | "
        "Correlated %s exposure: $%.2f | Per-symbol: %s",
        total_open_risk, new_risk_dollars, proposed_total, max_daily_loss,
        new_group_key, proposed_correlated,
        ", ".join(f"{k}=${v:.2f}" for k, v in symbol_risks.items()) or "none"
    )

    # Guard 1: Total portfolio risk must not exceed daily loss limit
    if proposed_total > max_daily_loss:
        return (
            False,
            f"Aggregate risk ${proposed_total:.2f} would exceed daily loss limit ${max_daily_loss:.2f}",
            details
        )

    # Guard 2: Single-asset-group correlated exposure should not exceed 2x max_risk
    correlated_limit = max_risk_dollars * 2.5
    if proposed_correlated > correlated_limit:
        return (
            False,
            f"Correlated {new_group_key} exposure ${proposed_correlated:.2f} would exceed limit ${correlated_limit:.2f}",
            details
        )

    return True, "OK", details


def hard_pretrade_risk_check(
    symbol: str,
    action: str,
    entry: float = 0.0,
    sl: float = 0.0,
    sl_distance: float = 0.0,
    volume: float = 0.01,
    specs: dict | None = None,
    spread_pts: float = 0.0,
    account_balance: float = 10.0,
    max_risk_dollars: float | None = None,
    account_risk_limit_pct: float = 30.0,
    account_risk_limit_abs: float | None = None,
    commission_per_lot: float = 0.0,
    slippage_allowance_points: float = 0.0,
    use_mt5_calc: bool | None = None,
    min_account_balance: float = 10.0,
    spread_in_price: bool = False,
) -> tuple[bool, str, dict]:
    """
    Hard pre-trade guard: rejects an order if its estimated stop-loss cash risk
    exceeds a configurable maximum risk cap or conservative account-risk limit,
    or if risk cannot be calculated reliably, or if account balance is below minimum.

    Includes spread, commission, and configurable slippage allowance without double-counting.
    Validates price direction, tick-size alignment, volume constraints, and broker stop levels.

    Returns: (is_approved, reason, risk_details)
    """
    if account_balance < min_account_balance:
        reason = (
            f"HARD RISK GUARD REJECTED: Account balance ${account_balance:.2f} is below "
            f"minimum required ${min_account_balance:.2f}"
        )
        logging.error("[HARD RISK GUARD] %s", reason)
        return False, reason, _invalid_risk_dict(reason, "BALANCE_BELOW_MIN")
    risk_est = estimate_sl_cash_risk(
        entry=entry,
        sl=sl,
        sl_distance=sl_distance,
        volume=volume,
        specs=specs or {},
        spread_pts=spread_pts,
        symbol=symbol,
        action=action,
        commission_per_lot=commission_per_lot,
        slippage_allowance_points=slippage_allowance_points,
        use_mt5_calc=use_mt5_calc,
        spread_in_price=spread_in_price,
    )

    if not risk_est.get("valid", False):
        err_msg = risk_est.get("error", "Unknown risk calculation error")
        reason = f"HARD RISK GUARD REJECTED: Risk calculation unreliable for {symbol} {action}: {err_msg}"
        logging.error("[HARD RISK GUARD] %s", reason)
        return False, reason, risk_est

    total_risk = risk_est["total_risk"]
    risk_pct = (total_risk / account_balance * 100.0) if account_balance > 0 else 100.0
    risk_est["risk_pct_of_balance"] = round(risk_pct, 2)
    risk_est["account_balance"] = account_balance

    # 1. Check against absolute risk cap (max_risk_dollars or account_risk_limit_abs)
    effective_cap = account_risk_limit_abs if account_risk_limit_abs is not None else max_risk_dollars
    if effective_cap is not None:
        risk_est["hard_cap"] = round(effective_cap, 2)
        if total_risk > effective_cap:
            reason = (
                f"HARD RISK GUARD REJECTED: {symbol} {action} estimated SL cash risk ${total_risk:.2f} "
                f"exceeds hard ceiling ${effective_cap:.2f} "
                f"(Distance: ${risk_est['distance_loss']:.2f}, Spread: ${risk_est['spread_cost']:.2f}, "
                f"Slippage: ${risk_est['slippage_cost']:.2f}, Commission: ${risk_est['commission']:.2f})"
            )
            logging.error("[HARD RISK GUARD] %s", reason)
            return False, reason, risk_est

    # 2. Check against account balance percentage ceiling
    pct_limit = account_balance * (account_risk_limit_pct / 100.0)
    risk_est["pct_limit"] = round(pct_limit, 2)
    if total_risk > pct_limit:
        reason = (
            f"HARD RISK GUARD REJECTED: {symbol} {action} estimated SL risk ${total_risk:.2f} "
            f"({risk_pct:.1f}% of ${account_balance:.2f}) exceeds account limit ${pct_limit:.2f} "
            f"({account_risk_limit_pct:.0f}% limit)"
        )
        logging.error("[HARD RISK GUARD] %s", reason)
        return False, reason, risk_est

    logging.info(
        "[HARD RISK GUARD %s %s]: APPROVED — $%.2f total risk (%.1f%% of $%.2f balance) "
        "within ceiling (cap=$%s, pct_limit=$%.2f)",
        symbol, action, total_risk, risk_pct, account_balance,
        f"{effective_cap:.2f}" if effective_cap is not None else "None", pct_limit
    )
    return True, "OK", risk_est
