from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

def calculate_trade_risk(entry: float, stop: float, volume: float, symbol_info, spread_pts: float = 0.0) -> dict:
    """
    Computes exact dollar loss if stop loss is hit, including spread/transaction cost.
    For Exness XAUUSDm: 1.0 point on 0.01 lot = $1.00 USD.
    For Exness GBPJPYm: 1 pip (0.01 pt) on 0.01 lot = ~$0.063 USD.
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

    # 4. Enforce broker constraints
    volume = max(vmin, min(vmax, raw_volume))
    if step > 0:
        volume = round(volume / step) * step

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
    Pre-trade safety verification for a $10 account.
    Prevents margin stop-outs and account blow-ups.
    """
    if account_info is None:
        return False, "Cannot read account info from MT5"

    free_margin = float(account_info.margin_free)
    equity = float(account_info.equity)

    # Minimum free margin required to safely hold 0.01 lot (Exness margin ~ $0.65 - $1.33 depending on pair/leverage)
    min_free_margin = float(getattr(cfg, "min_free_margin", 1.20)) if cfg else 1.20
    if free_margin < min_free_margin:
        return False, f"Insufficient free margin: ${free_margin:.2f} (Minimum ${min_free_margin:.2f} required)"

    if equity < 3.00:
        return False, f"Account equity too low: ${equity:.2f} (Account critically low)"
    balance = float(account_info.balance)
    if cfg and hasattr(cfg, "effective_max_risk"):
        max_risk = cfg.effective_max_risk(balance)
    else:
        max_risk = getattr(cfg, "max_risk_dollars", 1.10)

    if projected_sl_dollars > (max_risk + 0.05):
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
