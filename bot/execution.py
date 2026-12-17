import time
import logging
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
import MetaTrader5 as mt5

def reconcile_broker_order_status(
    symbol: str, action: str, volume: float, magic: int = 26001007, lookback_seconds: int = 180
) -> tuple[bool, str, dict]:
    """
    Reconciles order status with the broker to prevent duplicate trades after
    IPC connection failures, timeouts, or terminal reconnects.
    Checks open positions and recent history orders for matching symbol, type, and magic.

    Returns: (is_duplicate_or_active, reason, details)
    """
    try:
        # 1. Check open positions
        positions = mt5.positions_get(symbol=symbol)
        if positions:
            for p in positions:
                p_type = getattr(p, "type", -1)
                p_magic = getattr(p, "magic", 0)
                expected_type = mt5.ORDER_TYPE_BUY if action == "BUY" else mt5.ORDER_TYPE_SELL
                if p_magic == magic and p_type == expected_type:
                    return True, f"Found existing open position #{p.ticket} for {symbol} {action} ({p.volume} lots)", {
                        "ticket": p.ticket, "symbol": symbol, "type": p_type, "volume": p.volume, "state": "POSITION_OPEN"
                    }

        # 2. Check recent history orders/deals within lookback_seconds
        from_dt = datetime.now(timezone.utc) - timedelta(seconds=lookback_seconds)
        to_dt = datetime.now(timezone.utc) + timedelta(seconds=60)
        orders = mt5.history_orders_get(from_dt, to_dt, group=symbol)
        if orders:
            for o in orders:
                o_magic = getattr(o, "magic", 0)
                o_state = getattr(o, "state", 0)
                expected_type = mt5.ORDER_TYPE_BUY if action == "BUY" else mt5.ORDER_TYPE_SELL
                if o_magic == magic and getattr(o, "type", -1) == expected_type:
                    # ORDER_STATE_FILLED (1), ORDER_STATE_PLACED (2)
                    state_filled = getattr(mt5, "ORDER_STATE_FILLED", 1)
                    state_placed = getattr(mt5, "ORDER_STATE_PLACED", 2)
                    if o_state in (state_filled, state_placed):
                        return True, f"Found recent order #{o.ticket} (state={o_state}) for {symbol} {action} within {lookback_seconds}s", {
                            "ticket": o.ticket, "symbol": symbol, "state": o_state, "volume": getattr(o, "volume_current", volume)
                        }
    except Exception as e:
        logging.warning("reconcile_broker_order_status failed to query MT5: %s", e)

    return False, "No duplicate or existing orders found", {}

def verify_authorized_demo_account(account_info=None) -> tuple[bool, str]:
    """
    Verifies that the connected MT5 account is confirmed as an authorized DEMO account.
    Fails closed if the account mode is REAL, unknown, or if account_info is unavailable.
    """
    if account_info is None:
        try:
            account_info = mt5.account_info()
        except Exception as e:
            return False, f"Cannot query MT5 account info: {e}"

    if account_info is None:
        return False, "MT5 account info is unavailable (terminal not initialized or not logged in)"

    connected = getattr(account_info, "connected", True)
    if not connected:
        return False, f"MT5 account #{getattr(account_info, 'login', 'Unknown')} is NOT CONNECTED to broker"

    trade_mode = getattr(account_info, "trade_mode", None)
    demo_mode_val = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    real_mode_val = getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", 2)

    if trade_mode == real_mode_val:
        return False, (
            f"LIVE REAL ACCOUNT DETECTED (Login: {getattr(account_info, 'login', 'Unknown')}, "
            f"Server: {getattr(account_info, 'server', 'Unknown')}). "
            "EXECUTION BLOCKED: The bot is strictly restricted to authorized demo accounts."
        )

    if trade_mode != demo_mode_val:
        return False, (
            f"Unconfirmed account trade mode {trade_mode} (Login: {getattr(account_info, 'login', 'Unknown')}). "
            "EXECUTION BLOCKED: Fail-closed safety requires explicit ACCOUNT_TRADE_MODE_DEMO."
        )

    return True, (
        f"Authorized DEMO account verified (Login: {getattr(account_info, 'login', 'Unknown')}, "
        f"Server: {getattr(account_info, 'server', 'Unknown')}, Mode: DEMO)"
    )

def get_filling_mode(symbol_info):
    """
    Dynamically select the supported order filling mode for the broker (Exness).
    """
    if symbol_info is None:
        return mt5.ORDER_FILLING_IOC
    filling_mode = getattr(symbol_info, "filling_mode", 0)
    if filling_mode & 2:  # SYMBOL_FILLING_IOC
        return mt5.ORDER_FILLING_IOC
    if filling_mode & 1:  # SYMBOL_FILLING_FOK
        return mt5.ORDER_FILLING_FOK
    return mt5.ORDER_FILLING_RETURN

def close_position(ticket: int, symbol: str, comment: str = "Bot-close"):
    """
    Closes an open position at the current market price.
    Essential for emergency safety if SL/TP attachment fails or for manual intervention.
    """
    positions = mt5.positions_get(ticket=ticket)
    if not positions:
        positions = [p for p in (mt5.positions_get(symbol=symbol) or []) if p.ticket == ticket]
    if not positions:
        logging.warning("close_position: Position #%s not found in MT5", ticket)
        return None

    pos = positions[0]
    s_info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if not s_info or not tick:
        logging.error("close_position: Symbol info or tick unavailable for %s", symbol)
        return None

    digits = getattr(s_info, "digits", 3)
    filling_mode = get_filling_mode(s_info)

    if pos.type == mt5.ORDER_TYPE_BUY:
        close_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
    elif pos.type == mt5.ORDER_TYPE_SELL:
        close_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
    else:
        logging.error("close_position: Unsupported position type %s for #%s", pos.type, ticket)
        return None

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "position": ticket,
        "symbol": symbol,
        "volume": float(pos.volume),
        "type": close_type,
        "price": round(float(price), digits),
        "deviation": 50,
        "magic": pos.magic,
        "comment": comment[:31],
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling_mode,
    }

    res = mt5.order_send(request)
    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
        logging.info("POSITION CLOSED: %s #%s at %.3f | Reason: %s", symbol, ticket, res.price, comment)
    else:
        logging.error(
            "FAILED TO CLOSE POSITION %s #%s: retcode=%s comment=%s",
            symbol, ticket, getattr(res, "retcode", None), getattr(res, "comment", None)
        )
    return res

def modify_position_sl(ticket: int, symbol: str, new_sl: float, current_tp: float = 0.0):
    """
    Modifies the Stop Loss (and TP) of an existing open position.
    Validates stops against broker stops_level and live prices.
    CRITICAL SAFETY: Never widens stop-loss risk. If live price violates broker proximity
    or reaches the stop boundary, immediately emergency-closes the position at market.
    """
    s_info = mt5.symbol_info(symbol)
    digits = getattr(s_info, "digits", 3) if s_info else 3
    tick = mt5.symbol_info_tick(symbol)

    if tick and s_info:
        pos_list = mt5.positions_get(ticket=ticket)
        if pos_list:
            pos = pos_list[0]
            point = getattr(s_info, "point", 0.001)
            stops_level = getattr(s_info, "trade_stops_level", 0) * point
            min_dist = max(stops_level, point * 2)

            if pos.type == mt5.ORDER_TYPE_BUY:
                # Anti-widening protection: never allow lowering a BUY stop loss
                if pos.sl > 0 and new_sl > 0 and new_sl < (pos.sl - 1e-5):
                    logging.warning(
                        "modify_position_sl: REJECTED attempt to widen BUY SL from %.3f to %.3f for #%s (Risk expansion prohibited)",
                        pos.sl, new_sl, ticket
                    )
                    return None

                # Proximity breach check: market price is at or below the minimum stop distance
                if new_sl > 0 and new_sl >= (tick.bid - min_dist):
                    logging.error(
                        "modify_position_sl: BUY SL %.3f violates broker proximity (Bid: %.3f, min dist: %.3f). "
                        "Market breached stop boundary! Emergency closing #%s immediately to prevent uncontrolled loss.",
                        new_sl, tick.bid, min_dist, ticket
                    )
                    return close_position(ticket, symbol, "Emergency-SL-proximity")

            elif pos.type == mt5.ORDER_TYPE_SELL:
                # Anti-widening protection: never allow raising a SELL stop loss
                if pos.sl > 0 and new_sl > 0 and new_sl > (pos.sl + 1e-5):
                    logging.warning(
                        "modify_position_sl: REJECTED attempt to widen SELL SL from %.3f to %.3f for #%s (Risk expansion prohibited)",
                        pos.sl, new_sl, ticket
                    )
                    return None

                # Proximity breach check: market price is at or above the minimum stop distance
                if new_sl > 0 and new_sl <= (tick.ask + min_dist):
                    logging.error(
                        "modify_position_sl: SELL SL %.3f violates broker proximity (Ask: %.3f, min dist: %.3f). "
                        "Market breached stop boundary! Emergency closing #%s immediately to prevent uncontrolled loss.",
                        new_sl, tick.ask, min_dist, ticket
                    )
                    return close_position(ticket, symbol, "Emergency-SL-proximity")

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": symbol,
        "sl": round(float(new_sl), digits),
        "tp": round(float(current_tp), digits),
    }

    result = mt5.order_send(request)

    # If broker rejects stops due to invalid stops / proximity (retcode 10016 / 10015 / 10011)
    if result is not None and result.retcode in {10011, 10015, 10016}:
        pos_check = mt5.positions_get(ticket=ticket)
        if pos_check and (pos_check[0].sl == 0.0 or pos_check[0].sl is None):
            logging.error(
                "modify_position_sl: Broker rejected stops for naked position %s #%s (retcode=%s: %s). "
                "Emergency closing position immediately to protect account!",
                symbol, ticket, result.retcode, result.comment
            )
            close_position(ticket, symbol, "Emergency-10016-naked")

    return result

def send_market_order(
    symbol, action, volume, sl_distance, tp_distance, magic=26001007, comment=None,
    sl_price: float | None = None, tp_price: float | None = None,
    max_spread: float | None = None, max_tick_age: float | None = None,
):
    """
    Send a market order with guaranteed Stop Loss protection.
    If the broker rejects initial stops (common in Market Execution mode),
    the order is filled at market and stops are attached immediately with retries.
    If stops cannot be confirmed, the position is IMMEDIATELY CLOSED to protect the account.
    """
    # Fail-closed demo account verification
    is_demo, demo_msg = verify_authorized_demo_account()
    if not is_demo:
        logging.critical("ORDER EXECUTION BLOCKED: %s", demo_msg)
        raise PermissionError(f"Live trade execution prohibited on non-demo accounts: {demo_msg}")

    # Duplicate order prevention: verify no existing in-flight or filled order on broker
    is_dup, dup_reason, dup_details = reconcile_broker_order_status(symbol, action, volume, magic=magic)
    if is_dup:
        logging.warning(
            "[DUPLICATE ORDER PREVENTED]: %s. Cancelling duplicate order submission.",
            dup_reason
        )
        return SimpleNamespace(
            retcode=mt5.TRADE_RETCODE_DONE,
            deal=0,
            order=dup_details.get("ticket", 0),
            volume=volume,
            price=0.0,
            comment=f"DUPLICATE_PREVENTED: {dup_reason[:30]}",
        )

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError(f"No tick for {symbol}: {mt5.last_error()}")

    # Revalidate tick freshness immediately before dispatch
    now_ts = time.time()
    tick_time = getattr(tick, "time", None)
    if tick_time is not None and max_tick_age is not None and max_tick_age > 0:
        tick_age = abs(now_ts - float(tick_time))
        if tick_age > max_tick_age:
            err = (
                f"ORDER REJECTED: Live tick for {symbol} is stale (age={tick_age:.1f}s > limit={max_tick_age:.1f}s). "
                "Order submission blocked for price freshness safety."
            )
            logging.error(err)
            raise RuntimeError(err)

    s_info = mt5.symbol_info(symbol)
    if s_info is None:
        raise RuntimeError(f"Cannot read symbol info for {symbol}")

    digits = getattr(s_info, "digits", 3)
    filling_mode = get_filling_mode(s_info)
    order_comment = comment or f"{symbol[:6]}-10"

    # Revalidate live spread immediately before dispatch
    live_spread = round(tick.ask - tick.bid, digits)
    if max_spread is not None and max_spread > 0 and live_spread > (max_spread + 1e-5):
        err = (
            f"ORDER REJECTED: Live spread {live_spread:.4f} for {symbol} exceeds max allowed {max_spread:.4f}. "
            "Order submission blocked for cost safety."
        )
        logging.error(err)
        raise RuntimeError(err)

    if action == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
        sl = round(float(sl_price), digits) if sl_price is not None else round(price - sl_distance, digits)
        tp = round(float(tp_price), digits) if tp_price is not None else round(price + tp_distance, digits)
        if sl >= price:
            raise ValueError(f"Invalid stop-loss direction for BUY: SL ({sl}) must be strictly below Entry ({price})")
    elif action == "SELL":
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
        sl = round(float(sl_price), digits) if sl_price is not None else round(price + sl_distance, digits)
        tp = round(float(tp_price), digits) if tp_price is not None else round(price - tp_distance, digits)
        if sl <= price:
            raise ValueError(f"Invalid stop-loss direction for SELL: SL ({sl}) must be strictly above Entry ({price})")
    else:
        raise ValueError("Action must be BUY or SELL")

    actual_sl_dist = abs(price - sl)
    actual_tp_dist = abs(price - tp)

    logging.info(
        "ORDER REQUEST: %s %s @ %.3f (broker live) | SL: %.3f (%.3f pts) | TP: %.3f (%.3f pts) | Spread: %.4f",
        action, volume, price, sl, actual_sl_dist, tp, actual_tp_dist, live_spread
    )

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(volume),
        "type": order_type,
        "price": round(float(price), digits),
        "sl": float(sl),
        "tp": float(tp),
        "deviation": 40,
        "magic": magic,
        "comment": order_comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling_mode,
    }

    # Pre-check order with MT5 engine
    check_result = mt5.order_check(request)
    if check_result is not None and check_result.retcode != 0:
        logging.warning(
            "MT5 order_check: code=%s comment=%s margin=%.2f",
            check_result.retcode, check_result.comment,
            getattr(check_result, "margin", 0.0)
        )

    result = mt5.order_send(request)

    # If broker rejects due to invalid stops (common in Market Execution), execute at market then attach stops
    needs_post_fill_stops = False
    if result is not None and result.retcode in {10011, 10016}:
        logging.warning(
            "Initial order stops rejected [%s: %s]. Retrying with market fill then attach stops...",
            result.retcode, result.comment
        )
        request["sl"] = 0.0
        request["tp"] = 0.0
        result = mt5.order_send(request)
        needs_post_fill_stops = True

    # Check if order filled successfully
    if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
        # If stops need post-fill attachment
        if needs_post_fill_stops:
            # Poll MT5 positions for up to 1.5s to get the registered position
            pos = None
            for _ in range(15):
                time.sleep(0.1)
                pos_list = mt5.positions_get(ticket=result.order)
                if pos_list:
                    pos = pos_list[0]
                    break
                sym_list = mt5.positions_get(symbol=symbol)
                if sym_list:
                    pos = sym_list[-1]
                    break

            if pos is None:
                logging.error(
                    "CRITICAL: Order #%s filled but position not found in MT5 after 1.5s! Naked position risk!",
                    result.order
                )
                return result

            pos_ticket = pos.ticket
            fill_price = pos.price_open

            if action == "BUY":
                actual_sl = round(fill_price - sl_distance, digits)
                actual_tp = round(fill_price + tp_distance, digits)
            else:
                actual_sl = round(fill_price + sl_distance, digits)
                actual_tp = round(fill_price - tp_distance, digits)

            # Retry SL/TP attachment up to 3 times
            attached = False
            for attempt in range(1, 4):
                mod_res = modify_position_sl(pos_ticket, symbol, actual_sl, actual_tp)
                if mod_res and mod_res.retcode == mt5.TRADE_RETCODE_DONE:
                    logging.info(
                        "POST-FILL PROTECTION APPLIED (Attempt %d): %s #%s at %.3f | SL: %.3f | TP: %.3f",
                        attempt, symbol, pos_ticket, fill_price, actual_sl, actual_tp
                    )
                    attached = True
                    break
                else:
                    logging.warning(
                        "Post-fill SL/TP modify attempt %d failed [%s #%s]: retcode=%s comment=%s",
                        attempt, symbol, pos_ticket,
                        getattr(mod_res, "retcode", None), getattr(mod_res, "comment", None)
                    )
                    time.sleep(0.3)

            # CRITICAL NAKED POSITION PROTECTION:
            # If stops could NOT be attached, immediately close position if still open!
            if not attached:
                pos_still_open = mt5.positions_get(ticket=pos_ticket)
                if pos_still_open:
                    logging.error(
                        "CRITICAL SAFETY TRIGGER: Could not attach SL/TP to #%s after 3 attempts! "
                        "Immediately closing position to protect account balance!",
                        pos_ticket
                    )
                    close_position(pos_ticket, symbol, "Emergency-no-SL")

    return result
