import time
import logging
import MetaTrader5 as mt5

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

def send_market_order(symbol, action, volume, sl_distance, tp_distance, magic=26001007, comment=None):
    """
    Send a market order with guaranteed Stop Loss protection.
    If the broker rejects initial stops (common in Market Execution mode),
    the order is filled at market and stops are attached immediately with retries.
    If stops cannot be confirmed, the position is IMMEDIATELY CLOSED to protect the account.
    """
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError(f"No tick for {symbol}: {mt5.last_error()}")

    s_info = mt5.symbol_info(symbol)
    if s_info is None:
        raise RuntimeError(f"Cannot read symbol info for {symbol}")

    digits = getattr(s_info, "digits", 3)
    filling_mode = get_filling_mode(s_info)
    order_comment = comment or f"{symbol[:6]}-10"

    if action == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
        sl = round(price - sl_distance, digits)
        tp = round(price + tp_distance, digits)
    elif action == "SELL":
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
        sl = round(price + sl_distance, digits)
        tp = round(price - tp_distance, digits)
    else:
        raise ValueError("Action must be BUY or SELL")

    logging.info(
        "ORDER REQUEST: %s %s @ %.3f (broker live) | SL: %.3f (%.3f pts) | TP: %.3f (%.3f pts)",
        action, volume, price, sl, sl_distance, tp, tp_distance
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
