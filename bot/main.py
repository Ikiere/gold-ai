import time
import logging
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5
import pandas as pd

from config import CFG
from bot.mt5_client import MT5Client
from bot.strategy import analyze
from bot.structure import calculate_liquidity_tp
from bot.risk import position_size, calculate_trade_risk, can_open_trade, check_symbol_loss_cooldown
from bot.execution import send_market_order, modify_position_sl, close_position
from bot.session import SessionFilter
from bot.news import NewsFilter
from bot.journal import TradeJournal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

def manage_open_positions(client, symbols_map, cfg, journal=None):
    """
    Auto Break-Even, Dynamic Trailing Stop, Stale Expiry & Position Safety Manager:
    1. Detects and protects naked positions (SL == 0) with emergency SL or close.
    2. Enforces stale trade expiry: closes positions stagnant near entry > max_trade_duration_minutes.
    3. Moves SL to break-even + lock points once profit reaches threshold.
    4. Dynamically trails stop loss as profit runs beyond 1.0R.
    """
    all_positions = client.positions()
    if not all_positions:
        return

    now_ts = time.time()

    for pos in all_positions:
        broker_sym = pos.symbol
        profile = cfg.get_symbol_profile(broker_sym)
        s_info = mt5.symbol_info(broker_sym)
        digits = getattr(s_info, "digits", 3) if s_info else 3

        try:
            tick = client.tick(broker_sym)
        except RuntimeError:
            continue

        # 1. DEFENSE-IN-DEPTH: Naked position protection
        if pos.sl == 0.0 or pos.sl is None:
            logging.warning(
                "UNPROTECTED POSITION DETECTED: %s #%s has NO STOP LOSS! Attaching emergency stop...",
                broker_sym, pos.ticket
            )
            if pos.type == mt5.ORDER_TYPE_BUY:
                em_sl = round(pos.price_open - profile.max_sl_points, digits)
                em_tp = round(pos.price_open + (profile.max_sl_points * cfg.min_rr), digits)
            else:
                em_sl = round(pos.price_open + profile.max_sl_points, digits)
                em_tp = round(pos.price_open - (profile.max_sl_points * cfg.min_rr), digits)

            res = modify_position_sl(pos.ticket, broker_sym, em_sl, em_tp)
            if not res or res.retcode != mt5.TRADE_RETCODE_DONE:
                logging.error(
                    "EMERGENCY: Could not attach SL to naked position #%s! Closing immediately to protect account!",
                    pos.ticket
                )
                close_position(pos.ticket, broker_sym, "Close-naked-pos")
                if journal:
                    exit_p = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
                    journal.record_exit(pos.ticket, exit_p, pos.profit, "EMERGENCY_NO_SL")
            else:
                logging.info(
                    "EMERGENCY PROTECTION APPLIED: %s #%s SL -> %.3f | TP -> %.3f",
                    broker_sym, pos.ticket, em_sl, em_tp
                )
                if journal:
                    journal.update_sl(pos.ticket, em_sl)
            continue

        # 2. Time-Based Stale Trade Expiry
        open_time = getattr(pos, "time", 0)
        if open_time > 0 and cfg.max_trade_duration_minutes > 0:
            duration_mins = (now_ts - open_time) / 60
            if duration_mins >= cfg.max_trade_duration_minutes:
                logging.info(
                    "STALE TRADE EXPIRY: %s #%s open for %dm without resolution (P/L: $%.2f). Closing at market.",
                    broker_sym, pos.ticket, int(duration_mins), pos.profit
                )
                c_res = close_position(pos.ticket, broker_sym, "Stale-trade-expiry")
                if c_res and journal:
                    exit_p = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
                    journal.record_exit(pos.ticket, exit_p, pos.profit, "STALE_EXPIRY")
                continue

        be_trigger = profile.min_sl_points * cfg.break_even_trigger_rr
        trail_trigger = profile.min_sl_points * cfg.trailing_stop_trigger_rr

        # 3. BUY position management
        if pos.type == mt5.ORDER_TYPE_BUY:
            profit_pts = tick.bid - pos.price_open
            be_sl = pos.price_open + profile.be_lock_points

            # Auto Break-Even
            if cfg.use_break_even and profit_pts >= be_trigger and pos.sl < pos.price_open:
                res = modify_position_sl(pos.ticket, broker_sym, be_sl, pos.tp)
                if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                    logging.info(
                        "AUTO BREAK-EVEN: %s BUY #%s +%.3f pts in profit. SL -> %.3f (Risk-free!)",
                        broker_sym, pos.ticket, profit_pts, be_sl
                    )
                    if journal:
                        journal.update_sl(pos.ticket, be_sl)

            # Dynamic Trailing Stop
            elif cfg.use_trailing_stop and profit_pts >= trail_trigger:
                target_trail = round(tick.bid - (profile.min_sl_points * 0.8), digits)
                min_step = profile.be_lock_points * 0.5
                if target_trail > (pos.sl + min_step) and target_trail > pos.price_open:
                    res = modify_position_sl(pos.ticket, broker_sym, target_trail, pos.tp)
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        logging.info(
                            "TRAILING STOP: %s BUY #%s profit locked! SL -> %.3f (+%.3f pts)",
                            broker_sym, pos.ticket, target_trail, target_trail - pos.price_open
                        )
                        if journal:
                            journal.update_sl(pos.ticket, target_trail)

        # 4. SELL position management
        elif pos.type == mt5.ORDER_TYPE_SELL:
            profit_pts = pos.price_open - tick.ask
            be_sl = pos.price_open - profile.be_lock_points

            # Auto Break-Even
            if cfg.use_break_even and profit_pts >= be_trigger and pos.sl > pos.price_open:
                res = modify_position_sl(pos.ticket, broker_sym, be_sl, pos.tp)
                if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                    logging.info(
                        "AUTO BREAK-EVEN: %s SELL #%s +%.3f pts in profit. SL -> %.3f (Risk-free!)",
                        broker_sym, pos.ticket, profit_pts, be_sl
                    )
                    if journal:
                        journal.update_sl(pos.ticket, be_sl)

            # Dynamic Trailing Stop
            elif cfg.use_trailing_stop and profit_pts >= trail_trigger:
                target_trail = round(tick.ask + (profile.min_sl_points * 0.8), digits)
                min_step = profile.be_lock_points * 0.5
                if (pos.sl == 0 or target_trail < (pos.sl - min_step)) and target_trail < pos.price_open:
                    res = modify_position_sl(pos.ticket, broker_sym, target_trail, pos.tp)
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        logging.info(
                            "TRAILING STOP: %s SELL #%s profit locked! SL -> %.3f (+%.3f pts)",
                            broker_sym, pos.ticket, target_trail, pos.price_open - target_trail
                        )
                        if journal:
                            journal.update_sl(pos.ticket, target_trail)

def main():
    client = MT5Client()
    client.connect()

    try:
        acc = client.account()

        # ── Initialize Services ──────────────────────────────────────
        journal = TradeJournal()
        session_filter = SessionFilter(
            enabled=CFG.use_session_filter,
            allowed_hours_utc=CFG.allowed_sessions_utc,
            rollover_blackout_utc=CFG.rollover_blackout_utc,
        )
        news_filter = NewsFilter(
            enabled=CFG.use_news_filter,
            blackout_mins_before=CFG.news_blackout_mins_before,
            blackout_mins_after=CFG.news_blackout_mins_after,
        )
        tracked_open_tickets = set()

        # ── Resolve all configured symbols ──────────────────────────
        symbols_map = {}  # {config_name: broker_name}
        for sym_name in CFG.symbols:
            resolved = client.resolve_symbol(sym_name)
            if resolved:
                symbols_map[sym_name] = resolved
                profile = CFG.get_symbol_profile(resolved)
                s_info = mt5.symbol_info(resolved)
                logging.info(
                    "Symbol: %s -> %s | SL: %.2f-%.2f pts | Max Spread: %.3f | Tick Value: %.4f",
                    sym_name, resolved, profile.min_sl_points, profile.max_sl_points,
                    profile.max_spread, s_info.trade_tick_value if s_info else 0
                )
            else:
                logging.warning("Symbol %s not available on this broker — skipped.", sym_name)

        if not symbols_map:
            raise RuntimeError(
                f"None of the configured symbols {CFG.symbols} are available on this broker. "
                "Check your MT5 Market Watch."
            )

        logging.info("==================================================")
        logging.info("Exness Multi-Symbol Institutional Bot Initialized")
        logging.info("Account: %s | Leverage: 1:%s", acc.login, acc.leverage)
        logging.info("Balance: $%.2f | Equity: $%.2f", acc.balance, acc.equity)
        logging.info("Symbols: %s", ", ".join(f"{k}->{v}" for k, v in symbols_map.items()))
        risk_mode_desc = f"{CFG.risk_percent}% dynamic" if CFG.use_percent_risk else f"${CFG.max_risk_dollars:.2f} fixed"
        logging.info("Fixed Lot: %s | Max Positions: %d (Max/Sym: %d) | Max Risk: %s (Eff: $%.2f) | Min RR: %.2f:1 | Max RR: %.2f:1", CFG.fixed_lot, CFG.max_open_positions, CFG.max_positions_per_symbol, risk_mode_desc, CFG.effective_max_risk(acc.balance), CFG.min_rr, CFG.max_rr)
        logging.info("Capital Compounding: %s | Regime Filter: %s (ADX: %.1f)", CFG.auto_compound, CFG.use_regime_filter, CFG.adx_threshold)
        logging.info("Session Filter: %s (%s UTC) | Rollover Blackout: %s UTC", CFG.use_session_filter, CFG.allowed_sessions_utc, CFG.rollover_blackout_utc)
        logging.info("News Filter: %s (-%dm / +%dm around High Impact)", CFG.use_news_filter, CFG.news_blackout_mins_before, CFG.news_blackout_mins_after)
        logging.info("Trailing Stop: %s (Trigger: %.1fR) | Max Hold: %dm", CFG.use_trailing_stop, CFG.trailing_stop_trigger_rr, CFG.max_trade_duration_minutes)
        logging.info("Auto Break-Even: %s | DRY_RUN: %s", CFG.use_break_even, CFG.dry_run)
        logging.info("==================================================")

        session_start_time = datetime.now(timezone.utc)
        daily_start_equity = acc.equity
        market_closed_until = {}   # {broker_symbol: unix_timestamp}
        order_cooldown_until = 0   # Global cooldown after fill
        last_trade_m5_time = {}    # {broker_symbol: m5_bar_timestamp}
        last_observed_m5_bar = {}  # {broker_symbol: closed_bar_timestamp}

        while True:
            now = time.time()
            account = client.account()

            # 1. Track closures and manage active positions
            all_positions = client.positions()
            current_tickets = {p.ticket for p in all_positions}
            closed_tickets = tracked_open_tickets - current_tickets
            if closed_tickets:
                for t in closed_tickets:
                    pos_deals = mt5.history_deals_get(position=t)
                    if pos_deals:
                        exit_deals = [d for d in pos_deals if getattr(d, "entry", -1) == 1]
                        if exit_deals:
                            last_deal = exit_deals[-1]
                            journal.record_exit(
                                ticket=t,
                                exit_price=last_deal.price,
                                profit=last_deal.profit,
                                close_reason=last_deal.comment or "CLOSED",
                            )
                tracked_open_tickets = current_tickets
            else:
                tracked_open_tickets.update(current_tickets)

            manage_open_positions(client, symbols_map, CFG, journal=journal)

            # 2. Check Session Drawdown Protection
            session_drawdown = max(0.0, daily_start_equity - account.equity)
            if session_drawdown >= CFG.max_daily_loss_dollars:
                logging.warning(
                    "DAILY LOSS LOCK: Drawdown -$%.2f hit limit $%.2f. Trading halted.",
                    session_drawdown, CFG.max_daily_loss_dollars
                )
                time.sleep(CFG.loop_interval_sec)
                continue

            # 3. Check Session / Rollover Blackout Filter
            is_sess_ok, sess_reason = session_filter.is_trading_allowed()
            if not is_sess_ok:
                logging.info("[SESSION FILTER]: %s — scanning paused.", sess_reason)
                time.sleep(CFG.loop_interval_sec)
                continue

            # 4. Check if max positions already open
            if len(all_positions) >= CFG.max_open_positions:
                for pos in all_positions:
                    side_str = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
                    logging.info(
                        "POSITION ACTIVE: %s %s #%s (%.2f lot) | Profit: $%.2f | Open: %.3f | SL: %.3f | TP: %.3f",
                        pos.symbol, side_str, pos.ticket, pos.volume, pos.profit, pos.price_open, pos.sl, pos.tp
                    )
                time.sleep(CFG.loop_interval_sec)
                continue

            # ── Scan all symbols and score each setup ──────────────
            candidates = []
            scanned_summaries = []

            for cfg_name, broker_name in symbols_map.items():
                profile = CFG.get_symbol_profile(broker_name)

                # Check if this symbol already has the max allowed positions open
                sym_open_positions = [p for p in all_positions if p.symbol == broker_name]
                if len(sym_open_positions) >= CFG.max_positions_per_symbol:
                    scanned_summaries.append(f"{broker_name}: Active pos ({len(sym_open_positions)}/{CFG.max_positions_per_symbol})")
                    continue

                # Check market-closed cooldown
                if now < market_closed_until.get(broker_name, 0):
                    rem_sec = int(market_closed_until[broker_name] - now)
                    scanned_summaries.append(f"{broker_name}: Cooldown ({rem_sec}s left)")
                    continue

                # Check News Blackout Filter
                is_news_blackout, news_reason = news_filter.check_blackout(broker_name)
                if is_news_blackout:
                    logging.info("┌─── [ANALYZING %s]", broker_name)
                    logging.info("└─── NEWS FILTER: %s — trade blocked to prevent slippage.", news_reason)
                    scanned_summaries.append(f"{broker_name}: NEWS BLACKOUT")
                    continue

                try:
                    tick = client.tick(broker_name)
                except RuntimeError as e:
                    logging.warning("[%s Thinking]: Tick fetch error: %s", broker_name, e)
                    continue

                spread_pts = round(tick.ask - tick.bid, 4)

                # Spread filter per-symbol
                if spread_pts > profile.max_spread:
                    logging.info(
                        "┌─── [ANALYZING %s] Price: %.3f | Spread: %.4f (Max: %.4f)",
                        broker_name, tick.bid, spread_pts, profile.max_spread
                    )
                    logging.info(
                        "└─── SPREAD FILTER: Spread %.4f exceeds max %.4f — skipped to protect $10 account.",
                        spread_pts, profile.max_spread
                    )
                    scanned_summaries.append(f"{broker_name}: Spread {spread_pts:.4f} > {profile.max_spread:.4f} (Skipped)")
                    continue

                try:
                    frames = {
                        "M5": client.candles(broker_name, "M5", 300),
                        "M15": client.candles(broker_name, "M15", 300),
                        "H1": client.candles(broker_name, "H1", 300),
                        "H4": client.candles(broker_name, "H4", 300),
                    }
                except RuntimeError as e:
                    logging.warning("[%s Thinking]: Candle fetch error: %s", broker_name, e)
                    continue

                m5_df = frames["M5"]
                last_closed_m5_time = str(m5_df["time"].iloc[-2]) if len(m5_df) >= 2 else ""
                forming_bar_time = m5_df["time"].iloc[-1] if len(m5_df) >= 1 else None
                now_utc = datetime.now(timezone.utc)
                tick_time_utc = datetime.fromtimestamp(tick.time, timezone.utc) if (tick and getattr(tick, "time", 0) > 0) else now_utc

                # Validate broker data freshness and track forming vs closed candle age
                forming_dt = pd.to_datetime(forming_bar_time, utc=True) if forming_bar_time is not None else None
                closed_dt = pd.to_datetime(last_closed_m5_time, utc=True) if last_closed_m5_time else None
                newest_candle_age_sec = int((tick_time_utc - forming_dt).total_seconds()) if forming_dt is not None else 0
                closed_candle_age_sec = int((tick_time_utc - closed_dt).total_seconds()) if closed_dt is not None else 0

                if newest_candle_age_sec > 600:
                    logging.warning(
                        "[BROKER DATA STALE: %s]: Newest candle (%s UTC) is %ds behind broker tick (%s UTC). Waiting for terminal to sync.",
                        broker_name, str(forming_dt)[:19], newest_candle_age_sec, str(tick_time_utc)[:19]
                    )
                    scanned_summaries.append(f"{broker_name}: Stale data ({newest_candle_age_sec}s age)")
                    continue

                if forming_bar_time is not None:
                    forming_age_sec = int((now_utc - forming_dt).total_seconds())
                    bar_rem_sec = max(0, 300 - (forming_age_sec % 300))
                    bar_rem_str = f"{bar_rem_sec // 60}m {bar_rem_sec % 60:02d}s"
                    bar_info_str = (
                        f"M5 Closed: {last_closed_m5_time[:19]} UTC "
                        f"(Newest: {str(forming_dt)[:19]} UTC, Tick: {str(tick_time_utc)[11:19]} UTC, "
                        f"Newest Age: {newest_candle_age_sec}s, Closed Age: {closed_candle_age_sec}s) | "
                        f"Next Close in: {bar_rem_str}"
                    )
                else:
                    bar_info_str = "M5 Bar: Live"

                if broker_name not in last_observed_m5_bar:
                    last_observed_m5_bar[broker_name] = last_closed_m5_time
                elif last_observed_m5_bar[broker_name] != last_closed_m5_time:
                    logging.info(
                        "[NEW CANDLE CLOSE: %s]: M5 candle %s closed. Refreshing indicators and structure.",
                        broker_name, last_closed_m5_time[:19]
                    )
                    last_observed_m5_bar[broker_name] = last_closed_m5_time

                if last_trade_m5_time.get(broker_name) == last_closed_m5_time:
                    logging.info(
                        "┌─── [ANALYZING %s] Waiting for next M5 candle close (bar %s already traded)",
                        broker_name, last_closed_m5_time[:19]
                    )
                    scanned_summaries.append(f"{broker_name}: Wait new M5 bar")
                    continue

                # Run strategy analysis with symbol profile and extract full thinking steps
                signal = analyze(frames, CFG, profile=profile)

                # Log comprehensive step-by-step thinking breakdown with broker timestamp verification
                logging.info(
                    "┌─── [ANALYZING %s] Live Price: %.3f | Spread: %.4f (Limit: %.4f) | %s",
                    broker_name, tick.bid, spread_pts, profile.max_spread, bar_info_str
                )
                for step_line in signal.steps:
                    logging.info("│ %s", step_line)

                max_scale = getattr(CFG, "max_score", 100)
                if signal.action in {"BUY", "SELL"} and signal.score >= CFG.min_score:
                    # Pre-screen: check if symbol is in post-loss cooldown
                    is_cd_ok, rem_cd, cd_reason = check_symbol_loss_cooldown(broker_name, cooldown_seconds=600)
                    if not is_cd_ok:
                        logging.info(
                            "└─── Status: QUALIFIED %s SETUP (Score: %s/%s) [BLOCKED: %s]",
                            signal.action, signal.score, max_scale, cd_reason
                        )
                        scanned_summaries.append(f"{broker_name}: Post-loss cooldown ({rem_cd}s)")
                        continue

                    logging.info(
                        "└─── Status: QUALIFIED %s SETUP (Score: %s/%s — Threshold: %s/%s) | SL: %.3f pts | Target TP: %.3f pts",
                        signal.action, signal.score, max_scale, CFG.min_score, max_scale, signal.sl_points, signal.tp_points
                    )
                    candidates.append({
                        "cfg_name": cfg_name,
                        "broker_name": broker_name,
                        "profile": profile,
                        "signal": signal,
                        "spread": spread_pts,
                        "tick": tick,
                        "m5_time": last_closed_m5_time,
                    })
                    scanned_summaries.append(f"{broker_name}: QUALIFIED {signal.action} (Score: {signal.score}/{max_scale})")
                else:
                    logging.info(
                        "└─── Status: WAITING (Score: %s/%s — Threshold: %s/%s)",
                        signal.score, max_scale, CFG.min_score, max_scale
                    )
                    scanned_summaries.append(f"{broker_name}: WAIT (Score: {signal.score}/{max_scale})")

            # ── Pick the best setup (highest score wins) ───────────
            if not candidates or now < order_cooldown_until:
                if not candidates:
                    logging.info(
                        "└─── [SCAN SUMMARY]: %s | Next scan in %ds.",
                        " | ".join(scanned_summaries), CFG.loop_interval_sec
                    )
                if now < order_cooldown_until:
                    cooldown_rem = int(order_cooldown_until - now)
                    logging.info("[ORDER COOLDOWN]: %ds remaining before next trade attempt.", cooldown_rem)
                time.sleep(CFG.loop_interval_sec)
                continue

            # Compare candidates and execute the best unblocked setup
            max_scale = getattr(CFG, "max_score", 100)
            if len(candidates) > 1:
                logging.info("┌─── [PAIR SELECTION: Comparing Multiple Setups]")
                for cand in candidates:
                    logging.info(
                        "│ Candidate %s: %s | Score: %s/%s (Threshold: %s/%s) | Spread: %.4f",
                        cand["broker_name"], cand["signal"].action, cand["signal"].score, max_scale, CFG.min_score, max_scale, cand["spread"]
                    )

            candidates_sorted = sorted(candidates, key=lambda c: c["signal"].score, reverse=True)
            trade_executed = False

            for cand in candidates_sorted:
                broker_name = cand["broker_name"]
                signal = cand["signal"]
                profile = cand["profile"]
                s_info = mt5.symbol_info(broker_name)

                # Bound SL distance within per-symbol limits
                orig_sl_dist = signal.sl_points if signal.sl_points else profile.max_sl_points
                sl_dist = max(profile.min_sl_points, min(profile.max_sl_points, orig_sl_dist))

                # Dynamically cap SL distance so that even at minimum volume, risk (distance loss + spread cost) never exceeds max_risk_dollars
                tick_size = float(s_info.trade_tick_size) if s_info and s_info.trade_tick_size else 0.001
                tick_value = float(s_info.trade_tick_value) if s_info and s_info.trade_tick_value else 0.1
                vmin = float(s_info.volume_min) if s_info and s_info.volume_min else 0.01
                dollar_per_pt_min_lot = (1.0 / tick_size) * tick_value * vmin if tick_size > 0 else 1.0
                spread_pts = float(cand.get("spread", 0.0))
                spread_cost_min_lot = (spread_pts / tick_size) * tick_value * vmin if tick_size > 0 else 0.0
                max_risk = CFG.effective_max_risk(account.balance)
                max_safe_sl = (max_risk - spread_cost_min_lot) / dollar_per_pt_min_lot if dollar_per_pt_min_lot > 0 else profile.max_sl_points

                sl_was_capped = False
                if sl_dist > (max_safe_sl + 0.001):
                    logging.info(
                        "SL ANCHOR CAPPED: SL distance %.3f pts clamped to %.3f pts to enforce $%.2f max dollar risk at %.2f lot (Spread cost: $%.2f).",
                        sl_dist, max_safe_sl, max_risk, vmin, spread_cost_min_lot
                    )
                    sl_dist = round(max_safe_sl, 3)
                    sl_was_capped = True

                # Reject trade if capped SL distance violates minimum symbol SL
                if sl_dist < profile.min_sl_points:
                    logging.warning(
                        "TRADE BLOCKED [%s]: Capped SL distance %.3f pts is below minimum symbol SL distance %.3f pts -> Trying next candidate.",
                        broker_name, sl_dist, profile.min_sl_points
                    )
                    continue

                # Recalculate TP when SL was capped or adjusted from signal SL
                if sl_was_capped or (signal.sl_points and abs(sl_dist - signal.sl_points) > 0.001):
                    pools = getattr(signal, "pools", None)
                    if pools:
                        _, tp_dist, target_desc = calculate_liquidity_tp(
                            signal.action, signal.entry, sl_dist, CFG.min_rr, CFG.max_rr, pools
                        )
                    else:
                        target_rr = signal.rr if (signal.rr and signal.rr > 0) else CFG.min_rr
                        target_rr = max(CFG.min_rr, min(CFG.max_rr, target_rr))
                        tp_dist = round(sl_dist * target_rr, 4)
                        target_desc = f"Adjusted Target ({target_rr:.2f}:1 RR)"

                    effective_rr = round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0
                    unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0
                    logging.info(
                        "TP RECALCULATED: SL adjusted (%.3f -> %.3f pts) -> Recalculated TP: %.3f pts (RR: %.2f:1, target: %s)",
                        signal.sl_points or orig_sl_dist, sl_dist, tp_dist, effective_rr, target_desc
                    )
                else:
                    tp_dist = signal.tp_points if signal.tp_points else (sl_dist * CFG.min_rr)
                    effective_rr = round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0
                    unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0
                    target_desc = signal.target_desc if signal.target_desc else f"Standard Target ({CFG.min_rr:.2f}:1 RR)"

                # Enforce RR bounds: cap at max_rr, reject if below min_rr
                if unrounded_rr > (CFG.max_rr + 0.001):
                    tp_dist = round(sl_dist * CFG.max_rr, 4)
                    effective_rr = round(tp_dist / sl_dist, 2)
                    unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0
                    target_desc = f"Target Capped at Max RR ({CFG.max_rr:.2f}:1 RR)"
                    logging.info(
                        "TP CAPPED: RR exceeded max %.2f -> Capped TP to %.3f pts (RR: %.2f:1)",
                        CFG.max_rr, tp_dist, effective_rr
                    )

                if effective_rr < CFG.min_rr:
                    logging.warning(
                        "TRADE BLOCKED [%s]: Effective RR %.2f:1 (unrounded %.4f:1) is below minimum RR %.2f:1 -> Trying next candidate.",
                        broker_name, effective_rr, unrounded_rr, CFG.min_rr
                    )
                    continue

                effective_stop = (signal.entry + sl_dist) if signal.action == "SELL" else (signal.entry - sl_dist)
                volume = position_size(
                    account.balance, 0.01, signal.entry, effective_stop, s_info, CFG, spread_pts=spread_pts
                )

                # Compute complete risk in dollars (distance loss + spread cost)
                risk_details = calculate_trade_risk(signal.entry, effective_stop, volume, s_info, spread_pts=spread_pts)
                projected_risk = risk_details["total_risk"]

                is_safe, check_reason = can_open_trade(account, s_info, projected_risk, CFG, broker_symbol=broker_name, session_start=session_start_time)
                if not is_safe:
                    logging.warning("TRADE BLOCKED [%s]: %s -> Trying next candidate.", broker_name, check_reason)
                    continue

                logging.info(
                    "└─── Selected Winner for Execution: %s (Score: %s/%s) -> Executing trade.",
                    broker_name, signal.score, max_scale
                )

                risk_pct_of_balance = (projected_risk / account.balance) * 100.0 if account.balance > 0 else 0.0
                logging.info(
                    "TRADE EXECUTION: %s %s %s lots | SL: %.3f pts (Total risk: $%.2f [%.1f%% of balance $%.2f] [Dist: $%.2f + Spread: $%.2f]) | TP: %.3f pts (%s) | RR: %.2f:1 (Unrounded: %.4f:1)",
                    broker_name, signal.action, volume, sl_dist, projected_risk, risk_pct_of_balance, account.balance, risk_details["distance_loss"], risk_details["spread_cost"], tp_dist, target_desc, effective_rr, unrounded_rr
                )
                if risk_pct_of_balance > 5.0:
                    logging.warning(
                        "[RISK WARNING]: Trade risks $%.2f (%.1f%% of $%.2f balance). Standard conservative risk is 1.0-2.0%% ($%.2f-$%.2f). Note: on small standard accounts, 0.01 lot minimum broker constraint limits lower dollar risk.",
                        projected_risk, risk_pct_of_balance, account.balance, account.balance * 0.01, account.balance * 0.02
                    )

                if not CFG.dry_run:
                    result = send_market_order(
                        broker_name, signal.action, volume,
                        sl_dist, tp_dist
                    )
                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        time.sleep(0.3)
                        actual_pos = None
                        pos_query = mt5.positions_get(ticket=result.order)
                        if pos_query:
                            actual_pos = pos_query[0]
                        else:
                            sym_positions = mt5.positions_get(symbol=broker_name)
                            if sym_positions:
                                actual_pos = sym_positions[-1]

                        digits = getattr(s_info, "digits", 3) if s_info else 3
                        if actual_pos:
                            actual_ticket = int(actual_pos.ticket)
                            actual_open = float(actual_pos.price_open)
                            actual_sl = float(actual_pos.sl)
                            actual_tp = float(actual_pos.tp)
                            actual_vol = float(actual_pos.volume)
                            actual_sl_dist = abs(actual_open - actual_sl) if actual_sl > 0 else sl_dist
                            actual_tp_dist = abs(actual_open - actual_tp) if actual_tp > 0 else tp_dist
                            actual_rr = round(actual_tp_dist / actual_sl_dist, 2) if actual_sl_dist > 0 else effective_rr
                            unrounded_actual_rr = actual_tp_dist / actual_sl_dist if actual_sl_dist > 0 else 0.0
                            slippage = (actual_open - signal.entry) if signal.action == "BUY" else (signal.entry - actual_open)
                            post_risk = calculate_trade_risk(actual_open, actual_sl, actual_vol, s_info, spread_pts=spread_pts)

                            logging.info("┌─── [POST-FILL RECONCILIATION Position #%s (Order #%s): %s %s]", actual_ticket, result.order, broker_name, signal.action)
                            logging.info("│ Fill Price: %.3f (Signal: %.3f | Execution Slippage: %+.4f pts)", actual_open, signal.entry, slippage)
                            logging.info("│ Registered SL Price: %.3f (Dist: %.3f pts | Total Risk: $%.2f [Dist: $%.2f + Spread: $%.2f])", actual_sl, actual_sl_dist, post_risk["total_risk"], post_risk["distance_loss"], post_risk["spread_cost"])
                            logging.info("│ Registered TP Price: %.3f (Dist: %.3f pts | Target: %s)", actual_tp, actual_tp_dist, target_desc)
                            logging.info("└─── Realized RR: %.2f:1 (Unrounded: %.4f:1) | Exness Server Verified [OK]", actual_rr, unrounded_actual_rr)

                            tracked_open_tickets.add(actual_ticket)
                            last_trade_m5_time[broker_name] = cand.get("m5_time", "")

                            # Determine absolute SL and TP prices for journal persistence
                            rec_sl = actual_sl if actual_sl > 0 else (
                                round(actual_open - sl_dist, digits) if signal.action == "BUY" else round(actual_open + sl_dist, digits)
                            )
                            rec_tp = actual_tp if actual_tp > 0 else (
                                round(actual_open + tp_dist, digits) if signal.action == "BUY" else round(actual_open - tp_dist, digits)
                            )

                            journal.record_entry(
                                ticket=actual_ticket,
                                symbol=broker_name,
                                action=signal.action,
                                volume=actual_vol,
                                entry_price=actual_open,
                                sl=rec_sl,
                                tp=rec_tp,
                                score=signal.score,
                                setup_notes=f"RR={actual_rr:.2f}:1 (Unrounded={unrounded_actual_rr:.4f}); " + "; ".join(signal.reason),
                            )
                        else:
                            fill_price = result.price if getattr(result, "price", 0) > 0 else signal.entry
                            calc_sl = round(fill_price - sl_dist, digits) if signal.action == "BUY" else round(fill_price + sl_dist, digits)
                            calc_tp = round(fill_price + tp_dist, digits) if signal.action == "BUY" else round(fill_price - tp_dist, digits)

                            logging.info(
                                "ORDER FILLED: %s %s Order #%s at %.3f | SL: %.3f | TP: %.3f",
                                broker_name, signal.action, result.order, fill_price, calc_sl, calc_tp
                            )
                            tracked_open_tickets.add(result.order)
                            last_trade_m5_time[broker_name] = cand.get("m5_time", "")
                            journal.record_entry(
                                ticket=result.order,
                                symbol=broker_name,
                                action=signal.action,
                                volume=volume,
                                entry_price=fill_price,
                                sl=calc_sl,
                                tp=calc_tp,
                                score=signal.score,
                                setup_notes="; ".join(signal.reason),
                            )
                        order_cooldown_until = now + getattr(CFG, "order_cooldown_sec", 30)
                    elif result and (
                        result.retcode in {10018, 10019, 10044, 10017, 10021, 10022}
                        or "closed" in str(result.comment).lower()
                        or "disabled" in str(result.comment).lower()
                        or "no money" in str(result.comment).lower()
                    ):
                        logging.warning(
                            "%s unavailable or margin restricted (retcode=%s: %s). Cooled down for 5 min to trade alternative symbols.",
                            broker_name, result.retcode, result.comment
                        )
                        market_closed_until[broker_name] = now + 300
                    else:
                        logging.warning(
                            "ORDER RESPONSE [%s]: retcode=%s comment=%s",
                            broker_name, getattr(result, "retcode", None), getattr(result, "comment", None)
                        )
                        order_cooldown_until = now + 60
                else:
                    logging.info("DRY RUN: %s %s not sent. Set DRY_RUN=false to trade live.", broker_name, signal.action)

                trade_executed = True
                break

            if not trade_executed:
                logging.info(
                    "└─── [SCAN SUMMARY]: All qualified candidates blocked by risk or safety filters | Next scan in %ds.",
                    CFG.loop_interval_sec
                )

            time.sleep(CFG.loop_interval_sec)

    finally:
        client.shutdown()

if __name__ == "__main__":
    main()
