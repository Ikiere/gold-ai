import time
import logging
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5
import pandas as pd

from config import CFG
from bot.mt5_client import MT5Client
from bot.strategy import analyze
from bot.structure import calculate_liquidity_tp
from bot.risk import (
    position_size, calculate_trade_risk, can_open_trade, check_symbol_loss_cooldown,
    validate_contract_specs, estimate_sl_cash_risk, check_aggregate_risk, hard_pretrade_risk_check,
)
from bot.execution import send_market_order, modify_position_sl, close_position, verify_authorized_demo_account
from bot.session import SessionFilter
from bot.news import NewsFilter
from bot.journal import TradeJournal
from bot.historical_intelligence import HistoricalIntelligence
from bot.history_updater import HistoryUpdater
from bot.market_data import validate_market_data_freshness, validate_symbol_market_data
from bot.diagnostics import DIAGNOSTICS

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
    allowed_symbols = set(symbols_map.values())

    for pos in all_positions:
        broker_sym = pos.symbol
        if broker_sym not in allowed_symbols:
            continue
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
            pos_mode = cfg.get_mode_by_magic(getattr(pos, "magic", 0)) if hasattr(cfg, "get_mode_by_magic") else None
            em_rr = pos_mode.minimum_rr if pos_mode else cfg.min_rr
            if pos.type == mt5.ORDER_TYPE_BUY:
                em_sl = round(pos.price_open - profile.max_sl_points, digits)
                em_tp = round(pos.price_open + (profile.max_sl_points * em_rr), digits)
            else:
                em_sl = round(pos.price_open + profile.max_sl_points, digits)
                em_tp = round(pos.price_open - (profile.max_sl_points * em_rr), digits)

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

        # 2. Time-Based Stale Trade Expiry (Mode-Aware: preserves original position mode)
        open_time = getattr(pos, "time", 0)
        pos_mode_cfg = cfg.get_mode_by_magic(getattr(pos, "magic", 0)) if hasattr(cfg, "get_mode_by_magic") else None
        max_duration = pos_mode_cfg.maximum_hold_minutes if pos_mode_cfg else getattr(cfg, "max_trade_duration_minutes", 90)
        mode_label = pos_mode_cfg.name if pos_mode_cfg else "STANDARD"
        if open_time > 0 and max_duration > 0:
            duration_mins = (now_ts - open_time) / 60
            if duration_mins >= max_duration:
                logging.info(
                    "STALE TRADE EXPIRY (%s): %s #%s open for %dm (limit: %dm, P/L: $%.2f). Closing at market.",
                    mode_label, broker_sym, pos.ticket, int(duration_mins), max_duration, pos.profit
                )
                c_res = close_position(pos.ticket, broker_sym, f"Stale-{mode_label}-expiry")
                if c_res and journal:
                    exit_p = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
                    journal.record_exit(pos.ticket, exit_p, pos.profit, f"STALE_EXPIRY_{mode_label}")
                continue

        initial_sl = journal.get_initial_sl(pos.ticket) if journal and hasattr(journal, "get_initial_sl") else None
        initial_risk = abs(float(pos.price_open) - float(initial_sl)) if initial_sl else 0.0
        if initial_risk <= 0:
            # Legacy/manual positions without journal data: use the currently attached SL.
            initial_risk = abs(float(pos.price_open) - float(pos.sl)) if pos.sl else profile.max_sl_points
        be_trigger = initial_risk * cfg.break_even_trigger_rr
        trail_trigger = initial_risk * cfg.trailing_stop_trigger_rr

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

        if acc is None or float(acc.balance) < CFG.min_account_balance:
            balance = float(acc.balance) if acc is not None else 0.0
            raise SystemExit(
                f"Startup balance ${balance:.2f} is below the required ${CFG.min_account_balance:.2f}."
            )

        # ── Section E: Explicit Fail-Closed Demo Account Verification ──
        is_demo, demo_msg = verify_authorized_demo_account(acc)
        if not is_demo:
            logging.critical("FATAL SAFETY SHUTDOWN: %s", demo_msg)
            raise SystemExit(f"Execution terminated: {demo_msg}")
        logging.info("[ACCOUNT SAFETY]: %s", demo_msg)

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
        symbol_specs = {}  # {broker_name: validated_specs_dict}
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
                # ── AUDIT: Validate contract specifications with account currency ──
                specs = validate_contract_specs(resolved, s_info, account_info=acc)
                symbol_specs[resolved] = specs

                # ── Section B AUDIT: Verify cash risk with MT5 using live quote whenever terminal supports it ──
                comm_lot = getattr(CFG, "commission_per_lot", 0.0)
                slip_pts = getattr(CFG, "slippage_allowance_points", 0.0)
                authoritative_max_risk = CFG.effective_max_risk(acc.balance)
                tick = mt5.symbol_info_tick(resolved)
                digits = getattr(s_info, "digits", 3) if s_info else 3
                for audit_dir in ["BUY", "SELL"]:
                    for sl_label, sl_val in [("min_sl", profile.min_sl_points), ("max_sl", profile.max_sl_points)]:
                        if audit_dir == "BUY":
                            entry_price = float(tick.ask) if (tick and getattr(tick, "ask", 0) > 0) else 0.0
                            sl_price = round(entry_price - sl_val, digits) if entry_price > 0 else 0.0
                        else:
                            entry_price = float(tick.bid) if (tick and getattr(tick, "bid", 0) > 0) else 0.0
                            sl_price = round(entry_price + sl_val, digits) if entry_price > 0 else 0.0

                        if entry_price <= 0.0 or sl_price <= 0.0:
                            logging.warning(
                                "[AUDIT RISK %s %s %s]: Live quote unavailable (tick=%s). Cannot verify live MT5 cash risk.",
                                resolved, audit_dir, sl_label, tick
                            )
                            continue

                        risk_est = estimate_sl_cash_risk(
                            entry=entry_price, sl=sl_price, sl_distance=sl_val, volume=CFG.fixed_lot,
                            specs=specs, spread_pts=profile.max_spread,
                            symbol=resolved, action=f"AUDIT_{audit_dir}_{sl_label}",
                            commission_per_lot=comm_lot,
                            slippage_allowance_points=slip_pts,
                            use_mt5_calc=None,  # Auto-executes mt5.order_calc_profit when terminal connected
                        )

                        if not risk_est.get("valid", False):
                            logging.error(
                                "[AUDIT RISK VALIDATION FAILED %s %s %s]: %s (method=%s, mt5_calc=False)",
                                resolved, audit_dir, sl_label,
                                risk_est.get("error", "Unknown validation error"),
                                risk_est.get("calculation_method", "REJECTED")
                            )
                            continue

                        logging.info(
                            "[AUDIT RISK TRACE %s %s %s]: %.3f pts SL @ %.2f lot -> $%.2f dist + $%.2f spread + $%.2f slip + $%.2f comm = $%.2f total (max_risk=$%.2f, method=%s, mt5_calc=%s)",
                            resolved, audit_dir, sl_label, sl_val, CFG.fixed_lot,
                            risk_est["distance_loss"], risk_est["spread_cost"],
                            risk_est["slippage_cost"], risk_est["commission"],
                            risk_est["total_risk"], authoritative_max_risk,
                            risk_est.get("calculation_method", "N/A"),
                            risk_est.get("mt5_calc_used", False)
                        )
                        if risk_est["total_risk"] > authoritative_max_risk:
                            logging.warning(
                                "[AUDIT WARNING %s]: %s %s risk $%.2f EXCEEDS authoritative max_risk $%.2f at %.2f lot! Hard risk gate will enforce rejection.",
                                resolved, audit_dir, sl_label, risk_est["total_risk"], authoritative_max_risk, CFG.fixed_lot
                            )
            else:
                logging.warning("Symbol %s not available on this broker — skipped.", sym_name)

        if not symbols_map:
            raise RuntimeError(
                f"None of the configured symbols {CFG.symbols} are available on this broker. "
                "Check your MT5 Market Watch."
            )

        logging.info("==================================================")
        logging.info("Exness Gold-Only Trading Bot Initialized")
        logging.info("Account: %s | Leverage: 1:%s | Mode: DEMO VERIFIED", acc.login, acc.leverage)
        logging.info("Balance: $%.2f | Equity: $%.2f", acc.balance, acc.equity)
        logging.info("Symbols: %s", ", ".join(f"{k}->{v}" for k, v in symbols_map.items()))
        active_mode_cfg = CFG.get_mode_settings()
        auth_max_risk = CFG.effective_max_risk(acc.balance)
        logging.info("Trading Mode (Authoritative): %s (Magic: %d)", active_mode_cfg.name, active_mode_cfg.magic)
        logging.info("  - Entry Timeframes: %s | Context Timeframes: %s", active_mode_cfg.entry_timeframes, active_mode_cfg.context_timeframes)
        logging.info("  - Risk-Reward: Min Gross RR: %.2f:1 | Min Net RR: %.2f:1 | Max Target RR: %.2f:1", active_mode_cfg.minimum_rr, active_mode_cfg.min_net_rr, active_mode_cfg.maximum_rr)
        logging.info("  - Sizing & Limits: Cash Risk Cap: $%.2f | Sizing: %s | Max Positions: %d (Max/Sym: %d)", auth_max_risk, "Compounding" if CFG.auto_compound else f"Fixed {CFG.fixed_lot} lot", CFG.max_open_positions, CFG.max_positions_per_symbol)
        logging.info("  - Management: Max Hold Time: %dm | Cost/Target Ratio Cap: %.0f%% | Trailing Stop: %s (Trigger: %.1fR) | Break-Even: %s", active_mode_cfg.maximum_hold_minutes, active_mode_cfg.max_cost_to_target_ratio * 100, CFG.use_trailing_stop, CFG.trailing_stop_trigger_rr, CFG.use_break_even)
        for sym_k, sym_v in symbols_map.items():
            sym_prof = CFG.get_symbol_profile(sym_v)
            eff_thresh = CFG.get_effective_threshold(sym_v, active_mode_cfg.name)
            logging.info(
                "  - Symbol %s: Score Threshold: %d/100 | Min SL: %.3f pts | Max SL: %.3f pts | Max Spread: %.4f | Min ATR: %.3f",
                sym_v, eff_thresh, sym_prof.min_sl_points, sym_prof.max_sl_points, sym_prof.max_spread, sym_prof.scalp_min_atr
            )
        logging.info("Filters: Regime Filter=%s (ADX: %.1f) | Session Filter=%s | News Filter=%s | DRY_RUN=%s", CFG.use_regime_filter, CFG.adx_threshold, CFG.use_session_filter, CFG.use_news_filter, CFG.dry_run)
        logging.info("==================================================")

        session_start_time = datetime.now(timezone.utc)
        daily_start_equity = acc.equity
        market_closed_until = {}   # {broker_symbol: unix_timestamp}
        order_cooldown_until = 0   # Global cooldown after fill
        last_trade_m5_time = {}    # {broker_symbol: m5_bar_timestamp}
        last_observed_m5_bar = {}  # {broker_symbol: closed_bar_timestamp}
        submitted_setup_ids = set() # Set of unique setup_ids submitted to prevent repeated scans of same setup
        last_hist_update_time = 0.0

        hist_intel = HistoricalIntelligence(db_path=CFG.hist_intel_db_path, cfg=CFG)
        hist_updater = HistoryUpdater(client=client)
        logging.info(
            "Historical Intelligence: Enabled=%s | MinSamples=%d | MinWR=%.1f%% | Fallback=%s",
            CFG.use_historical_intelligence, CFG.hist_intel_min_samples,
            CFG.hist_intel_min_win_rate, CFG.hist_intel_fallback
        )

        while True:
            now = time.time()
            account = client.account()

            # 0. Stop new trading at the configured operating equity floor.
            if account.balance < CFG.min_operating_balance:
                logging.warning(
                    "ACCOUNT BALANCE TOO LOW: Balance $%.2f is below operating floor $%.2f. Trading halted to protect capital.",
                    account.balance, CFG.min_operating_balance
                )
                time.sleep(CFG.loop_interval_sec)
                continue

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

            # 2. Check Session Drawdown Protection (Dynamic scaling across all balance tiers)
            session_drawdown = max(0.0, daily_start_equity - account.equity)
            daily_loss_limit = CFG.effective_max_daily_loss(account.balance)
            if session_drawdown >= daily_loss_limit:
                logging.warning(
                    "DAILY LOSS LOCK: Drawdown -$%.2f hit limit $%.2f (Account: $%.2f). Trading halted.",
                    session_drawdown, daily_loss_limit, account.balance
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
                except Exception as e:
                    if client.is_ipc_error(e):
                        logging.error(
                            "[MT5 DISCONNECTED]: Terminal IPC connection failure while fetching tick for %s: %s. "
                            "Halting new entries and invalidating cached quotes.",
                            broker_name, e
                        )
                        scanned_summaries.append(f"{broker_name}: MT5_DISCONNECTED")
                        reconnected = client.reconnect(max_retries=3, base_delay=1.0)
                        if reconnected:
                            try:
                                acc_recheck = client.account()
                                is_demo_ok, demo_msg = verify_authorized_demo_account(acc_recheck)
                                if not is_demo_ok:
                                    logging.critical("[MT5 RECONNECT BLOCKED]: Demo account verification failed: %s", demo_msg)
                                    time.sleep(CFG.loop_interval_sec)
                                    continue
                                client.resolve_symbol(cfg_name)
                                logging.info("[MT5 RECONNECTED]: Connection restored and demo verified (Account: %s).", acc_recheck.login)
                            except Exception as re_err:
                                logging.error("Post-reconnect verification failed: %s", re_err)
                        time.sleep(CFG.loop_interval_sec)
                        continue
                    else:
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
                        "└─── SPREAD FILTER: Spread %.4f exceeds max %.4f — skipped to protect $%.2f account.",
                        spread_pts, profile.max_spread, account.balance
                    )
                    scanned_summaries.append(f"{broker_name}: Spread {spread_pts:.4f} > {profile.max_spread:.4f} (Skipped)")
                    continue

                try:
                    active_mode_cfg = CFG.get_mode_settings()
                    frames = {
                        "M5": client.candles(broker_name, "M5", 300),
                        "M15": client.candles(broker_name, "M15", 300),
                        "H1": client.candles(broker_name, "H1", 300),
                        "H4": client.candles(broker_name, "H4", 300),
                    }
                    if "M1" in active_mode_cfg.entry_timeframes:
                        try:
                            frames["M1"] = client.candles(broker_name, "M1", 300)
                        except Exception as m1_err:
                            logging.debug("[%s]: M1 candle fetch optional fallback: %s", broker_name, m1_err)
                except Exception as e:
                    if client.is_ipc_error(e):
                        logging.error(
                            "[MT5 DISCONNECTED]: Terminal IPC connection failure while fetching candles for %s: %s. "
                            "Halting new entries and invalidating cache.",
                            broker_name, e
                        )
                        scanned_summaries.append(f"{broker_name}: MT5_DISCONNECTED")
                        client.reconnect(max_retries=3, base_delay=1.0)
                        time.sleep(CFG.loop_interval_sec)
                        continue
                    else:
                        logging.warning("[%s Thinking]: Candle fetch error: %s", broker_name, e)
                        continue

                m5_df = frames["M5"]
                now_utc = datetime.now(timezone.utc)
                stale_threshold = getattr(CFG, "stale_data_threshold_sec", 600)
                max_drift = getattr(CFG, "max_clock_drift_sec", 15.0)

                # ── AUDIT: Validate symbol market data independently with reference clock ──
                is_fresh, freshness_reason, diag = validate_symbol_market_data(
                    symbol=broker_name,
                    tick=tick,
                    frames=frames,
                    m5_df=m5_df,
                    now_utc=now_utc,
                    stale_threshold_sec=stale_threshold,
                    tf_seconds=300,
                    max_clock_drift_sec=max_drift,
                )

                last_closed_m5_time = diag.get("closed_utc_str", "")
                forming_bar_time = diag.get("forming_utc_str", "")

                logging.debug(
                    "[DATA AUDIT %s]: Clock=%s (%s) | Tick=%s (Age: %.0fs) | Bid: %.3f Ask: %.3f Spread: %.4f | "
                    "Market: %s | Fresh: %s",
                    broker_name, diag["now_utc_str"], diag["time_source"], diag["tick_utc_str"],
                    diag["tick_age_sec"], diag["bid"], diag["ask"], diag["spread"],
                    diag["market_state"], is_fresh
                )

                market_state = diag.get("market_state", "UNKNOWN")
                if market_state == "MARKET_CLOSED":
                    # Section D: Clean periodic status reporting for legitimately closed sessions without spamming overdue warnings
                    logging.info(
                        "[MARKET STATUS %s]: MARKET_CLOSED — %s (Last tick: %s UTC, age: %.0fs). "
                        "Trading paused until broker session reopens.",
                        broker_name, diag.get("market_session_desc", "Market closed"),
                        diag["tick_utc_str"], diag["tick_age_sec"]
                    )
                    scanned_summaries.append(f"{broker_name}: MARKET_CLOSED")
                    continue

                if not is_fresh or market_state == "DATA_UNSAFE":
                    # Section D: Stale feed when market should be open
                    logging.warning(
                        "[BROKER DATA UNSAFE %s]: %s | Raw Timestamps: Clock=%s (%s), Tick=%s (Age: %.0fs) | "
                        "Spread: %.4f | Threshold: %ds",
                        broker_name, freshness_reason, diag["now_utc_str"], diag["time_source"],
                        diag["tick_utc_str"], diag["tick_age_sec"], diag["spread"], stale_threshold
                    )
                    scanned_summaries.append(f"{broker_name}: DATA_UNSAFE")
                    continue

                bar_info_str = (
                    f"M5 Closed: {diag['closed_utc_str']} UTC "
                    f"(Forming: {diag['forming_utc_str'][-8:]} UTC, Tick: {diag['tick_utc_str'][-8:]} UTC, "
                    f"Tick Age: {diag['tick_age_sec']:.0f}s, Forming Age: {diag['forming_age_sec']:.0f}s) | "
                    f"Next Close in: {diag['bar_rem_str']}"
                )

                if broker_name not in last_observed_m5_bar:
                    last_observed_m5_bar[broker_name] = last_closed_m5_time
                elif last_observed_m5_bar[broker_name] != last_closed_m5_time:
                    logging.info(
                        "[NEW CANDLE CLOSE: %s]: M5 candle %s closed. Refreshing indicators and structure.",
                        broker_name, last_closed_m5_time[:19]
                    )
                    last_observed_m5_bar[broker_name] = last_closed_m5_time
                    # Incremental history update hook (safe, lightweight WAL insert)
                    if (now - last_hist_update_time) >= 300:
                        try:
                            hist_updater.update([broker_name], ["M5", "M15", "H1", "H4"])
                            last_hist_update_time = now
                        except Exception as e:
                            logging.warning("Incremental history update failed: %s", e)

                if last_trade_m5_time.get(broker_name) == last_closed_m5_time:
                    logging.info(
                        "┌─── [ANALYZING %s] Waiting for next M5 candle close (bar %s already traded)",
                        broker_name, last_closed_m5_time[:19]
                    )
                    scanned_summaries.append(f"{broker_name}: Wait new M5 bar")
                    continue

                # Record market scan in diagnostics
                DIAGNOSTICS.record_scan(broker_name)

                # Run strategy analysis with symbol profile and extract full thinking steps
                signal = analyze(
                    frames, CFG, profile=profile,
                    mode_settings=active_mode_cfg,
                    spread=spread_pts
                )

                # Log comprehensive step-by-step thinking breakdown with broker timestamp verification
                logging.info(
                    "┌─── [ANALYZING %s] Live Price: %.3f | Spread: %.4f (Limit: %.4f) | %s",
                    broker_name, tick.bid, spread_pts, profile.max_spread, bar_info_str
                )
                for step_line in signal.steps:
                    logging.info("│ %s", step_line)

                max_scale = getattr(CFG, "max_score", 100)
                req_score = getattr(signal, "min_score", None) or CFG.get_effective_threshold(broker_name, active_mode_cfg.name)
                if signal.action in {"BUY", "SELL"} and signal.score >= req_score:
                    # Pre-screen: check if symbol is in post-loss cooldown
                    is_cd_ok, rem_cd, cd_reason = check_symbol_loss_cooldown(broker_name, cooldown_seconds=600)
                    if not is_cd_ok:
                        logging.info(
                            "└─── Status: QUALIFIED %s SETUP (Score: %s/%s) [BLOCKED: %s]",
                            signal.action, signal.score, max_scale, cd_reason
                        )
                        scanned_summaries.append(f"{broker_name}: Post-loss cooldown ({rem_cd}s)")
                        continue

                    # Historical Intelligence Evaluation against 10-year dataset
                    hist_eval = hist_intel.evaluate(
                        symbol=broker_name,
                        action=signal.action,
                        frames=frames,
                        signal=signal,
                        profile=profile,
                        mode=active_mode_cfg.name,
                    )

                    # ── AUDIT: Structured historical intelligence decision logging ──
                    h_features = hist_intel.extract_features(broker_name, frames, signal, profile)
                    est_cost_pct = getattr(CFG, "hist_intel_estimated_cost_pct", 0.15)
                    exp_after_costs = hist_eval.expectancy_dollars - (est_cost_pct * abs(hist_eval.expectancy_dollars)) if hist_eval.expectancy_dollars != 0 else 0.0
                    decision_tag = "APPROVED" if hist_eval.is_approved else (
                        hist_eval.status if hist_eval.status in ("REJECTED", "INSUFFICIENT_DATA") else "REJECTED"
                    )
                    logging.info(
                        "[HIST_INTEL AUDIT %s %s]: Decision=%s | Cluster=%s | Tier=%s | "
                        "Features: regime=%s session=%s mss=%s sweep=%s fvg=%s ob=%s | "
                        "N=%d WR=%.1f%% PF=%.2f Exp=$%.3f ExpAfterCosts=$%.3f | "
                        "ScoreAdj=%+d | Reason: %s",
                        broker_name, signal.action, decision_tag,
                        h_features.tier1_key(), hist_eval.match_tier,
                        h_features.regime, h_features.session,
                        h_features.has_mss, h_features.has_sweep,
                        h_features.has_fvg, h_features.has_ob,
                        hist_eval.sample_size, hist_eval.win_rate,
                        hist_eval.profit_factor, hist_eval.expectancy_dollars,
                        exp_after_costs, hist_eval.score_adjustment, hist_eval.reason
                    )

                    if not hist_eval.is_approved:
                        logging.info(
                            "└─── Status: QUALIFIED %s SETUP (Score: %s/%s) [BLOCKED BY HISTORICAL INTEL: %s]",
                            signal.action, signal.score, max_scale, hist_eval.reason
                        )
                        scanned_summaries.append(f"{broker_name}: Vetoed by History ({hist_eval.status})")
                        continue

                    effective_score = max(0, min(max_scale, signal.score + hist_eval.score_adjustment))
                    logging.info(
                        "└─── Status: QUALIFIED %s SETUP (Score: %s/%s -> Eff: %d/%s | %s) | SL: %.3f pts | Target TP: %.3f pts",
                        signal.action, signal.score, max_scale, effective_score, max_scale,
                        hist_eval.reason, signal.sl_points, signal.tp_points
                    )
                    candidates.append({
                        "cfg_name": cfg_name,
                        "broker_name": broker_name,
                        "profile": profile,
                        "signal": signal,
                        "spread": spread_pts,
                        "tick": tick,
                        "m5_time": last_closed_m5_time,
                        "effective_score": effective_score,
                        "hist_eval": hist_eval,
                    })
                    scanned_summaries.append(f"{broker_name}: QUALIFIED {signal.action} (Eff: {effective_score}/{max_scale})")
                else:
                    logging.info(
                        "└─── Status: WAITING (Score: %s/%s — Threshold: %s/%s)",
                        signal.score, max_scale, req_score, max_scale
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
                        "│ Candidate %s: %s | Score: %s (Eff: %s/%s) | Spread: %.4f | Hist: %s",
                        cand["broker_name"], cand["signal"].action, cand["signal"].score,
                        cand.get("effective_score", cand["signal"].score), max_scale, cand["spread"],
                        getattr(cand.get("hist_eval"), "status", "N/A")
                    )

            candidates_sorted = sorted(candidates, key=lambda c: c.get("effective_score", c["signal"].score), reverse=True)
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
                mode_min_rr = getattr(active_mode_cfg, "minimum_rr", CFG.min_rr)
                mode_max_rr = getattr(active_mode_cfg, "maximum_rr", CFG.max_rr)
                if sl_was_capped or (signal.sl_points and abs(sl_dist - signal.sl_points) > 0.001):
                    pools = getattr(signal, "pools", None)
                    if pools:
                        _, tp_dist, target_desc = calculate_liquidity_tp(
                            signal.action, signal.entry, sl_dist, mode_min_rr, mode_max_rr, pools
                        )
                    else:
                        target_rr = signal.rr if (signal.rr and signal.rr > 0) else mode_min_rr
                        target_rr = max(mode_min_rr, min(mode_max_rr, target_rr))
                        tp_dist = round(sl_dist * target_rr, 4)
                        target_desc = f"Adjusted Target ({target_rr:.2f}:1 RR)"

                    effective_rr = round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0
                    unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0
                    logging.info(
                        "TP RECALCULATED: SL adjusted (%.3f -> %.3f pts) -> Recalculated TP: %.3f pts (RR: %.2f:1, target: %s)",
                        signal.sl_points or orig_sl_dist, sl_dist, tp_dist, effective_rr, target_desc
                    )
                else:
                    tp_dist = signal.tp_points if signal.tp_points else (sl_dist * mode_min_rr)
                    effective_rr = round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0
                    unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0
                    target_desc = signal.target_desc if signal.target_desc else f"Standard Target ({mode_min_rr:.2f}:1 RR)"

                # Enforce RR bounds: cap at mode_max_rr, reject if below mode_min_rr
                if unrounded_rr > (mode_max_rr + 0.001):
                    tp_dist = round(sl_dist * mode_max_rr, 4)
                    effective_rr = round(tp_dist / sl_dist, 2)
                    unrounded_rr = tp_dist / sl_dist if sl_dist > 0 else 0.0
                    target_desc = f"Target Capped at Max RR ({mode_max_rr:.2f}:1 RR)"
                    logging.info(
                        "TP CAPPED: RR exceeded max %.2f -> Capped TP to %.3f pts (RR: %.2f:1)",
                        mode_max_rr, tp_dist, effective_rr
                    )

                if effective_rr < (mode_min_rr - 0.01):
                    logging.warning(
                        "TRADE BLOCKED [%s]: Effective RR %.2f:1 (unrounded %.4f:1) is below minimum RR %.2f:1 -> Trying next candidate.",
                        broker_name, effective_rr, unrounded_rr, mode_min_rr
                    )
                    continue

                # Prevent duplicate submissions from repeated scans of the same setup
                setup_id = getattr(signal, "setup_id", None) or f"{broker_name}_{signal.action}_{cand.get('m5_time', '')}"
                if setup_id in submitted_setup_ids:
                    logging.warning(
                        "TRADE BLOCKED [%s]: Duplicate setup %s has already been submitted in this session -> Trying next candidate.",
                        broker_name, setup_id
                    )
                    continue

                # Audit: Validate Net RR and cost to target ratio after SL/TP recalculation
                cand_friction = spread_pts + getattr(CFG, "slippage_allowance_points", 0.0)
                cand_net_tp = max(0.0, tp_dist - cand_friction)
                cand_net_sl = sl_dist + cand_friction
                cand_net_rr = round(cand_net_tp / cand_net_sl, 2) if cand_net_sl > 0 else 0.0
                cand_cost_ratio = (cand_friction / tp_dist) if tp_dist > 0 else 1.0

                mode_min_net_rr = getattr(active_mode_cfg, "min_net_rr", 1.00)
                logging.info(
                    "[NET RR VALIDATION %s]: Gross RR: %.2f:1 | Friction: %.3f pts (Spread: %.4f, Slip: %.4f) | "
                    "Net RR: %.2f:1 | Required Min Net RR: %.2f:1",
                    broker_name, effective_rr, cand_friction, spread_pts,
                    getattr(CFG, "slippage_allowance_points", 0.0), cand_net_rr, mode_min_net_rr
                )
                if cand_net_rr < (mode_min_net_rr - 0.01):
                    rejection_reason = (
                        f"Net RR {cand_net_rr:.2f}:1 after transaction friction {cand_friction:.3f} pts "
                        f"is below authoritative minimum net RR {mode_min_net_rr:.2f}:1 (Gross RR: {effective_rr:.2f}:1)"
                    )
                    logging.warning("TRADE BLOCKED [%s]: %s -> Trying next candidate.", broker_name, rejection_reason)
                    continue

                mode_max_cost_ratio = getattr(active_mode_cfg, "max_cost_to_target_ratio", 0.35)
                if cand_cost_ratio > mode_max_cost_ratio:
                    rejection_reason = (
                        f"Cost to Target ratio {cand_cost_ratio*100:.1f}% exceeds max allowed {mode_max_cost_ratio*100:.1f}% "
                        f"(friction {cand_friction:.3f} pts on target {tp_dist:.3f} pts)"
                    )
                    logging.warning("TRADE BLOCKED [%s]: %s -> Trying next candidate.", broker_name, rejection_reason)
                    continue

                effective_stop = (signal.entry + sl_dist) if signal.action == "SELL" else (signal.entry - sl_dist)
                effective_tp = (signal.entry - tp_dist) if signal.action == "SELL" else (signal.entry + tp_dist)
                volume = position_size(
                    account.balance, 0.01, signal.entry, effective_stop, s_info, CFG, spread_pts=spread_pts
                )
                if volume <= 0.0:
                    logging.warning(
                        "TRADE BLOCKED [%s]: Minimum broker lot exceeds authoritative cash-risk cap $%.2f -> Trying next candidate.",
                        broker_name, CFG.effective_max_risk(account.balance)
                    )
                    continue

                # Compute complete risk in dollars (distance loss + spread cost)
                risk_details = calculate_trade_risk(signal.entry, effective_stop, volume, s_info, spread_pts=spread_pts)
                projected_risk = risk_details["total_risk"]

                # ── AUDIT: Hard pre-trade risk guard ──
                broker_specs = symbol_specs.get(broker_name, validate_contract_specs(broker_name, s_info, account_info=account))
                hard_ok, hard_reason, hard_details = hard_pretrade_risk_check(
                    symbol=broker_name,
                    action=signal.action,
                    entry=signal.entry,
                    sl=effective_stop,
                    volume=volume,
                    specs=broker_specs,
                    spread_pts=spread_pts,
                    account_balance=account.balance,
                    max_risk_dollars=CFG.effective_max_risk(account.balance),
                    account_risk_limit_pct=getattr(CFG, "hard_risk_limit_pct", 30.0),
                    commission_per_lot=getattr(CFG, "commission_per_lot", 0.0),
                    slippage_allowance_points=getattr(CFG, "slippage_allowance_points", 0.0),
                    use_mt5_calc=True,
                    min_account_balance=CFG.min_operating_balance,
                )
                if not hard_ok:
                    logging.warning("TRADE BLOCKED [%s]: %s -> Trying next candidate.", broker_name, hard_reason)
                    continue

                projected_risk = hard_details["total_risk"]

                # ── AUDIT: Aggregate portfolio risk check ──
                agg_ok, agg_reason, agg_details = check_aggregate_risk(
                    open_positions=all_positions,
                    new_symbol=broker_name,
                    new_risk_dollars=projected_risk,
                    max_daily_loss=CFG.effective_max_daily_loss(account.balance),
                    max_risk_dollars=CFG.effective_max_risk(account.balance),
                )
                if not agg_ok:
                    logging.warning("TRADE BLOCKED [%s]: %s -> Trying next candidate.", broker_name, agg_reason)
                    continue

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
                    DIAGNOSTICS.record_order_submitted(broker_name, active_mode_cfg.name)
                    mode_magic = active_mode_cfg.magic
                    mode_comment = f"{broker_name[:6]}-{active_mode_cfg.name[:4]}-10"
                    result = send_market_order(
                        broker_name, signal.action, volume,
                        sl_dist, tp_dist,
                        magic=mode_magic,
                        comment=mode_comment,
                        sl_price=effective_stop,
                        tp_price=effective_tp,
                        max_spread=profile.max_spread,
                        max_tick_age=getattr(CFG, "max_clock_drift_sec", 15.0),
                    )
                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        submitted_setup_ids.add(setup_id)
                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        DIAGNOSTICS.record_order_filled(broker_name, active_mode_cfg.name)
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

                            h_eval = cand.get("hist_eval")
                            h_desc = f"HistIntel={getattr(h_eval, 'status', 'N/A')} (WR={getattr(h_eval, 'win_rate', 0.0):.1f}%, PF={getattr(h_eval, 'profit_factor', 0.0):.2f}, N={getattr(h_eval, 'sample_size', 0)}); " if h_eval else ""

                            journal.record_entry(
                                ticket=actual_ticket,
                                symbol=broker_name,
                                action=signal.action,
                                volume=actual_vol,
                                entry_price=actual_open,
                                sl=rec_sl,
                                tp=rec_tp,
                                score=signal.score,
                                setup_notes=h_desc + f"Mode={active_mode_cfg.name}; RR={actual_rr:.2f}:1 (Unrounded={unrounded_actual_rr:.4f}); " + "; ".join(signal.reason),
                                mode=active_mode_cfg.name,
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
                            h_eval = cand.get("hist_eval")
                            h_desc = f"HistIntel={getattr(h_eval, 'status', 'N/A')} (WR={getattr(h_eval, 'win_rate', 0.0):.1f}%, PF={getattr(h_eval, 'profit_factor', 0.0):.2f}, N={getattr(h_eval, 'sample_size', 0)}); " if h_eval else ""
                            journal.record_entry(
                                ticket=result.order,
                                symbol=broker_name,
                                action=signal.action,
                                volume=volume,
                                entry_price=fill_price,
                                sl=calc_sl,
                                tp=calc_tp,
                                score=signal.score,
                                setup_notes=h_desc + f"Mode={active_mode_cfg.name}; " + "; ".join(signal.reason),
                                mode=active_mode_cfg.name,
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
                        rej_msg = str(getattr(result, "comment", "ORDER_REJECTED"))
                        DIAGNOSTICS.record_order_rejected(broker_name, active_mode_cfg.name, rej_msg)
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

            # Periodic Strategy Diagnostics Report (Every 20 cycles ~ 5 mins)
            loop_cycle_count = getattr(main, "_loop_cycle_count", 0) + 1
            main._loop_cycle_count = loop_cycle_count
            if loop_cycle_count % 20 == 0:
                logging.info("\n" + DIAGNOSTICS.format_summary_report())

            time.sleep(CFG.loop_interval_sec)

    finally:
        client.shutdown()

if __name__ == "__main__":
    main()
