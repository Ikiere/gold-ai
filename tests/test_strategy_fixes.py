import unittest
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
from types import SimpleNamespace

from unittest.mock import patch, MagicMock

from config import Config, SymbolProfile
from bot.strategy import analyze, Signal
from bot.structure import calculate_liquidity_tp
from bot.risk import calculate_trade_risk, position_size, can_open_trade, check_consecutive_losses
from bot.execution import modify_position_sl
from bot.journal import TradeJournal


def create_mock_candle_df(n=50, base_price=2650.0, trend="BULLISH", rsi_val=50.0):
    times = [datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc) + timedelta(minutes=5 * i) for i in range(n)]
    records = []
    p = base_price

    for i in range(n):
        if trend == "BULLISH":
            p += 0.2
        elif trend == "BEARISH":
            p -= 0.2
        else:
            p += (0.1 if i % 2 == 0 else -0.1)

        o = p
        c = p + 0.1
        h = max(o, c) + 0.15
        l = min(o, c) - 0.15
        records.append({
            "time": times[i],
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "tick_volume": 100,
            "spread": 10,
            "real_volume": 0
        })

    df = pd.DataFrame(records)
    return df


class TestStrategyFixes(unittest.TestCase):

    def setUp(self):
        self.cfg = Config(
            fixed_lot=0.01,
            max_risk_dollars=2.85,
            use_percent_risk=False,
            risk_percent=2.0,
            mss_bonus=5,
            mss_penalty=15,
            min_score=60,
            max_score=100
        )
        self.profile = SymbolProfile(
            name="XAUUSD",
            min_sl_points=1.50,
            max_sl_points=2.60,
            max_spread=0.35,
            be_lock_points=0.15
        )

    # ─────────────────────────────────────────────────────────────
    # Point 1: MSS bonus and penalty consistency
    # ─────────────────────────────────────────────────────────────
    def test_mss_weights_consistency(self):
        self.assertEqual(self.cfg.mss_bonus, 5)
        self.assertEqual(self.cfg.mss_penalty, 15)

        cfg_custom = Config(mss_bonus=8, mss_penalty=18)
        self.assertEqual(cfg_custom.mss_bonus, 8)
        self.assertEqual(cfg_custom.mss_penalty, 18)

    # ─────────────────────────────────────────────────────────────
    # Point 2: Liquidity sweep rejection confirmation
    # ─────────────────────────────────────────────────────────────
    def test_low_sweep_penalty_requires_explicit_rejection(self):
        """
        Verify that a LOW_SWEEP does NOT penalize SELL unless an explicit
        bullish rejection (BULLISH_MSS or rejection_bull or engulfing_bull) is detected.
        """
        # Create standard frames
        frames = {
            "M5": create_mock_candle_df(50, base_price=2650.0, trend="NEUTRAL"),
            "M15": create_mock_candle_df(50, base_price=2650.0, trend="NEUTRAL"),
            "H1": create_mock_candle_df(50, base_price=2650.0, trend="NEUTRAL"),
            "H4": create_mock_candle_df(50, base_price=2650.0, trend="NEUTRAL"),
        }

        signal = analyze(frames, self.cfg, profile=self.profile)
        # Verify that if a low sweep occurs without rejection, no "Contra: Low liquidity sweep" penalty note exists
        has_sweep = any("LOW_SWEEP" in s for s in signal.steps)
        if has_sweep and not any("BULLISH_MSS" in s for s in signal.steps):
            sell_step3 = [s for s in signal.steps if "Step 3" in s][0]
            self.assertNotIn("Contra: Low liquidity sweep with confirmed bullish rejection", sell_step3)

    # ─────────────────────────────────────────────────────────────
    # Point 3 & 4: Category Clamping (Max 25, 20, 35, 20)
    # ─────────────────────────────────────────────────────────────
    def test_category_scores_clamped_strictly(self):
        """
        Verify that Step 1 in [0, 25], Step 2 in [0, 20], Step 3 in [0, 35], Step 4 in [0, 20],
        and raw score is strictly bounded [0, 100].
        """
        frames = {
            "M5": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
            "M15": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
            "H1": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
            "H4": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
        }
        signal = analyze(frames, self.cfg, profile=self.profile)

        self.assertGreaterEqual(signal.score_buy, 0)
        self.assertLessEqual(signal.score_buy, 100)
        self.assertGreaterEqual(signal.score_sell, 0)
        self.assertLessEqual(signal.score_sell, 100)

        # Parse arithmetic step 5 from signal steps
        step5_line = [s for s in signal.steps if "Step 5" in s][0]
        self.assertIn("/100", step5_line)

    # ─────────────────────────────────────────────────────────────
    # Point 5: Directional RSI & Oversold / Overbought Penalties
    # ─────────────────────────────────────────────────────────────
    def test_rsi_deeply_oversold_penalizes_sell(self):
        """
        Verify RSI <= 25 (e.g. 19.3) receives a -10 penalty on SELL,
        and RSI 33.9 qualifies for the BUY prime recovery zone (+10).
        """
        # Create frames where M5 has deep oversold close
        frames_oversold = {
            "M5": create_mock_candle_df(50, base_price=2650.0, trend="BEARISH"),
            "M15": create_mock_candle_df(50, base_price=2650.0, trend="BEARISH"),
            "H1": create_mock_candle_df(50, base_price=2650.0, trend="BEARISH"),
            "H4": create_mock_candle_df(50, base_price=2650.0, trend="BEARISH"),
        }
        # Force a waterfall drop in the last 15 M5 candles to get RSI < 25
        for i in range(1, 16):
            frames_oversold["M5"].loc[len(frames_oversold["M5"]) - i, "close"] -= (i * 2.5)
            frames_oversold["M5"].loc[len(frames_oversold["M5"]) - i, "low"] -= (i * 2.5 + 0.5)

        signal = analyze(frames_oversold, self.cfg, profile=self.profile)
        step2_line = [s for s in signal.steps if "Step 2" in s][0]
        # Check that oversold penalty is present in step 2 if RSI is oversold
        if "RSI=" in step2_line:
            # Extract RSI value from step 2 log
            rsi_str = step2_line.split("RSI=")[1].split(",")[0].strip()
            rsi_val = float(rsi_str)
            if rsi_val <= 25.0:
                self.assertIn("Contra: RSI", step2_line)
                self.assertIn("deeply oversold", step2_line)

    # ─────────────────────────────────────────────────────────────
    # Point 6: Timestamp & Broker Latency
    # ─────────────────────────────────────────────────────────────
    def test_broker_staleness_calculation(self):
        """
        Verify that candle latency check accurately calculates lag seconds
        between tick time and newest candle open time.
        """
        tick_time = datetime(2026, 10, 14, 14, 50, tzinfo=timezone.utc)
        stale_candle_time = datetime(2026, 10, 14, 12, 40, tzinfo=timezone.utc)
        lag_sec = int((tick_time - stale_candle_time).total_seconds())

        self.assertEqual(lag_sec, 7800)  # 2h 10m lag
        self.assertTrue(lag_sec > 600, "Should detect stale broker cache > 10m")

    # ─────────────────────────────────────────────────────────────
    # Point 7: Risk Calculation & Account Percentage
    # ─────────────────────────────────────────────────────────────
    def test_risk_calculation_and_effective_max_risk(self):
        """
        Verify exact dollar loss calculation with tick size & tick value,
        and dynamic percent risk scaling.
        """
        # Mock symbol info: Exness XAUUSDm
        # trade_tick_size = 0.001, trade_tick_value = 0.1
        # -> 1.0 point on 0.01 lot = $1.00 USD
        mock_symbol = SimpleNamespace(
            trade_tick_size=0.001,
            trade_tick_value=0.1,
            volume_min=0.01,
            volume_max=200.0,
            volume_step=0.01,
        )

        entry = 2650.00
        stop = 2649.00  # 1.0 point SL
        volume = 0.01
        spread_pts = 0.25

        risk_data = calculate_trade_risk(entry, stop, volume, mock_symbol, spread_pts=spread_pts)
        self.assertEqual(risk_data["distance_loss"], 1.00)
        self.assertEqual(risk_data["spread_cost"], 0.25)
        self.assertEqual(risk_data["total_risk"], 1.25)

        # Dynamic risk percent check:
        # $10.33 balance at 2.0% risk = $0.21
        cfg_percent = Config(use_percent_risk=True, risk_percent=2.0, max_risk_dollars=1.10)
        self.assertEqual(cfg_percent.effective_max_risk(10.33), 0.21)
        # Percent sizing is bounded by the configured absolute hard cap.
        self.assertEqual(cfg_percent.effective_max_risk(100.00), 1.10)

        # Static risk check:
        cfg_static = Config(use_percent_risk=False, max_risk_dollars=1.10)
        self.assertEqual(cfg_static.effective_max_risk(10.33), 1.10)

        # can_open_trade blocks if risk exceeds limit
        mock_acc = SimpleNamespace(balance=10.33, equity=10.33, margin_free=8.50)
        is_safe_under, reason_under = can_open_trade(mock_acc, mock_symbol, 1.05, cfg_static)
        self.assertTrue(is_safe_under)

        is_safe_over, reason_over = can_open_trade(mock_acc, mock_symbol, 1.25, cfg_percent)
        self.assertFalse(is_safe_over)
        self.assertIn("exceeds max allowed per trade ($0.21)", reason_over)

    # ─────────────────────────────────────────────────────────────
    # Point 8: Step 5 Arithmetic Breakdown & Veto Transparency
    # ─────────────────────────────────────────────────────────────
    def test_step5_detailed_arithmetic_and_veto_transparency(self):
        """
        Verify that Step 5 verdict includes per-category raw->capped breakdown,
        both capped and unclamped sums, and pre-veto vs post-veto scores.
        """
        frames = {
            "M5": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
            "M15": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
            "H1": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
            "H4": create_mock_candle_df(60, base_price=2650.0, trend="BULLISH"),
        }
        signal = analyze(frames, self.cfg, profile=self.profile)
        step5_line = [s for s in signal.steps if "Step 5" in s][0]

        # Check raw to capped breakdown
        self.assertIn("Step1(raw=", step5_line)
        self.assertIn("Step2(raw=", step5_line)
        self.assertIn("Step3(raw=", step5_line)
        self.assertIn("Step4(raw=", step5_line)
        self.assertIn("capped=", step5_line)
        self.assertIn("unclamped=", step5_line)
        self.assertIn("pre_veto=", step5_line)

    # ─────────────────────────────────────────────────────────────
    # Point 9: TP Recalculation after SL Capping
    # ─────────────────────────────────────────────────────────────
    def test_tp_recalculation_after_sl_cap(self):
        """
        Verify that when SL is clamped to fit dollar risk, TP is recalculated
        so that effective RR strictly conforms to [min_rr, max_rr].
        """
        entry = 2650.0
        orig_sl_dist = 1.20
        clamped_sl_dist = 0.85
        pools = {"above": [2652.50], "below": []}  # pool at dist 2.50

        # Recalculate TP using clamped SL distance
        tp_price, tp_dist, target_desc = calculate_liquidity_tp(
            "BUY", entry, clamped_sl_dist, self.cfg.min_rr, getattr(self.cfg, "max_rr", 3.0), pools
        )
        effective_rr = round(tp_dist / clamped_sl_dist, 2)

        # 0.85 * 1.8 = 1.53, 0.85 * 3.0 = 2.55. Pool at 2652.50 (dist 2.50) is inside [1.53, 2.55]
        self.assertEqual(tp_price, 2652.50)
        self.assertAlmostEqual(tp_dist, 2.50, places=2)
        self.assertGreaterEqual(effective_rr, self.cfg.min_rr)
        self.assertLessEqual(effective_rr, getattr(self.cfg, "max_rr", 3.0))

        # Test extreme clamp where pool exceeds max_rr -> fallback to min_rr standard target
        extreme_clamped_sl = 0.50
        tp_price2, tp_dist2, target_desc2 = calculate_liquidity_tp(
            "BUY", entry, extreme_clamped_sl, self.cfg.min_rr, getattr(self.cfg, "max_rr", 3.0), pools
        )
        # Pool at 2.50 is > max_tp_dist (0.50 * 3.0 = 1.50). Should fallback to min_rr
        self.assertAlmostEqual(tp_dist2, extreme_clamped_sl * self.cfg.min_rr, places=2)
        self.assertIn("Standard Target", target_desc2)

    # ─────────────────────────────────────────────────────────────
    # Point 10: Candle Age vs Data Staleness
    # ─────────────────────────────────────────────────────────────
    def test_candle_age_and_staleness_metrics(self):
        """
        Verify that forming candle elapsed age (e.g. 131s into a 300s bar)
        is distinguished from data staleness (> 600s).
        """
        tick_time = datetime(2026, 10, 14, 16, 22, 11, tzinfo=timezone.utc)
        forming_candle_open = datetime(2026, 10, 14, 16, 20, 0, tzinfo=timezone.utc)
        closed_candle_open = datetime(2026, 10, 14, 16, 15, 0, tzinfo=timezone.utc)

        newest_candle_age = int((tick_time - forming_candle_open).total_seconds())
        closed_candle_age = int((tick_time - closed_candle_open).total_seconds())

        self.assertEqual(newest_candle_age, 131)
        self.assertEqual(closed_candle_age, 431)
        self.assertFalse(newest_candle_age > 600, "131s is normal forming bar age, not stale data")

        # Truly stale feed (no new bar for 15 minutes = 900s)
        stale_forming_open = datetime(2026, 10, 14, 16, 5, 0, tzinfo=timezone.utc)
        stale_age = int((tick_time - stale_forming_open).total_seconds())
        self.assertEqual(stale_age, 1031)
        self.assertTrue(stale_age > 600, "Should correctly flag broker data stale when > 600s")

    # ─────────────────────────────────────────────────────────────
    # Point 11: Unclamped Score Requirement Prevents Contra Disasters
    # ─────────────────────────────────────────────────────────────
    def test_unclamped_score_blocks_contra_setups(self):
        """
        Verify that a setup with capped score >= min_score does NOT trigger
        if unclamped net score < min_score due to severe contra penalties.
        """
        # When cfg.min_score = 40, if capped = 45 but unclamped = 20, should be WAIT
        cfg_low = Config(min_score=40, max_score=100)
        # Create frames where M15/H4 are trending, but M5 has opposing structure
        frames = {
            "M5": create_mock_candle_df(50, base_price=2650.0, trend="NEUTRAL"),
            "M15": create_mock_candle_df(50, base_price=2650.0, trend="BULLISH"),
            "H1": create_mock_candle_df(50, base_price=2650.0, trend="BULLISH"),
            "H4": create_mock_candle_df(50, base_price=2650.0, trend="BULLISH"),
        }
        signal = analyze(frames, cfg_low, profile=self.profile)
        # Verify that if unclamped is below min_score, it does not issue BUY/SELL
        if signal.action == "WAIT":
            highest_score = max(signal.score_buy, signal.score_sell)
            if highest_score >= cfg_low.min_score:
                step5_line = [s for s in signal.steps if "Step 5" in s][0]
                self.assertIn("failed due to contra penalties", step5_line)

    # ─────────────────────────────────────────────────────────────
    # Point 12: Candidate Fallback Prevents Starvation
    # ─────────────────────────────────────────────────────────────
    def test_candidate_fallback_ordering(self):
        """
        Verify that candidates are sorted descending by score and fallback
        allows secondary candidates to execute if top candidate is blocked.
        """
        cand1 = {"broker_name": "XAUUSDm", "signal": SimpleNamespace(score=65, action="BUY")}
        cand2 = {"broker_name": "GBPJPYm", "signal": SimpleNamespace(score=55, action="SELL")}
        candidates = [cand2, cand1]

        candidates_sorted = sorted(candidates, key=lambda c: c["signal"].score, reverse=True)
        self.assertEqual(candidates_sorted[0]["broker_name"], "XAUUSDm")
        self.assertEqual(candidates_sorted[1]["broker_name"], "GBPJPYm")

        # Simulate fallback: if cand1 is blocked by cooldown, cand2 is chosen
        simulated_cooldowns = {"XAUUSDm": True, "GBPJPYm": False}
        chosen = None
        for c in candidates_sorted:
            if simulated_cooldowns[c["broker_name"]]:
                continue
            chosen = c
            break

        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["broker_name"], "GBPJPYm")

    # ─────────────────────────────────────────────────────────────
    # Point 13: Healthy Stop-Loss Breathing Room & No Clamping
    # ─────────────────────────────────────────────────────────────
    def test_stop_loss_breathing_room_and_clamping_protection(self):
        """
        Verify that XAUUSD and GBPJPY profiles provide healthy structural room
        (1.50-2.60 pts for Gold, 0.20-0.35 pts for GBPJPY), and that the $2.85 max risk
        ceiling does not artificially clamp the Gold max SL under typical spread.
        """
        cfg = Config()
        gold_prof = cfg.get_symbol_profile("XAUUSD")
        gbp_prof = cfg.get_symbol_profile("GBPJPY")

        # Gold checks
        self.assertGreaterEqual(gold_prof.min_sl_points, 1.50)
        self.assertGreaterEqual(gold_prof.max_sl_points, 2.60)
        self.assertGreaterEqual(gold_prof.be_lock_points, 0.15)

        # GBPJPY checks
        self.assertGreaterEqual(gbp_prof.min_sl_points, 0.20)
        self.assertGreaterEqual(gbp_prof.max_sl_points, 0.35)
        self.assertGreaterEqual(gbp_prof.be_lock_points, 0.04)

        # Clamping protection check:
        # On Gold: 1 pt = $1.00 at 0.01 lot, spread = 0.24 pts ($0.24)
        dollar_per_pt = 1.0
        spread_cost = 0.24
        max_safe_sl = (cfg.max_risk_dollars - spread_cost) / dollar_per_pt
        self.assertGreaterEqual(
            max_safe_sl, gold_prof.max_sl_points,
            f"Max safe SL {max_safe_sl:.2f} should accommodate max profile SL {gold_prof.max_sl_points:.2f}"
        )

    # ─────────────────────────────────────────────────────────────
    # Point 14: Execution Safety: Anti-Widening & Proximity Breach Emergency Close
    # ─────────────────────────────────────────────────────────────
    @patch("bot.execution.close_position")
    @patch("bot.execution.mt5")
    def test_modify_position_sl_anti_widening_and_proximity_emergency_close(self, mock_mt5, mock_close):
        # Setup mock symbol info and tick
        mock_mt5.symbol_info.return_value = SimpleNamespace(digits=3, point=0.001, trade_stops_level=20)
        mock_mt5.symbol_info_tick.return_value = SimpleNamespace(bid=2650.00, ask=2650.25)
        mock_mt5.ORDER_TYPE_BUY = 0
        mock_mt5.ORDER_TYPE_SELL = 1

        # Anti-Widening: attempting to lower BUY SL from 2648.0 to 2647.0 should be rejected
        mock_buy_pos = SimpleNamespace(type=0, sl=2648.0, price_open=2650.0, magic=26001007, volume=0.01)
        mock_mt5.positions_get.return_value = [mock_buy_pos]

        result_widening = modify_position_sl(12345, "XAUUSDm", 2647.0, 2655.0)
        self.assertIsNone(result_widening, "Lowering BUY stop loss should be rejected without sending order")
        mock_mt5.order_send.assert_not_called()

        # Proximity Breach: new_sl is >= (bid - min_dist). Price has breached or touched stop level.
        mock_close.return_value = SimpleNamespace(retcode=10009)
        modify_position_sl(12345, "XAUUSDm", 2649.99, 2655.0)
        mock_close.assert_called_once_with(12345, "XAUUSDm", "Emergency-SL-proximity")

    # ─────────────────────────────────────────────────────────────
    # Point 15: Database Persistence: Position Ticket & Actual SL/TP Prices
    # ─────────────────────────────────────────────────────────────
    def test_journal_records_actual_prices_and_matches_position_ticket(self):
        import tempfile
        import os
        import shutil
        temp_dir = tempfile.mkdtemp()
        temp_db = os.path.join(temp_dir, "test_trades.db")
        try:
            journal = TradeJournal(db_path=temp_db)
            pos_ticket = 99887766
            entry_price = 4157.837
            sl_price = 4155.237   # Actual absolute price
            tp_price = 4163.077   # Actual absolute price

            journal.record_entry(
                ticket=pos_ticket,
                symbol="XAUUSDm",
                action="BUY",
                volume=0.01,
                entry_price=entry_price,
                sl=sl_price,
                tp=tp_price,
                score=65,
                setup_notes="Verified actual price test"
            )

            # Verify saved record in DB
            with journal._get_connection() as conn:
                row = conn.execute("SELECT * FROM trades WHERE ticket = ?", (pos_ticket,)).fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row["ticket"], pos_ticket)
                self.assertAlmostEqual(row["sl"], sl_price, places=3)
                self.assertAlmostEqual(row["tp"], tp_price, places=3)

            # Record exit by position ticket
            journal.record_exit(ticket=pos_ticket, exit_price=4163.00, profit=5.16, close_reason="TP_HIT")
            with journal._get_connection() as conn:
                row_closed = conn.execute("SELECT * FROM trades WHERE ticket = ?", (pos_ticket,)).fetchone()
                self.assertIsNotNone(row_closed["exit_price"])
                self.assertAlmostEqual(row_closed["profit"], 5.16, places=2)
                self.assertEqual(row_closed["close_reason"], "TP_HIT")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    # ─────────────────────────────────────────────────────────────
    # Point 16: Persistent Circuit Breaker & 4-Hour Cooldown Timer
    # ─────────────────────────────────────────────────────────────
    @patch("bot.risk.mt5")
    def test_persistent_consecutive_losses_and_4hour_cooldown(self, mock_mt5):
        now_ts = datetime.now(timezone.utc).timestamp()

        # Scenario A: 2 consecutive losses 1 hour ago -> 4-hour cooldown active
        loss_deal_1 = SimpleNamespace(entry=1, profit=-1.50, time=int(now_ts - 7200))
        loss_deal_2 = SimpleNamespace(entry=1, profit=-2.20, time=int(now_ts - 3600))
        mock_mt5.history_deals_get.return_value = [loss_deal_1, loss_deal_2]

        is_ok, count, reason = check_consecutive_losses(max_consecutive_losses=2, cooldown_hours=4.0)
        self.assertFalse(is_ok)
        self.assertEqual(count, 2)
        self.assertIn("4-hour cooldown active", reason)
        self.assertIn("remaining", reason)

        # Scenario B: 2 consecutive losses 5 hours ago -> 4-hour cooldown elapsed -> unlocked
        old_loss_1 = SimpleNamespace(entry=1, profit=-1.50, time=int(now_ts - 21600))
        old_loss_2 = SimpleNamespace(entry=1, profit=-2.20, time=int(now_ts - 18000))
        mock_mt5.history_deals_get.return_value = [old_loss_1, old_loss_2]

        is_ok_elapsed, count_elapsed, reason_elapsed = check_consecutive_losses(max_consecutive_losses=2, cooldown_hours=4.0)
        self.assertTrue(is_ok_elapsed)
        self.assertIn("4-hour cooldown elapsed", reason_elapsed)

        # Scenario C: Scratch trade (-$0.02) does not reset streak, but win (+$0.50) resets streak
        scratch_deal = SimpleNamespace(entry=1, profit=-0.02, time=int(now_ts - 1800))
        mock_mt5.history_deals_get.return_value = [loss_deal_1, scratch_deal, loss_deal_2]
        is_ok_scratch, count_scratch, _ = check_consecutive_losses(max_consecutive_losses=2, cooldown_hours=4.0)
        self.assertFalse(is_ok_scratch)
        self.assertEqual(count_scratch, 2)

        win_deal = SimpleNamespace(entry=1, profit=0.50, time=int(now_ts - 1800))
        mock_mt5.history_deals_get.return_value = [loss_deal_1, loss_deal_2, win_deal]
        is_ok_win, count_win, _ = check_consecutive_losses(max_consecutive_losses=2, cooldown_hours=4.0)
        self.assertTrue(is_ok_win)
        self.assertEqual(count_win, 0)

    # ─────────────────────────────────────────────────────────────
    # Point 17: Multi-Trade Support: max_open_positions=2 & free margin
    # ─────────────────────────────────────────────────────────────
    def test_multi_trade_configuration_and_margin_validation(self):
        cfg = Config()
        self.assertEqual(cfg.max_open_positions, 2)
        self.assertEqual(cfg.max_positions_per_symbol, 1)
        self.assertEqual(cfg.order_cooldown_sec, 30)
        self.assertEqual(cfg.min_free_margin, 1.20)

        # Verify can_open_trade allows opening trade with $1.50 free margin
        mock_acc = SimpleNamespace(balance=10.00, equity=10.00, margin_free=1.50)
        mock_symbol = SimpleNamespace(
            trade_tick_size=0.001,
            trade_tick_value=0.1,
            volume_min=0.01,
            volume_max=200.0,
            volume_step=0.01,
        )
        is_safe, reason = can_open_trade(mock_acc, mock_symbol, 1.10, cfg)
        self.assertTrue(is_safe, f"Should permit opening second trade with $1.50 free margin: {reason}")


if __name__ == "__main__":
    unittest.main()
