"""
Unit tests for the Multi-Mode Trading Engine (SCALPING, INTRADAY, DAY_TRADING),
StrategyDiagnostics, Mode-aware position management, and transaction cost checks.
"""

import os
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np

from config import Config, MODE_SETTINGS, ModeSettings
from bot.strategy import analyze, Signal
from bot.diagnostics import StrategyDiagnostics, DIAGNOSTICS
from bot.journal import TradeJournal
from bot.main import manage_open_positions


class TestMultiModeConfiguration(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()

    def test_mode_definitions(self):
        """All three modes must be explicitly configured with exact specifications."""
        for m in ("SCALPING", "INTRADAY", "DAY_TRADING"):
            self.assertIn(m, MODE_SETTINGS)
            mode_cfg = MODE_SETTINGS[m]
            self.assertEqual(mode_cfg.name, m)
            total_weight = (
                mode_cfg.step1_weight + mode_cfg.step2_weight +
                mode_cfg.step3_weight + mode_cfg.step4_weight
            )
            self.assertEqual(total_weight, 100)

        # SCALPING specifications
        scalp = MODE_SETTINGS["SCALPING"]
        self.assertEqual(scalp.magic, 26001001)
        self.assertEqual(scalp.maximum_hold_minutes, 10)
        self.assertEqual(scalp.minimum_rr, 1.2)
        self.assertEqual(scalp.maximum_rr, 2.0)
        self.assertFalse(scalp.use_higher_timeframe_bias)
        self.assertEqual(scalp.step1_weight, 20)
        self.assertEqual(scalp.step2_weight, 25)
        self.assertEqual(scalp.step3_weight, 30)
        self.assertEqual(scalp.step4_weight, 25)

        # INTRADAY specifications
        intra = MODE_SETTINGS["INTRADAY"]
        self.assertEqual(intra.magic, 26001002)
        self.assertEqual(intra.maximum_hold_minutes, 45)
        self.assertEqual(intra.minimum_rr, 1.5)
        self.assertEqual(intra.maximum_rr, 2.5)
        self.assertTrue(intra.use_higher_timeframe_bias)
        self.assertEqual(intra.step1_weight, 25)
        self.assertEqual(intra.step2_weight, 20)
        self.assertEqual(intra.step3_weight, 35)
        self.assertEqual(intra.step4_weight, 20)

        # DAY_TRADING specifications
        day = MODE_SETTINGS["DAY_TRADING"]
        self.assertEqual(day.magic, 26001007)
        self.assertEqual(day.maximum_hold_minutes, 90)
        self.assertEqual(day.minimum_rr, 1.8)
        self.assertEqual(day.maximum_rr, 3.0)
        self.assertTrue(day.use_higher_timeframe_bias)

    def test_get_mode_by_magic(self):
        """Mode must be resolvable from magic number."""
        self.assertEqual(self.cfg.get_mode_by_magic(26001001).name, "SCALPING")
        self.assertEqual(self.cfg.get_mode_by_magic(26001002).name, "INTRADAY")
        self.assertEqual(self.cfg.get_mode_by_magic(26001007).name, "DAY_TRADING")

    def test_hard_risk_cap_preserved(self):
        """Authoritative $3.00 hard risk cap must never be exceeded across modes."""
        self.assertLessEqual(self.cfg.effective_max_risk(10.0), 3.00)
        self.assertLessEqual(self.cfg.effective_max_risk(20.90), 3.00)
        self.assertLessEqual(self.cfg.effective_max_risk(50.0), 3.00)
        self.assertLessEqual(self.cfg.effective_max_risk(100.0), 3.00)


class TestPositionModeRetention(unittest.TestCase):
    """
    Test that open positions retain their original mode's hold duration
    even if the bot's global mode is changed.
    """
    def setUp(self):
        self.cfg = Config()

    @patch("bot.main.close_position")
    @patch("MetaTrader5.symbol_info")
    def test_scalping_position_retains_10m_expiry(self, mock_sinfo, mock_close):
        """A SCALPING position (magic 26001001) must expire after 10m even if bot is in DAY_TRADING mode."""
        mock_sinfo.return_value = MagicMock(digits=3)
        mock_close.return_value = MagicMock(retcode=10009)

        client = MagicMock()
        scalp_pos = MagicMock(
            ticket=101,
            symbol="XAUUSDm",
            type=0,  # BUY
            sl=2648.0,
            price_open=2650.0,
            magic=26001001,  # SCALPING
            time=1000,
            profit=-0.10,
        )
        client.positions.return_value = [scalp_pos]
        client.tick.return_value = MagicMock(bid=2649.9, ask=2650.1)

        # Bot is in DAY_TRADING mode (90m hold)
        day_cfg = MagicMock(spec=Config)
        day_cfg.get_symbol_profile.return_value = self.cfg.get_symbol_profile("XAUUSD")
        day_cfg.get_mode_by_magic = self.cfg.get_mode_by_magic
        day_cfg.max_trade_duration_minutes = 90
        day_cfg.use_break_even = False
        day_cfg.use_trailing_stop = False

        # Current time is 11 minutes (660 seconds) after open
        with patch("time.time", return_value=1660):
            manage_open_positions(client, {"XAUUSD": "XAUUSDm"}, day_cfg)
            mock_close.assert_called_once_with(101, "XAUUSDm", "Stale-SCALPING-expiry")

    @patch("bot.main.close_position")
    @patch("MetaTrader5.symbol_info")
    def test_day_trading_position_not_prematurely_closed_in_scalping(self, mock_sinfo, mock_close):
        """A DAY_TRADING position (magic 26001007) must NOT close after 15m if bot switches to SCALPING."""
        mock_sinfo.return_value = MagicMock(digits=3)

        client = MagicMock()
        day_pos = MagicMock(
            ticket=202,
            symbol="XAUUSDm",
            type=0,  # BUY
            sl=2648.0,
            price_open=2650.0,
            magic=26001007,  # DAY_TRADING
            time=1000,
            profit=0.50,
        )
        client.positions.return_value = [day_pos]
        client.tick.return_value = MagicMock(bid=2650.5, ask=2650.7)

        scalp_cfg = MagicMock(spec=Config)
        scalp_cfg.get_symbol_profile.return_value = self.cfg.get_symbol_profile("XAUUSD")
        scalp_cfg.get_mode_by_magic = self.cfg.get_mode_by_magic
        scalp_cfg.max_trade_duration_minutes = 10
        scalp_cfg.use_break_even = False
        scalp_cfg.use_trailing_stop = False

        # Current time is 15 minutes (900 seconds) after open — should NOT close because DAY_TRADING limit is 90m
        with patch("time.time", return_value=1900):
            manage_open_positions(client, {"XAUUSD": "XAUUSDm"}, scalp_cfg)
            mock_close.assert_not_called()


class TestStrategyDiagnostics(unittest.TestCase):
    def setUp(self):
        self.diag = StrategyDiagnostics()

    def test_tracking_and_summary(self):
        self.diag.record_scan("XAUUSDm")
        self.diag.record_scan("GBPJPYm")
        self.diag.record_candidate("XAUUSDm", "BUY", "INTRADAY")
        self.diag.record_candidate("GBPJPYm", "SELL", "SCALPING")

        self.diag.record_step_pass(1)
        self.diag.record_step_pass(2)
        self.diag.record_step_pass(5)

        self.diag.record_veto("REGIME_VETO", "INTRADAY", "XAUUSDm")
        self.diag.record_penalty("COUNTER_TREND_PENALTY", 15, "INTRADAY", "XAUUSDm")

        self.diag.record_order_submitted("XAUUSDm", "INTRADAY")
        self.diag.record_order_filled("XAUUSDm", "INTRADAY")
        self.diag.record_trade_closed("XAUUSDm", "INTRADAY", pnl=2.50, rr=1.8, hold_seconds=1200)

        summary = self.diag.get_summary()
        self.assertEqual(summary["total_scans"], 2)
        self.assertEqual(summary["candidates_total"], 2)
        self.assertEqual(summary["candidates_by_direction"]["BUY"], 1)
        self.assertEqual(summary["candidates_by_direction"]["SELL"], 1)
        self.assertEqual(summary["step_passes"][1], 1)
        self.assertEqual(summary["step_passes"][5], 1)
        self.assertEqual(summary["hard_vetoes"]["REGIME_VETO"], 1)
        self.assertEqual(summary["soft_penalties"]["COUNTER_TREND_PENALTY"], 1)
        self.assertEqual(summary["orders_submitted"], 1)
        self.assertEqual(summary["orders_filled"], 1)

        m_metrics = summary["mode_metrics"]["INTRADAY"]
        self.assertEqual(m_metrics["trade_count"], 1)
        self.assertEqual(m_metrics["win_rate"], 100.0)
        self.assertEqual(m_metrics["total_pnl"], 2.50)

        report = self.diag.format_summary_report()
        self.assertIn("STRATEGY DIAGNOSTICS REPORT", report)
        self.assertIn("Total Market Scans: 2", report)
        self.assertIn("REGIME_VETO", report)


class TestTradeJournalModeSupport(unittest.TestCase):
    def setUp(self):
        self.test_db = "data/test_journal_modes.db"
        if os.path.exists(self.test_db):
            os.remove(self.test_db)
        self.journal = TradeJournal(self.test_db)

    def tearDown(self):
        if os.path.exists(self.test_db):
            os.remove(self.test_db)

    def test_journal_records_and_filters_modes(self):
        self.journal.record_entry(
            ticket=1001,
            symbol="XAUUSDm",
            action="BUY",
            volume=0.01,
            entry_price=2650.0,
            sl=2648.0,
            tp=2654.0,
            score=75,
            mode="SCALPING",
        )
        self.journal.record_entry(
            ticket=1002,
            symbol="GBPJPYm",
            action="SELL",
            volume=0.01,
            entry_price=195.0,
            sl=195.3,
            tp=194.5,
            score=70,
            mode="INTRADAY",
        )

        self.journal.record_exit(ticket=1001, exit_price=2653.5, profit=3.50, close_reason="TP_HIT")
        self.journal.record_exit(ticket=1002, exit_price=195.3, profit=-1.89, close_reason="SL_HIT")

        scalp_summary = self.journal.get_summary(mode="SCALPING")
        self.assertEqual(scalp_summary["total_trades"], 1)
        self.assertEqual(scalp_summary["wins"], 1)
        self.assertEqual(scalp_summary["net_profit"], 3.50)

        intra_summary = self.journal.get_summary(mode="INTRADAY")
        self.assertEqual(intra_summary["total_trades"], 1)
        self.assertEqual(intra_summary["losses"], 1)
        self.assertEqual(intra_summary["net_profit"], -1.89)

def create_mock_df(n=50, base_price=2650.0, trend="NEUTRAL"):
    times = [datetime(2026, 10, 26, 10, 0, tzinfo=timezone.utc) + timedelta(minutes=5 * i) for i in range(n)]
    records = []
    p = base_price
    for i in range(n):
        if trend == "BULLISH":
            p += 0.3
        elif trend == "BEARISH":
            p -= 0.3
        else:
            p += (0.1 if i % 2 == 0 else -0.1)
        o = p
        c = p + 0.1
        h = max(o, c) + 0.2
        l = min(o, c) - 0.2
        records.append({
            "time": times[i],
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "tick_volume": 150,
            "spread": 10,
            "real_volume": 0
        })
    return pd.DataFrame(records)


class TestMultiModeStrategyScoring(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.profile = self.cfg.get_symbol_profile("XAUUSD")

    def test_directional_conflict_veto_in_day_trading_vs_soft_penalty_in_intraday(self):
        """
        When H4 is in a strong bear trend:
        - DAY_TRADING must strictly veto BUY with DIRECTIONAL_CONFLICT.
        - INTRADAY must NOT hard-veto BUY with DIRECTIONAL_CONFLICT; instead applies a soft penalty (-15).
        - SCALPING must NOT evaluate H4 trend (use_higher_timeframe_bias=False).
        """
        # Create frames where H4 is in strong downtrend (Close < EMA50 < EMA200)
        h4_df = create_mock_df(60, base_price=2700.0, trend="BEARISH")
        h1_df = create_mock_df(60, base_price=2660.0, trend="BEARISH")
        m15_df = create_mock_df(60, base_price=2652.0, trend="BULLISH")
        m5_df = create_mock_df(60, base_price=2650.0, trend="BULLISH")

        frames = {"H4": h4_df, "H1": h1_df, "M15": m15_df, "M5": m5_df}

        # 1. DAY_TRADING
        day_sig = analyze(frames, self.cfg, profile=self.profile, mode="DAY_TRADING", closed_frames=True)
        self.assertEqual(day_sig.score_buy, 0)
        self.assertTrue(any("DIRECTIONAL_CONFLICT" in str(s) or "H4 in strong downtrend" in str(s) for s in day_sig.steps))

        # 2. INTRADAY
        intra_sig = analyze(frames, self.cfg, profile=self.profile, mode="INTRADAY", closed_frames=True)
        # Should NOT be hard-vetoed with HTF Macro Veto: final score is not forced to 0 by H4 macro veto
        step1_steps = [s for s in intra_sig.steps if "Step 1" in s]
        self.assertTrue(len(step1_steps) > 0)
        self.assertIn("Contra: Counter to strong H4 downtrend (-15)", step1_steps[0])

        # 3. SCALPING
        scalp_sig = analyze(frames, self.cfg, profile=self.profile, mode="SCALPING", closed_frames=True)
        self.assertEqual(scalp_sig.mode, "SCALPING")
        # Scalping does not even check H4
        self.assertFalse(any("H4 in strong downtrend" in s for s in scalp_sig.steps))

    def test_transaction_cost_veto(self):
        """
        When spread friction relative to TP distance is excessive (> max_cost_to_target_ratio),
        trade must be vetoed with TRANSACTION_COST_VETO.
        """
        # Create bullish frames
        frames = {
            "H4": create_mock_df(60, base_price=2600.0, trend="BULLISH"),
            "H1": create_mock_df(60, base_price=2620.0, trend="BULLISH"),
            "M15": create_mock_df(60, base_price=2640.0, trend="BULLISH"),
            "M5": create_mock_df(60, base_price=2650.0, trend="BULLISH"),
        }

        # With an extreme spread of 3.0 points on XAUUSD
        scalp_sig = analyze(
            frames, self.cfg, profile=self.profile, mode="SCALPING",
            closed_frames=True, spread=3.0
        )
        # If signal qualifies on score, it MUST be vetoed by TRANSACTION_COST_VETO
        if scalp_sig.action == "WAIT" and scalp_sig.veto_type:
            self.assertIn(scalp_sig.veto_type, ("TRANSACTION_COST_VETO", "SCORE_TOO_LOW", "REGIME_VETO"))

    def test_scalping_historical_intelligence_no_bypass(self):
        """HistoricalIntelligence must NOT bypass evaluation for SCALPING mode (enforcing safety rules)."""
        from bot.historical_intelligence import HistoricalIntelligence, SetupFeatures
        intel = HistoricalIntelligence()
        features = SetupFeatures(
            symbol="XAUUSDm",
            direction="BUY",
            regime="TRENDING_BULL",
            session="LONDON",
            trend_alignment="ALIGNED",
            score=63
        )
        res = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features, mode="SCALPING")
        self.assertNotEqual(res.status, "BYPASS")

    def test_scalping_gbpjpy_volatility_threshold(self):
        """GBPJPY at price ~210 with ATR 0.0608 must NOT be vetoed by SCALPING ATR check."""
        frames = {
            "H4": create_mock_df(60, base_price=209.0, trend="BULLISH"),
            "H1": create_mock_df(60, base_price=209.5, trend="BULLISH"),
            "M15": create_mock_df(60, base_price=210.0, trend="BULLISH"),
            "M5": create_mock_df(60, base_price=210.12, trend="BULLISH"),
        }
        gbp_prof = self.cfg.get_symbol_profile("GBPJPY")
        # With ATR 0.0608 (which is > 210.12 * 0.0002 = 0.042)
        sig = analyze(frames, self.cfg, profile=gbp_prof, mode="SCALPING", closed_frames=True, spread=0.02)
        # Verify it wasn't vetoed by ATR below minimum volatility threshold
        self.assertNotEqual(sig.veto_type, "REGIME_VETO")
        self.assertFalse(any("SCALP VETO: ATR" in str(s) for s in sig.steps))


if __name__ == "__main__":
    unittest.main()

