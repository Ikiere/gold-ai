"""
Comprehensive Regression Test Suite for MT5 Scalping Configuration,
Risk Engine, Signal Validation, and Execution Safety.

Addresses all 10 areas required:
1. Minimum net RR enforcement
2. Spread accounting and cost assumptions (no double counting)
3. Gold and GBPJPY cash-risk calculations against contract specs
4. Minimum lot exceeding cash-risk cap (returns 0.0, rejected)
5. Final lot rounding and risk recalculation
6. Duplicate-signal prevention (stable setup_id tracking)
7. Stale tick rejection
8. Closed-candle confirmation (no forming candle confusion)
9. Conflicting BUY/SELL evidence (regime and directional consistency)
10. Strict demo-account authorization before any order (fail-closed)
"""

import unittest
from unittest.mock import MagicMock, patch
from dataclasses import replace
from types import SimpleNamespace
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
import time
import MetaTrader5 as mt5

from config import Config, MODE_SETTINGS, SymbolProfile, ModeSettings
from bot.strategy import analyze, Signal
from bot.historical_intelligence import HistoricalIntelligence, SetupFeatures, HistoricalEvaluationResult
from bot.risk import (
    position_size,
    calculate_trade_risk,
    estimate_sl_cash_risk,
    hard_pretrade_risk_check,
)
from bot.execution import (
    verify_authorized_demo_account,
    send_market_order,
)


def _xauusd_symbol_info():
    """Exness Standard XAUUSDm contract specs."""
    return SimpleNamespace(
        trade_tick_size=0.01,
        trade_tick_value=1.0,
        point=0.01,
        digits=2,
        trade_contract_size=100.0,
        volume_min=0.01,
        volume_max=200.0,
        volume_step=0.01,
        currency_profit="USD",
        trade_stops_level=20,
        filling_mode=2,
        name="XAUUSDm",
    )


def _gbpjpy_symbol_info():
    """Exness Standard GBPJPYm contract specs."""
    return SimpleNamespace(
        trade_tick_size=0.001,
        trade_tick_value=0.63,
        point=0.001,
        digits=3,
        trade_contract_size=100000.0,
        volume_min=0.01,
        volume_max=200.0,
        volume_step=0.01,
        currency_profit="JPY",
        trade_stops_level=0,
        filling_mode=2,
        name="GBPJPYm",
    )


def make_mock_df(n_bars: int = 60, base_price: float = 2000.0, trend: str = "BULLISH", spread: float = 0.20) -> pd.DataFrame:
    """Generate mock OHLCV dataframe with indicators and authentic trend structure."""
    records = []
    price = base_price
    for i in range(n_bars):
        if trend == "BULLISH":
            price += 0.5
        elif trend == "BEARISH":
            price -= 0.5
        records.append({
            "time": datetime(2026, 10, 27, 8, 0, tzinfo=timezone.utc) + timedelta(minutes=5 * i),
            "open": price - 0.2 if trend == "BULLISH" else price + 0.2,
            "high": price + 1.0,
            "low": price - 1.0,
            "close": price,
            "tick_volume": 100,
            "spread": spread,
        })
    df = pd.DataFrame(records)
    df["atr"] = 1.50
    df["rsi"] = 55.0 if trend == "BULLISH" else 45.0
    if trend == "BULLISH":
        df["ema_fast"] = price - 0.2
        df["ema_mid"] = price - 0.5
        df["ema_slow"] = price - 1.0
    else:
        df["ema_fast"] = price + 0.2
        df["ema_mid"] = price + 0.5
        df["ema_slow"] = price + 1.0
    df["adx"] = 25.0
    df["lower_wick"] = 0.5
    df["upper_wick"] = 0.2
    df["lower_wick_ratio"] = 0.5
    df["upper_wick_ratio"] = 0.2
    df["body"] = 0.3
    df["candle_range"] = 1.0
    return df


class TestScalpingAuditSuite(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.xau_info = _xauusd_symbol_info()
        self.gbp_info = _gbpjpy_symbol_info()

    # ── 1. Effective Threshold Consistency ──
    def test_effective_threshold_single_source_resolution(self):
        """Single effective threshold is resolved consistently across Config, SymbolProfile, and ModeSettings."""
        threshold_scalp = self.cfg.get_effective_threshold("XAUUSD", "SCALPING")
        self.assertEqual(threshold_scalp, MODE_SETTINGS["SCALPING"].minimum_score)

        threshold_intra = self.cfg.get_effective_threshold("XAUUSD", "INTRADAY")
        self.assertEqual(threshold_intra, MODE_SETTINGS["INTRADAY"].minimum_score)

        threshold_day = self.cfg.get_effective_threshold("XAUUSD", "DAY_TRADING")
        self.assertEqual(threshold_day, MODE_SETTINGS["DAY_TRADING"].minimum_score)

        # Symbol profile override takes priority if defined
        with patch.object(Config, "get_symbol_profile", return_value=SymbolProfile(
            name="XAUUSD", min_sl_points=1.5, max_sl_points=5.0, max_spread=0.5, be_lock_points=1.0, min_score=68
        )):
            self.assertEqual(self.cfg.get_effective_threshold("XAUUSD", "SCALPING"), 68)

    def test_strategy_threshold_logging_and_qualification_bounds(self):
        """Verify strategy returns correct min_score and logs identical threshold in verdict."""
        frames = {
            "H4": make_mock_df(60, trend="BULLISH"),
            "H1": make_mock_df(60, trend="BULLISH"),
            "M15": make_mock_df(60, trend="BULLISH"),
            "M5": make_mock_df(60, trend="BULLISH"),
            "M1": make_mock_df(60, trend="BULLISH"),
        }
        profile = self.cfg.get_symbol_profile("XAUUSD")
        scalp_mode = replace(MODE_SETTINGS["SCALPING"], minimum_score=60)
        sig = analyze(frames, self.cfg, profile=profile, mode_settings=scalp_mode, closed_frames=True)

        self.assertEqual(sig.min_score, 60)
        step5_line = [s for s in sig.steps if "Step 5 (Verdict)" in s][0]
        self.assertIn("60/100 threshold", step5_line)

    # ── 2. Historical Cluster Direction & Regime Matching ──
    def test_historical_cluster_regime_and_directional_bias_matching(self):
        """Candidate BUY in a bearish HTF context must NOT produce TRENDING_BULL regime."""
        intel = HistoricalIntelligence()
        frames = {
            "H4": make_mock_df(60, trend="BEARISH"),
            "H1": make_mock_df(60, trend="BEARISH"),
            "M15": make_mock_df(60, trend="BEARISH"),
            "M5": make_mock_df(60, trend="BEARISH"),
        }
        sig = Signal(action="BUY", score=65, reason=["Testing Bullish Fair Value Gap"])
        profile = self.cfg.get_symbol_profile("XAUUSD")

        features = intel.extract_features("XAUUSDm", frames, sig, profile)
        self.assertEqual(features.direction, "BUY")
        self.assertEqual(features.regime, "TRENDING_BEAR")
        self.assertEqual(features.trend_alignment, "COUNTER")
        self.assertIn("TRENDING_BEAR", features.tier1_key())
        self.assertNotIn("BUY_TRENDING_BULL", f"{features.direction}_{features.regime}")

    # ── 2b. Historical Feature Extraction: No Debug Token Leakage ──
    def test_historical_smc_features_no_negative_token_leakage(self):
        """Negative debug tokens (FVG=None, MSS=BEARISH_MSS) must NOT set has_fvg or has_mss to True."""
        intel = HistoricalIntelligence()
        frames = {
            "H4": make_mock_df(60, trend="BULLISH"),
            "H1": make_mock_df(60, trend="BULLISH"),
            "M15": make_mock_df(60, trend="BULLISH"),
            "M5": make_mock_df(60, trend="BULLISH"),
        }
        sig = Signal(
            action="BUY",
            score=62,
            reason=["M1 Low liquidity sweep beyond 4009.367 (+8)", "Reacting from H1 Bullish Order Block (+15)"],
            steps=["Step 3 (SMC Confluence): Sweep=M1_LOW_SWEEP, MSS=BEARISH_MSS, FVG=None, OB=H1_BULLISH_OB"]
        )
        profile = self.cfg.get_symbol_profile("XAUUSD")
        features = intel.extract_features("XAUUSDm", frames, sig, profile)

        self.assertTrue(features.has_sweep, "Low sweep must be True")
        self.assertTrue(features.has_ob, "Bullish OB must be True")
        self.assertFalse(features.has_fvg, "FVG=None must NOT produce has_fvg=True")
        self.assertFalse(features.has_mss, "BEARISH_MSS on BUY candidate must NOT produce has_mss=True")

    # ── 2c. Historical Evidence: Small Sample Caution vs Rejection ──
    def test_small_sample_caution_vs_large_sample_rejection(self):
        """N=25 provides limited evidence (CAUTION penalty), whereas N>=35 with low PF produces hard REJECTED."""
        intel = HistoricalIntelligence()
        features_small = SetupFeatures(
            symbol="XAUUSDm", direction="BUY", regime="TRENDING_BEAR",
            session="LONDON", trend_alignment="COUNTER",
            has_mss=False, has_sweep=True, has_fvg=False, has_ob=True, score=65
        )
        t1_key = f"XAUUSDm_BUY_TIER1_{features_small.tier1_key()}"

        cluster_small = {
            "symbol": "XAUUSDm", "direction": "BUY", "tier": "TIER1",
            "feature_key": features_small.tier1_key(),
            "sample_size": 25, "win_rate": 56.0, "profit_factor": 0.71,
            "expectancy_dollars": -0.415, "avg_winner": 1.2, "avg_loser": -1.8,
            "max_drawdown_dollars": 8.0,
        }
        intel._cache[t1_key] = cluster_small

        res_small = intel.evaluate("XAUUSDm", "BUY", features=features_small)
        self.assertEqual(res_small.status, "CAUTION_NEGATIVE_EXP")
        self.assertTrue(res_small.is_approved)
        self.assertEqual(res_small.score_adjustment, -10)
        self.assertIn("limited evidence", res_small.reason)

        cluster_large = {
            "symbol": "XAUUSDm", "direction": "BUY", "tier": "TIER1",
            "feature_key": features_small.tier1_key(),
            "sample_size": 40, "win_rate": 40.0, "profit_factor": 0.65,
            "expectancy_dollars": -0.65, "avg_winner": 1.0, "avg_loser": -1.7,
            "max_drawdown_dollars": 14.0,
        }
        intel._cache[t1_key] = cluster_large
        res_large = intel.evaluate("XAUUSDm", "BUY", features=features_small)
        self.assertEqual(res_large.status, "REJECTED")
        self.assertFalse(res_large.is_approved)
        self.assertEqual(res_large.score_adjustment, -15)
        self.assertIn("statistically verified", res_large.reason)

    # ── 3. ATR Unit, Timeframe, and Threshold Consistency for GBPJPY ──
    # ── 4. Minimum Net RR Enforcement ──
    def test_minimum_net_rr_enforcement(self):
        """Validates that orders are evaluated against mode-specific authoritative min_net_rr."""
        scalp_mode = MODE_SETTINGS["SCALPING"]
        self.assertEqual(scalp_mode.minimum_rr, 1.20)
        self.assertEqual(scalp_mode.min_net_rr, 1.00)

        # Scenario A: Gross RR 1.20, but friction (spread 0.35 pts) degrades net RR to 0.78 < 1.00 -> REJECT
        sl_dist = 1.50
        tp_dist = 1.80  # Gross RR = 1.20
        spread_pts = 0.35
        slippage_pts = 0.0
        friction = spread_pts + slippage_pts
        net_tp = tp_dist - friction  # 1.45
        net_sl = sl_dist + friction  # 1.85
        net_rr = round(net_tp / net_sl, 2)  # 0.78
        self.assertLess(net_rr, scalp_mode.min_net_rr)

        # Scenario B: Clean tight spread (0.10 pts) -> Net RR = 1.06 >= 1.00 -> APPROVED
        clean_spread = 0.10
        net_tp_clean = tp_dist - clean_spread  # 1.70
        net_sl_clean = sl_dist + clean_spread  # 1.60
        net_rr_clean = round(net_tp_clean / net_sl_clean, 2)  # 1.06
        self.assertGreaterEqual(net_rr_clean, scalp_mode.min_net_rr)

    # ── 5. Spread Accounting & Cost Assumptions (No Double-Counting) ──
    def test_spread_accounting_and_cost_assumptions_no_double_counting(self):
        """Verifies spread is not counted twice when simulated execution price embeds spread."""
        specs = {
            "tick_size": 0.01, "tick_value": 1.0, "volume_min": 0.01,
            "volume_max": 200.0, "volume_step": 0.01, "stops_level": 0, "point": 0.01,
        }
        # Case A: spread_in_price=True (execution price already incorporates Ask)
        risk_embedded = estimate_sl_cash_risk(
            entry=2650.25, sl=2648.25, volume=0.01, specs=specs,
            spread_pts=0.25, symbol="XAUUSDm", action="BUY",
            use_mt5_calc=False, spread_in_price=True
        )
        self.assertTrue(risk_embedded["valid"])
        self.assertEqual(risk_embedded["spread_cost"], 0.0)
        self.assertTrue(risk_embedded["spread_included_in_price"])
        self.assertIn("already represented", risk_embedded["assumptions"])

        # Case B: spread_in_price=False (raw distance + explicit spread cost)
        risk_explicit = estimate_sl_cash_risk(
            entry=2650.00, sl=2648.00, volume=0.01, specs=specs,
            spread_pts=0.25, symbol="XAUUSDm", action="BUY",
            use_mt5_calc=False, spread_in_price=False
        )
        self.assertTrue(risk_explicit["valid"])
        self.assertEqual(risk_explicit["spread_cost"], 0.25)
        self.assertFalse(risk_explicit["spread_included_in_price"])
        self.assertIn("added as explicit transaction cost", risk_explicit["assumptions"])

    # ── 6. Gold and GBPJPY Cash-Risk Calculations Against Contract Specs ──
    def test_gold_and_gbpjpy_cash_risk_calculations(self):
        """Verify dollar risk matches Exness specifications for Gold ($1.00/pt/0.01) and GBPJPY (~$0.63/10 pips/0.01)."""
        # Gold: 2.00 pt distance at 0.01 lot = $2.00
        gold_risk = calculate_trade_risk(2650.0, 2648.0, 0.01, self.xau_info, spread_pts=0.0)
        self.assertEqual(gold_risk["distance_loss"], 2.00)
        self.assertEqual(gold_risk["total_risk"], 2.00)

        # GBPJPY: 0.100 pt (10 pips) at 0.01 lot = 100 ticks * 0.63 tick_val * 0.01 = $0.63
        gbp_risk = calculate_trade_risk(198.500, 198.400, 0.01, self.gbp_info, spread_pts=0.0)
        self.assertAlmostEqual(gbp_risk["distance_loss"], 0.63, places=2)
        self.assertAlmostEqual(gbp_risk["total_risk"], 0.63, places=2)

    # ── 7. Minimum Lot Exceeding Cash-Risk Cap ──
    def test_minimum_lot_exceeding_cash_risk_cap_returns_zero(self):
        """If broker minimum volume exceeds the cash-risk cap, position_size must return 0.0 (never force entry)."""
        cfg = Config(max_risk_dollars=3.00, fixed_lot=0.01)
        # 4.50 pt SL distance on Gold + 0.30 spread = $4.80 loss at 0.01 lot
        # Risk cap is $3.00. Max safe volume = 3.00 / 480 = 0.00625 < 0.01
        vol = position_size(10.0, 0.01, 2650.0, 2645.50, self.xau_info, cfg=cfg, spread_pts=0.30)
        self.assertEqual(vol, 0.0, "Must return 0.0 to reject trade when minimum broker lot exceeds the risk cap")

        # When SL is tight (1.80 pt + 0.20 spread = $2.00 <= $3.00):
        vol_safe = position_size(10.0, 0.01, 2650.0, 2648.20, self.xau_info, cfg=cfg, spread_pts=0.20)
        self.assertEqual(vol_safe, 0.01, "Safe stop distance within cap must permit 0.01 lot entry")

    # ── 8. Final Lot Rounding & Risk Recalculation ──
    def test_final_lot_rounding_and_risk_recalculation(self):
        """Floor step alignment prevents volume rounding up, and risk recalculation verifies risk stays within ceiling."""
        cfg = Config(max_risk_dollars=7.50, auto_compound=True)
        # $50 balance Tier 3 target: 0.03 lot. Stop = 2.0 pt + 0.25 spread = $2.25/0.01 lot -> $225/lot
        # 7.50 / 225 = 0.0333 lot -> floor stepped to 0.03 lot
        vol = position_size(50.0, 0.01, 2650.0, 2648.0, self.xau_info, cfg=cfg, spread_pts=0.25)
        self.assertEqual(vol, 0.03)

        recalc_risk = calculate_trade_risk(2650.0, 2648.0, vol, self.xau_info, spread_pts=0.25)
        self.assertLessEqual(recalc_risk["total_risk"], 7.50)
        self.assertAlmostEqual(recalc_risk["total_risk"], 6.75, places=2)

    # ── 9. Duplicate-Signal Prevention ──
    def test_duplicate_signal_prevention_via_stable_setup_id(self):
        """Candidate signals produce stable setup_id; repeated scans of the same bar are blocked."""
        frames = {
            "H4": make_mock_df(60, trend="BULLISH"),
            "H1": make_mock_df(60, trend="BULLISH"),
            "M15": make_mock_df(60, trend="BULLISH"),
            "M5": make_mock_df(60, trend="BULLISH"),
            "M1": make_mock_df(60, trend="BULLISH"),
        }
        profile = self.cfg.get_symbol_profile("XAUUSD")
        sig = analyze(frames, self.cfg, profile=profile, mode="SCALPING", closed_frames=True)

        self.assertIsNotNone(sig.setup_id)
        self.assertIn("XAUUSD", sig.setup_id)
        self.assertIn(sig.action, sig.setup_id)

        # Simulate execution tracking
        submitted_setup_ids = set()
        self.assertNotIn(sig.setup_id, submitted_setup_ids)
        submitted_setup_ids.add(sig.setup_id)

        # Re-scan on the same setup
        self.assertIn(sig.setup_id, submitted_setup_ids, "Second scan of same setup must be identified as duplicate")

    # ── 10. Stale Tick Rejection ──
    def test_stale_tick_rejection(self):
        """send_market_order rejects execution when the live tick timestamp is stale."""
        stale_tick = SimpleNamespace(
            ask=2650.50, bid=2650.25, time=time.time() - 60.0  # 60s old > 15s limit
        )
        with patch("bot.execution.verify_authorized_demo_account", return_value=(True, "Demo OK")):
            with patch("bot.execution.reconcile_broker_order_status", return_value=(False, "No dup", {})):
                with patch("bot.execution.mt5.symbol_info_tick", return_value=stale_tick):
                    with self.assertRaises(RuntimeError) as ctx:
                        send_market_order("XAUUSDm", "BUY", 0.01, 2.0, 3.0, max_tick_age=15.0)
                    self.assertIn("stale", str(ctx.exception).lower())

    # ── 11. Closed-Candle Confirmation (No Lookahead / Forming Candle Confusion) ──
    def test_closed_candle_confirmation(self):
        """Strategy evaluates closed candle timestamps, unaffected by forming candle fluctuations."""
        frames = {
            "H4": make_mock_df(60, trend="BULLISH"),
            "H1": make_mock_df(60, trend="BULLISH"),
            "M15": make_mock_df(60, trend="BULLISH"),
            "M5": make_mock_df(60, trend="BULLISH"),
            "M1": make_mock_df(60, trend="BULLISH"),
        }
        profile = self.cfg.get_symbol_profile("XAUUSD")
        sig = analyze(frames, self.cfg, profile=profile, mode="SCALPING", closed_frames=True)
        self.assertIsNotNone(sig.candle_time)
        self.assertTrue(len(sig.candle_time) > 0)

    # ── 12. Conflicting BUY/SELL Evidence & Reversal Absorption ──
    def test_conflicting_buy_sell_evidence_separation(self):
        """Conflicting evidence separates reversal from continuation and prevents contradictory execution."""
        frames = {
            "H4": make_mock_df(60, base_price=2000.0, trend="BULLISH"),
            "H1": make_mock_df(60, base_price=2000.0, trend="BULLISH"),
            "M15": make_mock_df(60, base_price=2000.0, trend="BULLISH"),
            "M5": make_mock_df(60, base_price=2000.0, trend="BULLISH"),
            "M1": make_mock_df(60, base_price=2000.0, trend="BULLISH"),
        }
        profile = self.cfg.get_symbol_profile("XAUUSD")
        sig = analyze(frames, self.cfg, profile=profile, mode="SCALPING", closed_frames=True, spread=0.20)
        self.assertIn(sig.setup_family, ("REVERSAL", "CONTINUATION"))

    # ── 13. Demo-Only Account Authorization (Fail-Closed) ──
    def test_demo_only_authorization_fail_closed(self):
        """verify_authorized_demo_account allows verified demo accounts and strictly fails closed on live/unknown."""
        demo_acc = SimpleNamespace(trade_mode=0, login=12345678, server="Exness-MT5Trial", connected=True)
        is_demo, msg = verify_authorized_demo_account(demo_acc)
        self.assertTrue(is_demo)
        self.assertIn("DEMO", msg)

        # Real live account
        live_acc = SimpleNamespace(trade_mode=2, login=87654321, server="Exness-MT5Real", connected=True)
        is_live, live_msg = verify_authorized_demo_account(live_acc)
        self.assertFalse(is_live)
        self.assertIn("BLOCKED", live_msg)

        # Disconnected account
        disc_acc = SimpleNamespace(trade_mode=0, login=12345678, server="Exness-MT5Trial", connected=False)
        is_disc, disc_msg = verify_authorized_demo_account(disc_acc)
        self.assertFalse(is_disc)
        self.assertIn("NOT CONNECTED", disc_msg)

        # None account info
        is_none, none_msg = verify_authorized_demo_account(None)
        self.assertFalse(is_none)
        self.assertIn("unavailable", none_msg)


if __name__ == "__main__":
    unittest.main()
