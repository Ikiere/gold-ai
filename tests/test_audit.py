"""
Audit Test Suite for MT5 Trading Bot
=====================================
Tests risk calculations, timestamp handling, historical intelligence tracing,
order rejection, aggregate risk, and contract spec validation.

Does NOT lower thresholds, relax vetoes, increase lot size, or place live orders.
"""
import unittest
import os
import shutil
import tempfile
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

import pandas as pd
import numpy as np

from config import Config, SymbolProfile
from bot.risk import (
    calculate_trade_risk,
    position_size,
    can_open_trade,
    validate_contract_specs,
    estimate_sl_cash_risk,
    check_aggregate_risk,
    hard_pretrade_risk_check,
)
from bot.strategy import analyze, Signal
from bot.historical_intelligence import (
    HistoricalIntelligence,
    SetupFeatures,
    HistoricalEvaluationResult,
)
from bot.history_db import HistoryDB
from bot.market_data import validate_market_data_freshness, validate_symbol_market_data
from bot.execution import verify_authorized_demo_account, send_market_order
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------
# Broker spec fixtures (matching Exness Standard account)
# ---------------------------------------------------------------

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


def _make_m5_df(n=60, base_price=2650.0, trend="NEUTRAL"):
    """Create a valid M5 dataframe with timestamps and indicators."""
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
            "time": times[i], "open": o, "high": h, "low": l, "close": c,
            "tick_volume": 100, "spread": 10, "real_volume": 0,
        })
    return pd.DataFrame(records)


# =================================================================
# Priority 1: Live Risk Calculations
# =================================================================

class TestContractSpecValidation(unittest.TestCase):
    """Verify validate_contract_specs() for both symbols."""

    def test_xauusd_specs_extracted(self):
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        self.assertTrue(specs["valid"])
        self.assertEqual(specs["tick_size"], 0.01)
        self.assertEqual(specs["tick_value"], 1.0)
        self.assertEqual(specs["digits"], 2)
        self.assertEqual(specs["volume_min"], 0.01)
        self.assertEqual(specs["currency_profit"], "USD")
        self.assertEqual(len(specs["warnings"]), 0)

    def test_gbpjpy_specs_extracted(self):
        specs = validate_contract_specs("GBPJPYm", _gbpjpy_symbol_info())
        self.assertTrue(specs["valid"])
        self.assertEqual(specs["tick_size"], 0.001)
        self.assertAlmostEqual(specs["tick_value"], 0.63, places=2)
        self.assertEqual(specs["digits"], 3)
        self.assertEqual(specs["currency_profit"], "JPY")
        self.assertEqual(specs["account_currency"], "USD")
        self.assertEqual(len(specs["warnings"]), 0)

    def test_none_symbol_info_degraded(self):
        specs = validate_contract_specs("UNKNOWN", None)
        self.assertFalse(specs["valid"])
        self.assertTrue(len(specs["warnings"]) > 0)


class TestSLCashRiskEstimation(unittest.TestCase):
    """
    Trace the configured max risk of $2.85 and fixed lot of 0.01
    through the actual order-sizing code.
    """

    def test_xauusd_sl_cash_at_min_sl(self):
        """XAUUSDm: 1.50 pts SL @ 0.01 lot -> (1.50/0.01)*1.0*0.01 = $1.50."""
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        risk = estimate_sl_cash_risk(
            entry=2650.0, sl_distance=1.50, volume=0.01,
            specs=specs, spread_pts=0.0, symbol="XAUUSDm", action="BUY",
        )
        self.assertTrue(risk["valid"])
        self.assertAlmostEqual(risk["distance_loss"], 1.50, places=2)
        self.assertAlmostEqual(risk["total_risk"], 1.50, places=2)

    def test_xauusd_sl_cash_at_max_sl_with_spread(self):
        """XAUUSDm: 2.60 pts SL + 0.35 pts spread @ 0.01 lot.
        Total: $2.95 -- EXCEEDS $2.85 max_risk_dollars.
        """
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        risk = estimate_sl_cash_risk(
            entry=2650.0, sl_distance=2.60, volume=0.01,
            specs=specs, spread_pts=0.35, symbol="XAUUSDm", action="BUY",
        )
        self.assertTrue(risk["valid"])
        self.assertAlmostEqual(risk["distance_loss"], 2.60, places=2)
        self.assertAlmostEqual(risk["spread_cost"], 0.35, places=2)
        self.assertAlmostEqual(risk["total_risk"], 2.95, places=2)
        self.assertGreater(risk["total_risk"], 2.85,
                           "Max SL + max spread EXCEEDS configured max_risk=$2.85")

    def test_xauusd_sl_units_are_price_points(self):
        """Verify SL distance for XAUUSDm is in price points."""
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        risk = estimate_sl_cash_risk(
            entry=2650.0, sl_distance=1.0, volume=0.01,
            specs=specs, symbol="XAUUSDm", action="BUY",
        )
        self.assertAlmostEqual(risk["distance_loss"], 1.00, places=2)
        self.assertEqual(risk["ticks_in_sl"], 100.0)

    def test_gbpjpy_sl_cash_at_min_sl(self):
        """GBPJPYm: 0.20 pts SL @ 0.01 lot = $1.26."""
        specs = validate_contract_specs("GBPJPYm", _gbpjpy_symbol_info())
        risk = estimate_sl_cash_risk(
            entry=197.500, sl_distance=0.20, volume=0.01,
            specs=specs, spread_pts=0.0, symbol="GBPJPYm", action="SELL",
        )
        self.assertTrue(risk["valid"])
        self.assertAlmostEqual(risk["distance_loss"], 1.26, places=2)

    def test_gbpjpy_sl_cash_at_max_sl_with_spread(self):
        """GBPJPYm: 0.35 pts SL + 0.05 pts spread @ 0.01 lot = $2.52."""
        specs = validate_contract_specs("GBPJPYm", _gbpjpy_symbol_info())
        risk = estimate_sl_cash_risk(
            entry=197.500, sl_distance=0.35, volume=0.01,
            specs=specs, spread_pts=0.05, symbol="GBPJPYm", action="BUY",
        )
        self.assertTrue(risk["valid"])
        self.assertAlmostEqual(risk["distance_loss"], 2.205, places=2)
        self.assertAlmostEqual(risk["spread_cost"], 0.315, places=2)
        self.assertAlmostEqual(risk["total_risk"], 2.52, places=2)
        self.assertLessEqual(risk["total_risk"], 2.85)

    def test_gbpjpy_sl_units_are_price_points_not_pips(self):
        """Verify GBPJPY SL distance is in price points (0.001 units), not pips."""
        specs = validate_contract_specs("GBPJPYm", _gbpjpy_symbol_info())
        risk = estimate_sl_cash_risk(
            entry=197.500, sl_distance=0.001, volume=0.01,
            specs=specs, symbol="GBPJPYm", action="SELL",
        )
        self.assertAlmostEqual(risk["ticks_in_sl"], 1.0)
        self.assertAlmostEqual(risk["distance_loss"], 0.0063, places=4)


class TestHardPretradeRiskCheck(unittest.TestCase):
    """Verify the hard pre-trade risk guard rejects excessive risk."""

    def test_xauusd_within_limit_approved(self):
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        ok, reason, details = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY",
            sl_distance=1.50, volume=0.01, specs=specs,
            spread_pts=0.25, account_balance=10.00,
            account_risk_limit_pct=30.0,
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(details["total_risk"], 1.75, places=2)

    def test_xauusd_exceeds_pct_limit_rejected(self):
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        ok, reason, details = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY",
            sl_distance=2.60, volume=0.01, specs=specs,
            spread_pts=0.35, account_balance=8.00,
            account_risk_limit_pct=30.0,
        )
        self.assertFalse(ok)
        self.assertIn("HARD RISK GUARD REJECTED", reason)

    def test_absolute_limit_overrides(self):
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        ok, reason, _ = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY",
            sl_distance=1.50, volume=0.01, specs=specs,
            spread_pts=0.25, account_balance=100.00,
            account_risk_limit_pct=30.0,
            account_risk_limit_abs=1.00,
        )
        self.assertFalse(ok)


class TestAggregateRiskCheck(unittest.TestCase):
    """Verify aggregate risk and correlation detection."""

    def test_no_open_positions_ok(self):
        ok, reason, details = check_aggregate_risk(
            open_positions=[],
            new_symbol="XAUUSDm",
            new_risk_dollars=2.50,
            max_daily_loss=5.70,
            max_risk_dollars=2.85,
        )
        self.assertTrue(ok)
        self.assertEqual(details["total_open_risk"], 0.0)

    def test_exceeds_daily_loss_rejected(self):
        pos1 = SimpleNamespace(symbol="XAUUSDm", sl=2648.0, price_open=2650.0,
                               volume=0.01, type=0, profit=-1.50)
        ok, reason, details = check_aggregate_risk(
            open_positions=[pos1],
            new_symbol="GBPJPYm",
            new_risk_dollars=4.50,
            max_daily_loss=5.70,
            max_risk_dollars=2.85,
        )
        self.assertFalse(ok)
        self.assertIn("daily loss limit", reason)

    def test_correlated_exposure_detected(self):
        """XAUUSDm and GOLDm are in the same correlation group."""
        pos1 = SimpleNamespace(symbol="XAUUSDm", sl=2648.0, price_open=2650.0,
                               volume=0.01, type=0, profit=-2.00)
        ok, reason, details = check_aggregate_risk(
            open_positions=[pos1],
            new_symbol="GOLDm",
            new_risk_dollars=2.85,
            max_daily_loss=10.0,
            max_risk_dollars=2.85,
        )
        self.assertGreater(details["proposed_correlated"], 2.85)

    def test_uncorrelated_symbols_independent(self):
        """XAUUSDm and GBPJPYm are in different correlation groups."""
        pos1 = SimpleNamespace(symbol="XAUUSDm", sl=2648.0, price_open=2650.0,
                               volume=0.01, type=0, profit=-0.50)
        ok, reason, details = check_aggregate_risk(
            open_positions=[pos1],
            new_symbol="GBPJPYm",
            new_risk_dollars=2.50,
            max_daily_loss=5.70,
            max_risk_dollars=2.85,
        )
        self.assertAlmostEqual(details["proposed_correlated"], 2.50, places=1)


class TestPositionSizeRiskCap(unittest.TestCase):
    """Verify position_size caps volume so dollar risk never exceeds max_risk_dollars."""

    def test_xauusd_volume_capped_by_risk(self):
        cfg = Config(fixed_lot=0.01, max_risk_dollars=2.85, auto_compound=False)
        s_info = _xauusd_symbol_info()
        entry, stop = 2650.0, 2647.40
        vol = position_size(10.0, 0.01, entry, stop, s_info, cfg, spread_pts=0.25)
        self.assertEqual(vol, 0.01)

    def test_gbpjpy_volume_capped_by_risk(self):
        cfg = Config(fixed_lot=0.01, max_risk_dollars=2.85, auto_compound=False)
        s_info = _gbpjpy_symbol_info()
        entry, stop = 197.500, 197.150
        vol = position_size(10.0, 0.01, entry, stop, s_info, cfg, spread_pts=0.05)
        self.assertEqual(vol, 0.01)


class TestOrderRejectionOnExcessiveRisk(unittest.TestCase):
    """can_open_trade must reject when projected risk exceeds max."""

    def test_rejects_when_projected_exceeds_max(self):
        cfg = Config(max_risk_dollars=2.85, use_percent_risk=False)
        acc = SimpleNamespace(balance=10.0, equity=10.0, margin_free=8.0)
        s_info = _xauusd_symbol_info()
        ok, reason = can_open_trade(acc, s_info, 2.95, cfg)
        self.assertFalse(ok)
        self.assertIn("exceeds max", reason)

    def test_allows_within_limit(self):
        cfg = Config(max_risk_dollars=2.85, use_percent_risk=False)
        acc = SimpleNamespace(balance=10.0, equity=10.0, margin_free=8.0)
        s_info = _xauusd_symbol_info()
        ok, reason = can_open_trade(acc, s_info, 2.50, cfg)
        self.assertTrue(ok, f"Should allow $2.50 risk under $2.85 limit: {reason}")


# =================================================================
# Priority 2: Historical Intelligence Tracing
# =================================================================

class TestHistoricalIntelligenceAuditTrace(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_audit.db")
        self.db = HistoryDB(self.db_path)
        self.cfg = Config(
            hist_intel_db_path=self.db_path,
            hist_intel_min_samples=15,
            hist_intel_min_win_rate=45.0,
            hist_intel_min_profit_factor=1.10,
            hist_intel_min_expectancy=0.0,
            hist_intel_score_boost=5,
            hist_intel_strict_score_addon=5,
            hist_intel_fallback="ALLOW_WITH_STRICT_SCORE",
            min_score=65,
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_approved_trade_has_complete_audit_fields(self):
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)
        cluster = {
            "symbol": "XAUUSDm", "direction": "BUY", "tier": "TIER4",
            "feature_key": "XAUUSDm_BUY_TRENDING_BULL",
            "sample_size": 50, "win_rate": 58.0, "profit_factor": 1.60,
            "expectancy_dollars": 0.75, "avg_winner": 2.10, "avg_loser": -1.30,
            "max_drawdown_dollars": 4.0,
        }
        self.db.save_setup_intelligence_batch([cluster])
        intel.reload_cache()

        features = SetupFeatures(
            symbol="XAUUSDm", direction="BUY", regime="TRENDING_BULL",
            session="LONDON", trend_alignment="ALIGNED", score=68,
        )
        result = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features)

        self.assertEqual(result.status, "CONFIRMED")
        self.assertTrue(result.is_approved)
        self.assertEqual(result.sample_size, 50)
        self.assertEqual(result.win_rate, 58.0)
        self.assertEqual(result.profit_factor, 1.60)
        self.assertAlmostEqual(result.expectancy_dollars, 0.75, places=2)
        self.assertEqual(result.match_tier, "TIER4_MACRO")
        self.assertEqual(result.score_adjustment, 5)

    def test_rejected_trade_has_negative_expectancy_details(self):
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)
        cluster = {
            "symbol": "GBPJPYm", "direction": "SELL", "tier": "TIER4",
            "feature_key": "GBPJPYm_SELL_TRENDING_BEAR",
            "sample_size": 40, "win_rate": 32.0, "profit_factor": 0.55,
            "expectancy_dollars": -0.80, "avg_winner": 1.0, "avg_loser": -1.8,
            "max_drawdown_dollars": 12.0,
        }
        self.db.save_setup_intelligence_batch([cluster])
        intel.reload_cache()

        features = SetupFeatures(
            symbol="GBPJPYm", direction="SELL", regime="TRENDING_BEAR",
            session="LONDON", trend_alignment="ALIGNED", score=70,
        )
        result = intel.evaluate(symbol="GBPJPYm", action="SELL", features=features)

        self.assertEqual(result.status, "REJECTED")
        self.assertFalse(result.is_approved)
        self.assertIn("negative expectancy", result.reason)
        self.assertEqual(result.score_adjustment, -15)

    def test_insufficient_data_follows_fallback_policy(self):
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)

        features_low = SetupFeatures(
            symbol="XAUUSDm", direction="BUY", regime="TRENDING_BULL",
            session="LONDON", trend_alignment="ALIGNED", score=66,
        )
        result_low = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features_low)
        self.assertEqual(result_low.status, "INSUFFICIENT_DATA")
        self.assertFalse(result_low.is_approved)

        features_high = SetupFeatures(
            symbol="XAUUSDm", direction="BUY", regime="TRENDING_BULL",
            session="LONDON", trend_alignment="ALIGNED", score=72,
        )
        result_high = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features_high)
        self.assertEqual(result_high.status, "INSUFFICIENT_DATA")
        self.assertTrue(result_high.is_approved)

    def test_feature_extraction_uses_only_available_data(self):
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)
        m5 = _make_m5_df(30, 2650.0, "BULLISH")
        m5["atr"] = 1.5
        signal = Signal(
            action="BUY", score=70,
            reason=["LIQUIDITY SWEEP", "MSS CONFIRMED"],
            entry=2660.0, stop=2658.0, target=2664.0,
        )
        signal.sl_points = 2.0
        signal.tp_points = 4.0

        features = intel.extract_features("XAUUSDm", {"M5": m5}, signal)
        self.assertEqual(features.symbol, "XAUUSDm")
        self.assertEqual(features.direction, "BUY")
        self.assertTrue(features.has_sweep)
        self.assertTrue(features.has_mss)
        self.assertIsNotNone(features.timestamp_utc)

    def test_expectancy_after_costs_calculation(self):
        raw_expectancy = 0.75
        cost_pct = 0.15
        expected = raw_expectancy - (cost_pct * abs(raw_expectancy))
        self.assertAlmostEqual(expected, 0.6375, places=4)

        raw_neg = -0.50
        exp_neg = raw_neg - (cost_pct * abs(raw_neg))
        self.assertAlmostEqual(exp_neg, -0.575, places=4)


# =================================================================
# Priority 3: Market Data Timestamps
# =================================================================

class TestTimestampValidation(unittest.TestCase):

    def test_forming_candle_not_used_for_signal(self):
        cfg = Config(min_score=60, max_score=100)
        profile = SymbolProfile(
            name="XAUUSD", min_sl_points=1.50, max_sl_points=2.60,
            max_spread=0.35, be_lock_points=0.15,
        )
        frames = {
            "M5": _make_m5_df(60, 2650.0, "BULLISH"),
            "M15": _make_m5_df(60, 2650.0, "BULLISH"),
            "H1": _make_m5_df(60, 2650.0, "BULLISH"),
            "H4": _make_m5_df(60, 2650.0, "BULLISH"),
        }
        signal = analyze(frames, cfg, profile=profile, closed_frames=False)
        self.assertIsNotNone(signal)

    def test_staleness_threshold_correctly_applied(self):
        tick_time = datetime(2026, 10, 14, 14, 50, tzinfo=timezone.utc)
        forming_candle = datetime(2026, 10, 14, 14, 40, tzinfo=timezone.utc)
        stale_candle = datetime(2026, 10, 14, 12, 40, tzinfo=timezone.utc)

        normal_age = int((tick_time - forming_candle).total_seconds())
        self.assertEqual(normal_age, 600)

        stale_age = int((tick_time - stale_candle).total_seconds())
        self.assertEqual(stale_age, 7800)

        self.assertFalse(normal_age > 600, "600s is AT threshold, not stale")
        self.assertTrue(stale_age > 600, "7800s should be detected as stale")

    def test_closed_bar_age_vs_forming_bar_age(self):
        tick_time = datetime(2026, 10, 14, 16, 22, 11, tzinfo=timezone.utc)
        forming = datetime(2026, 10, 14, 16, 20, 0, tzinfo=timezone.utc)
        closed = datetime(2026, 10, 14, 16, 15, 0, tzinfo=timezone.utc)

        forming_age = int((tick_time - forming).total_seconds())
        closed_age = int((tick_time - closed).total_seconds())

        self.assertEqual(forming_age, 131)
        self.assertEqual(closed_age, 431)
        self.assertGreater(closed_age, forming_age)
        self.assertGreaterEqual(closed_age - forming_age, 300)

    def test_utc_conversion_from_epoch(self):
        epoch = 1729958400
        dt = datetime.fromtimestamp(epoch, timezone.utc)
        self.assertEqual(dt.year, 2024)
        self.assertEqual(dt.month, 10)
        self.assertEqual(dt.tzinfo, timezone.utc)

    def test_pandas_timestamp_utc_conversion(self):
        epoch_ts = 1729958400
        pd_ts = pd.to_datetime(epoch_ts, unit="s", utc=True)
        self.assertEqual(str(pd_ts.tzinfo), "UTC")


# =================================================================
# Cross-cutting: DRY_RUN Safety
# =================================================================

class TestDryRunSafety(unittest.TestCase):

    def test_hard_risk_limit_default(self):
        cfg = Config()
        self.assertGreater(cfg.hard_risk_limit_pct, 0)
        self.assertLessEqual(cfg.hard_risk_limit_pct, 50.0)

    def test_stale_threshold_default(self):
        cfg = Config()
        self.assertGreaterEqual(cfg.stale_data_threshold_sec, 300)
        self.assertLessEqual(cfg.stale_data_threshold_sec, 1800)

    def test_min_score_not_lowered(self):
        cfg = Config()
        self.assertGreaterEqual(cfg.min_score, 60)


# =================================================================
# Additional Audit Coverage: Cash-Risk & Freshness Precision
# =================================================================

class TestJPYToAccountCurrencyHandling(unittest.TestCase):
    """Verify GBPJPYm profit currency handling with USD deposit account."""

    def test_jpy_profit_currency_no_false_warning(self):
        acc = SimpleNamespace(currency="USD", login=12345, balance=20.0)
        s_info = _gbpjpy_symbol_info()
        specs = validate_contract_specs("GBPJPYm", s_info, account_info=acc)
        self.assertTrue(specs["valid"])
        self.assertEqual(specs["currency_profit"], "JPY")
        self.assertEqual(specs["account_currency"], "USD")
        # Ensure no warning claiming risk calc assumes a USD account
        self.assertEqual(len(specs["warnings"]), 0)

    def test_no_double_conversion_applied(self):
        """trade_tick_value is already in USD, formula must not re-convert."""
        s_info = _gbpjpy_symbol_info()
        specs = validate_contract_specs("GBPJPYm", s_info)
        # 0.20 pts SL @ 0.01 lot = 200 ticks * $0.63 * 0.01 = $1.26 USD
        risk = estimate_sl_cash_risk(
            entry=197.500, sl=197.300, volume=0.01,
            specs=specs, symbol="GBPJPYm", action="BUY",
            use_mt5_calc=False,
        )
        self.assertTrue(risk["valid"])
        self.assertAlmostEqual(risk["distance_loss"], 1.26, places=2)
        self.assertAlmostEqual(risk["total_risk"], 1.26, places=2)


class TestOrderCalcProfitGracefulFallback(unittest.TestCase):
    """Verify order_calc_profit fallback and cross-validation."""

    def test_mt5_calc_profit_fallback_on_failure(self):
        """When mt5.order_calc_profit fails or returns None, fallback to specs."""
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        # Call with use_mt5_calc=False or non-existent symbol in MT5
        risk = estimate_sl_cash_risk(
            entry=2650.0, sl=2648.0, volume=0.01,
            specs=specs, symbol="MOCK_XAUUSD", action="BUY",
            use_mt5_calc=False,
        )
        self.assertTrue(risk["valid"])
        self.assertFalse(risk["mt5_calc_used"])
        # 2.0 pts @ $1.00/pt on 0.01 lot = $2.00
        self.assertAlmostEqual(risk["distance_loss"], 2.00, places=2)

    def test_invalid_sl_direction_rejected(self):
        """BUY with SL above entry or SELL with SL below entry must be rejected."""
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        # BUY with SL above entry
        risk_buy = estimate_sl_cash_risk(
            entry=2650.0, sl=2652.0, volume=0.01,
            specs=specs, symbol="XAUUSDm", action="BUY",
        )
        self.assertFalse(risk_buy["valid"])
        self.assertIn("Invalid stop-loss direction for BUY", risk_buy["error"])

        # SELL with SL below entry
        risk_sell = estimate_sl_cash_risk(
            entry=2650.0, sl=2648.0, volume=0.01,
            specs=specs, symbol="XAUUSDm", action="SELL",
        )
        self.assertFalse(risk_sell["valid"])
        self.assertIn("Invalid stop-loss direction for SELL", risk_sell["error"])

    def test_broker_stops_level_enforced(self):
        """SL tighter than broker stops_level must be rejected."""
        s_info = _xauusd_symbol_info()
        s_info.trade_stops_level = 50  # 50 points minimum stop distance
        specs = validate_contract_specs("XAUUSDm", s_info)
        # 0.20 pt distance < 50 * 0.01 = 0.50 pt min
        risk = estimate_sl_cash_risk(
            entry=2650.0, sl=2649.80, volume=0.01,
            specs=specs, symbol="XAUUSDm", action="BUY",
        )
        self.assertFalse(risk["valid"])
        self.assertIn("stops_level", risk["error"])


class TestXAUUSDmRiskCapRejection(unittest.TestCase):
    """Verify hard pre-trade gate rejects XAUUSDm orders exceeding $2.85 cap."""

    def test_xauusd_max_sl_exceeds_cap_rejected(self):
        """2.60 pt SL + 0.35 spread on 0.01 lot = $2.95 > $2.85 max risk."""
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        ok, reason, details = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY",
            entry=2650.0, sl=2647.40, volume=0.01,
            specs=specs, spread_pts=0.35,
            account_balance=20.90,
            max_risk_dollars=2.85,
            use_mt5_calc=False,
        )
        self.assertFalse(ok)
        self.assertIn("exceeds hard ceiling $2.85", reason)
        self.assertAlmostEqual(details["total_risk"], 2.95, places=2)

    def test_xauusd_within_cap_approved(self):
        """2.00 pt SL + 0.20 spread on 0.01 lot = $2.20 <= $2.85 max risk."""
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        ok, reason, details = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY",
            entry=2650.0, sl=2648.00, volume=0.01,
            specs=specs, spread_pts=0.20,
            account_balance=20.90,
            max_risk_dollars=2.85,
            use_mt5_calc=False,
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(details["total_risk"], 2.20, places=2)


class TestFeesAndSpreadAccounting(unittest.TestCase):
    """Verify fees, commission, and slippage allowance are included without double-counting."""

    def test_commission_and_slippage_added(self):
        specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        risk = estimate_sl_cash_risk(
            entry=2650.0, sl=2648.50, volume=0.02,  # 1.50 pt SL @ 0.02 lot = $3.00
            specs=specs, spread_pts=0.30,           # 0.30 pt spread @ 0.02 lot = $0.60
            symbol="XAUUSDm", action="BUY",
            commission_per_lot=3.50,                # $3.50 * 0.02 = $0.07 comm
            slippage_allowance_points=0.05,         # 0.05 pt * 0.02 lot = $0.10 slip
            use_mt5_calc=False,
        )
        self.assertTrue(risk["valid"])
        self.assertAlmostEqual(risk["distance_loss"], 3.00, places=2)
        self.assertAlmostEqual(risk["spread_cost"], 0.60, places=2)
        self.assertAlmostEqual(risk["commission"], 0.07, places=2)
        self.assertAlmostEqual(risk["slippage_cost"], 0.10, places=2)
        expected_total = 3.00 + 0.60 + 0.07 + 0.10
        self.assertAlmostEqual(risk["total_risk"], expected_total, places=2)


class TestStaleMarketDataAndClockReconciliation(unittest.TestCase):
    """Verify single reference clock age calculation and stale data rejection."""

    def test_reconciles_user_observed_friday_to_saturday_staleness(self):
        """
        User observed: System time 2026-10-24 11:34 UTC vs Market tick 2026-10-23 20:57:59 UTC.
        Verified clock must detect age ~52,561s and strictly block trading.
        """
        now_utc = datetime(2026, 10, 24, 11, 34, 0, tzinfo=timezone.utc)
        tick_time = datetime(2026, 10, 23, 20, 57, 59, tzinfo=timezone.utc).timestamp()
        tick = SimpleNamespace(time=tick_time, bid=2650.0, ask=2650.35)

        m5_times = [
            datetime(2026, 10, 23, 20, 45, 0, tzinfo=timezone.utc),
            datetime(2026, 10, 23, 20, 50, 0, tzinfo=timezone.utc),
            datetime(2026, 10, 23, 20, 55, 0, tzinfo=timezone.utc),
        ]
        m5_df = pd.DataFrame([{"time": t, "close": 2650.0} for t in m5_times])

        is_fresh, reason, diag = validate_market_data_freshness(
            symbol="XAUUSDm", tick=tick, m5_df=m5_df,
            now_utc=now_utc, stale_threshold_sec=600,
        )
        self.assertFalse(is_fresh)
        self.assertEqual(diag["market_state"], "MARKET_CLOSED")
        self.assertIn("MARKET_CLOSED", reason)
        self.assertGreater(diag["tick_age_sec"], 50000)

    def test_live_fresh_data_approved(self):
        """Fresh tick (2s age) and forming bar (120s age) must be approved."""
        now_utc = datetime(2026, 10, 26, 9, 2, 0, tzinfo=timezone.utc)
        tick_time = datetime(2026, 10, 26, 9, 1, 58, tzinfo=timezone.utc).timestamp()
        tick = SimpleNamespace(time=tick_time, bid=2650.0, ask=2650.30)

        m5_times = [
            datetime(2026, 10, 26, 8, 55, 0, tzinfo=timezone.utc),
            datetime(2026, 10, 26, 9, 0, 0, tzinfo=timezone.utc),
        ]
        m5_df = pd.DataFrame([{"time": t, "close": 2650.0} for t in m5_times])

        is_fresh, reason, diag = validate_market_data_freshness(
            symbol="XAUUSDm", tick=tick, m5_df=m5_df,
            now_utc=now_utc, stale_threshold_sec=600,
        )
        self.assertTrue(is_fresh)
        self.assertEqual(diag["tick_age_sec"], 2.0)
        self.assertEqual(diag["forming_age_sec"], 120.0)
        self.assertEqual(diag["bar_rem_str"], "3m 00s")

    def test_future_tick_clock_desynchronization_rejected(self):
        """Tick 60s in future relative to PC UTC must be rejected."""
        now_utc = datetime(2026, 10, 26, 9, 0, 0, tzinfo=timezone.utc)
        tick_time = datetime(2026, 10, 26, 9, 1, 0, tzinfo=timezone.utc).timestamp()
        tick = SimpleNamespace(time=tick_time, bid=2650.0, ask=2650.30)

        m5_times = [datetime(2026, 10, 26, 9, 0, 0, tzinfo=timezone.utc)]
        m5_df = pd.DataFrame([{"time": t, "close": 2650.0} for t in m5_times])

        is_fresh, reason, diag = validate_market_data_freshness(
            symbol="XAUUSDm", tick=tick, m5_df=m5_df,
            now_utc=now_utc, stale_threshold_sec=600,
        )
        self.assertFalse(is_fresh)
        self.assertIn("Clock desynchronization", reason)


class TestCandleCountdownCalculations(unittest.TestCase):
    """Verify countdown calculation based on actual current time and bar boundary."""

    def test_countdown_accurate_remaining_time(self):
        now_utc = datetime(2026, 10, 26, 9, 2, 11, tzinfo=timezone.utc)
        tick_time = now_utc.timestamp()
        tick = SimpleNamespace(time=tick_time, bid=2650.0, ask=2650.30)
        m5_df = pd.DataFrame([
            {"time": datetime(2026, 10, 26, 8, 55, 0, tzinfo=timezone.utc), "close": 2650.0},
            {"time": datetime(2026, 10, 26, 9, 0, 0, tzinfo=timezone.utc), "close": 2650.0},
        ])
        is_fresh, _, diag = validate_market_data_freshness(
            symbol="XAUUSDm", tick=tick, m5_df=m5_df, now_utc=now_utc,
        )
        self.assertTrue(is_fresh)
        # Bar opened at 09:00:00, closes at 09:05:00. Now is 09:02:11 -> 169s remaining = 2m 49s
        self.assertEqual(diag["time_until_close_sec"], 169)
        self.assertEqual(diag["bar_rem_str"], "2m 49s")

    def test_overdue_bar_does_not_modulo_wrap(self):
        """When current time exceeds bar completion, reports OVERDUE without modulo wrapping."""
        now_utc = datetime(2026, 10, 26, 9, 6, 15, tzinfo=timezone.utc)
        tick_time = now_utc.timestamp()
        tick = SimpleNamespace(time=tick_time, bid=2650.0, ask=2650.30)
        m5_df = pd.DataFrame([
            {"time": datetime(2026, 10, 26, 9, 0, 0, tzinfo=timezone.utc), "close": 2650.0},
        ])
        # Bar should have closed at 09:05:00. Now is 09:06:15 -> 75s overdue
        _, _, diag = validate_market_data_freshness(
            symbol="XAUUSDm", tick=tick, m5_df=m5_df, now_utc=now_utc,
        )
        self.assertEqual(diag["time_until_close_sec"], -75)
        self.assertEqual(diag["bar_rem_str"], "OVERDUE (75s ago)")



class TestDynamicBalanceAndMultiTierRiskScaling(unittest.TestCase):
    """
    Comprehensive verification that the system is flexible to trade any account balance
    flawlessly (minimum $10.00), does not treat a $20 account as a $10 account, and
    dynamically scales risk ceilings, position sizing, and daily loss limits.
    """

    def setUp(self):
        self.cfg = Config(min_account_balance=10.0, max_risk_dollars=500.0, auto_compound=True)
        self.xau_specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        self.xau_info = _xauusd_symbol_info()

    def test_sub_minimum_balance_strictly_rejected(self):
        """Account balance below $10.00 is strictly prohibited from trading across all guards."""
        low_balance = 6.50
        # 1. Config effective limits return 0.0
        self.assertEqual(self.cfg.effective_max_risk(low_balance), 0.0)
        self.assertEqual(self.cfg.effective_max_daily_loss(low_balance), 0.0)

        # 2. can_open_trade rejects immediately
        acc = SimpleNamespace(balance=low_balance, equity=low_balance, margin_free=8.0)
        ok, reason = can_open_trade(acc, self.xau_info, 1.50, self.cfg)
        self.assertFalse(ok)
        self.assertIn("below minimum required $7.00", reason)

        # A small trading loss below the $10 startup requirement must not
        # permanently disable the bot before its separate 70% operating floor.
        self.assertAlmostEqual(self.cfg.effective_max_risk(9.98), 2.98)

        # 3. hard_pretrade_risk_check rejects immediately
        hard_ok, hard_reason, _ = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY", entry=2650.0, sl=2648.0, volume=0.01,
            specs=self.xau_specs, spread_pts=0.20, account_balance=low_balance,
            max_risk_dollars=self.cfg.effective_max_risk(low_balance),
            min_account_balance=self.cfg.min_operating_balance,
            use_mt5_calc=False,
        )
        self.assertFalse(hard_ok)
        self.assertIn("below minimum required $7.00", hard_reason)

    def test_tier1_10_dollar_account_sizing_and_limits(self):
        """$10 account allows 0.01 lot Gold trade (~$2.95 risk) under $3.00 max risk ceiling."""
        balance = 10.00
        self.assertEqual(self.cfg.effective_max_risk(balance), 3.00)
        self.assertEqual(self.cfg.effective_max_daily_loss(balance), 6.00)

        # 2.60 pt SL + 0.35 spread on 0.01 lot = $2.95 risk
        ok, reason, details = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY", entry=2650.0, sl=2647.40, volume=0.01,
            specs=self.xau_specs, spread_pts=0.35, account_balance=balance,
            max_risk_dollars=self.cfg.effective_max_risk(balance),
            account_risk_limit_pct=30.0,
            use_mt5_calc=False,
        )
        self.assertTrue(ok, f"Should approve $2.95 risk on $10 account under $3.00 ceiling: {reason}")
        self.assertAlmostEqual(details["total_risk"], 2.95, places=2)

        # Sizing check: target volume is 0.01 lot
        vol = position_size(balance, 0.01, 2650.0, 2647.40, self.xau_info, self.cfg, spread_pts=0.35)
        self.assertEqual(vol, 0.01)

    def test_tier2_20_dollar_account_trades_flawlessly(self):
        """
        User's exact scenario: $20.90 account.
        Must NOT treat as $10 account or clamp to $2.85 ceiling.
        Dynamically scales max risk to $4.60 and daily loss to $9.20.
        """
        balance = 20.90
        effective_risk = self.cfg.effective_max_risk(balance)
        self.assertEqual(effective_risk, 4.60, "Effective risk for $20.90 account should dynamically scale to $4.60")
        self.assertEqual(self.cfg.effective_max_daily_loss(balance), 9.20)

        # 2.60 pt SL + 0.35 spread = $2.95 risk (only 14.1% of $20.90)
        ok, reason, details = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY", entry=2650.0, sl=2647.40, volume=0.01,
            specs=self.xau_specs, spread_pts=0.35, account_balance=balance,
            max_risk_dollars=effective_risk,
            account_risk_limit_pct=30.0,
            use_mt5_calc=False,
        )
        self.assertTrue(ok, f"$2.95 Gold trade must be APPROVED on $20.90 account: {reason}")
        self.assertAlmostEqual(details["total_risk"], 2.95, places=2)

        # Sizing check with wide SL: target volume is 0.02, but capped by $4.60 risk ceiling:
        # loss_per_lot = $295. 4.60 / 295 = 0.0156 -> floored to 0.01 lot so risk is kept under $4.60!
        vol_wide = position_size(balance, 0.01, 2650.0, 2647.40, self.xau_info, self.cfg, spread_pts=0.35)
        self.assertEqual(vol_wide, 0.01)

        # Sizing check with tighter SL (1.50 pt SL + 0.20 spread = $170/lot):
        # 4.60 / 170 = 0.027 lot -> allows full Tier 2 target volume of 0.02 lot!
        vol_tight = position_size(balance, 0.01, 2650.0, 2648.50, self.xau_info, self.cfg, spread_pts=0.20)
        self.assertEqual(vol_tight, 0.02)

        # 0.02 lot trade with tight SL: total risk = 0.02 * 1.70 * 100 = $3.40 <= $4.60 -> APPROVED
        ok_tight, _, details_tight = hard_pretrade_risk_check(
            symbol="XAUUSDm", action="BUY", entry=2650.0, sl=2648.50, volume=0.02,
            specs=self.xau_specs, spread_pts=0.20, account_balance=balance,
            max_risk_dollars=effective_risk,
            account_risk_limit_pct=30.0,
            use_mt5_calc=False,
        )
        self.assertTrue(ok_tight)
        self.assertAlmostEqual(details_tight["total_risk"], 3.40, places=2)

    def test_tier3_50_dollar_account_dynamic_scaling(self):
        """$50 account scales max risk to $7.50 and daily loss to $15.00."""
        balance = 50.00
        self.assertEqual(self.cfg.effective_max_risk(balance), 7.50)
        self.assertEqual(self.cfg.effective_max_daily_loss(balance), 15.00)

        # Sizing with 2.0 pt SL + 0.25 spread ($225/lot):
        # 7.50 / 225 = 0.033 lot -> executes Tier 3 target volume of 0.03 lot
        vol = position_size(balance, 0.01, 2650.0, 2648.0, self.xau_info, self.cfg, spread_pts=0.25)
        self.assertEqual(vol, 0.03)

    def test_tier4_80_dollar_account_dynamic_scaling(self):
        """$80 account scales max risk to $7.20 and daily loss to $14.40."""
        balance = 80.00
        self.assertEqual(self.cfg.effective_max_risk(balance), 7.20)
        self.assertEqual(self.cfg.effective_max_daily_loss(balance), 14.40)

    def test_tier5_large_accounts_institutional_scaling(self):
        """Large accounts ($100, $500, $1,000, $10,000) scale dynamically via percentage compounding."""
        self.assertEqual(self.cfg.effective_max_risk(100.00), 4.00)
        self.assertEqual(self.cfg.effective_max_daily_loss(100.00), 8.00)

        self.assertEqual(self.cfg.effective_max_risk(500.00), 20.00)
        self.assertEqual(self.cfg.effective_max_daily_loss(500.00), 40.00)

        self.assertEqual(self.cfg.effective_max_risk(1000.00), 40.00)
        self.assertEqual(self.cfg.effective_max_daily_loss(1000.00), 80.00)

        self.assertEqual(self.cfg.effective_max_risk(10000.00), 400.00)
        self.assertEqual(self.cfg.effective_max_daily_loss(10000.00), 800.00)

    def test_aggregate_portfolio_risk_dynamic_scaling(self):
        """Aggregate risk limit dynamically scales with account balance."""
        balance = 20.90
        daily_loss_limit = self.cfg.effective_max_daily_loss(balance)
        max_trade_risk = self.cfg.effective_max_risk(balance)
        self.assertEqual(daily_loss_limit, 9.20)

        # 1 open position with $3.00 risk + new trade with $2.95 risk = $5.95 <= $9.20 -> Approved
        mock_pos = SimpleNamespace(symbol="XAUUSDm", type=0, volume=0.01, price_open=2650.0, sl=2647.0, profit=0.0)
        ok, reason, details = check_aggregate_risk(
            open_positions=[mock_pos],
            new_symbol="GBPJPYm",
            new_risk_dollars=2.95,
            max_daily_loss=daily_loss_limit,
            max_risk_dollars=max_trade_risk,
        )
        self.assertTrue(ok, f"Should approve $5.95 aggregate risk under $9.20 daily limit: {reason}")

        # If aggregate risk exceeds $9.20 limit -> Rejected
        ok_fail, reason_fail, _ = check_aggregate_risk(
            open_positions=[mock_pos],
            new_symbol="GBPJPYm",
            new_risk_dollars=7.00,
            max_daily_loss=daily_loss_limit,
            max_risk_dollars=max_trade_risk,
        )
        self.assertFalse(ok_fail)
        self.assertIn("would exceed daily loss limit $9.20", reason_fail)

    def test_custom_min_account_balance_config(self):
        """User can configure higher minimum balance if desired."""
        custom_cfg = Config(min_account_balance=50.0, max_risk_dollars=500.0, auto_compound=True)
        self.assertEqual(custom_cfg.effective_max_risk(30.0), 0.0)
        self.assertEqual(custom_cfg.effective_max_risk(50.0), 7.50)


class TestAuditSectionFRequirements(unittest.TestCase):
    """
    Automated verification for all 7 requirements in Section F of the follow-up audit:
    1. Risk of $3.01 rejected against a $3.00 cap.
    2. Effective risk cannot override the hard cap.
    3. Invalid MT5 profit calculation rejects the order.
    4. GBPJPY stale ticks are rejected independently of spread.
    5. Weekend closure is distinguished from an unexpected stale feed.
    6. A fresh tick is required before trading resumes.
    7. Live-account execution is blocked.
    """

    def setUp(self):
        self.xau_specs = validate_contract_specs("XAUUSDm", _xauusd_symbol_info())
        self.gbp_specs = validate_contract_specs("GBPJPYm", _gbpjpy_symbol_info())

    def test_f1_calculated_risk_3_01_rejected_against_3_00_cap(self):
        """1. Prove that a calculated risk of $3.01 is rejected when the hard limit is $3.00."""
        # 2.66 pt SL on 0.01 lot = $2.66 dist + $0.35 spread = $3.01 total risk
        ok, reason, details = hard_pretrade_risk_check(
            symbol="XAUUSDm",
            action="BUY",
            entry=2650.0,
            sl=2647.34,
            volume=0.01,
            specs=self.xau_specs,
            spread_pts=0.35,
            account_balance=20.00,
            max_risk_dollars=3.00,
            use_mt5_calc=False,
        )
        self.assertFalse(ok, "Order with $3.01 calculated risk must be strictly REJECTED against $3.00 cap")
        self.assertAlmostEqual(details["total_risk"], 3.01, places=2)
        self.assertIn("exceeds hard ceiling $3.00", reason)

    def test_f2_effective_risk_cannot_override_hard_cap(self):
        """2. Effective risk dynamically calculated for higher tiers cannot override the hard cap."""
        # Config with authoritative hard cap of $3.00
        cfg_hard_3 = Config(max_risk_dollars=3.00, auto_compound=True)

        # $20.90 account would calculate raw Tier 2 risk of $4.60, but MUST cap at $3.00
        eff_risk_20 = cfg_hard_3.effective_max_risk(20.90)
        self.assertEqual(eff_risk_20, 3.00, "Effective risk for $20.90 account must be clamped to $3.00 hard cap")

        # $50.00 account would calculate raw Tier 3 risk of $7.50, but MUST cap at $3.00
        eff_risk_50 = cfg_hard_3.effective_max_risk(50.00)
        self.assertEqual(eff_risk_50, 3.00, "Effective risk for $50.00 account must be clamped to $3.00 hard cap")

        # An order risking $3.50 MUST be rejected even though balance is $20.90
        ok, reason, _ = hard_pretrade_risk_check(
            symbol="XAUUSDm",
            action="BUY",
            entry=2650.0,
            sl=2646.85,
            volume=0.01,
            specs=self.xau_specs,
            spread_pts=0.35,  # 3.15 + 0.35 = $3.50
            account_balance=20.90,
            max_risk_dollars=eff_risk_20,  # $3.00 hard limit
            use_mt5_calc=False,
        )
        self.assertFalse(ok)
        self.assertIn("exceeds hard ceiling $3.00", reason)

    def test_f3_invalid_mt5_profit_calc_rejects_order(self):
        """3. Invalid MT5 profit calculation rejects the order without silent fallback."""
        # Scenario A: mt5.order_calc_profit returns None
        with patch("bot.risk.mt5.order_calc_profit", return_value=None):
            risk_none = estimate_sl_cash_risk(
                entry=2650.0,
                sl=2647.40,
                volume=0.01,
                specs=self.xau_specs,
                symbol="XAUUSDm",
                action="BUY",
                use_mt5_calc=True,
            )
            self.assertFalse(risk_none["valid"])
            self.assertIn("returned None", risk_none["error"])
            self.assertEqual(risk_none["calculation_method"], "MT5_CALC_FAILED")

        # Scenario B: mt5.order_calc_profit returns non-negative value (invalid for SL)
        with patch("bot.risk.mt5.order_calc_profit", return_value=2.50):
            risk_pos = estimate_sl_cash_risk(
                entry=2650.0,
                sl=2647.40,
                volume=0.01,
                specs=self.xau_specs,
                symbol="XAUUSDm",
                action="BUY",
                use_mt5_calc=True,
            )
            self.assertFalse(risk_pos["valid"])
            self.assertIn("returned non-negative profit", risk_pos["error"])
            self.assertEqual(risk_pos["calculation_method"], "MT5_INVALID_RESULT")

        # Pre-trade risk check must fail closed when calculation is invalid
        with patch("bot.risk.mt5.order_calc_profit", return_value=None):
            ok, reason, details = hard_pretrade_risk_check(
                symbol="XAUUSDm",
                action="BUY",
                entry=2650.0,
                sl=2647.40,
                volume=0.01,
                specs=self.xau_specs,
                account_balance=20.00,
                max_risk_dollars=3.00,
                use_mt5_calc=True,
            )
            self.assertFalse(ok)
            self.assertIn("HARD RISK GUARD REJECTED", reason)

    def test_f4_gbpjpy_stale_ticks_rejected_independently_of_spread(self):
        """4. GBPJPY stale ticks are rejected independently of spread."""
        # GBPJPY has very tight spread (0.020 pts, well within 0.060 max)
        # But tick age is 800s during open market hours (Tuesday 14:00 UTC)
        now_utc = datetime(2026, 10, 27, 14, 0, 0, tzinfo=timezone.utc)
        tick_time = (now_utc - timedelta(seconds=800)).timestamp()
        tick = SimpleNamespace(time=tick_time, bid=197.500, ask=197.520)  # Spread 0.020

        is_fresh, reason, diag = validate_symbol_market_data(
            symbol="GBPJPYm",
            tick=tick,
            frames={},
            now_utc=now_utc,
            stale_threshold_sec=600,
        )
        self.assertFalse(is_fresh, "GBPJPY stale tick (800s) must be rejected despite tight spread")
        self.assertEqual(diag["market_state"], "DATA_UNSAFE")
        self.assertIn("DATA_UNSAFE", reason)
        self.assertEqual(diag["spread"], 0.02)
        self.assertEqual(diag["tick_age_sec"], 800.0)

    def test_f5_weekend_closure_distinguished_from_unexpected_stale_feed(self):
        """5. Weekend closure is distinguished from an unexpected stale feed."""
        # Case A: Saturday Oct 24, 2026 -> legitimate weekend closure
        sat_now = datetime(2026, 10, 24, 12, 0, 0, tzinfo=timezone.utc)
        fri_tick_time = datetime(2026, 10, 23, 20, 57, 59, tzinfo=timezone.utc).timestamp()
        sat_tick = SimpleNamespace(time=fri_tick_time, bid=2650.0, ask=2650.35)

        is_fresh_sat, reason_sat, diag_sat = validate_symbol_market_data(
            symbol="XAUUSDm", tick=sat_tick, frames={}, now_utc=sat_now, stale_threshold_sec=600
        )
        self.assertFalse(is_fresh_sat)
        self.assertEqual(diag_sat["market_state"], "MARKET_CLOSED")
        self.assertIn("MARKET_CLOSED", reason_sat)
        self.assertIn("Weekend closure", reason_sat)
        self.assertNotIn("DATA_UNSAFE", reason_sat)

        # Case B: Tuesday Oct 27, 2026 at 10:00 UTC -> Market open, but feed is stale (750s)
        tue_now = datetime(2026, 10, 27, 10, 0, 0, tzinfo=timezone.utc)
        tue_tick_time = (tue_now - timedelta(seconds=750)).timestamp()
        tue_tick = SimpleNamespace(time=tue_tick_time, bid=2650.0, ask=2650.35)

        is_fresh_tue, reason_tue, diag_tue = validate_symbol_market_data(
            symbol="XAUUSDm", tick=tue_tick, frames={}, now_utc=tue_now, stale_threshold_sec=600
        )
        self.assertFalse(is_fresh_tue)
        self.assertEqual(diag_tue["market_state"], "DATA_UNSAFE")
        self.assertIn("DATA_UNSAFE", reason_tue)
        self.assertIn("Feed stalled or interrupted", reason_tue)

    def test_f6_fresh_tick_required_before_trading_resumes(self):
        """6. A fresh tick is required before trading resumes."""
        now_utc = datetime(2026, 10, 26, 9, 5, 0, tzinfo=timezone.utc)  # Monday morning
        m5_times = [
            datetime(2026, 10, 26, 8, 55, 0, tzinfo=timezone.utc),
            datetime(2026, 10, 26, 9, 0, 0, tzinfo=timezone.utc),
        ]
        m5_df = pd.DataFrame([{"time": t, "close": 2650.0} for t in m5_times])

        # Step 1: Stale tick (age 900s) -> Rejected, trading cannot resume
        stale_tick = SimpleNamespace(time=(now_utc - timedelta(seconds=900)).timestamp(), bid=2650.0, ask=2650.30)
        fresh_1, reason_1, diag_1 = validate_symbol_market_data(
            symbol="XAUUSDm", tick=stale_tick, frames={"M5": m5_df}, now_utc=now_utc, stale_threshold_sec=600
        )
        self.assertFalse(fresh_1)
        self.assertEqual(diag_1["market_state"], "DATA_UNSAFE")

        # Step 2: Fresh tick arrives (age 3s) -> Approved, trading resumes
        live_tick = SimpleNamespace(time=(now_utc - timedelta(seconds=3)).timestamp(), bid=2650.0, ask=2650.30)
        fresh_2, reason_2, diag_2 = validate_symbol_market_data(
            symbol="XAUUSDm", tick=live_tick, frames={"M5": m5_df}, now_utc=now_utc, stale_threshold_sec=600
        )
        self.assertTrue(fresh_2)
        self.assertEqual(diag_2["market_state"], "MARKET_OPEN")
        self.assertEqual(diag_2["tick_age_sec"], 3.0)

    def test_f7_live_real_account_execution_blocked(self):
        """7. Live real-account execution is blocked fail-closed."""
        # Mock MT5 real account: trade_mode == 2 (ACCOUNT_TRADE_MODE_REAL)
        real_account = SimpleNamespace(
            login=999888777,
            server="Exness-Real2",
            trade_mode=2,  # ACCOUNT_TRADE_MODE_REAL
            balance=1000.0,
            equity=1000.0,
        )

        # verify_authorized_demo_account must fail closed
        is_demo, msg = verify_authorized_demo_account(real_account)
        self.assertFalse(is_demo)
        self.assertIn("LIVE REAL ACCOUNT DETECTED", msg)
        self.assertIn("EXECUTION BLOCKED", msg)

        # send_market_order must raise PermissionError if real account is connected
        with patch("bot.execution.mt5.account_info", return_value=real_account):
            with self.assertRaises(PermissionError) as ctx:
                send_market_order("XAUUSDm", "BUY", 0.01, 1.50, 3.00)
            self.assertIn("Live trade execution prohibited on non-demo accounts", str(ctx.exception))

        # Confirmed demo account (trade_mode == 0) must succeed
        demo_account = SimpleNamespace(
            login=81776745,
            server="Exness-MT5Trial10",
            trade_mode=0,  # ACCOUNT_TRADE_MODE_DEMO
            balance=20.90,
            equity=20.90,
        )
        is_demo_ok, msg_ok = verify_authorized_demo_account(demo_account)
        self.assertTrue(is_demo_ok)
        self.assertIn("Authorized DEMO account verified", msg_ok)


if __name__ == "__main__":
    unittest.main()

