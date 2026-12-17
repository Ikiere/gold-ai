import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

from config import Config
from bot.history_db import HistoryDB
from bot.historical_intelligence import (
    HistoricalIntelligence,
    SetupFeatures,
    HistoricalEvaluationResult
)
from bot.strategy import Signal


class TestHistoricalIntelligence(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_hist_intel.db")
        self.db = HistoryDB(self.db_path)
        self.cfg = Config(
            hist_intel_db_path=self.db_path,
            hist_intel_min_samples=15,
            hist_intel_min_win_rate=45.0,
            hist_intel_min_profit_factor=1.10,
            hist_intel_min_expectancy=0.0,
            hist_intel_score_boost=5,
            hist_intel_strict_score_addon=5,
            min_score=65,
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_missing_database_graceful_handling(self):
        """Verify that an absent database file does not crash and enforces safe fallback."""
        non_existent_db = os.path.join(self.test_dir, "does_not_exist.db")
        cfg = replace(self.cfg, hist_intel_db_path=non_existent_db)
        intel = HistoricalIntelligence(db_path=non_existent_db, cfg=cfg)
        if os.path.exists(non_existent_db):
            os.remove(non_existent_db)

        # In ALLOW_WITH_STRICT_SCORE fallback mode:
        # Score 68 is < 70 (65 + 5), so it should be rejected
        features = SetupFeatures(
            symbol="XAUUSDm",
            direction="BUY",
            regime="TRENDING_BULL",
            session="LONDON",
            trend_alignment="ALIGNED",
            score=68
        )
        res = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertEqual(res.status, "UNAVAILABLE")
        self.assertFalse(res.is_approved)
        self.assertIn("not found on disk", res.reason)

        # Score 72 is >= 70, so it passes strict score fallback
        features.score = 72
        res2 = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertEqual(res2.status, "UNAVAILABLE")
        self.assertTrue(res2.is_approved)

    def test_safe_fallback_policies(self):
        """Test BLOCK, ALLOW, and ALLOW_WITH_STRICT_SCORE fallback policies."""
        features = SetupFeatures(
            symbol="XAUUSDm",
            direction="BUY",
            regime="TRENDING_BULL",
            session="LONDON",
            trend_alignment="ALIGNED",
            score=66
        )

        # 1. BLOCK policy
        cfg_block = replace(self.cfg, hist_intel_fallback="BLOCK")
        intel_block = HistoricalIntelligence(db_path=self.db_path, cfg=cfg_block)
        res_block = intel_block.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertFalse(res_block.is_approved)
        self.assertEqual(res_block.status, "INSUFFICIENT_DATA")

        # 2. ALLOW_WITH_STRICT_SCORE policy: fails below 70, passes at or above 70
        cfg_strict = replace(self.cfg, hist_intel_fallback="ALLOW_WITH_STRICT_SCORE")
        intel_strict = HistoricalIntelligence(db_path=self.db_path, cfg=cfg_strict)
        features.score = 66
        res_strict_fail = intel_strict.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertFalse(res_strict_fail.is_approved)

        features.score = 70
        res_strict_pass = intel_strict.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertTrue(res_strict_pass.is_approved)

        # 3. ALLOW policy
        cfg_allow = replace(self.cfg, hist_intel_fallback="ALLOW")
        intel_allow = HistoricalIntelligence(db_path=self.db_path, cfg=cfg_allow)
        features.score = 60
        res_allow = intel_allow.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertTrue(res_allow.is_approved)

    def test_feature_extraction_leakage_prevention(self):
        """Verify that feature extraction uses only past/completed candle information without future leakage."""
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)

        dates = pd.date_range("2026-06-01 08:00:00", periods=20, freq="5min", tz="UTC")
        m5_df = pd.DataFrame({
            "time": dates,
            "open": np.linspace(2300, 2310, 20),
            "high": np.linspace(2302, 2312, 20),
            "low": np.linspace(2298, 2308, 20),
            "close": np.linspace(2301, 2311, 20),
            "atr": [1.5] * 20
        })

        sig = Signal(
            action="BUY",
            score=70,
            reason=["BULLISH MSS CONFIRMED", "LIQUIDITY SWEEP", "ORDER BLOCK TAP", "FVG MITIGATION"],
            entry=2311.0,
            stop=2308.0,
            target=2317.0
        )
        setattr(sig, "sl_points", 3.0)
        setattr(sig, "tp_points", 6.0)

        feats = intel.extract_features(
            symbol="XAUUSDm",
            frames={"M5": m5_df},
            signal=sig
        )

        self.assertEqual(feats.symbol, "XAUUSDm")
        self.assertEqual(feats.direction, "BUY")
        self.assertTrue(feats.has_mss)
        self.assertTrue(feats.has_sweep)
        self.assertTrue(feats.has_fvg)
        self.assertTrue(feats.has_ob)
        self.assertEqual(feats.session, "LONDON")  # 08:00 UTC is LONDON
        self.assertEqual(feats.entry_price, 2311.0)
        self.assertAlmostEqual(feats.rr, 2.0)
        self.assertEqual(feats.timestamp_utc, dates[-1].isoformat())

    def test_empirical_evaluation_positive_cluster(self):
        """Verify that precomputed clusters with solid win rate and profit factor get confirmed with a score boost."""
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)

        cluster = {
            "symbol": "XAUUSDm",
            "direction": "BUY",
            "tier": "TIER1",
            "feature_key": "XAUUSDm_BUY_TRENDING_BULL_LONDON_mss1_sw1_fvg1_ob1",
            "sample_size": 40,
            "win_rate": 60.0,
            "profit_factor": 1.75,
            "expectancy_dollars": 0.85,
            "avg_winner": 2.20,
            "avg_loser": -1.25,
            "max_drawdown_dollars": 3.50
        }
        self.db.save_setup_intelligence_batch([cluster])
        intel.reload_cache()

        features = SetupFeatures(
            symbol="XAUUSDm",
            direction="BUY",
            regime="TRENDING_BULL",
            session="LONDON",
            trend_alignment="ALIGNED",
            has_mss=True,
            has_sweep=True,
            has_fvg=True,
            has_ob=True,
            score=65
        )

        res = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertEqual(res.status, "CONFIRMED")
        self.assertTrue(res.is_approved)
        self.assertEqual(res.score_adjustment, 5)
        self.assertEqual(res.match_tier, "TIER1_EXACT")
        self.assertEqual(res.win_rate, 60.0)
        self.assertEqual(res.profit_factor, 1.75)

    def test_empirical_evaluation_negative_cluster_veto(self):
        """Verify that setups matching historically losing clusters are rejected (vetoed) with a penalty."""
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)

        cluster = {
            "symbol": "GBPJPYm",
            "direction": "SELL",
            "tier": "TIER3",
            "feature_key": "GBPJPYm_SELL_TRENDING_BEAR_ASIAN",
            "sample_size": 50,
            "win_rate": 30.0,
            "profit_factor": 0.55,
            "expectancy_dollars": -0.95,
            "avg_winner": 1.10,
            "avg_loser": -2.00,
            "max_drawdown_dollars": 15.0
        }
        self.db.save_setup_intelligence_batch([cluster])
        intel.reload_cache()

        features = SetupFeatures(
            symbol="GBPJPYm",
            direction="SELL",
            regime="TRENDING_BEAR",
            session="ASIAN",
            trend_alignment="ALIGNED",
            has_mss=False,
            has_sweep=False,
            has_fvg=False,
            has_ob=False,
            score=68
        )

        res = intel.evaluate(symbol="GBPJPYm", action="SELL", features=features)
        self.assertEqual(res.status, "REJECTED")
        self.assertFalse(res.is_approved)
        self.assertEqual(res.score_adjustment, -15)
        self.assertIn("negative expectancy", res.reason)

    def test_hierarchical_matching_fallback(self):
        """Verify that matching traverses from Tier 1 -> Tier 2 -> Tier 3 -> Tier 4 seamlessly."""
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)

        cluster = {
            "symbol": "XAUUSDm",
            "direction": "SELL",
            "tier": "TIER4",
            "feature_key": "XAUUSDm_SELL_TRENDING_BEAR",
            "sample_size": 80,
            "win_rate": 52.0,
            "profit_factor": 1.40,
            "expectancy_dollars": 0.40,
            "avg_winner": 2.00,
            "avg_loser": -1.40,
            "max_drawdown_dollars": 5.0
        }
        self.db.save_setup_intelligence_batch([cluster])
        intel.reload_cache()

        features = SetupFeatures(
            symbol="XAUUSDm",
            direction="SELL",
            regime="TRENDING_BEAR",
            session="NEW_YORK",
            trend_alignment="ALIGNED",
            has_mss=False,
            has_sweep=True,
            has_fvg=False,
            has_ob=True,
            score=66
        )

        res = intel.evaluate(symbol="XAUUSDm", action="SELL", features=features)
        self.assertEqual(res.status, "CONFIRMED")
        self.assertTrue(res.is_approved)
        self.assertEqual(res.match_tier, "TIER4_MACRO")

    def test_on_the_fly_calculation_from_raw_outcomes(self):
        """Verify that if precomputed cache is empty, outcomes table is queried dynamically."""
        intel = HistoricalIntelligence(db_path=self.db_path, cfg=self.cfg)

        outcomes = []
        for i in range(20):
            is_win = 1 if i < 12 else 0
            pnl = 2.0 if is_win else -1.0
            outcomes.append({
                "symbol": "XAUUSDm",
                "direction": "BUY",
                "regime": "TRENDING_BULL",
                "session": "LONDON",
                "trend_alignment": "ALIGNED",
                "has_mss": 1,
                "has_sweep": 0,
                "has_fvg": 1,
                "has_ob": 1,
                "score": 67,
                "entry_time_utc": 1700000000 + i * 1800,
                "entry_price": 2300.0,
                "sl_points": 2.0,
                "tp_points": 4.0,
                "exit_time_utc": 1700000000 + i * 1800 + 900,
                "exit_price": 2304.0 if is_win else 2298.0,
                "exit_reason": "TP" if is_win else "SL",
                "net_pnl_dollars": pnl,
                "r_multiple": 2.0 if is_win else -1.0,
                "is_win": is_win
            })
        self.db.save_setup_outcomes_batch(outcomes)

        features = SetupFeatures(
            symbol="XAUUSDm",
            direction="BUY",
            regime="TRENDING_BULL",
            session="LONDON",
            trend_alignment="ALIGNED",
            score=65
        )

        res = intel.evaluate(symbol="XAUUSDm", action="BUY", features=features)
        self.assertEqual(res.status, "CONFIRMED")
        self.assertTrue(res.is_approved)
        self.assertEqual(res.sample_size, 20)
        self.assertEqual(res.win_rate, 60.0)
        self.assertEqual(res.match_tier, "ON_THE_FLY_REGIME")


if __name__ == "__main__":
    unittest.main()
