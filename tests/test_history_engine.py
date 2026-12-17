import unittest
import os
import shutil
import tempfile
import sqlite3
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

from bot.history_db import HistoryDB
from bot.history_inspector import HistoryInspector, QualityReport
from bot.history_updater import HistoryUpdater


class TestHistoryEngine(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_history.db")
        self.db = HistoryDB(self.db_path)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_schema_initialization(self):
        """Verify all required tables and indexes are created in WAL mode."""
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = {row[0] for row in cursor.fetchall()}

            expected_tables = {
                "historical_candles",
                "data_download_runs",
                "data_quality_reports",
                "symbol_metadata",
                "candle_discrepancies",
                "strategy_experiments",
                "backtest_results",
            }
            self.assertTrue(expected_tables.issubset(tables), f"Missing tables: {expected_tables - tables}")

            cursor.execute("PRAGMA journal_mode;")
            journal_mode = cursor.fetchone()[0]
            self.assertEqual(journal_mode.lower(), "wal")

    def test_utc_handling_and_normalization(self):
        """Verify UTC timestamp normalization across int, string, and datetime formats."""
        t_utc = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        epoch_expected = int(t_utc.timestamp())

        candles = [
            {"time": t_utc, "open": 2300.0, "high": 2305.0, "low": 2298.0, "close": 2302.0, "tick_volume": 150, "spread": 0.2},
            {"time": "2025-06-01T12:05:00Z", "open": 2302.0, "high": 2308.0, "low": 2301.0, "close": 2307.0, "tick_volume": 180, "spread": 0.2},
            {"time": epoch_expected + 600, "open": 2307.0, "high": 2310.0, "low": 2306.0, "close": 2309.0, "tick_volume": 200, "spread": 0.2},
        ]

        ins, upd = self.db.insert_candles("XAUUSDm", "M5", candles)
        self.assertEqual(ins, 3)
        self.assertEqual(upd, 0)

        df = self.db.load_candles("XAUUSDm", "M5")
        self.assertEqual(len(df), 3)
        self.assertEqual(int(df["time"].iloc[0].timestamp()), epoch_expected)
        self.assertEqual(int(df["time"].iloc[1].timestamp()), epoch_expected + 300)
        self.assertEqual(int(df["time"].iloc[2].timestamp()), epoch_expected + 600)

    def test_duplicate_prevention_on_overlapping_downloads(self):
        """Ensure overlapping downloads do not produce duplicate records."""
        base_time = datetime(2025, 5, 1, 0, 0, 0, tzinfo=timezone.utc)
        chunk1 = [
            {"time": base_time + timedelta(minutes=5 * i), "open": 2000.0 + i, "high": 2002.0 + i, "low": 1999.0 + i, "close": 2001.0 + i, "tick_volume": 100, "spread": 0.15}
            for i in range(10)
        ]
        ins1, upd1 = self.db.insert_candles("XAUUSDm", "M5", chunk1)
        self.assertEqual(ins1, 10)
        self.assertEqual(upd1, 0)

        # Overlapping chunk with 5 identical bars and 5 new bars
        chunk2 = [
            {"time": base_time + timedelta(minutes=5 * i), "open": 2000.0 + i, "high": 2002.0 + i, "low": 1999.0 + i, "close": 2001.0 + i, "tick_volume": 100, "spread": 0.15}
            for i in range(5, 15)
        ]
        ins2, upd2 = self.db.insert_candles("XAUUSDm", "M5", chunk2)
        self.assertEqual(ins2, 5)  # only 5 new bars
        self.assertEqual(upd2, 0)  # existing bars identical, no update

        total_count = self.db.get_candle_count("XAUUSDm", "M5")
        self.assertEqual(total_count, 15)

    def test_discrepancy_detection_and_logging(self):
        """When an overlapping download has modified prices, record in discrepancy log."""
        t = datetime(2025, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
        initial_bar = [{"time": t, "open": 2000.0, "high": 2005.0, "low": 1995.0, "close": 2002.0, "tick_volume": 100, "spread": 0.2}]
        self.db.insert_candles("XAUUSDm", "H1", initial_bar)

        # Broker revised the high price
        revised_bar = [{"time": t, "open": 2000.0, "high": 2008.5, "low": 1995.0, "close": 2002.0, "tick_volume": 120, "spread": 0.2}]
        ins, upd = self.db.insert_candles("XAUUSDm", "H1", revised_bar)
        self.assertEqual(ins, 0)
        self.assertEqual(upd, 1)

        # Verify discrepancy table
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT existing_high, new_high FROM candle_discrepancies WHERE symbol='XAUUSDm'")
            disc = cursor.fetchone()
            self.assertIsNotNone(disc)
            self.assertAlmostEqual(disc[0], 2005.0)
            self.assertAlmostEqual(disc[1], 2008.5)

        # Verify updated candle in main table
        df = self.db.load_candles("XAUUSDm", "H1")
        self.assertAlmostEqual(df["high"].iloc[0], 2008.5)

    def test_data_quality_inspector_detects_invalid_ohlc(self):
        """Inspector must catch high < low, open outside range, negative values."""
        t_base = datetime(2025, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
        # 1 valid, 1 invalid (high < low), 1 invalid (negative open)
        bad_candles = [
            {"time": t_base, "open": 100.0, "high": 105.0, "low": 95.0, "close": 102.0, "tick_volume": 50, "spread": 1.0},
            {"time": t_base + timedelta(hours=1), "open": 100.0, "high": 90.0, "low": 95.0, "close": 92.0, "tick_volume": 50, "spread": 1.0},  # high < low
            {"time": t_base + timedelta(hours=2), "open": -5.0, "high": 105.0, "low": 95.0, "close": 100.0, "tick_volume": 50, "spread": 1.0},  # negative open
        ]
        self.db.insert_candles("TEST_SYM", "H1", bad_candles)

        inspector = HistoryInspector(db=self.db)
        report = inspector.audit_symbol_tf("TEST_SYM", "H1")
        self.assertEqual(report.invalid_ohlc_count, 2)
        self.assertIn("CRITICAL", report.notes)

    def test_gap_classification_weekend_vs_weekday(self):
        """Inspector must distinguish standard Friday-to-Sunday weekend closure from weekday gaps."""
        # Bar 1: Friday 21:00 UTC
        fri_close = datetime(2025, 5, 2, 21, 0, 0, tzinfo=timezone.utc)  # Friday
        # Bar 2: Sunday 22:00 UTC (49 hours later - normal weekend closure)
        sun_open = datetime(2025, 5, 4, 22, 0, 0, tzinfo=timezone.utc)   # Sunday
        # Bar 3: Sunday 23:00 UTC (1 hour later - normal continuous trading)
        sun_23 = datetime(2025, 5, 4, 23, 0, 0, tzinfo=timezone.utc)     # Sunday
        # Bar 4: Tuesday 18:00 UTC (43 hours later on weekday - unexplained gap)
        tue_18 = datetime(2025, 5, 6, 18, 0, 0, tzinfo=timezone.utc)     # Tuesday

        candles = [
            {"time": fri_close, "open": 190.0, "high": 191.0, "low": 189.0, "close": 190.5, "tick_volume": 100, "spread": 0.02},
            {"time": sun_open, "open": 190.5, "high": 191.2, "low": 190.1, "close": 191.0, "tick_volume": 80, "spread": 0.03},
            {"time": sun_23, "open": 191.0, "high": 191.5, "low": 190.8, "close": 191.2, "tick_volume": 120, "spread": 0.02},
            {"time": tue_18, "open": 191.2, "high": 192.0, "low": 191.0, "close": 191.8, "tick_volume": 110, "spread": 0.02},
        ]
        self.db.insert_candles("GBPJPYm", "H1", candles)

        inspector = HistoryInspector(db=self.db)
        report = inspector.audit_symbol_tf("GBPJPYm", "H1")

        self.assertEqual(report.total_candles, 4)
        self.assertEqual(report.weekend_gaps_count, 1)
        self.assertEqual(report.unexplained_gaps_count, 1)
        self.assertEqual(len(report.gaps_sample), 1)

    def test_interrupted_transaction_rollback(self):
        """Verify atomic transactions rollback when an error occurs."""
        candles = [
            {"time": datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5},
        ]
        self.db.insert_candles("FAIL_SYM", "M5", candles)
        self.assertEqual(self.db.get_candle_count("FAIL_SYM", "M5"), 1)

        # Attempt to insert a corrupted batch with invalid time that causes an exception
        bad_batch = [
            {"time": datetime(2025, 1, 1, 0, 5, tzinfo=timezone.utc), "open": 100.5, "high": 102.0, "low": 100.0, "close": 101.5},
            {"time": None, "open": 101.5, "high": 103.0, "low": 101.0, "close": 102.0},  # Causes TypeError
        ]

        with self.assertRaises(Exception):
            self.db.insert_candles("FAIL_SYM", "M5", bad_batch)

        # Database must still have only 1 candle, transaction rolled back
        self.assertEqual(self.db.get_candle_count("FAIL_SYM", "M5"), 1)

    def test_symbol_metadata_persistence(self):
        """Verify symbol metadata is stored and retrieved accurately."""
        meta = {
            "digits": 2,
            "point": 0.01,
            "contract_size": 100.0,
            "min_volume": 0.01,
            "max_volume": 200.0,
            "volume_step": 0.01,
            "currency_base": "XAU",
            "currency_profit": "USD",
            "currency_margin": "USD",
        }
        self.db.save_symbol_metadata("XAUUSDm", meta)
        retrieved = self.db.get_symbol_metadata("XAUUSDm")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["digits"], 2)
        self.assertEqual(retrieved["point"], 0.01)
        self.assertEqual(retrieved["contract_size"], 100.0)
        self.assertEqual(retrieved["currency_base"], "XAU")


if __name__ == "__main__":
    unittest.main()
