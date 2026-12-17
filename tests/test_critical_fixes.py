"""Unit tests for critical fixes:
1. MT5 Risk Calculation (invalid results, wrong stop direction, non-zero return on error, hard cap)
2. Timestamps and Candle Timing (clock offset measurement, drift tolerance, future candles, boundary validation)
3. MT5 IPC Connection Lifecycle and Duplicate Order Prevention
4. Demo-only execution switch and fail-closed safety
"""

import unittest
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone, timedelta
import math
import pandas as pd

from bot.risk import (
    estimate_sl_cash_risk,
    hard_pretrade_risk_check,
)
from bot.market_data import validate_symbol_market_data, normalize_to_utc_dt
from bot.mt5_client import MT5Client, MT5ConnectionError, is_ipc_error
from bot.history_updater import HistoryUpdater
from bot.execution import reconcile_broker_order_status, send_market_order, verify_authorized_demo_account
from config import Config


class TestRiskCalculationCriticalFixes(unittest.TestCase):
    """Tests for Issue 1: MT5 Risk Calculation."""

    def setUp(self):
        self.mock_mt5 = MagicMock()
        self.mock_mt5.ORDER_TYPE_BUY = 0
        self.mock_mt5.ORDER_TYPE_SELL = 1
        self.mock_mt5.SYMBOL_TRADE_MODE_FULL = 4
        self.mock_mt5.last_error.return_value = (0, "OK")

        # Mock symbol info
        sinfo = MagicMock()
        sinfo.name = "XAUUSDm"
        sinfo.visible = True
        sinfo.trade_mode = 4
        sinfo.trade_tick_size = 0.01
        sinfo.trade_tick_value = 1.0
        sinfo.trade_contract_size = 100.0
        sinfo.digits = 2
        sinfo.bid = 2650.00
        sinfo.ask = 2650.35
        self.mock_mt5.symbol_info.return_value = sinfo

        # Mock account info
        acc = MagicMock()
        acc.currency = "USD"
        self.mock_mt5.account_info.return_value = acc

    def test_invalid_stop_direction_buy_rejected(self):
        """BUY where stop-loss is >= entry price must be rejected and return None risk."""
        with patch("bot.risk.mt5", self.mock_mt5):
            res = estimate_sl_cash_risk(
                symbol="XAUUSDm",
                action="BUY",
                entry=2650.00,
                sl=2651.00,  # Invalid: SL is above entry for BUY
                volume=0.01,
            )
            self.assertFalse(res["mt5_calc_used"])
            self.assertEqual(res["calculation_method"], "INVALID_SL_DIRECTION")
            self.assertIsNone(res["total_risk"])
            self.assertIn("strictly below", res["error"])

    def test_invalid_stop_direction_sell_rejected(self):
        """SELL where stop-loss is <= entry price must be rejected and return None risk."""
        with patch("bot.risk.mt5", self.mock_mt5):
            res = estimate_sl_cash_risk(
                symbol="XAUUSDm",
                action="SELL",
                entry=2650.00,
                sl=2649.00,  # Invalid: SL is below entry for SELL
                volume=0.01,
            )
            self.assertFalse(res["mt5_calc_used"])
            self.assertEqual(res["calculation_method"], "INVALID_SL_DIRECTION")
            self.assertIsNone(res["total_risk"])
            self.assertIn("strictly above", res["error"])

    def test_invalid_action_rejected(self):
        """Action that is neither BUY nor SELL must be rejected."""
        with patch("bot.risk.mt5", self.mock_mt5):
            res = estimate_sl_cash_risk(
                symbol="XAUUSDm",
                action="HOLD_AUDIT",
                entry=2650.00,
                sl=2648.00,
                volume=0.01,
            )
            self.assertFalse(res["mt5_calc_used"])
            self.assertEqual(res["calculation_method"], "INVALID_DIRECTION")
            self.assertIsNone(res["total_risk"])

    def test_mt5_returns_none_rejected_and_never_zero(self):
        """When order_calc_profit returns None, method=MT5_CALC_FAILED and total_risk is None."""
        self.mock_mt5.order_calc_profit.return_value = None
        self.mock_mt5.last_error.return_value = (-10004, "No IPC connection")

        with patch("bot.risk.mt5", self.mock_mt5):
            res = estimate_sl_cash_risk(
                symbol="XAUUSDm",
                action="BUY",
                entry=2650.00,
                sl=2648.00,
                volume=0.01,
            )
            self.assertFalse(res["mt5_calc_used"])
            self.assertEqual(res["calculation_method"], "MT5_CALC_FAILED")
            self.assertIsNone(res["total_risk"])
            self.assertNotEqual(res["total_risk"], 0.0)

    def test_mt5_returns_positive_profit_for_sl_rejected(self):
        """When order_calc_profit returns positive profit (e.g. +$2.50) for a SL order, reject."""
        self.mock_mt5.order_calc_profit.return_value = 2.50

        with patch("bot.risk.mt5", self.mock_mt5):
            res = estimate_sl_cash_risk(
                symbol="XAUUSDm",
                action="BUY",
                entry=2650.00,
                sl=2648.00,
                volume=0.01,
            )
            self.assertFalse(res["mt5_calc_used"])
            self.assertEqual(res["calculation_method"], "MT5_INVALID_RESULT")
            self.assertIsNone(res["total_risk"])
            self.assertIn("non-negative profit", res["error"])

    def test_mt5_returns_nan_or_inf_rejected(self):
        """When order_calc_profit returns NaN or Inf, reject."""
        for bad_val in [float("nan"), float("inf"), float("-inf")]:
            self.mock_mt5.order_calc_profit.return_value = bad_val
            with patch("bot.risk.mt5", self.mock_mt5):
                res = estimate_sl_cash_risk(
                    symbol="XAUUSDm",
                    action="BUY",
                    entry=2650.00,
                    sl=2648.00,
                    volume=0.01,
                )
                self.assertFalse(res["mt5_calc_used"])
                self.assertEqual(res["calculation_method"], "MT5_INVALID_RESULT")
                self.assertIsNone(res["total_risk"])

    def test_valid_buy_and_sell_profit_calculations(self):
        """Valid BUY and SELL calculations return correct mt5_calc_used=True and positive total_risk."""
        # BUY: entry 2650.00, SL 2648.00 (loss of $2.00) + spread $0.35 = $2.35
        self.mock_mt5.order_calc_profit.return_value = -2.00
        with patch("bot.risk.mt5", self.mock_mt5):
            res_buy = estimate_sl_cash_risk(
                symbol="XAUUSDm",
                action="BUY",
                entry=2650.00,
                sl=2648.00,
                volume=0.01,
                spread_pts=0.35,
            )
            self.assertTrue(res_buy["mt5_calc_used"])
            self.assertEqual(res_buy["calculation_method"], "MT5_ORDER_CALC_PROFIT")
            self.assertAlmostEqual(res_buy["distance_loss"], 2.00, places=2)
            self.assertAlmostEqual(res_buy["spread_cost"], 0.35, places=2)
            self.assertAlmostEqual(res_buy["total_risk"], 2.35, places=2)

        # SELL: entry 2650.00, SL 2652.00 (loss of $2.00) + spread $0.35 = $2.35
        self.mock_mt5.order_calc_profit.return_value = -2.00
        with patch("bot.risk.mt5", self.mock_mt5):
            res_sell = estimate_sl_cash_risk(
                symbol="XAUUSDm",
                action="SELL",
                entry=2650.00,
                sl=2652.00,
                volume=0.01,
                spread_pts=0.35,
            )
            self.assertTrue(res_sell["mt5_calc_used"])
            self.assertEqual(res_sell["calculation_method"], "MT5_ORDER_CALC_PROFIT")
            self.assertAlmostEqual(res_sell["distance_loss"], 2.00, places=2)
            self.assertAlmostEqual(res_sell["total_risk"], 2.35, places=2)

    def test_hard_risk_cap_3_dollars_enforced(self):
        """Any order where total_risk > $3.00 must be rejected by hard_pretrade_risk_check."""
        self.mock_mt5.order_calc_profit.return_value = -2.80  # + $0.35 spread = $3.15 > $3.00
        with patch("bot.risk.mt5", self.mock_mt5):
            passed, reason, risk_detail = hard_pretrade_risk_check(
                symbol="XAUUSDm",
                action="BUY",
                entry=2650.00,
                sl=2647.20,
                volume=0.01,
                spread_pts=0.35,
                account_balance=100.0,
                max_risk_dollars=3.00,
            )
            self.assertFalse(passed)
            self.assertIn("exceeds hard ceiling $3.00", reason)
            self.assertGreater(risk_detail["total_risk"], 3.00)

    def test_hard_risk_check_fails_closed_when_mt5_fails(self):
        """When MT5 risk calculation fails, hard_pretrade_risk_check must reject the trade."""
        self.mock_mt5.order_calc_profit.return_value = None
        with patch("bot.risk.mt5", self.mock_mt5):
            passed, reason, risk_detail = hard_pretrade_risk_check(
                symbol="XAUUSDm",
                action="BUY",
                entry=2650.00,
                sl=2648.00,
                volume=0.01,
                account_balance=100.0,
                max_risk_dollars=3.00,
            )
            self.assertFalse(passed)
            self.assertIn("unreliable", reason.lower())
            self.assertIsNone(risk_detail["total_risk"])


class TestTimestampsAndCandleTimingCriticalFixes(unittest.TestCase):
    """Tests for Issue 2: Timestamps and Candle Timing."""

    def _make_sample_df(self, base_dt: datetime, count: int = 10, tf_minutes: int = 5) -> pd.DataFrame:
        """Create valid sample DataFrame aligned to timeframe boundaries."""
        rows = []
        for i in range(count):
            t = base_dt - timedelta(minutes=(count - 1 - i) * tf_minutes)
            rows.append({
                "time": int(t.timestamp()),
                "open": 2650.0 + i * 0.1,
                "high": 2651.0 + i * 0.1,
                "low": 2649.0 + i * 0.1,
                "close": 2650.5 + i * 0.1,
                "tick_volume": 100,
                "spread": 35,
                "real_volume": 0,
            })
        df = pd.DataFrame(rows)
        return df

    def test_normal_clock_alignment_passes(self):
        """Zero or minimal clock offset passes validation."""
        now_utc = datetime(2026, 10, 26, 8, 23, 10, tzinfo=timezone.utc)
        tick_time = now_utc  # offset = 0.0s

        # Forming candle opened at 08:20 (boundary of M5)
        forming_time = datetime(2026, 10, 26, 8, 20, 0, tzinfo=timezone.utc)
        df = self._make_sample_df(forming_time, count=10, tf_minutes=5)

        tick = MagicMock(bid=2650.0, ask=2650.35, time=int(tick_time.timestamp()))
        safe, reason, diag = validate_symbol_market_data(
            symbol="XAUUSDm",
            tick=tick,
            m5_df=df,
            now_utc=now_utc,
            tf_seconds=300,
            max_clock_drift_sec=15.0,
        )
        self.assertTrue(safe)
        self.assertAlmostEqual(diag["clock_offset_sec"], 0.0, places=1)
        self.assertEqual(diag["bar_rem_str"], "1m 50s")

    def test_small_measured_drift_within_tolerance_accepted_and_logged(self):
        """Small measured offset (+13s with tolerance 15s) is accepted and logged."""
        now_utc = datetime(2026, 10, 26, 8, 23, 10, tzinfo=timezone.utc)
        tick_time = datetime(2026, 10, 26, 8, 23, 23, tzinfo=timezone.utc)  # +13s

        forming_time = datetime(2026, 10, 26, 8, 20, 0, tzinfo=timezone.utc)
        df = self._make_sample_df(forming_time, count=10, tf_minutes=5)

        tick = MagicMock(bid=2650.0, ask=2650.35, time=int(tick_time.timestamp()))
        safe, reason, diag = validate_symbol_market_data(
            symbol="XAUUSDm",
            tick=tick,
            m5_df=df,
            now_utc=now_utc,
            tf_seconds=300,
            max_clock_drift_sec=15.0,
        )
        self.assertTrue(safe)
        self.assertAlmostEqual(diag["clock_offset_sec"], 13.0, places=1)
        self.assertAlmostEqual(diag["raw_tick_age_sec"], -13.0, places=1)
        # Never clamped to zero
        self.assertEqual(diag["raw_tick_age_sec"], -13.0)

    def test_large_measured_drift_exceeding_tolerance_rejected_with_data_unsafe(self):
        """Drift exceeding max_clock_drift_sec (e.g. +35s with tolerance 15s) is rejected with DATA_UNSAFE."""
        now_utc = datetime(2026, 10, 26, 8, 23, 10, tzinfo=timezone.utc)
        tick_time = datetime(2026, 10, 26, 8, 23, 45, tzinfo=timezone.utc)  # +35s

        forming_time = datetime(2026, 10, 26, 8, 20, 0, tzinfo=timezone.utc)
        df = self._make_sample_df(forming_time, count=10, tf_minutes=5)

        tick = MagicMock(bid=2650.0, ask=2650.35, time=int(tick_time.timestamp()))
        safe, reason, diag = validate_symbol_market_data(
            symbol="XAUUSDm",
            tick=tick,
            m5_df=df,
            now_utc=now_utc,
            tf_seconds=300,
            max_clock_drift_sec=15.0,
        )
        self.assertFalse(safe)
        self.assertIn("desynchronization", reason.lower())
        self.assertIn("35s ahead", reason)

    def test_forming_candle_future_timestamp_rejected(self):
        """If forming candle timestamp is in the future relative to tick feed, reject with DATA_UNSAFE."""
        now_utc = datetime(2026, 10, 26, 8, 23, 10, tzinfo=timezone.utc)
        tick_time = datetime(2026, 10, 26, 8, 23, 15, tzinfo=timezone.utc)

        # Forming candle at 08:25 (which hasn't started yet at tick 08:23:15)
        future_forming = datetime(2026, 10, 26, 8, 25, 0, tzinfo=timezone.utc)
        df = self._make_sample_df(future_forming, count=10, tf_minutes=5)

        tick = MagicMock(bid=2650.0, ask=2650.35, time=int(tick_time.timestamp()))
        safe, reason, diag = validate_symbol_market_data(
            symbol="XAUUSDm",
            tick=tick,
            m5_df=df,
            now_utc=now_utc,
            tf_seconds=300,
            max_clock_drift_sec=15.0,
        )
        self.assertFalse(safe)
        self.assertIn("in the future", reason)

    def test_candle_boundary_misalignment_rejected(self):
        """Candles not aligned to M5 timeframe boundaries (e.g. 08:21:17 instead of 08:20:00) must be rejected."""
        now_utc = datetime(2026, 10, 26, 8, 23, 30, tzinfo=timezone.utc)
        tick_time = now_utc

        # Misaligned forming candle: timestamp 08:21:17
        misaligned_forming = datetime(2026, 10, 26, 8, 21, 17, tzinfo=timezone.utc)
        df = self._make_sample_df(misaligned_forming, count=10, tf_minutes=5)

        tick = MagicMock(bid=2650.0, ask=2650.35, time=int(tick_time.timestamp()))
        safe, reason, diag = validate_symbol_market_data(
            symbol="XAUUSDm",
            tick=tick,
            m5_df=df,
            now_utc=now_utc,
            tf_seconds=300,
            max_clock_drift_sec=15.0,
        )
        self.assertFalse(safe)
        self.assertIn("not aligned", reason)

    def test_candle_boundary_transition_behavior(self):
        """Verify that at 08:23, the latest closed bar remains 08:15 until 08:25:00."""
        # At 08:23, completed bar is 08:15-08:20, forming bar is 08:20-08:25
        now_823 = datetime(2026, 10, 26, 8, 23, 0, tzinfo=timezone.utc)
        forming_820 = datetime(2026, 10, 26, 8, 20, 0, tzinfo=timezone.utc)
        df_823 = self._make_sample_df(forming_820, count=10, tf_minutes=5)

        # Closed bar is index -2 (08:15:00)
        closed_bar_823 = normalize_to_utc_dt(df_823.iloc[-2]["time"])
        self.assertEqual(closed_bar_823, datetime(2026, 10, 26, 8, 15, 0, tzinfo=timezone.utc))

        tick_823 = MagicMock(bid=2650.0, ask=2650.35, time=int(now_823.timestamp()))
        safe_823, _, diag_823 = validate_symbol_market_data(
            symbol="XAUUSDm",
            tick=tick_823,
            m5_df=df_823,
            now_utc=now_823,
            tf_seconds=300,
        )
        self.assertTrue(safe_823)
        self.assertEqual(diag_823["bar_rem_str"], "2m 00s")

        # Now at 08:25:05, forming bar is 08:25, newly completed bar is 08:20
        now_825 = datetime(2026, 10, 26, 8, 25, 5, tzinfo=timezone.utc)
        forming_825 = datetime(2026, 10, 26, 8, 25, 0, tzinfo=timezone.utc)
        df_825 = self._make_sample_df(forming_825, count=10, tf_minutes=5)

        closed_bar_825 = normalize_to_utc_dt(df_825.iloc[-2]["time"])
        self.assertEqual(closed_bar_825, datetime(2026, 10, 26, 8, 20, 0, tzinfo=timezone.utc))

        tick_825 = MagicMock(bid=2650.0, ask=2650.35, time=int(now_825.timestamp()))
        safe_825, _, diag_825 = validate_symbol_market_data(
            symbol="XAUUSDm",
            tick=tick_825,
            m5_df=df_825,
            now_utc=now_825,
            tf_seconds=300,
        )
        self.assertTrue(safe_825)
        self.assertEqual(diag_825["bar_rem_str"], "4m 55s")


class TestMT5IPCConnectionAndLifecycle(unittest.TestCase):
    """Tests for Issue 3: MT5 IPC Connection Lifecycle, Reconnection, and Order Reconciliation."""

    def test_ipc_error_detection(self):
        """Verify is_ipc_error correctly identifies -10004 and other IPC error codes."""
        self.assertTrue(is_ipc_error((-10004, "No IPC connection")))
        self.assertTrue(is_ipc_error((-10005, "Timeout")))
        self.assertTrue(is_ipc_error("Terminal disconnected: IPC failure"))
        self.assertFalse(is_ipc_error((0, "OK")))
        self.assertFalse(is_ipc_error((10004, "Requote")))

    def test_reference_counting_prevents_history_updater_killing_shared_connection(self):
        """HistoryUpdater using shared client must NOT shut down the client when it finishes."""
        mock_mt5 = MagicMock()
        mock_mt5.initialize.return_value = True

        client = MT5Client()
        with patch("bot.mt5_client.mt5", mock_mt5):
            client.connect()
            self.assertEqual(client._connection_count, 1)

            # HistoryUpdater passed shared client does not own it
            updater = HistoryUpdater(client=client)
            self.assertFalse(updater._owns_client)

            # When updater runs update, it will not close client
            # Standalone updater does own client
            updater_standalone = HistoryUpdater()
            self.assertTrue(updater_standalone._owns_client)

            # Client remains connected
            self.assertTrue(client._is_connected)
            mock_mt5.shutdown.assert_not_called()

            # Final shutdown
            client.shutdown()
            self.assertEqual(client._connection_count, 0)
            self.assertFalse(client._is_connected)
            mock_mt5.shutdown.assert_called_once()

    def test_mt5_reconnect_bounded_retries_and_backoff(self):
        """Reconnect attempts bounded retries and succeeds when terminal is available."""
        mock_mt5 = MagicMock()
        # Fail first 2 attempts with IPC error, succeed on 3rd
        mock_mt5.initialize.side_effect = [False, False, True]
        mock_mt5.last_error.return_value = (-10004, "No IPC connection")

        client = MT5Client()
        with patch("bot.mt5_client.mt5", mock_mt5), patch("time.sleep") as mock_sleep:
            success = client.reconnect(max_retries=3, base_delay=0.1, backoff_factor=2.0)
            self.assertTrue(success)
            self.assertTrue(client._is_connected)
            self.assertEqual(mock_sleep.call_count, 2)

    def test_duplicate_order_prevention_via_reconcile_broker_order_status(self):
        """Reconciliation prevents duplicate orders when an open position or recent order exists."""
        mock_mt5 = MagicMock()
        mock_mt5.ORDER_TYPE_BUY = 0
        mock_mt5.ORDER_TYPE_SELL = 1
        mock_mt5.TRADE_RETCODE_DONE = 10009
        mock_mt5.ACCOUNT_TRADE_MODE_DEMO = 0
        mock_mt5.ACCOUNT_TRADE_MODE_REAL = 2

        # Existing position for XAUUSDm BUY
        pos = MagicMock()
        pos.symbol = "XAUUSDm"
        pos.type = 0  # BUY
        pos.volume = 0.01
        pos.magic = 26001007
        pos.ticket = 998877
        mock_mt5.positions_get.return_value = [pos]
        mock_mt5.history_orders_get.return_value = []
        # Demo account verification
        acc = MagicMock()
        acc.trade_mode = 0  # DEMO (ACCOUNT_TRADE_MODE_DEMO = 0)
        acc.login = 123456
        acc.server = "Exness-Demo"
        acc.connected = True
        mock_mt5.account_info.return_value = acc

        with patch("bot.execution.mt5", mock_mt5):
            has_match, reason, details = reconcile_broker_order_status(
                symbol="XAUUSDm",
                action="BUY",
                volume=0.01,
                magic=26001007,
            )
            self.assertTrue(has_match)
            self.assertEqual(details["ticket"], 998877)

            # Now test send_market_order with existing duplicate
            res = send_market_order(
                symbol="XAUUSDm",
                action="BUY",
                volume=0.01,
                sl_distance=2.0,
                tp_distance=4.0,
                magic=26001007,
            )
            self.assertIsNotNone(res)
            self.assertIn("DUPLICATE_PREVENTED", res.comment)
            self.assertEqual(res.order, 998877)


class TestDemoOnlyExecution(unittest.TestCase):
    """Tests for Issue 4: Demo-only Execution switch and account verification."""

    def test_demo_verification_blocks_real_account(self):
        """Real account must be blocked and fail closed."""
        real_acc = MagicMock()
        real_acc.login = 123456
        real_acc.trade_mode = 2  # ACCOUNT_TRADE_MODE_REAL = 2
        real_acc.server = "Exness-Real1"
        real_acc.connected = True

        valid, msg = verify_authorized_demo_account(real_acc)
        self.assertFalse(valid)
        self.assertIn("REAL ACCOUNT DETECTED", msg)

    def test_demo_verification_fails_closed_when_disconnected(self):
        """Disconnected account must fail closed."""
        disc_acc = MagicMock()
        disc_acc.login = 123456
        disc_acc.trade_mode = 0  # ACCOUNT_TRADE_MODE_DEMO = 0
        disc_acc.server = "Exness-Demo"
        disc_acc.connected = False

        valid, msg = verify_authorized_demo_account(disc_acc)
        self.assertFalse(valid)
        self.assertIn("NOT CONNECTED", msg)

    def test_dry_run_is_default_disabled(self):
        """Config must default dry_run to True."""
        with patch.dict("os.environ", {}, clear=True):
            cfg_clean = Config()
            self.assertTrue(cfg_clean.dry_run)


if __name__ == "__main__":
    unittest.main()
