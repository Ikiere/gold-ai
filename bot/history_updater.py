import os
import logging
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5
import pandas as pd

from bot.mt5_client import MT5Client, TIMEFRAMES
from bot.history_db import HistoryDB
from bot.history_collector import HistoryCollector

logger = logging.getLogger(__name__)

BAR_SECONDS = {
    "M5": 300,
    "M15": 900,
    "H1": 3600,
    "H4": 14400,
}

class HistoryUpdater:
    """
    Incremental Historical Market-Data Updater.
    Pulls missing candles from MT5 since the latest stored record,
    using a small historical overlap to catch broker corrections without duplicate creation.
    Excludes forming uncompleted candles.
    """
    def __init__(self, db: HistoryDB | None = None, client: MT5Client | None = None):
        self.db = db or HistoryDB()
        self._owns_client = client is None
        self.client = client or MT5Client()

    def update(
        self,
        symbols: list[str] = ("XAUUSDm",),
        timeframes: list[str] = ("H4", "H1", "M15", "M5"),
        overlap_bars: int = 5
    ) -> dict[str, dict]:
        """
        Incrementally updates local database with newly completed bars from MT5.
        Returns update summary report.
        """
        if self._owns_client:
            self.client.connect()
        try:
            account = self.client.account()
            if not account:
                raise RuntimeError("Could not retrieve MT5 account info.")

            now_utc = datetime.now(timezone.utc)
            summary = {}

            for sym_input in symbols:
                resolved = self.client.resolve_symbol(sym_input)
                if not resolved:
                    logger.error("Symbol '%s' could not be resolved on MT5.", sym_input)
                    continue

                for tf in timeframes:
                    key = f"{resolved}_{tf}"
                    stats = self._update_symbol_tf(resolved, tf, now_utc, overlap_bars)
                    summary[key] = stats

            return summary

        finally:
            if self._owns_client:
                self.client.shutdown()

    def _update_symbol_tf(self, symbol: str, timeframe: str, now_utc: datetime, overlap_bars: int) -> dict:
        tf_code = TIMEFRAMES.get(timeframe)
        if tf_code is None:
            raise ValueError(f"Unknown timeframe: {timeframe}")

        sec_per_bar = BAR_SECONDS.get(timeframe, 300)
        latest_stored = self.db.get_latest_candle_time(symbol, timeframe)

        if latest_stored is None:
            logger.info("No prior data for %s %s. Initiating full collector...", symbol, timeframe)
            collector = HistoryCollector(db=self.db, client=self.client)
            res = collector.collect(symbols=[symbol], timeframes=[timeframe], years=1)
            return res.get(f"{symbol}_{timeframe}", {})

        # Calculate start range with small overlap (e.g. 5 bars ago)
        overlap_delta = timedelta(seconds=sec_per_bar * overlap_bars)
        fetch_start = latest_stored - overlap_delta

        logger.info(
            "Updating %s %s from %s (latest stored: %s)...",
            symbol, timeframe, fetch_start.isoformat(), latest_stored.isoformat()
        )

        try:
            rates = mt5.copy_rates_range(symbol, tf_code, fetch_start, now_utc)
            if rates is None or len(rates) == 0:
                logger.info("%s %s: Database is already up to date.", symbol, timeframe)
                return {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "inserted": 0,
                    "updated": 0,
                    "latest_candle": latest_stored.isoformat(),
                    "status": "UP_TO_DATE",
                }

            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)

            # Strictly exclude currently forming incomplete candle
            # A candle at time T is closed when current time >= T + sec_per_bar
            forming_threshold = now_utc - timedelta(seconds=sec_per_bar)
            df_closed = df[df["time"] <= forming_threshold].copy()

            if df_closed.empty:
                logger.info("%s %s: No new completed candles yet.", symbol, timeframe)
                return {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "inserted": 0,
                    "updated": 0,
                    "latest_candle": latest_stored.isoformat(),
                    "status": "UP_TO_DATE",
                }

            # Insert/upsert into database
            inserted, updated = self.db.insert_candles(symbol, timeframe, df_closed)
            new_latest = self.db.get_latest_candle_time(symbol, timeframe)

            logger.info(
                "Updated %s %s: %d new inserted, %d existing verified/updated. Latest: %s",
                symbol, timeframe, inserted, updated, new_latest.isoformat() if new_latest else "None"
            )

            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "inserted": inserted,
                "updated": updated,
                "latest_candle": new_latest.isoformat() if new_latest else None,
                "status": "UPDATED",
            }

        except Exception as e:
            logger.error("Failed to update %s %s: %s", symbol, timeframe, e)
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "inserted": 0,
                "updated": 0,
                "latest_candle": latest_stored.isoformat(),
                "status": f"ERROR: {str(e)}",
            }
