import os
import time
import logging
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5
import pandas as pd

from bot.mt5_client import MT5Client, TIMEFRAMES
from bot.history_db import HistoryDB

logger = logging.getLogger(__name__)

CHUNK_SIZES_DAYS = {
    "H4": 180,
    "H1": 90,
    "M15": 30,
    "M5": 14,
}

class HistoryCollector:
    """
    Lightweight, chunked historical market-data collector.
    Downloads up to 10 years of data from Exness MT5 in safe intervals,
    recording full download audits, errors, and actual broker coverage limits.
    """
    def __init__(self, db: HistoryDB | None = None, client: MT5Client | None = None):
        self.db = db or HistoryDB()
        self._owns_client = client is None
        self.client = client or MT5Client()

    def collect(
        self,
        symbols: list[str] = ("XAUUSDm",),
        timeframes: list[str] = ("H4", "H1", "M15", "M5"),
        years: int = 10,
        progress_callback=None
    ) -> dict[str, dict]:
        """
        Executes a historical collection run for specified symbols and timeframes.
        Returns a dictionary of run statistics per (symbol, timeframe).
        """
        if self._owns_client:
            self.client.connect()
        try:
            account = self.client.account()
            if not account:
                raise RuntimeError("Could not retrieve MT5 account info.")
            logger.info("Collector connected to MT5 Account %d on Server %s", account.login, account.server)

            now_utc = datetime.now(timezone.utc)
            target_start_utc = now_utc - timedelta(days=years * 365 + (years // 4))

            summary = {}

            for sym_input in symbols:
                resolved = self.client.resolve_symbol(sym_input)
                if not resolved:
                    logger.error("Symbol '%s' could not be resolved on MT5.", sym_input)
                    continue

                # Capture and store broker metadata
                self._save_symbol_metadata(resolved)

                for tf_str in timeframes:
                    key = f"{resolved}_{tf_str}"
                    logger.info("Starting historical download for %s %s (Target: %d years)...", resolved, tf_str, years)
                    stats = self._download_symbol_tf(resolved, tf_str, target_start_utc, now_utc, progress_callback)
                    summary[key] = stats

            return summary

        finally:
            if self._owns_client:
                self.client.shutdown()

    def _save_symbol_metadata(self, symbol: str):
        info = mt5.symbol_info(symbol)
        if not info:
            return
        meta = {
            "digits": info.digits,
            "point": info.point,
            "contract_size": getattr(info, "trade_contract_size", 100.0),
            "min_volume": getattr(info, "volume_min", 0.01),
            "max_volume": getattr(info, "volume_max", 100.0),
            "volume_step": getattr(info, "volume_step", 0.01),
            "currency_base": getattr(info, "currency_base", ""),
            "currency_profit": getattr(info, "currency_profit", ""),
            "currency_margin": getattr(info, "currency_margin", ""),
        }
        self.db.save_symbol_metadata(symbol, meta)
        logger.info(
            "Saved metadata for %s: Digits=%d, Point=%s, ContractSize=%s, MinVol=%s",
            symbol, meta["digits"], meta["point"], meta["contract_size"], meta["min_volume"]
        )

    def _download_symbol_tf(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime,
        progress_callback=None
    ) -> dict:
        tf_code = TIMEFRAMES.get(timeframe)
        if tf_code is None:
            raise ValueError(f"Unknown timeframe: {timeframe}")

        chunk_days = CHUNK_SIZES_DAYS.get(timeframe, 14)
        chunk_delta = timedelta(days=chunk_days)

        # Generate chunk ranges backwards from end_date to start_date
        current_end = end_date
        total_chunks = max(1, int((end_date - start_date).total_seconds() / chunk_delta.total_seconds()) + 1)
        chunk_idx = 0

        total_inserted = 0
        total_updated = 0
        earliest_candle_found = None
        latest_candle_found = None
        errors = []

        # Track consecutive empty chunks to detect broker history cutoff early
        consecutive_empty = 0

        while current_end > start_date:
            chunk_idx += 1
            current_start = max(start_date, current_end - chunk_delta)

            try:
                rates = mt5.copy_rates_range(symbol, tf_code, current_start, current_end)
                if rates is None or len(rates) == 0:
                    consecutive_empty += 1
                    err = mt5.last_error()
                    if err[0] != 1 and err[0] != 0:
                        errors.append(f"Chunk {current_start.date()} to {current_end.date()}: MT5 error {err}")
                    # If we encounter 4 consecutive empty chunks (e.g. 56 days on M5 or 360 days on H1), we reached the broker's history boundary
                    if consecutive_empty >= 4:
                        logger.info(
                            "%s %s: Reached broker historical boundary at %s (no older data provided by broker).",
                            symbol, timeframe, current_end.date()
                        )
                        break
                else:
                    consecutive_empty = 0
                    df = pd.DataFrame(rates)
                    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)

                    # Filter out forming bar if current_end is near now
                    # (only keep closed candles for historical data)
                    now_ts = datetime.now(timezone.utc)
                    df = df[df["time"] < (now_ts - timedelta(seconds=10))]

                    if not df.empty:
                        c_first = df["time"].iloc[0].to_pydatetime()
                        c_last = df["time"].iloc[-1].to_pydatetime()

                        if earliest_candle_found is None or c_first < earliest_candle_found:
                            earliest_candle_found = c_first
                        if latest_candle_found is None or c_last > latest_candle_found:
                            latest_candle_found = c_last

                        ins, upd = self.db.insert_candles(symbol, timeframe, df)
                        total_inserted += ins
                        total_updated += upd

            except Exception as e:
                errors.append(f"Chunk {current_start.date()} to {current_end.date()}: {str(e)}")
                logger.error("Error downloading chunk for %s %s: %s", symbol, timeframe, e)

            if progress_callback:
                progress_callback(symbol, timeframe, chunk_idx, total_chunks, total_inserted)

            current_end = current_start

        # Determine coverage status
        ten_years_ago = end_date - timedelta(days=3652)
        if earliest_candle_found is None:
            coverage = "UNAVAILABLE"
        elif earliest_candle_found <= (ten_years_ago + timedelta(days=30)):
            coverage = "FULLY_AVAILABLE"
        else:
            coverage = "PARTIALLY_AVAILABLE"

        status = "SUCCESS" if not errors else ("PARTIAL" if total_inserted > 0 else "ERROR")
        err_msg = "; ".join(errors) if errors else None

        self.db.save_download_run(
            symbol=symbol,
            timeframe=timeframe,
            requested_start=start_date,
            requested_end=end_date,
            actual_start=earliest_candle_found,
            actual_end=latest_candle_found,
            candles_downloaded=total_inserted + total_updated,
            status=status,
            error_message=err_msg
        )

        total_db_count = self.db.get_candle_count(symbol, timeframe)
        logger.info(
            "Finished %s %s: %d new, %d updated (Total in DB: %d). Coverage: %s (From: %s to %s)",
            symbol, timeframe, total_inserted, total_updated, total_db_count,
            coverage, earliest_candle_found or "None", latest_candle_found or "None"
        )

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "requested_start": start_date.isoformat(),
            "requested_end": end_date.isoformat(),
            "actual_earliest": earliest_candle_found.isoformat() if earliest_candle_found else None,
            "actual_latest": latest_candle_found.isoformat() if latest_candle_found else None,
            "candles_inserted": total_inserted,
            "candles_updated": total_updated,
            "total_in_db": total_db_count,
            "coverage": coverage,
            "status": status,
            "errors": errors,
        }
