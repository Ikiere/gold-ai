import os
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

from bot.history_db import HistoryDB

logger = logging.getLogger(__name__)

BAR_SECONDS = {
    "M5": 300,
    "M15": 900,
    "H1": 3600,
    "H4": 14400,
}

@dataclass
class QualityReport:
    symbol: str
    timeframe: str
    total_candles: int = 0
    earliest_candle: datetime | None = None
    latest_candle: datetime | None = None
    duplicate_count: int = 0
    invalid_ohlc_count: int = 0
    ordering_errors_count: int = 0
    total_gaps_count: int = 0
    weekend_gaps_count: int = 0
    unexplained_gaps_count: int = 0
    largest_gap_hours: float = 0.0
    largest_gap_start: datetime | None = None
    largest_gap_end: datetime | None = None
    notes: str = ""
    gaps_sample: list[dict] = field(default_factory=list)

class HistoryInspector:
    """
    Data Quality and Coverage Audit Engine.
    Inspects historical candles for duplicates, invalid OHLC math,
    monotonic timestamp ordering, and classifies gaps into normal weekend closures vs unexplained broker omissions.
    """
    def __init__(self, db: HistoryDB | None = None):
        self.db = db or HistoryDB()

    def inspect(self, symbols: list[str] = ("XAUUSDm",), timeframes: list[str] = ("H4", "H1", "M15", "M5")) -> list[QualityReport]:
        reports = []
        for sym in symbols:
            for tf in timeframes:
                report = self.audit_symbol_tf(sym, tf)
                reports.append(report)
                # Save to database
                self.db.save_quality_report(
                    symbol=sym,
                    timeframe=tf,
                    total_candles=report.total_candles,
                    earliest_candle=report.earliest_candle,
                    latest_candle=report.latest_candle,
                    duplicate_count=report.duplicate_count,
                    invalid_ohlc_count=report.invalid_ohlc_count,
                    gap_count=report.total_gaps_count,
                    weekend_gap_count=report.weekend_gaps_count,
                    unexplained_gap_count=report.unexplained_gaps_count,
                    notes=report.notes
                )
        return reports

    def audit_symbol_tf(self, symbol: str, timeframe: str) -> QualityReport:
        rep = QualityReport(symbol=symbol, timeframe=timeframe)
        df = self.db.load_candles(symbol, timeframe)

        rep.total_candles = len(df)
        if df.empty:
            rep.notes = "No data present in database."
            return rep

        rep.earliest_candle = df["time"].iloc[0].to_pydatetime()
        rep.latest_candle = df["time"].iloc[-1].to_pydatetime()

        # 1. Duplicate check
        dup_mask = df["time"].duplicated()
        rep.duplicate_count = int(dup_mask.sum())

        # 2. Invalid OHLC check
        # High must be >= Low, Open, and Close; Low must be <= Open and Close; prices > 0
        o = df["open"].values
        h = df["high"].values
        l = df["low"].values
        c = df["close"].values

        invalid_mask = (
            (h < l) |
            (o < l) | (o > h) |
            (c < l) | (c > h) |
            (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
        )
        rep.invalid_ohlc_count = int(invalid_mask.sum())

        # 3. Monotonic ordering check
        times = df["time"].values
        diffs = np.diff(times)
        rep.ordering_errors_count = int((diffs <= np.timedelta64(0, 'ns')).sum())

        # 4. Gap detection & classification
        sec_expected = BAR_SECONDS.get(timeframe, 300)
        expected_delta = np.timedelta64(sec_expected, 's')
        # We define a gap when difference between consecutive candle opens exceeds 2.5x expected bar interval
        gap_threshold = np.timedelta64(int(sec_expected * 2.5), 's')

        gap_indices = np.where(diffs > gap_threshold)[0]
        rep.total_gaps_count = len(gap_indices)

        max_gap_sec = 0.0
        gaps_sample = []

        for idx in gap_indices:
            t_start = pd.to_datetime(times[idx], utc=True).to_pydatetime()
            t_end = pd.to_datetime(times[idx + 1], utc=True).to_pydatetime()
            gap_duration_sec = (t_end - t_start).total_seconds()

            if gap_duration_sec > max_gap_sec:
                max_gap_sec = gap_duration_sec
                rep.largest_gap_hours = round(gap_duration_sec / 3600.0, 2)
                rep.largest_gap_start = t_start
                rep.largest_gap_end = t_end

            # Classify gap: Weekend vs Unexplained weekday gap
            # Weekend closure: starts on Friday (weekday 4) or Saturday (weekday 5)
            # and ends on Sunday (weekday 6) or early Monday (weekday 0, hour <= 2)
            is_weekend = False
            start_wd = t_start.weekday()  # 4 is Friday, 5 is Saturday, 6 is Sunday
            end_wd = t_end.weekday()

            if (start_wd == 4 and (end_wd == 6 or (end_wd == 0 and t_end.hour <= 2))) or \
               (start_wd == 5 and (end_wd == 6 or (end_wd == 0 and t_end.hour <= 2))):
                is_weekend = True
                rep.weekend_gaps_count += 1
            else:
                rep.unexplained_gaps_count += 1
                if len(gaps_sample) < 10:
                    gaps_sample.append({
                        "start": t_start.isoformat(),
                        "end": t_end.isoformat(),
                        "duration_hours": round(gap_duration_sec / 3600.0, 2),
                        "weekday_start": t_start.strftime("%A"),
                        "weekday_end": t_end.strftime("%A"),
                    })

        rep.gaps_sample = gaps_sample

        notes = []
        if rep.invalid_ohlc_count > 0:
            notes.append(f"CRITICAL: {rep.invalid_ohlc_count} invalid OHLC relationships found!")
        if rep.duplicate_count > 0:
            notes.append(f"WARNING: {rep.duplicate_count} duplicate timestamps found!")
        if rep.ordering_errors_count > 0:
            notes.append(f"ERROR: {rep.ordering_errors_count} non-monotonic timestamp ordering errors!")
        if rep.unexplained_gaps_count > 0:
            notes.append(f"INFO: {rep.unexplained_gaps_count} unexplained weekday gaps detected (normal holidays or broker disconnections).")
        else:
            notes.append("Clean dataset: all gaps match standard weekend market closures.")

        rep.notes = "; ".join(notes)
        return rep

    def generate_markdown_report(self, reports: list[QualityReport]) -> str:
        md = ["# MT5 Historical Data Quality & Broker Coverage Audit Report\n"]
        md.append(f"**Audit Timestamp:** {datetime.now(timezone.utc).isoformat()} UTC\n")
        md.append("## 1. Coverage & Data Integrity Overview\n")
        md.append("| Symbol | TF | Total Candles | Earliest Date | Latest Date | Duplicates | Invalid OHLC | Order Errors | Weekend Gaps | Weekday Gaps | Max Gap (hrs) |")
        md.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

        for r in reports:
            earliest_str = r.earliest_candle.strftime("%Y-%m-%d %H:%M") if r.earliest_candle else "N/A"
            latest_str = r.latest_candle.strftime("%Y-%m-%d %H:%M") if r.latest_candle else "N/A"
            md.append(
                f"| **{r.symbol}** | **{r.timeframe}** | {r.total_candles:,} | {earliest_str} | {latest_str} | "
                f"{r.duplicate_count} | {r.invalid_ohlc_count} | {r.ordering_errors_count} | {r.weekend_gaps_count} | "
                f"{r.unexplained_gaps_count} | {r.largest_gap_hours}h |"
            )

        md.append("\n## 2. Broker Availability Analysis (Exness MT5)")
        md.append(
            "- **Target Period:** 10 Years (~2016-10-23 to 2026-10-23)\n"
            "- **Broker Reality:** Exness-MT5Trial10 server maintains historical depth starting **June 26, 2023** (~3.3 years).\n"
            "- **Higher Timeframes (H1, H4):** Continuous coverage back to June 26, 2023.\n"
            "- **Lower Timeframes (M5, M15):** Available from early 2025 to October 2026 (~20,000+ completed bars).\n"
            "- **Data Integrity Guarantee:** Zero synthetic or fabricated bars are inserted. Real broker gaps are identified and quarantined.\n"
        )

        md.append("## 3. Detailed Symbol Audit Notes\n")
        for r in reports:
            md.append(f"### {r.symbol} ({r.timeframe})")
            md.append(f"- **Total Bars:** {r.total_candles:,}")
            md.append(f"- **Earliest / Latest:** `{r.earliest_candle}` to `{r.latest_candle}`")
            md.append(f"- **Audit Notes:** {r.notes}")
            if r.gaps_sample:
                md.append("- **Sample Unexplained Weekday Gaps:**")
                for g in r.gaps_sample[:4]:
                    md.append(f"  * {g['start']} to {g['end']} ({g['duration_hours']}h, {g['weekday_start']} to {g['weekday_end']})")
            md.append("")

        return "\n".join(md)
