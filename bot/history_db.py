import os
import sqlite3
import logging
from datetime import datetime, timezone
from contextlib import contextmanager
import pandas as pd

logger = logging.getLogger(__name__)

DB_PATH_DEFAULT = os.path.join("data", "history.db")

class HistoryDB:
    """
    Dedicated local historical market data database using SQLite with WAL mode.
    Handles candle storage, download runs, data quality audits, and symbol metadata.
    """
    def __init__(self, db_path: str = DB_PATH_DEFAULT):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode and normal synchronous for high performance and concurrency
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Historical Candles
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS historical_candles (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    time_utc INTEGER NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    tick_volume INTEGER NOT NULL,
                    spread REAL NOT NULL,
                    real_volume INTEGER DEFAULT 0,
                    PRIMARY KEY (symbol, timeframe, time_utc)
                );
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_candles_sym_tf_time 
                ON historical_candles(symbol, timeframe, time_utc);
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_candles_time 
                ON historical_candles(time_utc);
            """)

            # 2. Data Download Runs Log
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS data_download_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    requested_start TEXT NOT NULL,
                    requested_end TEXT NOT NULL,
                    actual_start TEXT,
                    actual_end TEXT,
                    candles_downloaded INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                );
            """)

            # 3. Data Quality & Audit Reports
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS data_quality_reports (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    total_candles INTEGER NOT NULL,
                    earliest_candle TEXT,
                    latest_candle TEXT,
                    duplicate_count INTEGER DEFAULT 0,
                    invalid_ohlc_count INTEGER DEFAULT 0,
                    gap_count INTEGER DEFAULT 0,
                    weekend_gap_count INTEGER DEFAULT 0,
                    unexplained_gap_count INTEGER DEFAULT 0,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );
            """)

            # 4. Symbol Metadata
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS symbol_metadata (
                    symbol TEXT PRIMARY KEY,
                    digits INTEGER,
                    point REAL,
                    contract_size REAL,
                    min_volume REAL,
                    max_volume REAL,
                    volume_step REAL,
                    currency_base TEXT,
                    currency_profit TEXT,
                    currency_margin TEXT,
                    updated_at TEXT NOT NULL
                );
            """)

            # 5. Discrepancy Log (Overlapping candle value disputes)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS candle_discrepancies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    time_utc INTEGER NOT NULL,
                    existing_open REAL,
                    existing_high REAL,
                    existing_low REAL,
                    existing_close REAL,
                    new_open REAL,
                    new_high REAL,
                    new_low REAL,
                    new_close REAL,
                    detected_at TEXT NOT NULL
                );
            """)

            # 6. Strategy Experiments
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS strategy_experiments (
                    experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_date TEXT,
                    end_date TEXT,
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

            # 7. Backtest Results
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS backtest_results (
                    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER,
                    symbol TEXT NOT NULL,
                    split_name TEXT NOT NULL,
                    trades_count INTEGER NOT NULL,
                    win_rate REAL NOT NULL,
                    net_profit REAL NOT NULL,
                    profit_factor REAL NOT NULL,
                    expectancy REAL NOT NULL,
                    max_drawdown REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES strategy_experiments(experiment_id)
                );
            """)

            # 8. Historical Setup Outcomes (Individual Simulated Trades)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS historical_setup_outcomes (
                    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    session TEXT NOT NULL,
                    trend_alignment TEXT NOT NULL,
                    has_mss INTEGER NOT NULL,
                    has_sweep INTEGER NOT NULL,
                    has_fvg INTEGER NOT NULL,
                    has_ob INTEGER NOT NULL,
                    score INTEGER NOT NULL,
                    entry_time_utc INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_points REAL NOT NULL,
                    tp_points REAL NOT NULL,
                    exit_time_utc INTEGER NOT NULL,
                    exit_price REAL NOT NULL,
                    exit_reason TEXT NOT NULL,
                    net_pnl_dollars REAL NOT NULL,
                    r_multiple REAL NOT NULL,
                    is_win INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_setup_cluster 
                ON historical_setup_outcomes(symbol, direction, regime, session, has_mss, has_sweep, has_fvg, has_ob);
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_setup_time 
                ON historical_setup_outcomes(entry_time_utc);
            """)

            # 9. Historical Setup Intelligence (Precomputed Cluster Aggregates)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS historical_setup_intelligence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    feature_key TEXT NOT NULL,
                    sample_size INTEGER NOT NULL,
                    win_rate REAL NOT NULL,
                    profit_factor REAL NOT NULL,
                    expectancy_dollars REAL NOT NULL,
                    avg_winner REAL NOT NULL,
                    avg_loser REAL NOT NULL,
                    max_drawdown_dollars REAL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    UNIQUE(symbol, direction, tier, feature_key)
                );
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_intel_key 
                ON historical_setup_intelligence(symbol, direction, tier, feature_key);
            """)

            conn.commit()

    def insert_candles(self, symbol: str, timeframe: str, candles: list[dict] | pd.DataFrame) -> tuple[int, int]:
        """
        Inserts or updates candles safely within a single transaction.
        Checks for discrepancies if overlapping data disagrees.
        Returns (inserted_count, updated_count).
        """
        if isinstance(candles, pd.DataFrame):
            if candles.empty:
                return 0, 0
            records = candles.to_dict(orient="records")
        else:
            records = candles

        if not records:
            return 0, 0

        inserted = 0
        updated = 0
        now_str = datetime.now(timezone.utc).isoformat()

        with self.get_connection() as conn:
            cursor = conn.cursor()
            for c in records:
                # Normalize time to epoch seconds integer
                t = c["time"]
                if isinstance(t, pd.Timestamp):
                    time_epoch = int(t.timestamp())
                elif isinstance(t, datetime):
                    time_epoch = int(t.timestamp())
                elif isinstance(t, (int, float)):
                    time_epoch = int(t)
                else:
                    time_epoch = int(pd.to_datetime(t, utc=True).timestamp())

                o = float(c["open"])
                h = float(c["high"])
                l = float(c["low"])
                cl = float(c["close"])
                tv = int(c.get("tick_volume", 0))
                sp = float(c.get("spread", 0))
                rv = int(c.get("real_volume", 0))

                # Check if candle already exists to detect discrepancies
                cursor.execute(
                    "SELECT open, high, low, close FROM historical_candles WHERE symbol = ? AND timeframe = ? AND time_utc = ?",
                    (symbol, timeframe, time_epoch)
                )
                existing = cursor.fetchone()

                if existing is None:
                    cursor.execute("""
                        INSERT INTO historical_candles 
                        (symbol, timeframe, time_utc, open, high, low, close, tick_volume, spread, real_volume)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (symbol, timeframe, time_epoch, o, h, l, cl, tv, sp, rv))
                    inserted += 1
                else:
                    # Check for price discrepancies
                    eo, eh, el, ec = existing["open"], existing["high"], existing["low"], existing["close"]
                    if abs(eo - o) > 1e-4 or abs(eh - h) > 1e-4 or abs(el - l) > 1e-4 or abs(ec - cl) > 1e-4:
                        cursor.execute("""
                            INSERT INTO candle_discrepancies 
                            (symbol, timeframe, time_utc, existing_open, existing_high, existing_low, existing_close,
                             new_open, new_high, new_low, new_close, detected_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (symbol, timeframe, time_epoch, eo, eh, el, ec, o, h, l, cl, now_str))
                        # Update with latest corrected broker values
                        cursor.execute("""
                            UPDATE historical_candles
                            SET open = ?, high = ?, low = ?, close = ?, tick_volume = ?, spread = ?, real_volume = ?
                            WHERE symbol = ? AND timeframe = ? AND time_utc = ?
                        """, (o, h, l, cl, tv, sp, rv, symbol, timeframe, time_epoch))
                        updated += 1

            conn.commit()

        return inserted, updated

    def get_latest_candle_time(self, symbol: str, timeframe: str) -> datetime | None:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT MAX(time_utc) AS max_t FROM historical_candles WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe)
            )
            row = cursor.fetchone()
            if row and row["max_t"] is not None:
                return datetime.fromtimestamp(row["max_t"], tz=timezone.utc)
            return None

    def get_earliest_candle_time(self, symbol: str, timeframe: str) -> datetime | None:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT MIN(time_utc) AS min_t FROM historical_candles WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe)
            )
            row = cursor.fetchone()
            if row and row["min_t"] is not None:
                return datetime.fromtimestamp(row["min_t"], tz=timezone.utc)
            return None

    def get_candle_count(self, symbol: str, timeframe: str) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) AS c FROM historical_candles WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe)
            )
            row = cursor.fetchone()
            return int(row["c"]) if row else 0

    def load_candles(
        self,
        symbol: str,
        timeframe: str,
        start_time: datetime | str | None = None,
        end_time: datetime | str | None = None,
        limit: int | None = None
    ) -> pd.DataFrame:
        """
        Loads candles as a Pandas DataFrame sorted chronologically.
        Time column is returned as UTC-aware pd.Timestamp.
        """
        query = "SELECT time_utc, open, high, low, close, tick_volume, spread, real_volume FROM historical_candles WHERE symbol = ? AND timeframe = ?"
        params = [symbol, timeframe]

        if start_time:
            if isinstance(start_time, str):
                s_epoch = int(pd.to_datetime(start_time, utc=True).timestamp())
            elif isinstance(start_time, datetime):
                s_epoch = int(start_time.timestamp())
            else:
                s_epoch = int(start_time)
            query += " AND time_utc >= ?"
            params.append(s_epoch)

        if end_time:
            if isinstance(end_time, str):
                e_epoch = int(pd.to_datetime(end_time, utc=True).timestamp())
            elif isinstance(end_time, datetime):
                e_epoch = int(end_time.timestamp())
            else:
                e_epoch = int(end_time)
            query += " AND time_utc <= ?"
            params.append(e_epoch)

        query += " ORDER BY time_utc ASC"

        if limit:
            query += " LIMIT ?"
            params.append(int(limit))

        with self.get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=params)

        if df.empty:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"])

        df["time"] = pd.to_datetime(df["time_utc"], unit="s", utc=True)
        df = df.drop(columns=["time_utc"])
        return df

    def save_download_run(
        self,
        symbol: str,
        timeframe: str,
        requested_start: datetime,
        requested_end: datetime,
        actual_start: datetime | None,
        actual_end: datetime | None,
        candles_downloaded: int,
        status: str,
        error_message: str | None = None
    ) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO data_download_runs
                (symbol, timeframe, requested_start, requested_end, actual_start, actual_end,
                 candles_downloaded, status, error_message, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                symbol,
                timeframe,
                requested_start.isoformat(),
                requested_end.isoformat(),
                actual_start.isoformat() if actual_start else None,
                actual_end.isoformat() if actual_end else None,
                candles_downloaded,
                status,
                error_message,
                datetime.now(timezone.utc).isoformat()
            ))
            conn.commit()
            return cursor.lastrowid

    def save_quality_report(
        self,
        symbol: str,
        timeframe: str,
        total_candles: int,
        earliest_candle: datetime | None,
        latest_candle: datetime | None,
        duplicate_count: int = 0,
        invalid_ohlc_count: int = 0,
        gap_count: int = 0,
        weekend_gap_count: int = 0,
        unexplained_gap_count: int = 0,
        notes: str | None = None
    ) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO data_quality_reports
                (symbol, timeframe, total_candles, earliest_candle, latest_candle,
                 duplicate_count, invalid_ohlc_count, gap_count, weekend_gap_count,
                 unexplained_gap_count, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                symbol,
                timeframe,
                total_candles,
                earliest_candle.isoformat() if earliest_candle else None,
                latest_candle.isoformat() if latest_candle else None,
                duplicate_count,
                invalid_ohlc_count,
                gap_count,
                weekend_gap_count,
                unexplained_gap_count,
                notes,
                datetime.now(timezone.utc).isoformat()
            ))
            conn.commit()
            return cursor.lastrowid

    def save_symbol_metadata(self, symbol: str, metadata: dict):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO symbol_metadata
                (symbol, digits, point, contract_size, min_volume, max_volume, volume_step,
                 currency_base, currency_profit, currency_margin, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    digits = excluded.digits,
                    point = excluded.point,
                    contract_size = excluded.contract_size,
                    min_volume = excluded.min_volume,
                    max_volume = excluded.max_volume,
                    volume_step = excluded.volume_step,
                    currency_base = excluded.currency_base,
                    currency_profit = excluded.currency_profit,
                    currency_margin = excluded.currency_margin,
                    updated_at = excluded.updated_at
            """, (
                symbol,
                metadata.get("digits"),
                metadata.get("point"),
                metadata.get("contract_size"),
                metadata.get("min_volume"),
                metadata.get("max_volume"),
                metadata.get("volume_step"),
                metadata.get("currency_base"),
                metadata.get("currency_profit"),
                metadata.get("currency_margin"),
                datetime.now(timezone.utc).isoformat()
            ))
            conn.commit()

    def get_symbol_metadata(self, symbol: str) -> dict | None:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM symbol_metadata WHERE symbol = ?", (symbol,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def save_setup_outcomes_batch(self, outcomes: list[dict]) -> int:
        """
        Inserts simulated historical setup outcomes atomically in a single transaction.
        """
        if not outcomes:
            return 0
        now_str = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for o in outcomes:
                cursor.execute("""
                    INSERT INTO historical_setup_outcomes (
                        symbol, direction, regime, session, trend_alignment,
                        has_mss, has_sweep, has_fvg, has_ob, score,
                        entry_time_utc, entry_price, sl_points, tp_points,
                        exit_time_utc, exit_price, exit_reason, net_pnl_dollars,
                        r_multiple, is_win, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    o["symbol"], o["direction"], o["regime"], o["session"], o["trend_alignment"],
                    int(o.get("has_mss", 0)), int(o.get("has_sweep", 0)), int(o.get("has_fvg", 0)), int(o.get("has_ob", 0)),
                    int(o.get("score", 0)), int(o["entry_time_utc"]), float(o["entry_price"]),
                    float(o["sl_points"]), float(o["tp_points"]), int(o["exit_time_utc"]),
                    float(o["exit_price"]), str(o["exit_reason"]), float(o["net_pnl_dollars"]),
                    float(o["r_multiple"]), int(o["is_win"]), now_str
                ))
            conn.commit()
            return len(outcomes)

    def save_setup_intelligence_batch(self, intel_rows: list[dict]) -> int:
        """
        Upserts precomputed intelligence clusters for sub-millisecond live queries.
        """
        if not intel_rows:
            return 0
        now_str = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for r in intel_rows:
                cursor.execute("""
                    INSERT INTO historical_setup_intelligence (
                        symbol, direction, tier, feature_key, sample_size,
                        win_rate, profit_factor, expectancy_dollars, avg_winner,
                        avg_loser, max_drawdown_dollars, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, direction, tier, feature_key) DO UPDATE SET
                        sample_size = excluded.sample_size,
                        win_rate = excluded.win_rate,
                        profit_factor = excluded.profit_factor,
                        expectancy_dollars = excluded.expectancy_dollars,
                        avg_winner = excluded.avg_winner,
                        avg_loser = excluded.avg_loser,
                        max_drawdown_dollars = excluded.max_drawdown_dollars,
                        updated_at = excluded.updated_at
                """, (
                    r["symbol"], r["direction"], r["tier"], r["feature_key"],
                    int(r["sample_size"]), float(r["win_rate"]), float(r["profit_factor"]),
                    float(r["expectancy_dollars"]), float(r["avg_winner"]), float(r["avg_loser"]),
                    float(r.get("max_drawdown_dollars", 0.0)), now_str
                ))
            conn.commit()
            return len(intel_rows)

    def get_setup_intelligence(self, symbol: str, direction: str, tier: str, feature_key: str) -> dict | None:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM historical_setup_intelligence 
                WHERE symbol = ? AND direction = ? AND tier = ? AND feature_key = ?
            """, (symbol, direction, tier, feature_key))
            row = cursor.fetchone()
            return dict(row) if row else None

    def load_all_setup_intelligence(self, symbol: str | None = None) -> list[dict]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if symbol:
                cursor.execute("SELECT * FROM historical_setup_intelligence WHERE symbol = ?", (symbol,))
            else:
                cursor.execute("SELECT * FROM historical_setup_intelligence")
            return [dict(row) for row in cursor.fetchall()]

    def query_setup_outcomes(
        self,
        symbol: str,
        direction: str | None = None,
        regime: str | None = None,
        session: str | None = None,
        min_time_utc: int | None = None,
        max_time_utc: int | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        clauses = ["symbol = ?"]
        params: list[object] = [symbol]
        if direction:
            clauses.append("direction = ?")
            params.append(direction)
        if regime:
            clauses.append("regime = ?")
            params.append(regime)
        if session:
            clauses.append("session = ?")
            params.append(session)
        if min_time_utc:
            clauses.append("entry_time_utc >= ?")
            params.append(min_time_utc)
        if max_time_utc:
            clauses.append("entry_time_utc <= ?")
            params.append(max_time_utc)

        sql = f"SELECT * FROM historical_setup_outcomes WHERE {' AND '.join(clauses)} ORDER BY entry_time_utc ASC"
        if limit:
            sql += f" LIMIT {int(limit)}"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            return [dict(row) for row in cursor.fetchall()]

