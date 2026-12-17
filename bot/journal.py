import os
import sqlite3
import logging
from datetime import datetime, timezone
from contextlib import contextmanager

class TradeJournal:
    """
    SQLite-backed Trade Journal:
    Persists trade executions, modifications, exits, and performance analytics.
    """
    def __init__(self, db_path: str = "data/trades.db"):
        self.db_path = db_path
        self._ensure_dir()
        self._init_db()

    def _ensure_dir(self):
        d = os.path.dirname(self.db_path)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket INTEGER UNIQUE,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    volume REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    entry_time TEXT NOT NULL,
                    sl REAL NOT NULL,
                    initial_sl REAL,
                    tp REAL NOT NULL,
                    exit_price REAL,
                    exit_time TEXT,
                    profit REAL,
                    close_reason TEXT,
                    hold_duration_sec INTEGER,
                    score INTEGER DEFAULT 0,
                    setup_notes TEXT,
                    mode TEXT DEFAULT 'DAY_TRADING'
                )
            """)
            conn.commit()
            # Migration check: Ensure 'mode' column exists on existing databases
            cols = [col[1] for col in conn.execute("PRAGMA table_info(trades)").fetchall()]
            if "initial_sl" not in cols:
                conn.execute("ALTER TABLE trades ADD COLUMN initial_sl REAL")
                conn.execute("UPDATE trades SET initial_sl = sl WHERE initial_sl IS NULL")
                conn.commit()
            if "mode" not in cols:
                try:
                    conn.execute("ALTER TABLE trades ADD COLUMN mode TEXT DEFAULT 'DAY_TRADING'")
                    conn.commit()
                except Exception:
                    pass

    def record_entry(
        self,
        ticket: int,
        symbol: str,
        action: str,
        volume: float,
        entry_price: float,
        sl: float,
        tp: float,
        score: int = 0,
        setup_notes: str = "",
        entry_time: datetime | None = None,
        mode: str = "DAY_TRADING",
    ):
        now_str = (entry_time or datetime.now(timezone.utc)).isoformat()
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO trades (
                        ticket, symbol, action, volume, entry_price, entry_time, sl, initial_sl, tp, score, setup_notes, mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (ticket, symbol, action, volume, entry_price, now_str, sl, sl, tp, score, setup_notes, mode))
                conn.commit()
            logging.info("TradeJournal: Recorded %s entry for %s #%s @ %.3f", mode, symbol, ticket, entry_price)
        except Exception as e:
            logging.error("TradeJournal: Failed to record entry #%s: %s", ticket, e)

    def record_exit(
        self,
        ticket: int,
        exit_price: float,
        profit: float,
        close_reason: str = "CLOSED",
        exit_time: datetime | None = None,
    ):
        now = exit_time or datetime.now(timezone.utc)
        now_str = now.isoformat()
        try:
            with self._get_connection() as conn:
                # Fetch trade details to calculate RR and notify diagnostics
                row = conn.execute("SELECT symbol, action, entry_price, initial_sl, sl, entry_time, mode FROM trades WHERE ticket = ?", (ticket,)).fetchone()
                duration_sec = 0
                trade_symbol = "UNKNOWN"
                trade_mode = "DAY_TRADING"
                rr = 1.0
                if row:
                    trade_symbol = row["symbol"] or "UNKNOWN"
                    trade_mode = row["mode"] or "DAY_TRADING"
                    if row["entry_time"]:
                        try:
                            entry_dt = datetime.fromisoformat(row["entry_time"])
                            duration_sec = int((now - entry_dt).total_seconds())
                        except Exception:
                            pass
                    try:
                        original_sl = row["initial_sl"] if row["initial_sl"] is not None else row["sl"]
                        sl_dist = abs(float(row["entry_price"]) - float(original_sl))
                        if sl_dist > 0:
                            actual_dist = (exit_price - float(row["entry_price"])) if row["action"] == "BUY" else (float(row["entry_price"]) - exit_price)
                            rr = round(actual_dist / sl_dist, 2)
                    except Exception:
                        pass

                conn.execute("""
                    UPDATE trades SET
                        exit_price = ?,
                        exit_time = ?,
                        profit = ?,
                        close_reason = ?,
                        hold_duration_sec = ?
                    WHERE ticket = ?
                """, (exit_price, now_str, profit, close_reason, duration_sec, ticket))
                conn.commit()

            try:
                from .diagnostics import DIAGNOSTICS
                DIAGNOSTICS.record_trade_closed(trade_symbol, trade_mode, profit, rr, duration_sec)
            except Exception:
                pass

            logging.info(
                "TradeJournal: Recorded exit for %s #%s @ %.3f | P/L: $%.2f | Reason: %s (Duration: %dm)",
                trade_symbol, ticket, exit_price, profit, close_reason, duration_sec // 60
            )
        except Exception as e:
            logging.error("TradeJournal: Failed to record exit #%s: %s", ticket, e)

    def update_sl(self, ticket: int, new_sl: float):
        try:
            with self._get_connection() as conn:
                conn.execute("UPDATE trades SET sl = ? WHERE ticket = ?", (new_sl, ticket))
                conn.commit()
        except Exception as e:
            logging.warning("TradeJournal: Failed to update SL for #%s: %s", ticket, e)

    def get_initial_sl(self, ticket: int) -> float | None:
        """Return the stop recorded at entry, unaffected by later stop management."""
        try:
            with self._get_connection() as conn:
                row = conn.execute(
                    "SELECT initial_sl, sl FROM trades WHERE ticket = ?", (ticket,)
                ).fetchone()
                if row is None:
                    return None
                value = row["initial_sl"] if row["initial_sl"] is not None else row["sl"]
                return float(value) if value is not None else None
        except Exception as e:
            logging.warning("TradeJournal: Failed to read initial SL for #%s: %s", ticket, e)
            return None

    def get_summary(self, mode: str | None = None) -> dict:
        try:
            with self._get_connection() as conn:
                if mode:
                    closed = conn.execute("SELECT * FROM trades WHERE exit_price IS NOT NULL AND UPPER(mode) = ?", (mode.upper().strip(),)).fetchall()
                else:
                    closed = conn.execute("SELECT * FROM trades WHERE exit_price IS NOT NULL").fetchall()
                total = len(closed)
                if total == 0:
                    return {"total_trades": 0, "win_rate": 0.0, "net_profit": 0.0, "profit_factor": 0.0}

                wins = [r for r in closed if (r["profit"] or 0) > 0]
                losses = [r for r in closed if (r["profit"] or 0) <= 0]
                gross_win = sum(r["profit"] for r in wins)
                gross_loss = abs(sum(r["profit"] for r in losses))
                net_p = gross_win - gross_loss
                pf = (gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)

                return {
                    "total_trades": total,
                    "wins": len(wins),
                    "losses": len(losses),
                    "win_rate": round(len(wins) / total * 100, 1),
                    "net_profit": round(net_p, 2),
                    "profit_factor": round(pf, 2),
                }
        except Exception as e:
            logging.warning("TradeJournal: Could not compute summary: %s", e)
            return {}
