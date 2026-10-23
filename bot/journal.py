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
                    tp REAL NOT NULL,
                    exit_price REAL,
                    exit_time TEXT,
                    profit REAL,
                    close_reason TEXT,
                    hold_duration_sec INTEGER,
                    score INTEGER DEFAULT 0,
                    setup_notes TEXT
                )
            """)
            conn.commit()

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
    ):
        now_str = (entry_time or datetime.now(timezone.utc)).isoformat()
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO trades (
                        ticket, symbol, action, volume, entry_price, entry_time, sl, tp, score, setup_notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (ticket, symbol, action, volume, entry_price, now_str, sl, tp, score, setup_notes))
                conn.commit()
            logging.info("TradeJournal: Recorded entry for %s #%s @ %.3f", symbol, ticket, entry_price)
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
                # Find entry_time to compute duration
                row = conn.execute("SELECT entry_time FROM trades WHERE ticket = ?", (ticket,)).fetchone()
                duration_sec = 0
                if row and row["entry_time"]:
                    try:
                        entry_dt = datetime.fromisoformat(row["entry_time"])
                        duration_sec = int((now - entry_dt).total_seconds())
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
            logging.info(
                "TradeJournal: Recorded exit for #%s @ %.3f | P/L: $%.2f | Reason: %s (Duration: %dm)",
                ticket, exit_price, profit, close_reason, duration_sec // 60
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

    def get_summary(self) -> dict:
        try:
            with self._get_connection() as conn:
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
