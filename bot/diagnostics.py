"""
Strategy Diagnostics Module for MT5 Multi-Mode Trading Engine.
Tracks real-time system metrics, signal generation funnel, veto reasons,
soft filter penalties, order lifecycle events, and mode-specific performance metrics.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    symbol: str
    mode: str
    pnl: float
    rr: float
    hold_seconds: float
    timestamp: float = field(default_factory=time.time)


class StrategyDiagnostics:
    """
    Central diagnostics engine for multi-mode trading.
    Thread-safe collector for strategy funnel statistics, veto tracking,
    and performance metrics.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.start_time: float = time.time()
            self.total_scans: int = 0
            self.scans_per_symbol: dict[str, int] = defaultdict(int)

            # Funnel tracking: Candidate opportunities
            self.candidates_total: int = 0
            self.candidates_per_symbol: dict[str, int] = defaultdict(int)
            self.candidates_by_direction: dict[str, int] = defaultdict(int)  # "BUY", "SELL"
            self.candidates_by_mode: dict[str, int] = defaultdict(int)

            # Step progression (Candidates passing each step)
            self.step_passes: dict[int, int] = defaultdict(int)  # 1: int, 2: int, 3: int, 4: int, 5: int (Final passed)

            # Veto tracking
            self.hard_vetoes: dict[str, int] = defaultdict(int)
            self.vetoes_by_mode: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            self.vetoes_by_symbol: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

            # Soft penalties applied
            self.soft_penalties: dict[str, int] = defaultdict(int)
            self.penalty_points: dict[str, int] = defaultdict(int)

            # Order execution tracking
            self.orders_submitted: int = 0
            self.orders_filled: int = 0
            self.orders_rejected: int = 0
            self.rejections_by_reason: dict[str, int] = defaultdict(int)

            # Signal timestamps for frequency / latency metrics
            self.signal_timestamps: list[float] = []

            # Trade performance tracking
            self.completed_trades: list[TradeRecord] = []

    def record_scan(self, symbol: str) -> None:
        with self._lock:
            self.total_scans += 1
            self.scans_per_symbol[symbol] += 1

    def record_candidate(self, symbol: str, direction: str, mode: str) -> None:
        with self._lock:
            self.candidates_total += 1
            self.candidates_per_symbol[symbol] += 1
            self.candidates_by_direction[direction.upper()] += 1
            self.candidates_by_mode[mode.upper()] += 1

    def record_step_pass(self, step_num: int) -> None:
        with self._lock:
            self.step_passes[step_num] += 1

    def record_veto(self, veto_type: str, mode: str = "INTRADAY", symbol: str = "") -> None:
        with self._lock:
            v_type = veto_type.upper().strip()
            self.hard_vetoes[v_type] += 1
            self.vetoes_by_mode[mode.upper().strip()][v_type] += 1
            if symbol:
                self.vetoes_by_symbol[symbol.upper().strip()][v_type] += 1

    def record_penalty(self, penalty_type: str, points: int = 0, mode: str = "INTRADAY", symbol: str = "") -> None:
        with self._lock:
            p_type = penalty_type.upper().strip()
            self.soft_penalties[p_type] += 1
            self.penalty_points[p_type] += abs(points)

    def record_signal(self) -> None:
        with self._lock:
            self.signal_timestamps.append(time.time())

    def record_order_submitted(self, symbol: str, mode: str) -> None:
        with self._lock:
            self.orders_submitted += 1

    def record_order_filled(self, symbol: str, mode: str) -> None:
        with self._lock:
            self.orders_filled += 1

    def record_order_rejected(self, symbol: str, mode: str, reason: str) -> None:
        with self._lock:
            self.orders_rejected += 1
            self.rejections_by_reason[reason] += 1

    def record_trade_closed(self, symbol: str, mode: str, pnl: float, rr: float, hold_seconds: float) -> None:
        with self._lock:
            self.completed_trades.append(
                TradeRecord(
                    symbol=symbol,
                    mode=mode.upper(),
                    pnl=pnl,
                    rr=rr,
                    hold_seconds=hold_seconds,
                )
            )

    def get_avg_time_between_signals_seconds(self) -> float | None:
        with self._lock:
            if len(self.signal_timestamps) < 2:
                return None
            intervals = [
                self.signal_timestamps[i] - self.signal_timestamps[i - 1]
                for i in range(1, len(self.signal_timestamps))
            ]
            return sum(intervals) / len(intervals)

    def get_mode_metrics(self, mode: str) -> dict[str, Any]:
        with self._lock:
            m = mode.upper().strip()
            trades = [t for t in self.completed_trades if t.mode == m]
            if not trades:
                return {
                    "trade_count": 0,
                    "win_rate": 0.0,
                    "profit_factor": 0.0,
                    "avg_hold_minutes": 0.0,
                    "avg_rr": 0.0,
                    "total_pnl": 0.0,
                }

            wins = [t for t in trades if t.pnl > 0]
            losses = [t for t in trades if t.pnl < 0]
            gross_profit = sum(t.pnl for t in wins)
            gross_loss = abs(sum(t.pnl for t in losses))

            win_rate = (len(wins) / len(trades)) * 100.0
            profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
            avg_hold_minutes = (sum(t.hold_seconds for t in trades) / len(trades)) / 60.0
            avg_rr = sum(t.rr for t in trades) / len(trades)
            total_pnl = sum(t.pnl for t in trades)

            return {
                "trade_count": len(trades),
                "win_rate": round(win_rate, 1),
                "profit_factor": round(profit_factor, 2),
                "avg_hold_minutes": round(avg_hold_minutes, 1),
                "avg_rr": round(avg_rr, 2),
                "total_pnl": round(total_pnl, 2),
            }

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            uptime_sec = max(1.0, time.time() - self.start_time)
            avg_signal_interval = self.get_avg_time_between_signals_seconds()

            # Step pass percentages relative to candidates evaluated
            step_pcts = {}
            if self.candidates_total > 0:
                for step in range(1, 6):
                    step_pcts[f"step_{step}_pct"] = round(
                        (self.step_passes[step] / self.candidates_total) * 100.0, 1
                    )

            return {
                "uptime_seconds": round(uptime_sec, 0),
                "total_scans": self.total_scans,
                "candidates_total": self.candidates_total,
                "candidates_by_direction": dict(self.candidates_by_direction),
                "candidates_by_mode": dict(self.candidates_by_mode),
                "step_passes": dict(self.step_passes),
                "step_percentages": step_pcts,
                "hard_vetoes": dict(self.hard_vetoes),
                "soft_penalties": dict(self.soft_penalties),
                "orders_submitted": self.orders_submitted,
                "orders_filled": self.orders_filled,
                "orders_rejected": self.orders_rejected,
                "avg_signal_interval_sec": round(avg_signal_interval, 1) if avg_signal_interval is not None else None,
                "mode_metrics": {
                    mode: self.get_mode_metrics(mode)
                    for mode in ("SCALPING", "INTRADAY", "DAY_TRADING")
                },
            }

    def format_summary_report(self) -> str:
        with self._lock:
            uptime_min = (time.time() - self.start_time) / 60.0
            lines = [
                "=" * 60,
                f"STRATEGY DIAGNOSTICS REPORT (Active {uptime_min:.1f} mins)",
                "=" * 60,
                f"Total Market Scans: {self.total_scans}",
                f"Candidate Setups Evaluated: {self.candidates_total} "
                f"(BUY: {self.candidates_by_direction.get('BUY', 0)}, SELL: {self.candidates_by_direction.get('SELL', 0)})",
            ]

            if self.candidates_total > 0:
                lines.append("\n[Scoring Funnel Progression]")
                for step in range(1, 5):
                    passed = self.step_passes.get(step, 0)
                    pct = (passed / self.candidates_total) * 100.0
                    lines.append(f"  Step {step}: {passed}/{self.candidates_total} ({pct:.1f}%)")
                step5_passed = self.step_passes.get(5, 0)
                step5_pct = (step5_passed / self.candidates_total) * 100.0
                lines.append(f"  Step 5 (Final Validated Signals): {step5_passed}/{self.candidates_total} ({step5_pct:.1f}%)")

            if self.hard_vetoes:
                lines.append("\n[Top Hard Veto Reasons (Why Trades Were Blocked)]")
                sorted_vetoes = sorted(self.hard_vetoes.items(), key=lambda x: x[1], reverse=True)
                for veto_name, count in sorted_vetoes[:6]:
                    lines.append(f"  - {veto_name}: {count} occurrences")

            if self.soft_penalties:
                lines.append("\n[Soft Filter Penalties Applied]")
                sorted_penalties = sorted(self.soft_penalties.items(), key=lambda x: x[1], reverse=True)
                for p_name, count in sorted_penalties[:5]:
                    pts = self.penalty_points.get(p_name, 0)
                    lines.append(f"  - {p_name}: {count} times (total -{pts} pts)")

            lines.append("\n[Execution Statistics]")
            lines.append(f"  Orders Submitted: {self.orders_submitted}")
            lines.append(f"  Orders Filled: {self.orders_filled}")
            lines.append(f"  Orders Rejected: {self.orders_rejected}")
            if self.rejections_by_reason:
                for reason, count in self.rejections_by_reason.items():
                    lines.append(f"    * {reason}: {count}")

            avg_int = self.get_avg_time_between_signals_seconds()
            if avg_int is not None:
                lines.append(f"  Avg Time Between Signals: {avg_int / 60.0:.1f} mins")
            else:
                lines.append("  Avg Time Between Signals: N/A (fewer than 2 signals)")

            lines.append("\n[Mode Performance Metrics]")
            for mode_name in ("SCALPING", "INTRADAY", "DAY_TRADING"):
                m = self.get_mode_metrics(mode_name)
                lines.append(
                    f"  {mode_name:12}: Trades={m['trade_count']:2d} | WinRate={m['win_rate']:5.1f}% | "
                    f"PF={m['profit_factor']:4.2f} | AvgHold={m['avg_hold_minutes']:4.1f}m | "
                    f"AvgRR={m['avg_rr']:4.2f} | PnL=${m['total_pnl']:6.2f}"
                )
            lines.append("=" * 60)
            return "\n".join(lines)


# Global singleton instance
DIAGNOSTICS = StrategyDiagnostics()
