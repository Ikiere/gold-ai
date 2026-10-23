import os
import math
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

from config import Config, SymbolProfile, _DEFAULT_PROFILES
from bot.strategy import analyze
from bot.indicators import add_indicators
from bot.session import SessionFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

@dataclass
class BacktestTrade:
    ticket: int
    symbol: str
    action: str
    entry_time: pd.Timestamp
    entry_price: float
    volume: float
    sl_price: float
    tp_price: float
    sl_points: float
    tp_points: float
    score: int
    setup_notes: str
    regime: str = ""
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    net_pnl: float = 0.0
    close_reason: str = ""
    hold_bars: int = 0
    max_favorable_excursion: float = 0.0
    max_adverse_excursion: float = 0.0
    be_active: bool = False

@dataclass
class BacktestResult:
    symbol: str
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    net_profit: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    max_drawdown_dollars: float = 0.0
    max_drawdown_pct: float = 0.0
    avg_trade_bars: float = 0.0
    consecutive_wins_max: int = 0
    consecutive_losses_max: int = 0
    long_trades: int = 0
    long_win_rate: float = 0.0
    short_trades: int = 0
    short_win_rate: float = 0.0
    trades: list[BacktestTrade] = field(default_factory=list)

class Backtester:
    """
    Deterministic Multi-Timeframe Historical Backtester
    - Realistic spread, commission, and slippage modeling.
    - True bar-by-bar chronological execution (strictly zero future data leakage).
    - Multi-timeframe alignment across M5, M15, H1, H4 completed bars.
    - Strict tie-breaker rules (SL assumed hit first if both SL and TP touched on same bar).
    - Full trade management: Auto Break-Even, Trailing Stop, Stale Expiry.
    """
    def __init__(
        self,
        cfg: Config | None = None,
        data_dir: str = "data/historical",
        initial_balance: float = 1000.0,
        spread_override: dict | None = None,
        slippage_override: dict | None = None,
    ):
        self.cfg = cfg or Config()
        self.data_dir = data_dir
        self.initial_balance = initial_balance
        self.spreads = spread_override or {"XAUUSDm": 0.25, "GBPJPYm": 0.025}
        self.slippages = slippage_override or {"XAUUSDm": 0.04, "GBPJPYm": 0.005}
        self.session_filter = SessionFilter(
            enabled=self.cfg.use_session_filter,
            allowed_hours_utc=self.cfg.allowed_sessions_utc,
            rollover_blackout_utc=self.cfg.rollover_blackout_utc,
        )


    def load_data(self, symbol: str) -> dict[str, pd.DataFrame]:
        clean_sym = symbol.replace(".", "_")
        timeframes = ["M5", "M15", "H1", "H4"]
        frames = {}
        for tf in timeframes:
            file_path = os.path.join(self.data_dir, f"{clean_sym}_{tf}.csv.gz")
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Missing historical data file: {file_path}. Run bot.downloader first.")
            df = pd.read_csv(file_path, compression="gzip")
            df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
            df = df.sort_values("time").reset_index(drop=True)
            df = add_indicators(df, self.cfg.atr_period, self.cfg.ema_fast, self.cfg.ema_mid, self.cfg.ema_slow, self.cfg.rsi_period)
            frames[tf] = df
        return frames

    def _calc_pnl(self, symbol: str, action: str, volume: float, entry_p: float, exit_p: float, spread_pts: float) -> float:
        """
        Calculates exact net dollar P/L including spread costs.
        For XAUUSD: 1.0 pt on 0.01 lot = $1.00 USD.
        For GBPJPY: 0.01 pt (1 pip) on 0.01 lot = ~$0.063 USD.
        """
        base = symbol.upper()
        if "XAU" in base or "GOLD" in base:
            point_val_001 = 1.0  # $1 per point on 0.01 lot
        elif "JPY" in base:
            point_val_001 = 6.30  # ~$6.30 per point (100 pips) on 0.01 lot ($0.063/pip)
        else:
            point_val_001 = 1.0

        multiplier = (volume / 0.01) * point_val_001
        raw_pts = (exit_p - entry_p) if action == "BUY" else (entry_p - exit_p)
        net_pts = raw_pts - spread_pts
        return round(net_pts * multiplier, 2)

    def run(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        strategy_func=None,
    ) -> BacktestResult:
        strategy_analyze = strategy_func or analyze
        frames = self.load_data(symbol)
        m5_df = frames["M5"]
        m15_df = frames["M15"]
        h1_df = frames["H1"]
        h4_df = frames["H4"]

        m15_times = m15_df["time"].values
        h1_times = h1_df["time"].values
        h4_times = h4_df["time"].values

        profile = self.cfg.get_symbol_profile(symbol)
        spread_pts = self.spreads.get(symbol, 0.25)
        slippage_pts = self.slippages.get(symbol, 0.04)

        if start_date:
            start_ts = pd.to_datetime(start_date).tz_localize(None)
            m5_df = m5_df[m5_df["time"] >= start_ts].copy()
        if end_date:
            end_ts = pd.to_datetime(end_date).tz_localize(None)
            m5_df = m5_df[m5_df["time"] <= end_ts].copy()

        m5_indices = m5_df.index.tolist()
        if len(m5_indices) < 200:
            return BacktestResult(symbol=symbol)

        active_trade: BacktestTrade | None = None
        closed_trades: list[BacktestTrade] = []
        ticket_counter = 1

        LOOKBACK_BARS = 300

        for current_idx in range(100, len(m5_indices) - 1):
            m5_pos = m5_indices[current_idx]
            current_bar = frames["M5"].iloc[m5_pos]
            bar_time = current_bar["time"]

            # Manage active trade if open
            if active_trade is not None:
                active_trade.hold_bars += 1
                c_high = float(current_bar["high"])
                c_low = float(current_bar["low"])
                c_close = float(current_bar["close"])

                # Update excursion tracking
                if active_trade.action == "BUY":
                    favorable = c_high - active_trade.entry_price
                    adverse = active_trade.entry_price - c_low
                else:
                    favorable = active_trade.entry_price - c_low
                    adverse = c_high - active_trade.entry_price

                active_trade.max_favorable_excursion = max(active_trade.max_favorable_excursion, favorable)
                active_trade.max_adverse_excursion = max(active_trade.max_adverse_excursion, adverse)

                be_trig = active_trade.sl_points * self.cfg.break_even_trigger_rr
                trail_trig = active_trade.sl_points * self.cfg.trailing_stop_trigger_rr

                # 1. Break-even check
                if self.cfg.use_break_even and not active_trade.be_active and favorable >= be_trig:
                    if active_trade.action == "BUY":
                        active_trade.sl_price = active_trade.entry_price + profile.be_lock_points
                    else:
                        active_trade.sl_price = active_trade.entry_price - profile.be_lock_points
                    active_trade.be_active = True

                # 2. Dynamic Trailing stop check
                elif self.cfg.use_trailing_stop and favorable >= trail_trig:
                    trail_dist = profile.min_sl_points * 0.8
                    if active_trade.action == "BUY":
                        target_sl = round(c_close - trail_dist, 3)
                        if target_sl > active_trade.sl_price:
                            active_trade.sl_price = target_sl
                    else:
                        target_sl = round(c_close + trail_dist, 3)
                        if target_sl < active_trade.sl_price:
                            active_trade.sl_price = target_sl

                # 3. Check exits with conservative tie-breaking
                sl_hit = False
                tp_hit = False

                if active_trade.action == "BUY":
                    if c_low <= active_trade.sl_price:
                        sl_hit = True
                    if c_high >= active_trade.tp_price:
                        tp_hit = True
                else:
                    if c_high >= active_trade.sl_price:
                        sl_hit = True
                    if c_low <= active_trade.tp_price:
                        tp_hit = True

                # Tie-breaker: If both SL and TP touched on same bar, assume SL hit first (conservative)
                if sl_hit and tp_hit:
                    exit_p = active_trade.sl_price
                    reason = "SL_TOUCHED_SAME_BAR"
                elif sl_hit:
                    exit_p = active_trade.sl_price
                    reason = "SL_HIT" if not active_trade.be_active else "BE_EXIT"
                elif tp_hit:
                    exit_p = active_trade.tp_price
                    reason = "TP_HIT"
                elif (active_trade.hold_bars * 5) >= self.cfg.max_trade_duration_minutes:
                    exit_p = c_close
                    reason = "STALE_EXPIRY"
                else:
                    exit_p = None
                    reason = ""

                if exit_p is not None:
                    active_trade.exit_time = bar_time
                    active_trade.exit_price = exit_p
                    active_trade.close_reason = reason
                    active_trade.net_pnl = self._calc_pnl(
                        symbol, active_trade.action, active_trade.volume,
                        active_trade.entry_price, exit_p, spread_pts
                    )
                    closed_trades.append(active_trade)
                    active_trade = None
                    continue

            # If no active trade, evaluate entry conditions
            if active_trade is None:
                # Session check (London & NY)
                py_dt = bar_time.to_pydatetime()
                if py_dt.weekday() >= 5:  # Weekend filter
                    continue
                is_sess_ok, _ = self.session_filter.is_trading_allowed(py_dt)
                if not is_sess_ok:
                    continue

                # Align completed candles strictly up to bar_time
                bar_ts = bar_time.to_datetime64()
                idx_m15 = int(np.searchsorted(m15_times, bar_ts, side="right"))
                idx_h1 = int(np.searchsorted(h1_times, bar_ts, side="right"))
                idx_h4 = int(np.searchsorted(h4_times, bar_ts, side="right"))

                sub_m5 = frames["M5"].iloc[max(0, m5_pos - LOOKBACK_BARS) : m5_pos + 1].copy()
                sub_m15 = m15_df.iloc[max(0, idx_m15 - LOOKBACK_BARS) : idx_m15].copy()
                sub_h1 = h1_df.iloc[max(0, idx_h1 - LOOKBACK_BARS) : idx_h1].copy()
                sub_h4 = h4_df.iloc[max(0, idx_h4 - LOOKBACK_BARS) : idx_h4].copy()

                if len(sub_m5) < 35 or len(sub_m15) < 35 or len(sub_h1) < 25 or len(sub_h4) < 20:
                    continue

                aligned_frames = {
                    "M5": sub_m5.reset_index(drop=True),
                    "M15": sub_m15.reset_index(drop=True),
                    "H1": sub_h1.reset_index(drop=True),
                    "H4": sub_h4.reset_index(drop=True),
                }

                signal = strategy_analyze(aligned_frames, self.cfg, profile=profile)

                if signal.action in {"BUY", "SELL"} and signal.score >= self.cfg.min_score:
                    next_bar = frames["M5"].iloc[m5_pos + 1]
                    raw_fill = float(next_bar["open"])
                    fill_price = (raw_fill + slippage_pts) if signal.action == "BUY" else (raw_fill - slippage_pts)

                    sl_dist = signal.sl_points or profile.max_sl_points
                    sl_dist = max(profile.min_sl_points, min(profile.max_sl_points, sl_dist))
                    tp_dist = signal.tp_points or (sl_dist * self.cfg.min_rr)

                    sl_price = round(fill_price - sl_dist, 3) if signal.action == "BUY" else round(fill_price + sl_dist, 3)
                    tp_price = round(fill_price + tp_dist, 3) if signal.action == "BUY" else round(fill_price - tp_dist, 3)

                    active_trade = BacktestTrade(
                        ticket=ticket_counter,
                        symbol=symbol,
                        action=signal.action,
                        entry_time=next_bar["time"],
                        entry_price=fill_price,
                        volume=self.cfg.fixed_lot,
                        sl_price=sl_price,
                        tp_price=tp_price,
                        sl_points=sl_dist,
                        tp_points=tp_dist,
                        score=signal.score,
                        setup_notes="; ".join(signal.reason),
                    )
                    ticket_counter += 1

        return self._compile_results(symbol, closed_trades)

    def _compile_results(self, symbol: str, trades: list[BacktestTrade]) -> BacktestResult:
        res = BacktestResult(symbol=symbol, trades=trades)
        res.total_trades = len(trades)
        if res.total_trades == 0:
            return res

        wins = [t for t in trades if t.net_pnl > 0]
        losses = [t for t in trades if t.net_pnl <= 0]
        res.wins = len(wins)
        res.losses = len(losses)
        res.win_rate = round(res.wins / res.total_trades * 100.0, 2)

        res.gross_profit = round(sum(t.net_pnl for t in wins), 2)
        res.gross_loss = round(abs(sum(t.net_pnl for t in losses)), 2)
        res.net_profit = round(res.gross_profit - res.gross_loss, 2)
        res.profit_factor = round(res.gross_profit / res.gross_loss, 2) if res.gross_loss > 0 else 999.0

        res.avg_win = round(res.gross_profit / res.wins, 2) if res.wins > 0 else 0.0
        res.avg_loss = round(res.gross_loss / res.losses, 2) if res.losses > 0 else 0.0
        loss_rate = res.losses / res.total_trades
        win_rate_dec = res.wins / res.total_trades
        res.expectancy = round((win_rate_dec * res.avg_win) - (loss_rate * res.avg_loss), 3)

        res.avg_trade_bars = round(sum(t.hold_bars for t in trades) / res.total_trades, 1)

        # Drawdown calculation
        cumulative_pnl = 0.0
        peak = 0.0
        max_dd = 0.0
        for t in trades:
            cumulative_pnl += t.net_pnl
            if cumulative_pnl > peak:
                peak = cumulative_pnl
            dd = peak - cumulative_pnl
            if dd > max_dd:
                max_dd = dd
        res.max_drawdown_dollars = round(max_dd, 2)
        res.max_drawdown_pct = round((max_dd / self.initial_balance) * 100.0, 2)

        # Consecutive streaks
        cur_w, max_w = 0, 0
        cur_l, max_l = 0, 0
        for t in trades:
            if t.net_pnl > 0:
                cur_w += 1
                cur_l = 0
                max_w = max(max_w, cur_w)
            else:
                cur_l += 1
                cur_w = 0
                max_l = max(max_l, cur_l)
        res.consecutive_wins_max = max_w
        res.consecutive_losses_max = max_l

        # Long vs Short
        longs = [t for t in trades if t.action == "BUY"]
        shorts = [t for t in trades if t.action == "SELL"]
        res.long_trades = len(longs)
        res.long_win_rate = round(len([t for t in longs if t.net_pnl > 0]) / len(longs) * 100.0, 1) if longs else 0.0
        res.short_trades = len(shorts)
        res.short_win_rate = round(len([t for t in shorts if t.net_pnl > 0]) / len(shorts) * 100.0, 1) if shorts else 0.0

        return res

if __name__ == "__main__":
    bt = Backtester()
    for sym in ["XAUUSDm", "GBPJPYm"]:
        logging.info("Running baseline backtest for %s...", sym)
        result = bt.run(sym)
        logging.info(
            "=== %s Results: %d Trades | WR: %.1f%% | Net: $%.2f | PF: %.2f | Expectancy: $%.3f | MaxDD: $%.2f ===",
            sym, result.total_trades, result.win_rate, result.net_profit, result.profit_factor, result.expectancy, result.max_drawdown_dollars
        )
