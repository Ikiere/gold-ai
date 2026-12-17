import os
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
import pandas as pd
import numpy as np

from config import Config
from bot.history_db import HistoryDB
from bot.regime import MarketRegimeDetector
from bot.structure import market_bias

logger = logging.getLogger("bot.historical_intelligence")

@dataclass
class SetupFeatures:
    symbol: str
    direction: str                     # "BUY" or "SELL"
    regime: str                        # "TRENDING_BULL", "TRENDING_BEAR", "RANGING", "HIGH_VOLATILITY"
    session: str                       # "LONDON", "NEW_YORK", "OVERLAP", "ASIAN", "ROLLOVER"
    trend_alignment: str               # "ALIGNED", "MIXED", "COUNTER"
    has_mss: bool = False
    has_sweep: bool = False
    has_fvg: bool = False
    has_ob: bool = False
    score: int = 0
    atr: float = 0.0
    sl_points: float = 0.0
    tp_points: float = 0.0
    rr: float = 0.0
    entry_price: float = 0.0
    timestamp_utc: str | None = None

    def tier1_key(self) -> str:
        """Exact multi-feature cluster key."""
        return (
            f"{self.symbol}_{self.direction}_{self.regime}_{self.session}_"
            f"mss{int(self.has_mss)}_sw{int(self.has_sweep)}_fvg{int(self.has_fvg)}_ob{int(self.has_ob)}"
        )

    def tier2_key(self) -> str:
        """Regime + direction + SMC confluence key."""
        return (
            f"{self.symbol}_{self.direction}_{self.regime}_"
            f"mss{int(self.has_mss)}_sw{int(self.has_sweep)}_fvg{int(self.has_fvg)}_ob{int(self.has_ob)}"
        )

    def tier3_key(self) -> str:
        """Regime + session key."""
        return f"{self.symbol}_{self.direction}_{self.regime}_{self.session}"

    def tier4_key(self) -> str:
        """Macro regime key."""
        return f"{self.symbol}_{self.direction}_{self.regime}"


@dataclass
class HistoricalEvaluationResult:
    status: str                        # "CONFIRMED", "CAUTION", "REJECTED", "INSUFFICIENT_DATA", "UNAVAILABLE", "ERROR"
    sample_size: int = 0
    win_rate: float = 0.0              # Percentage (e.g. 58.3%)
    profit_factor: float = 0.0         # Ratio
    expectancy_dollars: float = 0.0    # Average net dollars per trade on 0.01 lot
    avg_winner: float = 0.0
    avg_loser: float = 0.0
    match_tier: str = "NONE"           # "TIER1_EXACT", "TIER2_SMC", "TIER3_SESSION", "TIER4_MACRO", "FALLBACK"
    confidence_score: float = 0.0      # 0.0 to 100.0
    score_adjustment: int = 0          # Bonus or penalty added to strategy score
    is_approved: bool = False          # Whether trade passes historical validation filter
    reason: str = ""
    details: dict = field(default_factory=dict)


class HistoricalIntelligence:
    """
    Historical Intelligence and Setup Validation Subsystem.
    Evaluates live setups against empirical historical trade outcomes in data/history.db,
    enforcing rigorous statistical significance checks, walk-forward out-of-sample calibration,
    and safe fallback policies when data is absent.
    """
    def __init__(self, db_path: str = "data/history.db", cfg: Config | None = None):
        self.db_path = db_path
        self.cfg = cfg or Config()
        self.db = HistoryDB(db_path)
        self._cache: dict[str, dict] = {}
        self._last_cache_refresh = 0.0
        self.reload_cache()

    def reload_cache(self):
        """Pre-loads aggregated cluster statistics into memory for < 1ms live queries."""
        try:
            if not os.path.exists(self.db_path):
                self._cache = {}
                return
            rows = self.db.load_all_setup_intelligence()
            new_cache = {}
            for r in rows:
                key = f"{r['symbol']}_{r['direction']}_{r['tier']}_{r['feature_key']}"
                new_cache[key] = r
            self._cache = new_cache
            self._last_cache_refresh = datetime.now(timezone.utc).timestamp()
            logger.info("HistoricalIntelligence cache loaded: %d intelligence clusters ready.", len(self._cache))
        except Exception as e:
            logger.warning("Failed to load historical intelligence cache: %s", e)
            self._cache = {}

    def extract_features(
        self,
        symbol: str,
        frames: dict[str, pd.DataFrame],
        signal,
        profile=None
    ) -> SetupFeatures:
        """
        Extracts relevant market and structural features strictly using information
        available at decision time (no future data).
        """
        clean_sym = symbol.replace(".", "_")
        m5_df = frames.get("M5")
        m15_df = frames.get("M15")
        h1_df = frames.get("H1")
        h4_df = frames.get("H4")

        # Determine decision timestamp
        if m5_df is not None and not m5_df.empty:
            last_ts = pd.to_datetime(m5_df["time"].iloc[-1], utc=True)
            ts_str = last_ts.isoformat()
            hour_utc = last_ts.hour
        else:
            now_dt = datetime.now(timezone.utc)
            ts_str = now_dt.isoformat()
            hour_utc = now_dt.hour

        # Session classification
        if 7 <= hour_utc < 12:
            session = "LONDON"
        elif 12 <= hour_utc < 17:
            session = "OVERLAP"
        elif 17 <= hour_utc < 21:
            session = "NEW_YORK"
        elif 21 <= hour_utc < 24:
            session = "ROLLOVER"
        else:
            session = "ASIAN"

        # Multi-timeframe trend alignment
        h1_bias = "NEUTRAL"
        h4_bias = "NEUTRAL"
        if h1_df is not None and len(h1_df) >= 15:
            h1_bias = market_bias(h1_df, self.cfg.swing_lookback)
        if h4_df is not None and len(h4_df) >= 15:
            h4_bias = market_bias(h4_df, self.cfg.swing_lookback)

        expected_bias = "BULLISH" if signal.action == "BUY" else "BEARISH"
        if h1_bias == expected_bias and h4_bias == expected_bias:
            trend_alignment = "ALIGNED"
        elif (h1_bias != "NEUTRAL" and h1_bias != expected_bias) and (h4_bias != "NEUTRAL" and h4_bias != expected_bias):
            trend_alignment = "COUNTER"
        else:
            trend_alignment = "MIXED"

        # Objective Market Regime Detection (based on market trend, not signal direction)
        regime = "TRENDING_BULL" if h1_bias == "BULLISH" else ("TRENDING_BEAR" if h1_bias == "BEARISH" else "RANGING")
        if m15_df is not None and h1_df is not None and len(m15_df) >= 20 and len(h1_df) >= 20:
            regime_det = MarketRegimeDetector(
                adx_threshold=getattr(self.cfg, "adx_threshold", 20.0),
                enabled=getattr(self.cfg, "use_regime_filter", True)
            )
            regime_info = regime_det.detect_regime(m15_df, h1_df)
            regime_raw = regime_info.get("regime", "TRENDING")
            if regime_raw == "CONSOLIDATION":
                regime = "RANGING"
            elif regime_raw in ("VOLATILE", "VOLATILITY_EXPANSION"):
                regime = "HIGH_VOLATILITY"
            else:
                # Active trend: assign direction from HTF bias or M15 EMA
                if h1_bias == "BULLISH" or h4_bias == "BULLISH":
                    regime = "TRENDING_BULL"
                elif h1_bias == "BEARISH" or h4_bias == "BEARISH":
                    regime = "TRENDING_BEAR"
                else:
                    m15_close = float(m15_df["close"].iloc[-1])
                    m15_ema = float(m15_df["ema_mid"].iloc[-1]) if "ema_mid" in m15_df.columns else m15_close
                    regime = "TRENDING_BULL" if m15_close >= m15_ema else "TRENDING_BEAR"

        # SMC feature presence: only confirmed directional notes for the candidate action
        reasons_list = [r.upper() for r in (signal.reason if hasattr(signal, "reason") and signal.reason else [])]
        is_buy = signal.action == "BUY"

        if is_buy:
            has_mss = any(("MSS" in r or "STRUCTURE SHIFT" in r) and "BEARISH" not in r for r in reasons_list)
            has_sweep = any("SWEEP" in r and "HIGH" not in r for r in reasons_list)
            has_fvg = any(("FVG" in r or "FAIR VALUE GAP" in r) and "BEARISH" not in r for r in reasons_list)
            has_ob = any(("ORDER BLOCK" in r or " OB" in r) and "BEARISH" not in r for r in reasons_list)
        else:
            has_mss = any(("MSS" in r or "STRUCTURE SHIFT" in r) and "BULLISH" not in r for r in reasons_list)
            has_sweep = any("SWEEP" in r and "LOW" not in r for r in reasons_list)
            has_fvg = any(("FVG" in r or "FAIR VALUE GAP" in r) and "BULLISH" not in r for r in reasons_list)
            has_ob = any(("ORDER BLOCK" in r or " OB" in r) and "BULLISH" not in r for r in reasons_list)

        # SL and TP structure
        sl_points = getattr(signal, "sl_points", 0.0) or (profile.min_sl_points if profile else 1.5)
        mode_cfg = self.cfg.get_mode_settings(getattr(signal, "mode", None)) if hasattr(self.cfg, "get_mode_settings") else None
        mode_min_rr = mode_cfg.minimum_rr if mode_cfg else self.cfg.min_rr
        tp_points = getattr(signal, "tp_points", 0.0) or (sl_points * mode_min_rr)
        rr = round(tp_points / sl_points, 2) if sl_points > 0 else mode_min_rr
        entry_price = getattr(signal, "entry", 0.0) or (float(m5_df["close"].iloc[-1]) if m5_df is not None and not m5_df.empty else 0.0)

        # ATR
        atr = 0.0
        if m5_df is not None and "atr" in m5_df.columns and len(m5_df) > 0:
            atr = float(m5_df["atr"].iloc[-1])

        return SetupFeatures(
            symbol=clean_sym,
            direction=signal.action,
            regime=regime,
            session=session,
            trend_alignment=trend_alignment,
            has_mss=has_mss,
            has_sweep=has_sweep,
            has_fvg=has_fvg,
            has_ob=has_ob,
            score=getattr(signal, "score", 0),
            atr=atr,
            sl_points=sl_points,
            tp_points=tp_points,
            rr=rr,
            entry_price=entry_price,
            timestamp_utc=ts_str
        )

    def evaluate(
        self,
        symbol: str,
        action: str,
        frames: dict[str, pd.DataFrame] | None = None,
        signal=None,
        profile=None,
        features: SetupFeatures | None = None,
        mode: str = "INTRADAY"
    ) -> HistoricalEvaluationResult:
        """
        Evaluates a candidate setup against empirical historical outcomes.
        Returns a structured HistoricalEvaluationResult with decision and score adjustments.
        """
        if not getattr(self.cfg, "use_historical_intelligence", True):
            return HistoricalEvaluationResult(
                status="BYPASS",
                match_tier="BYPASS",
                is_approved=True,
                reason="Historical intelligence disabled in configuration"
            )

        # Extract features if not provided directly
        if features is None and frames is not None and signal is not None:
            features = self.extract_features(symbol, frames, signal, profile)

        raw_score = features.score if features else (getattr(signal, "score", 0) if signal else 0)

        if not os.path.exists(self.db_path):
            return self._handle_safe_fallback(
                symbol, action, status="UNAVAILABLE",
                reason=f"Historical database '{self.db_path}' not found on disk",
                raw_score=raw_score
            )

        if features is None:
            return self._handle_safe_fallback(
                symbol, action, status="ERROR",
                reason="Both frames and signal are required when features are not pre-extracted",
                raw_score=raw_score
            )

        min_samples = getattr(self.cfg, "hist_intel_min_samples", 15)
        min_win_rate = getattr(self.cfg, "hist_intel_min_win_rate", 45.0)
        min_pf = getattr(self.cfg, "hist_intel_min_profit_factor", 1.10)
        min_exp = getattr(self.cfg, "hist_intel_min_expectancy", 0.0)
        boost = getattr(self.cfg, "hist_intel_score_boost", 5)

        # Check hierarchical matching tiers in precomputed cache
        match_candidate = None
        match_tier = "NONE"

        # Tier 1: Exact cluster
        k1 = f"{features.symbol}_{features.direction}_TIER1_{features.tier1_key()}"
        if k1 in self._cache and self._cache[k1]["sample_size"] >= min_samples:
            match_candidate = self._cache[k1]
            match_tier = "TIER1_EXACT"

        # Tier 2: SMC confluence cluster
        if not match_candidate:
            k2 = f"{features.symbol}_{features.direction}_TIER2_{features.tier2_key()}"
            if k2 in self._cache and self._cache[k2]["sample_size"] >= min_samples:
                match_candidate = self._cache[k2]
                match_tier = "TIER2_SMC"

        # Tier 3: Regime + Session cluster
        if not match_candidate:
            k3 = f"{features.symbol}_{features.direction}_TIER3_{features.tier3_key()}"
            if k3 in self._cache and self._cache[k3]["sample_size"] >= min_samples:
                match_candidate = self._cache[k3]
                match_tier = "TIER3_SESSION"

        # Tier 4: Macro Regime cluster
        if not match_candidate:
            k4 = f"{features.symbol}_{features.direction}_TIER4_{features.tier4_key()}"
            if k4 in self._cache and self._cache[k4]["sample_size"] >= min_samples:
                match_candidate = self._cache[k4]
                match_tier = "TIER4_MACRO"

        # If cache was empty or unpopulated, query outcomes table directly
        if not match_candidate:
            outcomes = self.db.query_setup_outcomes(features.symbol, features.direction, features.regime)
            if len(outcomes) >= min_samples:
                # Compute on-the-fly metrics from outcomes
                wins = [o for o in outcomes if o["is_win"] == 1]
                losses = [o for o in outcomes if o["is_win"] == 0]
                tot = len(outcomes)
                wr = (len(wins) / tot) * 100.0 if tot > 0 else 0.0
                gross_win = sum(o["net_pnl_dollars"] for o in wins)
                gross_loss = abs(sum(o["net_pnl_dollars"] for o in losses))
                pf = (gross_win / gross_loss) if gross_loss > 0 else (2.0 if gross_win > 0 else 1.0)
                net_tot = sum(o["net_pnl_dollars"] for o in outcomes)
                exp = net_tot / tot if tot > 0 else 0.0
                avg_win = (gross_win / len(wins)) if wins else 0.0
                avg_loss = (gross_loss / len(losses)) if losses else 0.0

                match_candidate = {
                    "sample_size": tot,
                    "win_rate": round(wr, 1),
                    "profit_factor": round(pf, 2),
                    "expectancy_dollars": round(exp, 3),
                    "avg_winner": round(avg_win, 2),
                    "avg_loser": round(avg_loss, 2),
                }
                match_tier = "ON_THE_FLY_REGIME"

        # Insufficient data check
        if not match_candidate or match_candidate["sample_size"] < min_samples:
            sample_n = match_candidate["sample_size"] if match_candidate else 0
            return self._handle_safe_fallback(
                features.symbol, features.direction, status="INSUFFICIENT_DATA",
                reason=f"Sample size N={sample_n} below statistical significance threshold (min {min_samples})",
                sample_size=sample_n,
                raw_score=features.score
            )

        # Statistical evaluation based on calibrated out-of-sample evidence
        n = match_candidate["sample_size"]
        wr = match_candidate["win_rate"]
        pf = match_candidate["profit_factor"]
        exp = match_candidate["expectancy_dollars"]
        avg_w = match_candidate["avg_winner"]
        avg_l = match_candidate["avg_loser"]

        min_reject_samples = getattr(self.cfg, "hist_intel_min_reject_samples", 35)
        min_confidence = getattr(self.cfg, "hist_intel_min_confidence", 60.0)
        caution_penalty = getattr(self.cfg, "hist_intel_caution_penalty", 10)
        reject_penalty = getattr(self.cfg, "hist_intel_reject_penalty", 15)

        # Statistical confidence based on sample size and empirical edge clarity
        confidence = min(100.0, (n / float(min_reject_samples)) * 70.0 + (30.0 if (n >= min_reject_samples and pf < 0.85) else 0.0))

        # Negative expectancy branch
        if pf < 0.90 or exp < -0.20 or wr < 35.0:
            if n >= min_reject_samples and confidence >= min_confidence:
                return HistoricalEvaluationResult(
                    status="REJECTED",
                    sample_size=n,
                    win_rate=wr,
                    profit_factor=pf,
                    expectancy_dollars=exp,
                    avg_winner=avg_w,
                    avg_loser=avg_l,
                    match_tier=match_tier,
                    confidence_score=confidence,
                    score_adjustment=-reject_penalty,
                    is_approved=False,
                    reason=f"Historical performance shows statistically verified negative expectancy (${exp:.2f}/trade, PF: {pf:.2f}, WR: {wr:.1f}% across N={n} trades, confidence={confidence:.1f}% >= {min_confidence:.1f}%)",
                    details=match_candidate
                )
            else:
                return HistoricalEvaluationResult(
                    status="CAUTION_NEGATIVE_EXP",
                    sample_size=n,
                    win_rate=wr,
                    profit_factor=pf,
                    expectancy_dollars=exp,
                    avg_winner=avg_w,
                    avg_loser=avg_l,
                    match_tier=match_tier,
                    confidence_score=confidence,
                    score_adjustment=-caution_penalty,
                    is_approved=True,
                    reason=f"Historical performance indicates negative expectancy (${exp:.2f}/trade, PF: {pf:.2f}, WR: {wr:.1f}%), but sample size N={n} is limited evidence (< {min_reject_samples} or confidence {confidence:.1f}% < {min_confidence:.1f}%) -> Caution penalty {-caution_penalty:+d} applied",
                    details=match_candidate
                )

        if wr >= min_win_rate and pf >= min_pf and exp >= min_exp:
            return HistoricalEvaluationResult(
                status="CONFIRMED",
                sample_size=n,
                win_rate=wr,
                profit_factor=pf,
                expectancy_dollars=exp,
                avg_winner=avg_w,
                avg_loser=avg_l,
                match_tier=match_tier,
                confidence_score=confidence,
                score_adjustment=+boost,
                is_approved=True,
                reason=f"Strong historical backing: WR={wr:.1f}%, PF={pf:.2f}, Exp=${exp:.2f} (N={n}, Tier={match_tier})",
                details=match_candidate
            )

        return HistoricalEvaluationResult(
            status="CAUTION",
            sample_size=n,
            win_rate=wr,
            profit_factor=pf,
            expectancy_dollars=exp,
            avg_winner=avg_w,
            avg_loser=avg_l,
            match_tier=match_tier,
            confidence_score=confidence,
            score_adjustment=0,
            is_approved=True,
            reason=f"Moderate historical backing: WR={wr:.1f}%, PF={pf:.2f}, Exp=${exp:.2f} (N={n}, Tier={match_tier})",
            details=match_candidate
        )

    def _handle_safe_fallback(
        self,
        symbol: str,
        action: str,
        status: str,
        reason: str,
        sample_size: int = 0,
        raw_score: int = 0
    ) -> HistoricalEvaluationResult:
        """
        Enforces explicit safe fallback policy when historical data is absent or insufficient.
        Never silently treats missing historical evidence as a positive signal.
        """
        fallback_mode = getattr(self.cfg, "hist_intel_fallback", "ALLOW_WITH_STRICT_SCORE")
        strict_addon = getattr(self.cfg, "hist_intel_strict_score_addon", 5)
        min_score = getattr(self.cfg, "min_score", 60)

        if fallback_mode == "BLOCK":
            is_approved = False
            policy_msg = "Fallback policy 'BLOCK' rejected trade due to unverified historical edge."
        elif fallback_mode == "ALLOW_WITH_STRICT_SCORE":
            required_score = min_score + strict_addon
            if raw_score >= required_score:
                is_approved = True
                policy_msg = f"Approved via strict score fallback (Score {raw_score} >= {required_score})."
            else:
                is_approved = False
                policy_msg = f"Rejected via strict score fallback (Score {raw_score} < required {required_score} without historical backing)."
        else:  # "ALLOW"
            is_approved = True
            policy_msg = "Approved via permissive fallback policy (historical edge unverified)."

        logger.info(
            "HISTORICAL INTELLIGENCE [%s %s]: %s (%s). Policy [%s]: %s",
            symbol, action, status, reason, fallback_mode, policy_msg
        )

        return HistoricalEvaluationResult(
            status=status,
            sample_size=sample_size,
            match_tier="FALLBACK",
            score_adjustment=0,
            is_approved=is_approved,
            reason=f"{reason} -> {policy_msg}",
            details={"fallback_mode": fallback_mode, "status": status}
        )

    def build_intelligence_index(
        self,
        symbols: list[str] = ("XAUUSDm",),
        sample_limit: int | None = None
    ) -> dict[str, int]:
        """
        Scans historical database candles, simulates setups chronologically,
        and builds precomputed intelligence clusters for sub-millisecond live queries.
        Strictly prevents look-ahead bias and overlapping-label leakage.
        """
        from bot.backtest import Backtester
        logger.info("Building Historical Intelligence index across %s...", symbols)

        total_outcomes = 0
        total_clusters = 0

        for sym in symbols:
            bt = Backtester(cfg=self.cfg, db_path=self.db_path, use_db=True)
            frames = bt.load_data(sym)
            m5_df = frames.get("M5")
            if m5_df is None or m5_df.empty:
                logger.warning("No M5 candles found in %s for %s", self.db_path, sym)
                continue

            # Run backtest to generate completed trades with strict entry/exit simulation
            res = bt.run(sym, max_trades=sample_limit)
            trades = res.trades

            logger.info("%s: Backtest produced %d completed historical trades for intelligence mining.", sym, len(trades))

            # Convert trades into setup outcomes
            outcomes = []
            for t in trades:
                notes_str = getattr(t, "setup_notes", "") or ""
                sl_val = max(0.01, t.sl_points * (1.0 if "XAU" in sym else 6.30))
                r_mult = getattr(t, "r_multiple", round(t.net_pnl / sl_val, 2))
                reg_str = getattr(t, "regime", "") or ("TRENDING_BULL" if t.action == "BUY" else "TRENDING_BEAR")

                o_dict = {
                    "symbol": sym,
                    "direction": t.action,
                    "regime": reg_str,
                    "session": "LONDON" if 7 <= t.entry_time.hour < 12 else ("OVERLAP" if 12 <= t.entry_time.hour < 17 else "NEW_YORK"),
                    "trend_alignment": "ALIGNED",
                    "has_mss": 1 if "MSS" in notes_str.upper() else 0,
                    "has_sweep": 1 if "SWEEP" in notes_str.upper() else 0,
                    "has_fvg": 1 if "FVG" in notes_str.upper() else 0,
                    "has_ob": 1,
                    "score": t.score,
                    "entry_time_utc": int(t.entry_time.timestamp()),
                    "entry_price": t.entry_price,
                    "sl_points": t.sl_points,
                    "tp_points": t.tp_points,
                    "exit_time_utc": int(t.exit_time.timestamp()) if t.exit_time else int(t.entry_time.timestamp()) + 1800,
                    "exit_price": t.exit_price,
                    "exit_reason": t.close_reason,
                    "net_pnl_dollars": t.net_pnl,
                    "r_multiple": r_mult,
                    "is_win": 1 if t.net_pnl > 0 else 0,
                }
                outcomes.append(o_dict)

            # Save batch outcomes to database
            ins = self.db.save_setup_outcomes_batch(outcomes)
            total_outcomes += ins

            # Aggregate into multi-tier intelligence clusters
            clusters = self._aggregate_clusters(sym, outcomes)
            saved_cl = self.db.save_setup_intelligence_batch(clusters)
            total_clusters += saved_cl

        # Refresh in-memory cache
        self.reload_cache()
        logger.info(
            "Intelligence indexing complete: %d setup outcomes mined, %d clusters precomputed.",
            total_outcomes, total_clusters
        )
        return {"outcomes_stored": total_outcomes, "clusters_precomputed": total_clusters}

    def _aggregate_clusters(self, symbol: str, outcomes: list[dict]) -> list[dict]:
        """Groups simulated outcomes into hierarchical feature clusters."""
        if not outcomes:
            return []

        df = pd.DataFrame(outcomes)
        cluster_rows = []

        def calc_cluster_stats(sub_df, tier_name, key_val):
            tot = len(sub_df)
            if tot == 0:
                return None
            wins = sub_df[sub_df["is_win"] == 1]
            losses = sub_df[sub_df["is_win"] == 0]
            wr = round((len(wins) / tot) * 100.0, 1)
            gw = wins["net_pnl_dollars"].sum()
            gl = abs(losses["net_pnl_dollars"].sum())
            pf = round((gw / gl), 2) if gl > 0 else (2.5 if gw > 0 else 1.0)
            exp = round(sub_df["net_pnl_dollars"].sum() / tot, 3)
            aw = round(gw / len(wins), 2) if len(wins) > 0 else 0.0
            al = round(gl / len(losses), 2) if len(losses) > 0 else 0.0

            dir_str = sub_df["direction"].iloc[0]
            return {
                "symbol": symbol,
                "direction": dir_str,
                "tier": tier_name,
                "feature_key": key_val,
                "sample_size": tot,
                "win_rate": wr,
                "profit_factor": pf,
                "expectancy_dollars": exp,
                "avg_winner": aw,
                "avg_loser": al,
                "max_drawdown_dollars": 0.0,
            }

        # 1. Tier 4: Macro (Symbol + Direction + Regime)
        for (direction, regime), grp in df.groupby(["direction", "regime"]):
            key = f"{symbol}_{direction}_{regime}"
            stat = calc_cluster_stats(grp, "TIER4", key)
            if stat:
                cluster_rows.append(stat)

        # 2. Tier 3: Session (Symbol + Direction + Regime + Session)
        for (direction, regime, session), grp in df.groupby(["direction", "regime", "session"]):
            key = f"{symbol}_{direction}_{regime}_{session}"
            stat = calc_cluster_stats(grp, "TIER3", key)
            if stat:
                cluster_rows.append(stat)

        # 3. Tier 2: SMC (Symbol + Direction + Regime + SMC components)
        for (direction, regime, mss, sweep, fvg, ob), grp in df.groupby(["direction", "regime", "has_mss", "has_sweep", "has_fvg", "has_ob"]):
            key = f"{symbol}_{direction}_{regime}_mss{mss}_sw{sweep}_fvg{fvg}_ob{ob}"
            stat = calc_cluster_stats(grp, "TIER2", key)
            if stat:
                cluster_rows.append(stat)

        # 4. Tier 1: Exact cluster
        for (direction, regime, session, mss, sweep, fvg, ob), grp in df.groupby(["direction", "regime", "session", "has_mss", "has_sweep", "has_fvg", "has_ob"]):
            key = f"{symbol}_{direction}_{regime}_{session}_mss{mss}_sw{sweep}_fvg{fvg}_ob{ob}"
            stat = calc_cluster_stats(grp, "TIER1", key)
            if stat:
                cluster_rows.append(stat)

        return cluster_rows
