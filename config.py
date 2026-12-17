import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

def env_bool(name, default=True):
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}

# Per-symbol risk profiles (SL distances tuned for healthy M5 breathing room)
_DEFAULT_PROFILES = {
    "XAUUSD": {"min_sl": 1.50, "max_sl": 2.60, "max_spread": 0.35, "be_lock": 0.35, "scalp_min_atr": 1.00},
}

@dataclass(frozen=True)
class ModeSettings:
    """Configuration for an independent trading mode (SCALPING, INTRADAY, DAY_TRADING)."""
    name: str
    magic: int
    entry_timeframes: tuple[str, ...]
    context_timeframes: tuple[str, ...]
    minimum_score: int
    minimum_rr: float
    maximum_rr: float
    maximum_hold_minutes: int
    use_higher_timeframe_bias: bool
    use_regime_filter: bool
    require_mss: bool
    max_cost_to_target_ratio: float = 0.35
    min_net_rr: float = 1.0
    step1_weight: int = 25
    step2_weight: int = 20
    step3_weight: int = 35
    step4_weight: int = 20

MODE_SETTINGS: dict[str, ModeSettings] = {
    "SCALPING": ModeSettings(
        name="SCALPING",
        magic=26001001,
        entry_timeframes=("M1", "M5"),
        context_timeframes=("M5", "M15"),
        minimum_score=60,
        minimum_rr=1.2,
        maximum_rr=2.0,
        maximum_hold_minutes=10,
        use_higher_timeframe_bias=False,
        use_regime_filter=True,
        require_mss=False,
        max_cost_to_target_ratio=0.35,
        min_net_rr=1.0,
        step1_weight=20,
        step2_weight=25,
        step3_weight=30,
        step4_weight=25,
    ),
    "INTRADAY": ModeSettings(
        name="INTRADAY",
        magic=26001002,
        entry_timeframes=("M5",),
        context_timeframes=("M15", "H1"),
        minimum_score=60,
        minimum_rr=1.5,
        maximum_rr=2.5,
        maximum_hold_minutes=45,
        use_higher_timeframe_bias=True,
        use_regime_filter=True,
        require_mss=False,
        max_cost_to_target_ratio=0.25,
        min_net_rr=1.2,
        step1_weight=25,
        step2_weight=20,
        step3_weight=35,
        step4_weight=20,
    ),
    "DAY_TRADING": ModeSettings(
        name="DAY_TRADING",
        magic=26001007,
        entry_timeframes=("M5",),
        context_timeframes=("M15", "H1", "H4"),
        minimum_score=65,
        minimum_rr=1.8,
        maximum_rr=3.0,
        maximum_hold_minutes=90,
        use_higher_timeframe_bias=True,
        use_regime_filter=True,
        require_mss=False,
        max_cost_to_target_ratio=0.20,
        min_net_rr=1.5,
        step1_weight=25,
        step2_weight=20,
        step3_weight=35,
        step4_weight=20,
    ),
}

@dataclass(frozen=True)
class SymbolProfile:
    """Per-symbol risk parameters tuned for a $10 account."""
    name: str
    min_sl_points: float
    max_sl_points: float
    max_spread: float
    be_lock_points: float = 0.04
    min_score: int | None = None
    scalp_min_atr: float | None = None

def _load_symbol_profile(base_name: str) -> SymbolProfile:
    """
    Load per-symbol profile from env vars, falling back to built-in defaults.
    Env var pattern: <SYMBOL>_MIN_SL_POINTS, <SYMBOL>_MAX_SL_POINTS, <SYMBOL>_MAX_SPREAD, <SYMBOL>_BE_LOCK_POINTS, <SYMBOL>_MIN_SCORE, <SYMBOL>_SCALP_MIN_ATR
    """
    base = base_name.upper()
    defaults = _DEFAULT_PROFILES.get(base, {"min_sl": 0.20, "max_sl": 0.35, "max_spread": 0.05, "be_lock": 0.04})

    min_score_env = os.getenv(f"{base}_MIN_SCORE")
    min_score = int(min_score_env) if min_score_env else None

    scalp_min_atr_env = os.getenv(f"{base}_SCALP_MIN_ATR")
    scalp_min_atr = float(scalp_min_atr_env) if scalp_min_atr_env else defaults.get("scalp_min_atr")

    return SymbolProfile(
        name=base,
        min_sl_points=float(os.getenv(f"{base}_MIN_SL_POINTS", str(defaults["min_sl"]))),
        max_sl_points=float(os.getenv(f"{base}_MAX_SL_POINTS", str(defaults["max_sl"]))),
        max_spread=float(os.getenv(f"{base}_MAX_SPREAD", str(defaults["max_spread"]))),
        be_lock_points=float(os.getenv(f"{base}_BE_LOCK_POINTS", str(defaults["be_lock"]))),
        min_score=min_score,
        scalp_min_atr=scalp_min_atr,
    )

@dataclass(frozen=True)
class Config:
    # Gold-only symbols to scan. Non-Gold names are discarded by symbols.
    symbols_raw: str = os.getenv("SYMBOLS", "XAUUSD")

    # Account sizing and dynamic risk configuration (Least balance is $10.00)
    min_account_balance: float = float(os.getenv("MIN_ACCOUNT_BALANCE", "10.0"))
    min_operating_balance_fraction: float = float(os.getenv("MIN_OPERATING_BALANCE_FRACTION", "0.70"))
    fixed_lot: float = float(os.getenv("FIXED_LOT", "0.01"))
    max_risk_dollars: float = float(os.getenv("MAX_RISK_DOLLARS", "3.00"))
    use_percent_risk: bool = env_bool("USE_PERCENT_RISK", False)
    risk_percent: float = float(os.getenv("RISK_PERCENT", "2.0"))
    min_rr: float = float(os.getenv("MIN_RR", "1.8"))
    max_daily_loss_dollars: float = float(os.getenv("MAX_DAILY_LOSS_DOLLARS", "6.00"))
    max_open_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "2"))
    max_positions_per_symbol: int = int(os.getenv("MAX_POSITIONS_PER_SYMBOL", "1"))
    order_cooldown_sec: int = int(os.getenv("ORDER_COOLDOWN_SEC", "30"))
    min_free_margin: float = float(os.getenv("MIN_FREE_MARGIN", "1.20"))

    # Market Structure Shift (MSS) Weights
    mss_bonus: int = int(os.getenv("MSS_BONUS", "5"))
    mss_penalty: int = int(os.getenv("MSS_PENALTY", "15"))

    # Auto Break-Even & Trailing Stop management
    use_break_even: bool = env_bool("USE_BREAK_EVEN", True)
    break_even_trigger_rr: float = float(os.getenv("BREAK_EVEN_TRIGGER_RR", "1.0"))
    break_even_lock_points: float = float(os.getenv("BREAK_EVEN_LOCK_POINTS", "0.35"))
    use_trailing_stop: bool = env_bool("USE_TRAILING_STOP", True)
    trailing_stop_trigger_rr: float = float(os.getenv("TRAILING_STOP_TRIGGER_RR", "1.0"))
    max_trade_duration_minutes: int = int(os.getenv("MAX_TRADE_DURATION_MINUTES", "90"))

    # Circuit breakers & Safety
    max_consecutive_losses: int = int(os.getenv("MAX_CONSECUTIVE_LOSSES", "2"))
    use_session_filter: bool = env_bool("USE_SESSION_FILTER", True)
    allowed_sessions_utc: str = os.getenv("ALLOWED_SESSIONS_UTC", "07:00-19:00")
    rollover_blackout_utc: str = os.getenv("ROLLOVER_BLACKOUT_UTC", "20:55-23:05")
    use_news_filter: bool = env_bool("USE_NEWS_FILTER", True)
    news_blackout_mins: int = int(os.getenv("NEWS_BLACKOUT_MINS", "15"))
    news_blackout_mins_before: int = int(os.getenv("NEWS_BLACKOUT_MINS_BEFORE", os.getenv("NEWS_BLACKOUT_MINS", "15")))
    news_blackout_mins_after: int = int(os.getenv("NEWS_BLACKOUT_MINS_AFTER", os.getenv("NEWS_BLACKOUT_MINS", "15")))

    # Capital Compounding Engine
    auto_compound: bool = env_bool("AUTO_COMPOUND", True)

    # Market Regime Detection
    use_regime_filter: bool = env_bool("USE_REGIME_FILTER", True)
    adx_threshold: float = float(os.getenv("ADX_THRESHOLD", "20.0"))

    # Dynamic Liquidity Take-Profit
    max_rr: float = float(os.getenv("MAX_RR", "3.0"))

    # Strategy setup scoring threshold (Standardized 100-point scale)
    max_score: int = int(os.getenv("MAX_SCORE", "100"))
    min_score: int = int(os.getenv("MIN_SCORE", "60"))

    # Indicators & Structure
    atr_period: int = int(os.getenv("ATR_PERIOD", "14"))
    ema_fast: int = int(os.getenv("EMA_FAST", "20"))
    ema_mid: int = int(os.getenv("EMA_MID", "50"))
    ema_slow: int = int(os.getenv("EMA_SLOW", "200"))
    rsi_period: int = int(os.getenv("RSI_PERIOD", "14"))
    swing_lookback: int = int(os.getenv("SWING_LOOKBACK", "6"))

    # Historical Intelligence Integration
    use_historical_intelligence: bool = env_bool("USE_HISTORICAL_INTELLIGENCE", True)
    hist_intel_min_samples: int = int(os.getenv("HIST_INTEL_MIN_SAMPLES", "15"))
    hist_intel_min_win_rate: float = float(os.getenv("HIST_INTEL_MIN_WIN_RATE", "45.0"))
    hist_intel_min_profit_factor: float = float(os.getenv("HIST_INTEL_MIN_PROFIT_FACTOR", "1.10"))
    hist_intel_min_expectancy: float = float(os.getenv("HIST_INTEL_MIN_EXPECTANCY", "0.0"))
    hist_intel_fallback: str = os.getenv("HIST_INTEL_FALLBACK", "ALLOW_WITH_STRICT_SCORE")
    hist_intel_db_path: str = os.getenv("HIST_INTEL_DB_PATH", "data/history.db")
    hist_intel_score_boost: int = int(os.getenv("HIST_INTEL_SCORE_BOOST", "5"))
    hist_intel_strict_score_addon: int = int(os.getenv("HIST_INTEL_STRICT_SCORE_ADDON", "5"))
    hist_intel_min_reject_samples: int = int(os.getenv("HIST_INTEL_MIN_REJECT_SAMPLES", "35"))
    hist_intel_min_confidence: float = float(os.getenv("HIST_INTEL_MIN_CONFIDENCE", "60.0"))
    hist_intel_caution_penalty: int = int(os.getenv("HIST_INTEL_CAUTION_PENALTY", "10"))
    hist_intel_reject_penalty: int = int(os.getenv("HIST_INTEL_REJECT_PENALTY", "15"))
    hist_intel_enable_scalping: bool = env_bool("HIST_INTEL_ENABLE_SCALPING", False)

    # Operation & Multi-Mode Engine
    trading_mode: str = os.getenv("TRADING_MODE", "INTRADAY").upper()
    dry_run: bool = field(default_factory=lambda: env_bool("DRY_RUN", True))
    loop_interval_sec: int = int(os.getenv("LOOP_INTERVAL_SEC", "15"))

    # Audit & Safety Instrumentation
    hard_risk_limit_pct: float = float(os.getenv("HARD_RISK_LIMIT_PCT", "30.0"))
    stale_data_threshold_sec: int = int(os.getenv("STALE_DATA_THRESHOLD_SEC", "600"))
    hist_intel_estimated_cost_pct: float = float(os.getenv("HIST_INTEL_ESTIMATED_COST_PCT", "0.15"))
    commission_per_lot: float = float(os.getenv("COMMISSION_PER_LOT", "0.0"))
    slippage_allowance_points: float = float(os.getenv("SLIPPAGE_ALLOWANCE_POINTS", "0.0"))
    max_clock_drift_sec: float = float(os.getenv("MAX_CLOCK_DRIFT_SEC", "15.0"))

    def get_effective_threshold(self, symbol: str | None = None, mode_name: str | None = None) -> int:
        """
        Returns the single authoritative score qualification threshold for a symbol and mode.
        Priority: SymbolProfile.min_score > ModeSettings.minimum_score > Config.min_score.
        """
        mode_cfg = self.get_mode_settings(mode_name)
        if symbol:
            prof = self.get_symbol_profile(symbol)
            if prof and prof.min_score is not None:
                return prof.min_score
        return mode_cfg.minimum_score

    def get_mode_settings(self, mode_name: str | None = None) -> ModeSettings:
        """Returns the ModeSettings for the active or requested mode."""
        name = (mode_name or self.trading_mode).upper().strip()
        if name not in MODE_SETTINGS:
            return MODE_SETTINGS["INTRADAY"]
        return MODE_SETTINGS[name]

    def get_mode_by_magic(self, magic: int) -> ModeSettings:
        """Identifies which mode originally opened a position by its magic number."""
        for mode_cfg in MODE_SETTINGS.values():
            if mode_cfg.magic == magic:
                return mode_cfg
        return self.get_mode_settings()

    @property
    def symbols(self) -> list[str]:
        configured = [s.strip() for s in self.symbols_raw.split(",") if s.strip()]
        # Runtime allowlist: this build is intentionally Gold-only.
        return [s for s in configured if s.upper().startswith(("XAUUSD", "GOLD"))]

    def get_symbol_profile(self, symbol_base: str) -> SymbolProfile:
        """Get the risk profile for a symbol, stripping broker suffixes."""
        # Normalize Gold aliases and broker suffixes.
        base = symbol_base.upper()
        for suffix in ("M", ".M", "ECN", ".ECN", "PRO", ".PRO", "C", ".C"):
            if base.endswith(suffix) and len(base) > len(suffix):
                candidate = base[: -len(suffix)]
                if candidate in _DEFAULT_PROFILES:
                    base = candidate
                    break
        if base.startswith("GOLD"):
            base = "XAUUSD"
        return _load_symbol_profile(base)

    def effective_max_risk(self, balance: float) -> float:
        """
        Computes the authoritative dollar risk limit based on account balance.
        Enforces one unambiguous hard ceiling: no trade may exceed max_risk_dollars.
        Effective risk dynamically scales for micro accounts, but CANNOT override the hard cap.
        """
        operating_floor = self.min_operating_balance
        available_risk = max(0.0, balance - operating_floor)
        if available_risk <= 0.0:
            return 0.0

        if self.use_percent_risk and balance > 0:
            # Percent sizing must obey the same absolute ceiling as every other mode.
            return min(self.max_risk_dollars, available_risk, round(balance * (self.risk_percent / 100.0), 2))

        if self.auto_compound:
            # Dynamic capital compounding risk ladder:
            if balance < 15.0:
                # Tier 1 ($10.00 - $14.99): Bootstrap tier ($3.00 cap)
                raw_risk = min(3.00, self.max_risk_dollars)
            elif balance < 30.0:
                # Tier 2 ($15.00 - $29.99, e.g. $20.90 account): Growth tier
                raw_risk = round(max(self.min_account_balance * 0.30, balance * 0.22), 2)
            elif balance < 60.0:
                # Tier 3 ($30.00 - $59.99): Compounding tier
                raw_risk = round(balance * 0.15, 2)
            elif balance < 100.0:
                # Tier 4 ($60.00 - $99.99): Acceleration tier
                raw_risk = round(balance * 0.09, 2)
            else:
                # Tier 5 (>= $100.00): Institutional dynamic risk
                dynamic_pct = max(2.0, self.risk_percent) if self.risk_percent > 2.0 else 4.0
                raw_risk = round(balance * (dynamic_pct / 100.0), 2)

            # Hard cap constraint: Effective risk CANNOT override the authoritative hard cap
            return min(self.max_risk_dollars, available_risk, raw_risk)

        # Fallback when auto_compound=False and use_percent_risk=False
        return min(self.max_risk_dollars, available_risk)

    def effective_max_daily_loss(self, balance: float) -> float:
        """
        Computes effective daily dollar loss limit based on account balance.
        Scales dynamically with account size (2x single trade risk limit),
        protecting capital across all tiers while preventing artificial circuit-breaker trips.
        """
        if balance < self.min_operating_balance:
            return 0.0

        if not self.auto_compound and not self.use_percent_risk:
            return self.max_daily_loss_dollars

        trade_risk = self.effective_max_risk(balance)
        return round(max(self.max_daily_loss_dollars if balance < 15.0 else 0.0, trade_risk * 2.0), 2)

    @property
    def min_operating_balance(self) -> float:
        """Equity floor during operation; startup still requires min_account_balance."""
        return max(0.0, self.min_account_balance * self.min_operating_balance_fraction)

CFG = Config()
