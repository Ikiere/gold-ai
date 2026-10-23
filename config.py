import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

def env_bool(name, default=True):
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}

# Per-symbol risk profiles (SL distances tuned for healthy M5 breathing room)
_DEFAULT_PROFILES = {
    "XAUUSD": {"min_sl": 1.50, "max_sl": 2.60, "max_spread": 0.35, "be_lock": 0.35},
    "GBPJPY": {"min_sl": 0.20, "max_sl": 0.35, "max_spread": 0.050, "be_lock": 0.040},
}

@dataclass(frozen=True)
class SymbolProfile:
    """Per-symbol risk parameters tuned for a $10 account."""
    name: str
    min_sl_points: float
    max_sl_points: float
    max_spread: float
    be_lock_points: float = 0.04

def _load_symbol_profile(base_name: str) -> SymbolProfile:
    """
    Load per-symbol profile from env vars, falling back to built-in defaults.
    Env var pattern: <SYMBOL>_MIN_SL_POINTS, <SYMBOL>_MAX_SL_POINTS, <SYMBOL>_MAX_SPREAD, <SYMBOL>_BE_LOCK_POINTS
    """
    base = base_name.upper()
    defaults = _DEFAULT_PROFILES.get(base, {"min_sl": 0.20, "max_sl": 0.35, "max_spread": 0.05, "be_lock": 0.04})

    return SymbolProfile(
        name=base,
        min_sl_points=float(os.getenv(f"{base}_MIN_SL_POINTS", str(defaults["min_sl"]))),
        max_sl_points=float(os.getenv(f"{base}_MAX_SL_POINTS", str(defaults["max_sl"]))),
        max_spread=float(os.getenv(f"{base}_MAX_SPREAD", str(defaults["max_spread"]))),
        be_lock_points=float(os.getenv(f"{base}_BE_LOCK_POINTS", str(defaults["be_lock"]))),
    )

@dataclass(frozen=True)
class Config:
    # Symbols to trade (comma-separated; bot picks the best setup)
    symbols_raw: str = os.getenv("SYMBOLS", "XAUUSD")

    # Exness Standard small $10 account configuration
    fixed_lot: float = float(os.getenv("FIXED_LOT", "0.01"))
    max_risk_dollars: float = float(os.getenv("MAX_RISK_DOLLARS", "2.85"))
    use_percent_risk: bool = env_bool("USE_PERCENT_RISK", False)
    risk_percent: float = float(os.getenv("RISK_PERCENT", "2.0"))
    min_rr: float = float(os.getenv("MIN_RR", "1.8"))
    max_daily_loss_dollars: float = float(os.getenv("MAX_DAILY_LOSS_DOLLARS", "5.70"))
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

    # Operation
    dry_run: bool = env_bool("DRY_RUN", True)
    loop_interval_sec: int = int(os.getenv("LOOP_INTERVAL_SEC", "15"))

    @property
    def symbols(self) -> list[str]:
        return [s.strip() for s in self.symbols_raw.split(",") if s.strip()]

    def get_symbol_profile(self, symbol_base: str) -> SymbolProfile:
        """Get the risk profile for a symbol, stripping broker suffixes."""
        # Strip common broker suffixes: "XAUUSDm" -> "XAUUSD", "GBPJPYm" -> "GBPJPY"
        base = symbol_base.upper()
        for suffix in ("M", ".M", "ECN", ".ECN", "PRO", ".PRO", "C", ".C"):
            if base.endswith(suffix) and len(base) > len(suffix):
                candidate = base[: -len(suffix)]
                if candidate in _DEFAULT_PROFILES:
                    base = candidate
                    break
        return _load_symbol_profile(base)

    def effective_max_risk(self, balance: float) -> float:
        """
        Computes effective dollar risk limit based on account balance.
        If USE_PERCENT_RISK=true, computes risk as (balance * (risk_percent / 100)),
        otherwise falls back to fixed max_risk_dollars.
        """
        if self.use_percent_risk and balance > 0:
            return round(balance * (self.risk_percent / 100.0), 2)
        return self.max_risk_dollars

CFG = Config()
