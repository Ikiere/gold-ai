import pandas as pd

class MarketRegimeDetector:
    """
    Pillar 1: Market Regime Detection
    Classifies the current market into:
    - TRENDING (Favorable for pullback & continuation strategies)
    - CONSOLIDATION (Chop/Squeeze - Failsafe blocks trading to preserve capital)
    - VOLATILITY_EXPANSION (High momentum runner state)
    """
    def __init__(self, adx_threshold: float = 20.0, enabled: bool = True):
        self.adx_threshold = adx_threshold
        self.enabled = enabled

    def detect_regime(self, m15_df: pd.DataFrame, h1_df: pd.DataFrame) -> dict:
        """
        Evaluates M15 and H1 data to detect market regime.
        Returns:
            {
                "regime": "TRENDING" | "CONSOLIDATION" | "VOLATILE",
                "is_favorable": bool,
                "m15_adx": float,
                "h1_adx": float,
                "details": str
            }
        """
        if not self.enabled:
            return {
                "regime": "TRENDING",
                "is_favorable": True,
                "m15_adx": 25.0,
                "h1_adx": 25.0,
                "details": "Regime detector disabled by config"
            }

        if len(m15_df) < 25 or len(h1_df) < 25:
            return {
                "regime": "TRENDING",
                "is_favorable": True,
                "m15_adx": 20.0,
                "h1_adx": 20.0,
                "details": "Insufficient history for regime analysis"
            }

        m15_last = m15_df.iloc[-1]
        h1_last = h1_df.iloc[-1]

        m15_adx = float(m15_last.get("adx", 20.0))
        h1_adx = float(h1_last.get("adx", 20.0))
        bb_width = float(m15_last.get("bb_width", 0.005))

        # Check for extreme chop / squeeze (ADX below threshold on both M15 and H1)
        if m15_adx < self.adx_threshold and h1_adx < (self.adx_threshold + 2.0):
            return {
                "regime": "CONSOLIDATION",
                "is_favorable": False,
                "m15_adx": round(m15_adx, 1),
                "h1_adx": round(h1_adx, 1),
                "details": f"Consolidation chop (M15 ADX={m15_adx:.1f} < {self.adx_threshold}) — Staying in cash to avoid range churn"
            }

        # Volatility expansion
        if m15_adx >= 35.0 or h1_adx >= 35.0:
            return {
                "regime": "VOLATILITY_EXPANSION",
                "is_favorable": True,
                "m15_adx": round(m15_adx, 1),
                "h1_adx": round(h1_adx, 1),
                "details": f"Strong directional trend (M15 ADX={m15_adx:.1f}, H1 ADX={h1_adx:.1f}) — Prime trend-following conditions"
            }

        # Normal trend
        return {
            "regime": "TRENDING",
            "is_favorable": True,
            "m15_adx": round(m15_adx, 1),
            "h1_adx": round(h1_adx, 1),
            "details": f"Active trend regime (M15 ADX={m15_adx:.1f})"
        }
