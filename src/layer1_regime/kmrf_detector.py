"""
KMRF Regime Detector — Kaufman Adaptive MA + Enhanced Rules

Replaces the HMM-based regime detector with a deterministic,
interpretable regime classifier built on Kaufman Adaptive Moving
Average (KAMA) trend signals, VIX dynamics, and momentum features.

The HMM suffers from unsupervised state-labeling ambiguity in
low-VIX bull markets (74% classified as "Recovery" during 2023-2025).
KAMA's Efficiency Ratio directly measures trend strength (0-1),
eliminating this failure mode.
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


class KMRFRegimeDetector:
    """
    4-state regime classifier using KAMA trend detection + enhanced rules.

    States: Bull / Volatile / Bear / Recovery
    No training required — computed directly from price history.
    """

    def __init__(
        self,
        kama_period: int = 10,
        kama_fast: int = 2,
        kama_slow: int = 30,
        vix_volatile_threshold: float = 28.0,
        rv_volatile_threshold: float = 0.25,
        vix_bull_ceiling: float = 22.0,
        vix_bear_floor: float = 22.0,
        kama_er_bear_min: float = 0.20,
        kama_er_bull_min: float = 0.15,
        vix_slope_recovery_threshold: float = -0.10,
    ):
        self.kama_period = kama_period
        self.kama_fast = kama_fast
        self.kama_slow = kama_slow

        # Classification thresholds
        self.vix_volatile = vix_volatile_threshold
        self.rv_volatile = rv_volatile_threshold
        self.vix_bull_ceiling = vix_bull_ceiling
        self.vix_bear_floor = vix_bear_floor
        self.kama_er_bear_min = kama_er_bear_min
        self.kama_er_bull_min = kama_er_bull_min
        self.vix_slope_recovery = vix_slope_recovery_threshold

    # ------------------------------------------------------------------
    # KAMA computation
    # ------------------------------------------------------------------

    def _compute_kama(self, prices: np.ndarray) -> np.ndarray:
        """
        Kaufman Adaptive Moving Average.

        KAMA adapts its smoothing constant based on the Efficiency Ratio:
        - High ER (trending): fast response
        - Low ER (choppy): slow response
        """
        n = len(prices)
        if n < self.kama_period + 1:
            return prices.copy()

        fast_sc = 2.0 / (self.kama_fast + 1)
        slow_sc = 2.0 / (self.kama_slow + 1)

        kama = np.full(n, np.nan)
        kama[self.kama_period] = prices[self.kama_period]

        for i in range(self.kama_period + 1, n):
            er = self._efficiency_ratio_at(prices, i)
            sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
            kama[i] = kama[i - 1] + sc * (prices[i] - kama[i - 1])

        return kama

    def _efficiency_ratio_at(self, prices: np.ndarray, idx: int) -> float:
        """Efficiency Ratio at a specific index."""
        direction = abs(prices[idx] - prices[idx - self.kama_period])
        volatility = np.sum(np.abs(np.diff(prices[idx - self.kama_period : idx + 1])))
        if volatility == 0:
            return 0.0
        return direction / volatility

    def _efficiency_ratio(self, prices: np.ndarray) -> float:
        """Current (latest) Efficiency Ratio."""
        if len(prices) < self.kama_period + 1:
            return 0.0
        return self._efficiency_ratio_at(prices, len(prices) - 1)

    # ------------------------------------------------------------------
    # Main prediction
    # ------------------------------------------------------------------

    def predict_regime(
        self,
        features: pd.DataFrame,
        spy_close: pd.Series,
    ) -> Tuple[str, dict]:
        """
        Classify current market regime.

        Args:
            features: DataFrame with vix, spy_returns, realized_vol_21d, etc.
            spy_close: Raw SPY close price series (for KAMA computation).

        Returns:
            (regime_name, metadata_dict)
        """
        if features.empty or spy_close.empty:
            return "Recovery", {"confidence": 0.50, "reason": "No data"}

        # Extract latest values
        last = features.iloc[-1]
        vix = float(last.get("vix", 20))
        rv = float(last.get("realized_vol_21d", 0.15))

        # Compute derived features
        prices = spy_close.dropna().values.astype(float)
        if len(prices) < self.kama_period + 6:
            return self._fallback_classify(vix, rv, features)

        kama = self._compute_kama(prices)
        kama_er = self._efficiency_ratio(prices)

        # KAMA direction: compare current to 5 bars ago
        kama_now = kama[-1]
        kama_5ago = kama[-6] if len(kama) >= 6 and not np.isnan(kama[-6]) else kama_now
        kama_direction = np.sign(kama_now - kama_5ago)

        # SPY momentum
        returns = features["spy_returns"].dropna()
        spy_ret_21d = float(returns.tail(21).sum()) if len(returns) >= 21 else 0.0
        spy_ret_63d = float(returns.tail(63).sum()) if len(returns) >= 63 else 0.0

        # VIX slope (10-day)
        vix_series = features["vix"].dropna()
        if len(vix_series) >= 11:
            vix_10ago = float(vix_series.iloc[-11])
            vix_slope_10d = (vix - vix_10ago) / max(vix_10ago, 1.0)
        else:
            vix_slope_10d = 0.0

        # Build metadata
        metadata = {
            "kama_er": round(kama_er, 4),
            "kama_direction": int(kama_direction),
            "vix": round(vix, 2),
            "vix_slope_10d": round(vix_slope_10d, 4),
            "spy_ret_21d": round(spy_ret_21d, 4),
            "spy_ret_63d": round(spy_ret_63d, 4),
            "realized_vol": round(rv, 4),
        }

        # ---- CLASSIFICATION RULES (priority order) ----

        # 1. Volatile: VIX or realized vol spike overrides everything
        if vix > self.vix_volatile or rv > self.rv_volatile:
            regime = "Volatile"
            confidence = 0.85
            reason = f"Vol override: VIX={vix:.1f}, RV={rv:.3f}"

        # 2. Bear: KAMA trending down + elevated VIX or negative momentum
        elif (
            kama_direction < 0
            and kama_er > self.kama_er_bear_min
            and (vix > self.vix_bear_floor or spy_ret_63d < -0.05)
        ):
            regime = "Bear"
            confidence = 0.80
            reason = f"KAMA down (ER={kama_er:.2f}), VIX={vix:.1f}, 63d={spy_ret_63d:.1%}"

        # 3. Bull: KAMA trending up + low VIX + positive momentum
        elif (
            kama_direction > 0
            and (kama_er > self.kama_er_bull_min or spy_ret_21d > 0.02)
            and vix < self.vix_bull_ceiling
        ):
            regime = "Bull"
            confidence = 0.80
            reason = f"KAMA up (ER={kama_er:.2f}), VIX={vix:.1f}, 21d={spy_ret_21d:.1%}"

        # 4. Recovery: VIX declining + positive short-term momentum
        elif (
            vix_slope_10d < self.vix_slope_recovery
            and spy_ret_21d > 0
            and kama_direction >= 0
        ):
            regime = "Recovery"
            confidence = 0.70
            reason = f"VIX falling ({vix_slope_10d:.1%}), 21d={spy_ret_21d:.1%}"

        # 5. Default tiebreaker: positive momentum → Bull, else Recovery
        elif spy_ret_21d > 0:
            regime = "Bull"
            confidence = 0.65
            reason = f"Default: positive 21d momentum ({spy_ret_21d:.1%})"
        else:
            regime = "Recovery"
            confidence = 0.60
            reason = f"Default: flat/negative 21d momentum ({spy_ret_21d:.1%})"

        metadata["confidence"] = confidence
        metadata["reason"] = reason
        metadata["regime"] = regime

        logger.info(f"KMRF Regime: {regime} (conf={confidence:.2f}) — {reason}")
        return regime, metadata

    def _fallback_classify(
        self, vix: float, rv: float, features: pd.DataFrame
    ) -> Tuple[str, dict]:
        """Simple fallback when insufficient price history for KAMA."""
        returns = features["spy_returns"].dropna()
        spy_ret_21d = float(returns.tail(21).sum()) if len(returns) >= 21 else 0.0

        if vix > self.vix_volatile or rv > self.rv_volatile:
            regime, conf = "Volatile", 0.75
        elif vix > self.vix_bear_floor and spy_ret_21d < -0.02:
            regime, conf = "Bear", 0.65
        elif vix < self.vix_bull_ceiling and spy_ret_21d > 0:
            regime, conf = "Bull", 0.65
        else:
            regime, conf = "Recovery", 0.55

        return regime, {
            "confidence": conf,
            "reason": f"Fallback: VIX={vix:.1f}, 21d={spy_ret_21d:.1%}",
            "regime": regime,
        }
