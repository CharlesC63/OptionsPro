"""
ML-Enhanced Kelly Sizer — Scales position size by ML model confidence.

Extends the base Kelly-VIX sizing with:
  - ML rank score → confidence multiplier (higher score = larger position)
  - ATR regime scaling (high vol = smaller positions)
  - Squeeze fire boost (breakout setups get slight size increase)

Composition with existing Kelly sizer:
  final_size = base_kelly × ml_confidence × vix_mult × atr_regime × dd_modifier
"""

import numpy as np
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class MLKellySizer:
    """Scales position sizing by ML model confidence and feature signals."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.min_confidence = cfg.get("min_confidence_mult", 0.3)
        self.max_confidence = cfg.get("max_confidence_mult", 1.0)
        self.atr_high_vol_scale = cfg.get("atr_high_vol_scale", 0.7)
        self.squeeze_fire_boost = cfg.get("squeeze_fire_boost", 1.15)

        # v9: Squeeze Ultra sizing
        ultra_cfg = cfg.get("squeeze_ultra", {}).get("boost", {})
        self.ultra_ideal_mult = ultra_cfg.get("size_multiplier_ideal", 1.15)
        self.ultra_nonideal_mult = ultra_cfg.get("size_multiplier_nonideal", 0.90)

    def compute_multiplier(
        self,
        rank_score: Optional[float] = None,
        max_score: float = 1.0,
        features: Optional[Dict] = None,
        ultra_signal: Optional[Dict] = None,
    ) -> float:
        """Compute a sizing multiplier from ML signals.

        Args:
            rank_score: ML ranker's relevance score for this stock
            max_score: Maximum possible score (for normalization)
            features: Feature dict with atr_zscore, sq_20_fired, etc.
            ultra_signal: optional Squeeze Ultra signal dict (v9)

        Returns:
            Multiplier in [min_confidence, max_confidence] range.
            Multiply this with the base Kelly fraction.
        """
        mult = 1.0
        features = features or {}

        # ML confidence scaling
        if rank_score is not None and max_score > 0:
            normalized = np.clip(rank_score / max_score, 0, 1)
            # Map [0, 1] → [min_confidence, max_confidence]
            ml_mult = (
                self.min_confidence
                + (self.max_confidence - self.min_confidence) * normalized
            )
            mult *= ml_mult

        # ATR regime scaling (high vol → smaller positions)
        atr_z = features.get("atr_zscore", 0)
        if atr_z > 0.5:
            mult *= self.atr_high_vol_scale

        # Squeeze fire boost (breakout setups)
        if features.get("sq_20_fired", False):
            mult *= self.squeeze_fire_boost

        # v9: Squeeze Ultra sizing adjustment
        if ultra_signal:
            if ultra_signal.get("ultra_ideal_bull") or ultra_signal.get("ultra_ideal_bear"):
                mult *= self.ultra_ideal_mult
            elif ultra_signal.get("ultra_squeeze_on", False):
                mult *= self.ultra_nonideal_mult
            # else: no squeeze → no adjustment (×1.00)

        return np.clip(mult, self.min_confidence, 1.5)
