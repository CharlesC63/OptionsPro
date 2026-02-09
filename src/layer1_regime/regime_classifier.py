"""
Regime Classifier — Rule-Based Fallback & Ensemble

Provides a simpler rule-based regime classifier as a fallback when
the HMM model is unavailable or for validation/comparison.
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class RuleBasedRegimeClassifier:
    """
    Simple rule-based regime classification using VIX levels,
    returns, and volatility.  Used as a fallback or for ensemble
    blending with the HMM model.
    """

    # Thresholds calibrated on 2010-2025 market data
    THRESHOLDS = {
        "vix_low": 15,
        "vix_high": 25,
        "vix_extreme": 35,
        "returns_positive": 0.0,
        "returns_negative": -0.001,
        "vol_low": 0.12,
        "vol_high": 0.25,
    }

    def classify(self, vix: float, spy_return: float, realized_vol: float) -> dict:
        """
        Classify current market regime using simple rules.

        Returns:
            regime: Bull / Volatile / Bear / Recovery
            confidence: 0-1
            reason: explanation string
        """
        if vix < self.THRESHOLDS["vix_low"] and spy_return > 0:
            return {
                "regime": "Bull",
                "confidence": 0.80,
                "reason": f"Low VIX ({vix:.1f}) + positive returns",
            }

        if vix > self.THRESHOLDS["vix_high"] and spy_return < self.THRESHOLDS["returns_negative"]:
            return {
                "regime": "Bear",
                "confidence": 0.85,
                "reason": f"High VIX ({vix:.1f}) + negative returns",
            }

        if vix > self.THRESHOLDS["vix_high"] or realized_vol > self.THRESHOLDS["vol_high"]:
            return {
                "regime": "Volatile",
                "confidence": 0.75,
                "reason": f"Elevated VIX ({vix:.1f}) or vol ({realized_vol:.3f})",
            }

        # Recovery: VIX declining from elevated, returns turning positive
        return {
            "regime": "Recovery",
            "confidence": 0.65,
            "reason": f"Moderate VIX ({vix:.1f}), transition conditions",
        }

    def classify_series(self, features: pd.DataFrame) -> pd.DataFrame:
        """Apply classification to a full DataFrame of features."""
        results = []
        for idx, row in features.iterrows():
            result = self.classify(
                vix=row.get("vix", 20),
                spy_return=row.get("spy_returns", 0),
                realized_vol=row.get("realized_vol_21d", 0.15),
            )
            result["date"] = idx
            results.append(result)

        return pd.DataFrame(results).set_index("date")


class EnsembleRegimeClassifier:
    """
    Blends HMM and rule-based classifiers for robust regime detection.
    When they agree, confidence is boosted. When they disagree,
    the ensemble flags uncertainty.
    """

    def __init__(self, hmm_weight: float = 0.70, rules_weight: float = 0.30):
        self.hmm_weight = hmm_weight
        self.rules_weight = rules_weight
        self.rule_classifier = RuleBasedRegimeClassifier()

    def classify(
        self,
        hmm_regime: str,
        hmm_confidence: float,
        vix: float,
        spy_return: float,
        realized_vol: float,
    ) -> dict:
        """
        Ensemble classification combining HMM and rule-based signals.
        """
        rule_result = self.rule_classifier.classify(vix, spy_return, realized_vol)
        rule_regime = rule_result["regime"]
        rule_confidence = rule_result["confidence"]

        if hmm_regime == rule_regime:
            # Agreement → high confidence
            ensemble_confidence = min(
                self.hmm_weight * hmm_confidence + self.rules_weight * rule_confidence + 0.10,
                0.99,
            )
            return {
                "regime": hmm_regime,
                "confidence": ensemble_confidence,
                "agreement": True,
                "hmm_regime": hmm_regime,
                "rule_regime": rule_regime,
            }
        else:
            # Disagreement → use HMM but flag uncertainty
            ensemble_confidence = self.hmm_weight * hmm_confidence
            return {
                "regime": hmm_regime,
                "confidence": ensemble_confidence,
                "agreement": False,
                "hmm_regime": hmm_regime,
                "rule_regime": rule_regime,
                "warning": f"HMM says {hmm_regime}, rules say {rule_regime}",
            }
