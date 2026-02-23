"""
Feature Drift Detector — PSI + KS Tests for Distribution Shift

Monitors whether the live feature distributions have drifted from
the training set. Triggers retrain when drift is significant.

Metrics:
  - PSI (Population Stability Index): >0.1 = moderate, >0.2 = significant
  - KS (Kolmogorov-Smirnov): p < 0.05 = significant distribution shift

Usage:
    # Save reference during training
    detector = DriftDetector()
    detector.save_reference(train_features, "models/feature_reference.pkl")

    # Check drift in production
    detector = DriftDetector.from_reference("models/feature_reference.pkl")
    report = detector.check_drift(current_features)
    if report["should_retrain"]:
        trigger_retrain()
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# PSI thresholds
PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.2

# KS thresholds
KS_ALPHA = 0.05

# Retrain thresholds
RETRAIN_MEAN_PSI = 0.2
RETRAIN_KS_FRACTION = 0.30  # >30% of features with significant KS


class DriftDetector:
    """
    Detects feature distribution drift between training and production data.

    Stores per-feature bin edges and expected proportions from the training set,
    then computes PSI and KS statistics against new data.
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self._reference: Optional[Dict] = None
        self._feature_names: List[str] = []

    def save_reference(
        self, features: pd.DataFrame, path: str = "models/feature_reference.pkl"
    ) -> None:
        """
        Compute and save reference distributions from training features.

        Args:
            features: Training feature DataFrame (rows=samples, cols=features)
            path: Where to save the reference pickle
        """
        reference = {}
        for col in features.columns:
            vals = features[col].dropna().values
            if len(vals) < self.n_bins * 2:
                continue

            # Compute bin edges using quantiles (handles skewed distributions)
            try:
                _, bin_edges = np.histogram(vals, bins=self.n_bins)
                # Use quantile-based bins for better coverage
                percentiles = np.linspace(0, 100, self.n_bins + 1)
                q_edges = np.percentile(vals, percentiles)
                # Ensure unique edges
                q_edges = np.unique(q_edges)
                if len(q_edges) < 3:
                    q_edges = bin_edges

                counts, _ = np.histogram(vals, bins=q_edges)
                proportions = counts / counts.sum()
                # Avoid zero proportions (causes log(0) in PSI)
                proportions = np.clip(proportions, 1e-6, None)
                proportions = proportions / proportions.sum()

                reference[col] = {
                    "bin_edges": q_edges,
                    "proportions": proportions,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "n_samples": len(vals),
                    "raw_values": vals,  # For KS test
                }
            except Exception as e:
                logger.warning(f"Skipping feature {col} for reference: {e}")

        self._reference = reference
        self._feature_names = list(reference.keys())

        # Save to disk
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            pickle.dump({
                "reference": reference,
                "feature_names": self._feature_names,
                "n_bins": self.n_bins,
                "saved_at": pd.Timestamp.now().isoformat(),
            }, f)

        logger.info(
            f"Drift reference saved: {len(reference)} features → {path}"
        )

    @classmethod
    def from_reference(cls, path: str = "models/feature_reference.pkl") -> "DriftDetector":
        """Load a saved reference and return a DriftDetector instance."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        detector = cls(n_bins=data.get("n_bins", 10))
        detector._reference = data["reference"]
        detector._feature_names = data["feature_names"]
        logger.info(
            f"Drift reference loaded: {len(detector._feature_names)} features "
            f"(saved {data.get('saved_at', 'unknown')})"
        )
        return detector

    def compute_psi(self, current_features: pd.DataFrame) -> Dict[str, float]:
        """
        Compute Population Stability Index per feature.

        PSI = Σ (actual_i - expected_i) * ln(actual_i / expected_i)

        Interpretation:
          <0.1  = no significant change
          0.1-0.2 = moderate change, monitor
          >0.2  = significant change, investigate/retrain
        """
        if self._reference is None:
            raise ValueError("No reference loaded. Call save_reference() or from_reference() first.")

        psi_scores = {}
        for col in self._feature_names:
            if col not in current_features.columns:
                continue

            ref = self._reference[col]
            vals = current_features[col].dropna().values
            if len(vals) < 10:
                continue

            try:
                counts, _ = np.histogram(vals, bins=ref["bin_edges"])
                actual = counts / counts.sum()
                actual = np.clip(actual, 1e-6, None)
                actual = actual / actual.sum()

                expected = ref["proportions"]
                # Trim to matching length if bin count differs
                n = min(len(actual), len(expected))
                actual = actual[:n]
                expected = expected[:n]

                psi = float(np.sum((actual - expected) * np.log(actual / expected)))
                psi_scores[col] = psi
            except Exception as e:
                logger.debug(f"PSI computation failed for {col}: {e}")

        return psi_scores

    def compute_ks(self, current_features: pd.DataFrame) -> Dict[str, Dict]:
        """
        Compute Kolmogorov-Smirnov test per feature.

        Returns dict of {feature: {"statistic": float, "p_value": float, "significant": bool}}
        """
        if self._reference is None:
            raise ValueError("No reference loaded.")

        ks_results = {}
        for col in self._feature_names:
            if col not in current_features.columns:
                continue

            ref = self._reference[col]
            ref_vals = ref.get("raw_values")
            if ref_vals is None:
                continue

            curr_vals = current_features[col].dropna().values
            if len(curr_vals) < 10:
                continue

            try:
                stat, p_value = stats.ks_2samp(ref_vals, curr_vals)
                ks_results[col] = {
                    "statistic": float(stat),
                    "p_value": float(p_value),
                    "significant": p_value < KS_ALPHA,
                }
            except Exception as e:
                logger.debug(f"KS test failed for {col}: {e}")

        return ks_results

    def check_drift(self, current_features: pd.DataFrame) -> Dict:
        """
        Run full drift check (PSI + KS) and return actionable report.

        Returns:
            {
                "should_retrain": bool,
                "retrain_reason": str,
                "mean_psi": float,
                "max_psi": float,
                "psi_significant_count": int,
                "ks_significant_fraction": float,
                "top_drifted_features": [...],
                "psi_scores": {...},
                "ks_results": {...},
            }
        """
        psi_scores = self.compute_psi(current_features)
        ks_results = self.compute_ks(current_features)

        # PSI summary
        psi_values = list(psi_scores.values())
        mean_psi = np.mean(psi_values) if psi_values else 0
        max_psi = max(psi_values) if psi_values else 0
        psi_significant = sum(1 for v in psi_values if v > PSI_SIGNIFICANT)

        # KS summary
        ks_sig_count = sum(1 for v in ks_results.values() if v["significant"])
        ks_total = len(ks_results) if ks_results else 1
        ks_sig_fraction = ks_sig_count / ks_total

        # Top drifted features (by PSI)
        top_drifted = sorted(psi_scores.items(), key=lambda x: -x[1])[:10]

        # Retrain decision
        should_retrain = False
        retrain_reason = ""
        if mean_psi > RETRAIN_MEAN_PSI:
            should_retrain = True
            retrain_reason = f"Mean PSI {mean_psi:.3f} > {RETRAIN_MEAN_PSI}"
        elif ks_sig_fraction > RETRAIN_KS_FRACTION:
            should_retrain = True
            retrain_reason = (
                f"{ks_sig_fraction:.0%} of features have significant KS "
                f"(> {RETRAIN_KS_FRACTION:.0%} threshold)"
            )

        report = {
            "should_retrain": should_retrain,
            "retrain_reason": retrain_reason,
            "mean_psi": float(mean_psi),
            "max_psi": float(max_psi),
            "psi_significant_count": psi_significant,
            "ks_significant_fraction": float(ks_sig_fraction),
            "top_drifted_features": [
                {"feature": f, "psi": round(p, 4)} for f, p in top_drifted
            ],
            "psi_scores": {k: round(v, 4) for k, v in psi_scores.items()},
            "ks_results": ks_results,
            "features_checked": len(psi_scores),
        }

        if should_retrain:
            logger.warning(f"DRIFT DETECTED — retrain recommended: {retrain_reason}")
        else:
            logger.info(
                f"Drift check OK: mean PSI={mean_psi:.3f}, "
                f"KS sig={ks_sig_fraction:.0%}"
            )

        return report

    def should_retrain(self, current_features: pd.DataFrame) -> Tuple[bool, str]:
        """Convenience method: returns (should_retrain, reason)."""
        report = self.check_drift(current_features)
        return report["should_retrain"], report["retrain_reason"]
