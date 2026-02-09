"""
HMM Regime Detector — 4-State Hidden Markov Model

Classifies market regimes into Bull / Volatile / Bear / Recovery
using VIX, SPY returns, realized vol, yield spreads, and credit spreads.
"""

import numpy as np
import pandas as pd
from hmmlearn import hmm
import yaml
import pickle
import logging
from typing import Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class HMMRegimeDetector:
    """
    4-state Gaussian HMM for market regime detection.

    States are automatically labeled based on their statistical
    characteristics (VIX level, return direction, volatility).
    """

    def __init__(self, config_path: str = "config/regime_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.model = hmm.GaussianHMM(
            n_components=self.config["hmm"]["n_states"],
            covariance_type=self.config["hmm"]["covariance_type"],
            n_iter=self.config["hmm"]["n_iter"],
            random_state=self.config["hmm"]["random_state"],
        )
        self.regime_names = self.config["regime_names"]
        self.feature_cols = self.config["features"]
        self.transition_threshold = self.config["transition_threshold"]
        self.fitted = False

    def fit(self, features: pd.DataFrame) -> "HMMRegimeDetector":
        """
        Train HMM on historical features.

        Args:
            features: DataFrame with columns matching config['features']
        """
        X = features[self.feature_cols].dropna().values
        if len(X) < 252:
            raise ValueError(f"Need at least 252 samples, got {len(X)}")

        self.model.fit(X)
        self.fitted = True
        self._label_states(features)

        logger.info(
            f"HMM trained on {len(X)} samples, "
            f"log-likelihood: {self.model.score(X):.2f}"
        )
        return self

    def _label_states(self, features: pd.DataFrame) -> None:
        """
        Assign interpretable labels to HMM states based on
        the mean characteristics of each state.
        """
        X = features[self.feature_cols].dropna().values
        states = self.model.predict(X)
        features_clean = features[self.feature_cols].dropna()

        state_chars = {}
        for state in range(self.model.n_components):
            mask = states == state
            state_chars[state] = {
                "vix_mean": features_clean.loc[mask, "vix"].mean(),
                "spy_returns_mean": features_clean.loc[mask, "spy_returns"].mean(),
                "realized_vol_mean": features_clean.loc[mask, "realized_vol_21d"].mean(),
                "count": mask.sum(),
            }

        # Label based on VIX level and return direction
        state_labels = {}
        assigned = set()

        # Bear: high VIX + negative returns
        bear_state = max(
            state_chars,
            key=lambda s: state_chars[s]["vix_mean"] - state_chars[s]["spy_returns_mean"] * 1000,
        )
        state_labels[bear_state] = "Bear"
        assigned.add(bear_state)

        # Bull: low VIX + positive returns
        bull_state = max(
            (s for s in state_chars if s not in assigned),
            key=lambda s: -state_chars[s]["vix_mean"] + state_chars[s]["spy_returns_mean"] * 1000,
        )
        state_labels[bull_state] = "Bull"
        assigned.add(bull_state)

        # Volatile: high realized vol among remaining
        remaining = [s for s in state_chars if s not in assigned]
        volatile_state = max(
            remaining,
            key=lambda s: state_chars[s]["realized_vol_mean"],
        )
        state_labels[volatile_state] = "Volatile"
        assigned.add(volatile_state)

        # Recovery: whatever is left
        for s in state_chars:
            if s not in assigned:
                state_labels[s] = "Recovery"

        self.regime_names = state_labels
        logger.info(f"State labels assigned: {state_labels}")
        for s, chars in state_chars.items():
            logger.info(
                f"  State {s} ({state_labels[s]}): "
                f"VIX={chars['vix_mean']:.1f}, "
                f"Ret={chars['spy_returns_mean']:.4f}, "
                f"RV={chars['realized_vol_mean']:.3f}, "
                f"N={chars['count']}"
            )

    def predict_regime(self, features: pd.DataFrame) -> Tuple[str, dict]:
        """
        Predict current regime with confidence scores.

        Args:
            features: DataFrame with recent feature history

        Returns:
            (regime_name, metadata_dict)
        """
        if not self.fitted:
            raise ValueError("Model not fitted — call fit() or load_model() first")

        X = features[self.feature_cols].dropna().values
        if len(X) == 0:
            raise ValueError("No valid feature rows after dropna")

        state = self.model.predict(X)[-1]
        _, posteriors = self.model.score_samples(X)
        current_probs = posteriors[-1]

        regime_name = self.regime_names[state]
        confidence = float(current_probs[state])

        # Transition matrix analysis
        trans_mat = self.model.transmat_
        persistence = float(trans_mat[state, state])

        metadata = {
            "state": int(state),
            "regime": regime_name,
            "confidence": confidence,
            "high_confidence": confidence > self.transition_threshold,
            "persistence": persistence,
            "all_probabilities": {
                self.regime_names[i]: float(current_probs[i])
                for i in range(len(current_probs))
            },
            "transition_matrix": trans_mat.tolist(),
        }

        logger.info(
            f"Regime: {regime_name} (conf={confidence:.2f}, "
            f"persist={persistence:.2f})"
        )
        return regime_name, metadata

    def get_regime_history(self, features: pd.DataFrame) -> pd.DataFrame:
        """Get full regime history for backtesting."""
        if not self.fitted:
            raise ValueError("Model not fitted")

        X = features[self.feature_cols].dropna().values
        states = self.model.predict(X)
        _, posteriors = self.model.score_samples(X)

        result = features[self.feature_cols].dropna().copy()
        result["state"] = states
        result["regime"] = [self.regime_names[s] for s in states]
        result["confidence"] = [posteriors[i, states[i]] for i in range(len(states))]

        return result

    def save_model(self, path: str) -> None:
        """Persist trained model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "labels": self.regime_names,
                    "feature_cols": self.feature_cols,
                },
                f,
            )
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        """Load trained model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.regime_names = data["labels"]
        self.feature_cols = data.get("feature_cols", self.feature_cols)
        self.fitted = True
        logger.info(f"Model loaded from {path}")
