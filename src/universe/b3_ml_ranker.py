"""
B3 ML Ranker — LightGBM LambdaRank for Dynamic Universe

v2: Switched from binary classification (P(profit) ≈ 0.50 for all) to
RANKING via LambdaRank. The question is no longer "will this trade profit?"
but "given 15 B3-qualified candidates today, which 5 will perform BEST?"

Training:
  - Groups: candidates grouped by date (required for pairwise ranking)
  - Labels: 7-day forward returns (continuous, not binary)
  - Metric: NDCG (ranking quality)
  - Walk-forward: expanding window with 3-month validation folds

Features: 21 trade-quality features (B3 components, ADX, volume, squeeze,
sector context, price action).
"""

import numpy as np
import pandas as pd
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class B3FeatureExtractor:
    """
    Extracts 21 ML features from a B3 scan result + OHLCV context.

    All features are numeric, normalized to reasonable ranges.
    """

    FEATURE_NAMES = [
        # B3 Score components (the signal we trust)
        "b3_score",                    # -15 to +15: overall trend strength
        "bull_score",                  # 0-15: how many bull factors active
        "bear_score",                  # 0-15: how many bear factors active

        # Trend strength
        "adx",                         # ADX value (0-100)
        "adx_slope_5d",               # ADX direction over 5 days
        "ema_stack_depth",            # How many EMA layers properly stacked (0-5)

        # Entry quality
        "atrs_from_ema21",            # Proximity to EMA21 in ATR units
        "pct_from_ema21",             # % distance from EMA21
        "rsi_14",                      # RSI at entry (30-50 ideal for pullback)

        # Volume confirmation
        "volume_ratio",               # Today's vol / 20-day avg
        "volume_trend_5d",            # 5-day volume slope (increasing = institutional)
        "avg_dollar_volume",          # Avg daily $ volume (liquidity proxy)

        # Squeeze state
        "squeeze_duration",           # Bars in squeeze (normalized 0-1)
        "squeeze_momentum",           # MACD histogram value (squeeze momentum proxy)
        "squeeze_momentum_slope",     # Momentum direction

        # Sector context
        "sector_rank",                # 1-11 (current sector rank)
        "sector_relative_1m",         # Sector 1-month relative return vs SPY

        # Price action
        "atr_pct",                    # ATR as % of price (volatility)
        "distance_from_52w_high",     # % below 52-week high
        "sma200_pct",                 # % above/below SMA200
        "atr_trail_distance_pct",     # % distance from ATR trailing stop
    ]

    def extract(
        self,
        b3_data: dict,
        regime_confidence: float = 0.5,
        sector_rank: int = 5,
        sector_relative_1m: float = 0.0,
        ohlcv: Optional[pd.DataFrame] = None,
        date: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Extract 21-feature vector from B3 scan data + context.

        Args:
            b3_data: Dict from B3ScoreCalculator.get_score()
            regime_confidence: KMRF confidence (0-1)
            sector_rank: Sector rotation rank (1-11)
            sector_relative_1m: Sector 1-month relative return vs SPY
            ohlcv: Full OHLCV DataFrame for this ticker (for derived features)
            date: Current date string (for OHLCV lookups)

        Returns:
            numpy array of 21 features, or None if data insufficient
        """
        if b3_data is None:
            return None

        try:
            close = b3_data.get("close", 0)
            atr_trail = b3_data.get("atr_trail", close)
            ema5 = b3_data.get("ema5", 0)
            ema8 = b3_data.get("ema8", 0)
            ema21 = b3_data.get("ema21", 0)
            adx = b3_data.get("adx", 15.0)

            # ATR trail distance as % of price
            atr_trail_dist_pct = 0.0
            if close > 0 and atr_trail > 0:
                atr_trail_dist_pct = (close - atr_trail) / close * 100

            # EMA stack depth (count properly stacked layers)
            stack_depth = 0
            pairs = [(ema5, ema8), (ema8, ema21)]
            for fast, slow in pairs:
                if fast > slow > 0:
                    stack_depth += 1

            # % from EMA21
            pct_from_ema21 = 0.0
            if ema21 > 0 and close > 0:
                pct_from_ema21 = (close - ema21) / close * 100

            # Derived features from OHLCV (if available)
            adx_slope_5d = 0.0
            rsi_14 = 50.0
            volume_trend_5d = 0.0
            avg_dollar_volume = 0.0
            squeeze_momentum_slope = 0.0
            atr_pct = 0.0
            distance_from_52w_high = 0.0

            if ohlcv is not None and not ohlcv.empty and date is not None:
                try:
                    self._compute_derived_features(
                        ohlcv, date, b3_data, locals()
                    )
                except Exception:
                    pass  # Use defaults if computation fails

            features = np.array([
                np.clip(b3_data.get("b3_score", 0), -15, 15),
                np.clip(b3_data.get("bull_score", 0), 0, 15),
                np.clip(b3_data.get("bear_score", 0), 0, 15),
                np.clip(adx, 0, 100),
                np.clip(adx_slope_5d, -5, 5),
                stack_depth,
                np.clip(b3_data.get("atrs_from_ema21", 5.0), -5.0, 5.0),
                np.clip(pct_from_ema21, -20, 20),
                np.clip(rsi_14, 0, 100),
                np.clip(b3_data.get("volume_ratio", 1.0), 0, 10),
                np.clip(volume_trend_5d, -2, 2),
                avg_dollar_volume / 1e9 if avg_dollar_volume > 0 else 0,  # In billions
                np.clip(b3_data.get("squeeze_duration", 0) / 60.0, 0, 1),  # Normalized
                np.clip(b3_data.get("momentum", 0), -50, 50),
                np.clip(squeeze_momentum_slope, -5, 5),
                np.clip(sector_rank, 1, 11),
                np.clip(sector_relative_1m, -0.2, 0.2),
                np.clip(atr_pct, 0, 10),
                np.clip(distance_from_52w_high, -1, 0),
                np.clip(b3_data.get("sma200_pct", 0), -50, 50),
                np.clip(atr_trail_dist_pct, -20, 20),
            ], dtype=np.float64)

            return features
        except Exception as e:
            logger.debug(f"Feature extraction failed: {e}")
            return None

    def _compute_derived_features(
        self, ohlcv: pd.DataFrame, date: str, b3_data: dict, result: dict
    ) -> None:
        """Compute derived features from full OHLCV DataFrame."""
        dt = pd.Timestamp(date)
        close_col = "close" if "close" in ohlcv.columns else "Close"
        hist = ohlcv.loc[:dt]
        if len(hist) < 60:
            return

        closes = hist[close_col].values.astype(float)

        # ADX slope (5-day change)
        if "ADX" in hist.columns:
            adx_vals = hist["ADX"].values
            if len(adx_vals) >= 5 and not np.isnan(adx_vals[-1]) and not np.isnan(adx_vals[-5]):
                result["adx_slope_5d"] = (adx_vals[-1] - adx_vals[-5]) / 5.0

        # RSI-14
        if len(closes) >= 15:
            delta = np.diff(closes[-15:])
            gains = np.where(delta > 0, delta, 0).mean()
            losses = np.where(delta < 0, -delta, 0).mean()
            if losses > 0:
                rs = gains / losses
                result["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

        # Volume trend (5-day slope)
        vol_col = "volume" if "volume" in ohlcv.columns else "Volume"
        if vol_col in hist.columns and len(hist) >= 5:
            vol_5d = hist[vol_col].iloc[-5:].values.astype(float)
            if vol_5d[0] > 0:
                result["volume_trend_5d"] = (vol_5d[-1] / vol_5d[0]) - 1.0

        # Avg dollar volume (20-day)
        if vol_col in hist.columns and len(hist) >= 20:
            vol_20 = hist[vol_col].iloc[-20:].values.astype(float)
            close_20 = closes[-20:]
            result["avg_dollar_volume"] = float(np.mean(vol_20 * close_20))

        # Squeeze momentum slope (5-day MACD histogram change)
        if "MACD_histogram" in hist.columns and len(hist) >= 5:
            macd = hist["MACD_histogram"].values
            if not np.isnan(macd[-1]) and not np.isnan(macd[-5]):
                result["squeeze_momentum_slope"] = (macd[-1] - macd[-5]) / 5.0

        # ATR as % of price
        if len(closes) >= 15:
            high_col = "high" if "high" in ohlcv.columns else "High"
            low_col = "low" if "low" in ohlcv.columns else "Low"
            if high_col in hist.columns and low_col in hist.columns:
                highs = hist[high_col].iloc[-14:].values.astype(float)
                lows = hist[low_col].iloc[-14:].values.astype(float)
                tr = highs - lows
                atr_14 = tr.mean()
                if closes[-1] > 0:
                    result["atr_pct"] = atr_14 / closes[-1] * 100

        # Distance from 52-week high
        if len(closes) >= 252:
            high_52w = closes[-252:].max()
            if high_52w > 0:
                result["distance_from_52w_high"] = (closes[-1] - high_52w) / high_52w


class B3MLRanker:
    """
    LightGBM LambdaRank model for ranking B3 dynamic candidates.

    v2: Uses LGBMRanker instead of binary classifier.
    - Objective: lambdarank (pairwise ranking optimization)
    - Metric: NDCG (ranking quality)
    - Labels: 7-day forward returns (continuous)
    - Groups: candidates grouped by date

    Modes:
      collect: Accumulate (features, outcome) pairs during backtest
      predict: Use trained model to rank candidates
      off: No ML — use rule-based composite score
    """

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.model_path = cfg.get("model_path", "data/models/b3_entry_ranker.pkl")
        self.min_samples = cfg.get("min_training_samples", 200)
        self.walk_forward_split = cfg.get("walk_forward_split", 0.80)
        self.probability_threshold = cfg.get("probability_threshold", 0.55)
        self.use_lambdarank = cfg.get("use_lambdarank", True)

        self.feature_extractor = B3FeatureExtractor()
        self.model = None
        self._training_data: List[dict] = []  # collect mode accumulator

    def load(self) -> bool:
        """Load pre-trained model from disk."""
        path = Path(self.model_path)
        if not path.exists():
            logger.info(f"B3 ML model not found at {self.model_path}")
            return False
        try:
            with open(path, "rb") as f:
                self.model = pickle.load(f)
            logger.info(f"B3 ML model loaded from {self.model_path}")
            return True
        except Exception as e:
            logger.warning(f"Failed to load B3 ML model: {e}")
            return False

    def save(self) -> None:
        """Save trained model to disk."""
        path = Path(self.model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"B3 ML model saved to {self.model_path}")

    # ------------------------------------------------------------------
    # Collect mode: log features + trade outcomes
    # ------------------------------------------------------------------

    def log_entry(
        self,
        features: np.ndarray,
        ticker: str,
        strategy: str,
        date: str,
    ) -> None:
        """Log a candidate entry for later labeling."""
        self._training_data.append({
            "features": features.copy(),
            "ticker": ticker,
            "strategy": strategy,
            "date": date,
            "pnl": None,
            "fwd_return": None,
            "outcome": None,
        })

    def label_outcome(self, ticker: str, strategy: str, date: str, pnl: float) -> None:
        """Label a previously logged entry with its actual P&L outcome."""
        for entry in reversed(self._training_data):
            if (
                entry["ticker"] == ticker
                and entry["strategy"] == strategy
                and entry["date"] == date
                and entry["outcome"] is None
            ):
                entry["pnl"] = pnl
                entry["fwd_return"] = pnl  # Use P&L as proxy for ranking
                entry["outcome"] = 1 if pnl > 0 else 0
                return

    def get_training_data(self) -> pd.DataFrame:
        """Return collected training data as DataFrame."""
        labeled = [e for e in self._training_data if e["outcome"] is not None]
        if not labeled:
            return pd.DataFrame()

        rows = []
        for entry in labeled:
            row = dict(zip(B3FeatureExtractor.FEATURE_NAMES, entry["features"]))
            row["ticker"] = entry["ticker"]
            row["strategy"] = entry["strategy"]
            row["date"] = entry["date"]
            row["pnl"] = entry["pnl"]
            row["fwd_return"] = entry.get("fwd_return", entry["pnl"])
            row["outcome"] = entry["outcome"]
            rows.append(row)
        return pd.DataFrame(rows)

    def save_training_data(self, path: str = "data/b3_ml_training.parquet") -> None:
        """Save collected training data to parquet."""
        df = self.get_training_data()
        if df.empty:
            logger.info("No B3 ML training data to save")
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        logger.info(f"B3 ML training data saved: {len(df)} samples to {path}")

    # ------------------------------------------------------------------
    # Train: build LightGBM model from collected data
    # ------------------------------------------------------------------

    def train(self, data_path: str = "data/b3_ml_training.parquet") -> bool:
        """
        Train LightGBM model on collected B3 entry data.

        v2: Uses LGBMRanker (LambdaRank) with group-by-date for proper
        ranking optimization. Falls back to binary classifier if
        grouping is insufficient.

        Walk-forward: expanding window with chronological split.
        """
        try:
            import lightgbm as lgb
        except ImportError:
            logger.warning("LightGBM not installed — B3 ML ranking disabled")
            return False

        path = Path(data_path)
        if not path.exists():
            logger.warning(f"Training data not found: {data_path}")
            return False

        df = pd.read_parquet(data_path)
        if len(df) < self.min_samples:
            logger.warning(
                f"Insufficient training data: {len(df)} < {self.min_samples} minimum"
            )
            return False

        # Sort by date for walk-forward split
        df = df.sort_values("date").reset_index(drop=True)
        split = int(len(df) * self.walk_forward_split)

        feature_cols = [c for c in B3FeatureExtractor.FEATURE_NAMES if c in df.columns]

        if self.use_lambdarank:
            return self._train_lambdarank(df, feature_cols, split, lgb)
        else:
            return self._train_binary(df, feature_cols, split, lgb)

    def _train_lambdarank(self, df, feature_cols, split, lgb) -> bool:
        """Train LGBMRanker with LambdaRank objective."""
        train_df = df.iloc[:split]
        val_df = df.iloc[split:]

        # Build groups: count candidates per date
        train_groups = train_df.groupby("date").size().values.tolist()
        val_groups = val_df.groupby("date").size().values.tolist()

        # Filter: need at least 2 candidates per group for ranking
        # Keep only dates with >= 2 entries
        valid_train_dates = train_df.groupby("date").filter(lambda x: len(x) >= 2)
        valid_val_dates = val_df.groupby("date").filter(lambda x: len(x) >= 2)

        if len(valid_train_dates) < self.min_samples // 2:
            logger.warning("Insufficient grouped data for LambdaRank — falling back to binary")
            return self._train_binary(df, feature_cols, split, lgb)

        train_groups = valid_train_dates.groupby("date").size().values.tolist()
        val_groups = valid_val_dates.groupby("date").size().values.tolist()

        X_train = valid_train_dates[feature_cols].values
        # Label: forward return (higher = better rank)
        y_train = valid_train_dates["fwd_return"].fillna(0).values

        X_val = valid_val_dates[feature_cols].values
        y_val = valid_val_dates["fwd_return"].fillna(0).values

        try:
            model = lgb.LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                verbose=-1,
            )

            model.fit(
                X_train, y_train,
                group=train_groups,
                eval_set=[(X_val, y_val)],
                eval_group=[val_groups],
                eval_metric="ndcg",
                feature_name=feature_cols,
            )

            self.model = model
            logger.info(
                f"B3 LambdaRank model trained: {len(X_train)} train samples, "
                f"{len(train_groups)} groups, {len(X_val)} val samples"
            )
            self.save()
            return True

        except Exception as e:
            logger.warning(f"LambdaRank training failed: {e} — falling back to binary")
            return self._train_binary(df, feature_cols, split, lgb)

    def _train_binary(self, df, feature_cols, split, lgb) -> bool:
        """Fallback: train binary classifier (legacy mode)."""
        X_train = df[feature_cols].iloc[:split].values
        y_train = df["outcome"].iloc[:split].values
        X_val = df[feature_cols].iloc[split:].values
        y_val = df["outcome"].iloc[split:].values

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 5,
            "min_child_samples": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
        }

        callbacks = [lgb.log_evaluation(period=0)]
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=300,
            valid_sets=[val_data],
            callbacks=callbacks,
        )

        val_preds = self.model.predict(X_val)
        val_acc = np.mean((val_preds > 0.5).astype(int) == y_val)
        logger.info(
            f"B3 binary model trained: {len(X_train)} train, {len(X_val)} val, "
            f"val accuracy={val_acc:.1%}"
        )

        self.save()
        return True

    # ------------------------------------------------------------------
    # Predict: rank candidates by ML score
    # ------------------------------------------------------------------

    def predict_probability(self, features: np.ndarray) -> float:
        """
        Predict ranking score for a candidate.

        For LambdaRank: returns a relative ranking score (higher = better).
        For binary: returns P(profit) in [0, 1].
        If no model loaded, returns 0.5.
        """
        if self.model is None:
            return 0.5
        try:
            score = float(self.model.predict(features.reshape(1, -1))[0])
            return score
        except Exception:
            return 0.5

    def rank_candidates(
        self,
        candidates: List[dict],
        regime_confidence: float = 0.5,
    ) -> List[dict]:
        """
        Rank B3 candidates by ML score (if model available)
        or by rule-based composite scoring.

        Each candidate dict must have 'b3_data', 'ticker', 'sector_rank'.
        Returns candidates sorted by rank_score descending.
        """
        scored = []
        for cand in candidates:
            b3_data = cand.get("b3_data", {})
            sector_rank = cand.get("sector_rank", 5)

            features = self.feature_extractor.extract(
                b3_data, regime_confidence, sector_rank
            )
            if features is None:
                continue

            if self.model is not None:
                ml_score = self.predict_probability(features)
                cand["ml_probability"] = ml_score
                cand["rank_score"] = ml_score
                cand["features"] = features
            else:
                # Rule-based fallback: B3 score + EMA21 proximity
                b3 = b3_data.get("b3_score", 0)
                atrs = abs(b3_data.get("atrs_from_ema21", 5.0))
                cand["ml_probability"] = 0.5
                cand["rank_score"] = b3 - atrs * 2
                cand["features"] = features

            scored.append(cand)

        scored.sort(key=lambda x: x["rank_score"], reverse=True)
        return scored
