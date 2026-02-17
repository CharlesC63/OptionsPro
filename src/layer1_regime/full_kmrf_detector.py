"""
Full KMRF Regime Detector — KAMA + MSR + Random Forest

Based on Pomorski & Gorse (2023) "Improving Portfolio Performance Using
a Novel Method for Predicting Financial Regimes" (UCL).

Three-layer architecture:
  Layer 1: KAMA — trend direction via Efficiency Ratio
  Layer 2: MSR — volatility regime (low/high variance) via Markov Switching
  Layer 3: RF  — next-day regime prediction from 60+ technical features

5 regimes: Bull, Bull_Volatile, Bear, Bear_Mild, Sideways
"""

import numpy as np
import pandas as pd
import logging
import warnings
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class FullKMRFDetector:
    """
    5-state regime predictor using KAMA + MSR + Random Forest.

    States:
      Bull          — KAMA up + low variance (calm uptrend)
      Bull_Volatile — KAMA up + high variance (volatile uptrend)
      Bear          — KAMA down + high variance (crash/panic)
      Bear_Mild     — KAMA down + low variance (grinding decline)
      Sideways      — low ER / flat KAMA (range-bound)

    Interface is drop-in compatible with KMRFRegimeDetector:
      predict_regime(features, spy_close) -> (regime_name, metadata_dict)
    """

    REGIMES = ["Bull", "Bull_Volatile", "Bear", "Bear_Mild", "Sideways"]
    LABEL_MAP = {"Bull": 0, "Bull_Volatile": 1, "Bear": 2, "Bear_Mild": 3, "Sideways": 4}
    LABEL_MAP_INV = {v: k for k, v in LABEL_MAP.items()}

    def __init__(self, config: dict = None):
        cfg = config or {}

        # KAMA parameters
        self.kama_period = cfg.get("kama_period", 10)
        self.kama_fast = cfg.get("kama_fast", 2)
        self.kama_slow = cfg.get("kama_slow", 30)
        self.er_flat_threshold = cfg.get("kama_er_flat_threshold", 0.10)

        # MSR parameters
        self.msr_k_regimes = cfg.get("msr_k_regimes", 2)
        self.msr_fallback_rv_pct = cfg.get("msr_fallback_rv_percentile", 75)

        # RF parameters (from KMRF paper Table 2)
        self.rf_params = {
            "n_estimators": cfg.get("rf_n_estimators", 220),
            "max_depth": cfg.get("rf_max_depth", 13),
            "min_samples_split": cfg.get("rf_min_samples_split", 76),
            "min_samples_leaf": cfg.get("rf_min_samples_leaf", 34),
            "max_features": cfg.get("rf_max_features", "sqrt"),
            "class_weight": cfg.get("rf_class_weight", "balanced"),
            "random_state": cfg.get("rf_random_state", 42),
            "n_jobs": -1,
        }

        self.rf_model = None
        self.is_trained = False
        self.feature_names = None
        self._msr_hv_threshold = None  # fallback RV threshold

    # ==================================================================
    # KAMA computation (reused from kmrf_detector.py)
    # ==================================================================

    def _compute_kama(self, prices: np.ndarray) -> np.ndarray:
        n = len(prices)
        if n < self.kama_period + 1:
            return prices.copy()

        fast_sc = 2.0 / (self.kama_fast + 1)
        slow_sc = 2.0 / (self.kama_slow + 1)

        kama = np.full(n, np.nan)
        kama[self.kama_period] = prices[self.kama_period]

        for i in range(self.kama_period + 1, n):
            direction = abs(prices[i] - prices[i - self.kama_period])
            volatility = np.sum(
                np.abs(np.diff(prices[i - self.kama_period : i + 1]))
            )
            er = direction / volatility if volatility > 0 else 0.0
            sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
            kama[i] = kama[i - 1] + sc * (prices[i] - kama[i - 1])

        return kama

    def _efficiency_ratio_series(self, prices: np.ndarray) -> np.ndarray:
        """Compute ER for every valid index."""
        n = len(prices)
        er = np.zeros(n)
        for i in range(self.kama_period, n):
            direction = abs(prices[i] - prices[i - self.kama_period])
            volatility = np.sum(
                np.abs(np.diff(prices[i - self.kama_period : i + 1]))
            )
            er[i] = direction / volatility if volatility > 0 else 0.0
        return er

    def _kama_direction_series(self, kama: np.ndarray, lookback: int = 5) -> np.ndarray:
        """KAMA direction: sign(KAMA[t] - KAMA[t-lookback])."""
        direction = np.zeros(len(kama))
        for i in range(lookback, len(kama)):
            if np.isnan(kama[i]) or np.isnan(kama[i - lookback]):
                continue
            direction[i] = np.sign(kama[i] - kama[i - lookback])
        return direction

    # ==================================================================
    # MSR (Markov Switching Regression)
    # ==================================================================

    def _fit_msr(self, returns: np.ndarray) -> Optional[np.ndarray]:
        """
        Fit 2-state MSR on returns. Returns high-vol probability per day.
        Falls back to realized-vol threshold if MSR fails to converge.
        """
        try:
            from statsmodels.tsa.regime_switching.markov_regression import (
                MarkovRegression,
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = MarkovRegression(
                    returns,
                    k_regimes=self.msr_k_regimes,
                    switching_variance=True,
                )
                results = model.fit(maxiter=200, disp=False)

            # Identify which state is high-vol
            variances = []
            for i in range(self.msr_k_regimes):
                key = f"sigma2[{i}]"
                if key in results.params:
                    variances.append(results.params[key])
                else:
                    variances.append(0.0)
            hv_state = int(np.argmax(variances))

            smoothed = results.smoothed_marginal_probabilities
            # statsmodels may return DataFrame or numpy array
            if hasattr(smoothed, 'values'):
                hv_prob = smoothed[hv_state].values
            elif isinstance(smoothed, np.ndarray):
                hv_prob = smoothed[:, hv_state] if smoothed.ndim == 2 else smoothed
            else:
                hv_prob = np.array(smoothed[hv_state])
            return hv_prob

        except Exception as e:
            logger.warning(f"MSR fit failed: {e} — using RV fallback")
            return None

    def _rv_fallback(self, returns: np.ndarray, window: int = 21) -> np.ndarray:
        """Fallback: high-vol = RV above 75th percentile of rolling 21d vol."""
        rv = pd.Series(returns).rolling(window).std().values * np.sqrt(252)
        valid = rv[~np.isnan(rv)]
        if len(valid) == 0:
            return np.zeros(len(returns))
        threshold = np.percentile(valid, self.msr_fallback_rv_pct)
        self._msr_hv_threshold = threshold
        hv_prob = np.where(rv > threshold, 0.8, 0.2)
        hv_prob[:window] = 0.2
        return hv_prob

    # ==================================================================
    # Label generation
    # ==================================================================

    def _generate_labels(
        self,
        prices: np.ndarray,
        returns: np.ndarray,
        hv_prob: np.ndarray,
    ) -> np.ndarray:
        """
        Generate 5-state regime labels from KAMA direction + MSR vol.

        No look-ahead: labels[t] uses only KAMA[t] and hv_prob[t].
        """
        kama = self._compute_kama(prices)
        er = self._efficiency_ratio_series(prices)
        kama_dir = self._kama_direction_series(kama, lookback=10)

        n = len(prices)
        labels = np.full(n, self.LABEL_MAP["Sideways"])

        for i in range(self.kama_period + 10, n):
            is_hv = hv_prob[i] > 0.5 if i < len(hv_prob) else False
            is_flat = er[i] < self.er_flat_threshold

            if is_flat:
                labels[i] = self.LABEL_MAP["Sideways"]
            elif kama_dir[i] > 0 and not is_hv:
                labels[i] = self.LABEL_MAP["Bull"]
            elif kama_dir[i] > 0 and is_hv:
                labels[i] = self.LABEL_MAP["Bull_Volatile"]
            elif kama_dir[i] < 0 and is_hv:
                labels[i] = self.LABEL_MAP["Bear"]
            elif kama_dir[i] < 0 and not is_hv:
                labels[i] = self.LABEL_MAP["Bear_Mild"]
            else:
                labels[i] = self.LABEL_MAP["Sideways"]

        return labels

    # ==================================================================
    # Feature engineering
    # ==================================================================

    def _build_features(self, ohlcv: pd.DataFrame, external: dict = None) -> pd.DataFrame:
        """
        Build 60+ technical features for the Random Forest.
        All features are trailing (no look-ahead).
        """
        close = ohlcv["close"]
        high = ohlcv["high"]
        low = ohlcv["low"]
        volume = ohlcv["volume"]
        returns = close.pct_change()

        features = pd.DataFrame(index=ohlcv.index)

        # --- Returns & Momentum ---
        for p in [1, 5, 10, 21, 63]:
            features[f"return_{p}d"] = close.pct_change(p)

        # Cumulative returns
        features["cum_ret_21d"] = returns.rolling(21).sum()
        features["cum_ret_63d"] = returns.rolling(63).sum()

        # --- Volatility ---
        for p in [5, 10, 21, 63]:
            features[f"vol_{p}d"] = returns.rolling(p).std() * np.sqrt(252)

        # Vol ratios
        features["vol_ratio_5_21"] = features["vol_5d"] / features["vol_21d"].replace(0, np.nan)
        features["vol_ratio_10_63"] = features["vol_10d"] / features["vol_63d"].replace(0, np.nan)

        # Garman-Klass volatility
        log_hl = np.log(high / low) ** 2
        log_co = np.log(close / close.shift(1)) ** 2
        gk_inner = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        features["gk_vol_21"] = np.sqrt(gk_inner.rolling(21).mean() * 252)

        # --- KAMA Features ---
        prices_arr = close.values.astype(float)
        er_arr = self._efficiency_ratio_series(prices_arr)
        features["er_10"] = er_arr

        # ER with period=20
        er20 = np.zeros(len(prices_arr))
        for i in range(20, len(prices_arr)):
            d = abs(prices_arr[i] - prices_arr[i - 20])
            v = np.sum(np.abs(np.diff(prices_arr[i - 20 : i + 1])))
            er20[i] = d / v if v > 0 else 0.0
        features["er_20"] = er20

        kama = self._compute_kama(prices_arr)
        kama_dir = self._kama_direction_series(kama, 5)
        features["kama_dir_5"] = kama_dir
        features["kama_dir_10"] = self._kama_direction_series(kama, 10)

        # Price relative to KAMA
        features["price_vs_kama"] = (close.values - kama) / np.where(kama > 0, kama, np.nan)

        # --- RSI ---
        for period in [14, 21]:
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / loss.replace(0, np.nan)
            features[f"rsi_{period}"] = 100 - (100 / (1 + rs))

        # --- Moving Average Crossovers ---
        for fast, slow in [(5, 21), (10, 50), (21, 63)]:
            sma_fast = close.rolling(fast).mean()
            sma_slow = close.rolling(slow).mean()
            features[f"ma_cross_{fast}_{slow}"] = (sma_fast - sma_slow) / sma_slow.replace(0, np.nan)

        # Price vs SMAs
        features["price_vs_sma50"] = close / close.rolling(50).mean() - 1
        features["price_vs_sma200"] = close / close.rolling(200).mean() - 1

        # --- ADX ---
        features["adx_14"] = self._compute_adx(high, low, close, 14)
        features["adx_21"] = self._compute_adx(high, low, close, 21)

        # --- Volume ---
        features["vol_ratio_10d"] = volume / volume.rolling(10).mean().replace(0, np.nan)
        features["vol_ratio_21d"] = volume / volume.rolling(21).mean().replace(0, np.nan)

        # OBV slope
        obv = (np.sign(close.diff()) * volume).cumsum()
        features["obv_slope_10"] = obv.diff(10) / 10
        features["obv_slope_21"] = obv.diff(21) / 21

        # --- Energy Ratio (from tsfresh, top feature in KMRF paper) ---
        for chunk in [5, 10]:
            energy = (returns ** 2).rolling(chunk).sum()
            total = (returns ** 2).rolling(63).sum()
            features[f"energy_ratio_{chunk}"] = energy / total.replace(0, np.nan)

        # --- Linear regression slopes ---
        for period in [10, 21]:
            x = np.arange(period, dtype=float)
            features[f"linreg_slope_{period}"] = close.rolling(period).apply(
                lambda y: np.polyfit(x, y.values, 1)[0] if len(y) == period else np.nan,
                raw=False,
            )

        # --- External features ---
        if external:
            for name, series in external.items():
                aligned = series.reindex(ohlcv.index, method="ffill")
                features[name] = aligned

                # VIX-specific derived features
                if name == "vix":
                    features["vix_pct_rank"] = aligned.rolling(252).apply(
                        lambda w: (w.iloc[:-1] < w.iloc[-1]).sum() / max(len(w) - 1, 1)
                        if len(w) > 1 else 0.5,
                        raw=False,
                    )
                    features["vix_slope_5d"] = aligned.pct_change(5)
                    features["vix_slope_10d"] = aligned.pct_change(10)

                # Yield/credit spread changes
                if name in ("yield_spread_10y_3m", "credit_spread_hy_ig"):
                    features[f"{name}_chg_21d"] = aligned.diff(21)

        return features

    def _compute_adx(self, high, low, close, period):
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)

        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr.replace(0, np.nan))
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr.replace(0, np.nan))
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
        return dx.rolling(period).mean()

    # ==================================================================
    # Training
    # ==================================================================

    def train(
        self,
        spy_ohlcv: pd.DataFrame,
        vix: pd.Series,
        yield_spread: pd.Series = None,
        credit_spread: pd.Series = None,
        cutoff_date: str = None,
    ) -> None:
        """
        Train the KMRF model on historical data.

        Args:
            spy_ohlcv: SPY OHLCV DataFrame (must include close, high, low, volume)
            vix: VIX index series
            yield_spread: 10Y-3M yield spread (optional)
            credit_spread: HY-IG credit spread (optional)
            cutoff_date: Only use data strictly before this date (prevent leakage)
        """
        from sklearn.ensemble import RandomForestClassifier

        # Filter to pre-cutoff data
        if cutoff_date:
            dt = pd.Timestamp(cutoff_date)
            spy_ohlcv = spy_ohlcv.loc[:dt].iloc[:-1]  # strictly before

        if len(spy_ohlcv) < 400:
            raise ValueError(
                f"Insufficient training data: {len(spy_ohlcv)} rows (need >= 400)"
            )

        # Ensure OHLCV columns
        required = ["close", "high", "low", "volume"]
        for col in required:
            if col not in spy_ohlcv.columns:
                raise ValueError(f"Missing column in spy_ohlcv: {col}")

        logger.info(
            f"Training Full KMRF on {len(spy_ohlcv)} bars "
            f"({spy_ohlcv.index[0].date()} to {spy_ohlcv.index[-1].date()})"
        )

        prices = spy_ohlcv["close"].values.astype(float)
        returns = spy_ohlcv["close"].pct_change().dropna().values

        # Step 1: MSR or fallback
        hv_prob = self._fit_msr(returns)
        if hv_prob is None:
            hv_prob = self._rv_fallback(returns)
        # Align hv_prob to prices (returns has 1 fewer element)
        hv_prob_aligned = np.zeros(len(prices))
        hv_prob_aligned[1:1 + len(hv_prob)] = hv_prob

        # Step 2: Generate labels
        labels = self._generate_labels(prices, returns, hv_prob_aligned)

        # Step 3: Build features
        # Guard against empty or all-NaN series — they contaminate feature rows
        # and cause "0 valid samples" after NaN removal. Also guard against
        # incompatible index dtypes (empty pd.Series has int64 RangeIndex).
        def _has_data(s):
            return s is not None and len(s) > 0 and not s.isna().all()

        external = {}
        if _has_data(vix):
            external["vix"] = vix
        if _has_data(yield_spread):
            external["yield_spread_10y_3m"] = yield_spread
        if _has_data(credit_spread):
            external["credit_spread_hy_ig"] = credit_spread

        feature_df = self._build_features(spy_ohlcv, external)
        self.feature_names = feature_df.columns.tolist()

        # Step 4: Align labels and features
        # Features have NaN rows at the start (due to rolling windows)
        valid_mask = feature_df.notna().all(axis=1)
        feature_df = feature_df[valid_mask]
        aligned_labels = labels[valid_mask.values]

        if len(feature_df) < 200:
            raise ValueError(
                f"Only {len(feature_df)} valid samples after feature NaN removal"
            )

        # Step 5: Shift labels by 1 day (predict tomorrow's regime from today)
        X = feature_df.values[:-1]
        y = aligned_labels[1:]

        # Log label distribution
        unique, counts = np.unique(y, return_counts=True)
        dist = {self.LABEL_MAP_INV.get(u, "?"): int(c) for u, c in zip(unique, counts)}
        logger.info(f"Training label distribution: {dist}")

        # Step 6: Train Random Forest
        base_rf = RandomForestClassifier(**self.rf_params)
        base_rf.fit(X, y)

        # Step 7: Calibrate RF probabilities with isotonic regression (v3.4)
        # Raw RF predict_proba tends to cluster around ~0.40-0.45 for minority
        # classes, causing excessive fallback to rule-based KMRF. Isotonic
        # calibration spreads confidence over [0, 1] to reflect true accuracy.
        try:
            from sklearn.calibration import CalibratedClassifierCV

            if len(X) >= 300:
                calibrated = CalibratedClassifierCV(
                    base_rf, method='isotonic', cv=3
                )
                calibrated.fit(X, y)
                self.rf_model = calibrated
                self._base_rf = base_rf  # keep for feature importances
                logger.info(
                    f"RF calibrated (isotonic, 3-fold) on {len(X)} samples"
                )
            else:
                self.rf_model = base_rf
                self._base_rf = base_rf
                logger.info("Skipped calibration (insufficient data)")
        except Exception as e:
            logger.warning(f"RF calibration failed: {e} — using uncalibrated")
            self.rf_model = base_rf
            self._base_rf = base_rf

        self.is_trained = True

        # Log top feature importances (from base RF)
        importances = self._base_rf.feature_importances_
        top_idx = np.argsort(importances)[-10:][::-1]
        top_feats = [(self.feature_names[i], round(importances[i], 4)) for i in top_idx]
        logger.info(f"Top 10 features: {top_feats}")

    # ==================================================================
    # Prediction
    # ==================================================================

    def predict_regime(
        self,
        features: pd.DataFrame,
        spy_close: pd.Series,
    ) -> Tuple[str, dict]:
        """
        Predict current regime. Drop-in replacement for KMRFRegimeDetector.

        Args:
            features: DataFrame from data_loader.get_regime_features_for_date()
                      Must include: spy_close, spy_returns, realized_vol_21d, vix,
                      and optionally: spy_high, spy_low, spy_volume,
                      yield_spread_10y_3m, credit_spread_hy_ig
            spy_close: SPY close price series (for KAMA)

        Returns:
            (regime_name, metadata_dict)
        """
        if not self.is_trained:
            return "Sideways", {"confidence": 0.50, "reason": "Model not trained"}

        if features.empty or spy_close.empty:
            return "Sideways", {"confidence": 0.50, "reason": "No data"}

        # Build OHLCV-like DataFrame for feature builder
        ohlcv = pd.DataFrame(index=features.index)
        ohlcv["close"] = features["spy_close"] if "spy_close" in features.columns else spy_close
        ohlcv["high"] = features.get("spy_high", ohlcv["close"])
        ohlcv["low"] = features.get("spy_low", ohlcv["close"])
        ohlcv["volume"] = features.get("spy_volume", 0)

        # External features
        external = {}
        if "vix" in features.columns:
            external["vix"] = features["vix"]
        if "yield_spread_10y_3m" in features.columns:
            external["yield_spread_10y_3m"] = features["yield_spread_10y_3m"]
        if "credit_spread_hy_ig" in features.columns:
            external["credit_spread_hy_ig"] = features["credit_spread_hy_ig"]

        try:
            feature_df = self._build_features(ohlcv, external)

            # Align to training features: keep only training columns,
            # pad missing columns with 0 (e.g. macro features absent at
            # prediction time when no FRED_API_KEY).
            aligned = pd.DataFrame(index=feature_df.index)
            for col in self.feature_names:
                if col in feature_df.columns:
                    aligned[col] = feature_df[col]
                else:
                    aligned[col] = 0.0  # neutral pad for missing features

            # Take last valid row (only check core features for NaN,
            # padded features are always 0.0)
            valid = aligned.dropna()
            if valid.empty:
                return "Sideways", {"confidence": 0.50, "reason": "All features NaN"}

            X_latest = valid.values[-1:]

            pred_class = self.rf_model.predict(X_latest)[0]
            pred_proba = self.rf_model.predict_proba(X_latest)[0]

            regime = self.LABEL_MAP_INV.get(pred_class, "Sideways")
            confidence = float(pred_proba.max())

            # Build probability dict
            classes = self.rf_model.classes_
            probabilities = {}
            for i, cls in enumerate(classes):
                name = self.LABEL_MAP_INV.get(cls, "Unknown")
                probabilities[name] = round(float(pred_proba[i]), 4)

        except Exception as e:
            logger.warning(f"Full KMRF prediction failed: {e}")
            return "Sideways", {"confidence": 0.50, "reason": f"Prediction error: {e}"}

        # KAMA metadata
        prices = spy_close.dropna().values.astype(float)
        kama_er = 0.0
        kama_direction = 0
        if len(prices) >= self.kama_period + 11:
            kama = self._compute_kama(prices)
            er_arr = self._efficiency_ratio_series(prices)
            kama_er = float(er_arr[-1])
            kama_now = kama[-1]
            kama_10ago = kama[-11] if not np.isnan(kama[-11]) else kama_now
            kama_direction = int(np.sign(kama_now - kama_10ago))

        metadata = {
            "confidence": round(confidence, 4),
            "regime": regime,
            "reason": f"RF: {regime} (p={confidence:.2f}), ER={kama_er:.2f}, KAMA dir={kama_direction}",
            "kama_er": round(kama_er, 4),
            "kama_direction": kama_direction,
            "vix": round(float(features["vix"].iloc[-1]) if "vix" in features.columns else 20.0, 2),
            "probabilities": probabilities,
        }

        logger.info(
            f"Full KMRF Regime: {regime} (conf={confidence:.2f}) — "
            f"probs={probabilities}, ER={kama_er:.2f}"
        )
        return regime, metadata
