"""
Triple Barrier Labeling — Marcos López de Prado's method for trade outcome labels.

Applies three barriers to future price action from each entry point:
  1. Take-profit (upper): entry + pt_mult × ATR → label 2 (strong positive)
  2. Stop-loss (lower): entry - sl_mult × ATR → label 0 (negative)
  3. Vertical (time): max_days forward → label based on return sign/magnitude

Labels:
  2 = Strong positive (take-profit hit first)
  1 = Weak positive (time exit with positive return > threshold)
  0 = Negative (stop-loss hit first, or time exit with non-positive return)

Vectorized implementation for speed on large datasets.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Compute True Range."""
    prev_close = close.shift(1)
    return pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)


class TripleBarrierLabeler:
    """Applies triple barrier method to generate ranking labels from OHLCV data."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.pt_mult = cfg.get("take_profit_atr_mult", 2.0)
        self.sl_mult = cfg.get("stop_loss_atr_mult", 1.5)
        self.max_days = cfg.get("max_holding_days", 10)
        self.min_return_weak = cfg.get("min_return_for_weak_positive", 0.005)
        self.atr_period = cfg.get("atr_period", 14)

    def label(self, ohlcv: pd.DataFrame) -> pd.Series:
        """Generate triple-barrier labels for each bar in OHLCV data.

        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]
                   and DatetimeIndex.

        Returns:
            Series with labels (0, 1, 2) aligned to ohlcv index.
            Last max_days rows will be NaN (insufficient forward data).
        """
        high = ohlcv["high"].values.astype(float)
        low = ohlcv["low"].values.astype(float)
        close = ohlcv["close"].values.astype(float)

        # Compute ATR
        tr = _true_range(ohlcv["high"], ohlcv["low"], ohlcv["close"])
        atr = tr.rolling(self.atr_period, min_periods=self.atr_period).mean().values

        n = len(ohlcv)
        labels = np.full(n, np.nan)

        for i in range(n - self.max_days):
            if np.isnan(atr[i]) or atr[i] <= 0:
                continue

            entry = close[i]
            pt_level = entry + self.pt_mult * atr[i]
            sl_level = entry - self.sl_mult * atr[i]

            # Scan forward bars
            pt_day = -1
            sl_day = -1

            for j in range(1, self.max_days + 1):
                idx = i + j
                if idx >= n:
                    break

                # Check take-profit (upper barrier)
                if high[idx] >= pt_level and pt_day < 0:
                    pt_day = j

                # Check stop-loss (lower barrier)
                if low[idx] <= sl_level and sl_day < 0:
                    sl_day = j

                if pt_day > 0 and sl_day > 0:
                    break

            # Determine which barrier was hit first
            if pt_day > 0 and (sl_day < 0 or pt_day <= sl_day):
                labels[i] = 2  # Strong positive: take-profit hit first
            elif sl_day > 0 and (pt_day < 0 or sl_day < pt_day):
                labels[i] = 0  # Negative: stop-loss hit first
            else:
                # Time exit — both barriers missed
                exit_idx = min(i + self.max_days, n - 1)
                ret = (close[exit_idx] - entry) / entry
                if ret > self.min_return_weak:
                    labels[i] = 1  # Weak positive
                else:
                    labels[i] = 0  # Negative / flat

        result = pd.Series(labels, index=ohlcv.index, name="label")
        valid = result.notna()

        # Log distribution
        if valid.sum() > 0:
            counts = result[valid].value_counts().sort_index()
            total = valid.sum()
            dist = ", ".join(f"{int(k)}={int(v)} ({v/total:.1%})" for k, v in counts.items())
            logger.info(f"Triple barrier labels: {int(total)} samples — {dist}")

        return result

    def label_universe(
        self,
        ohlcv_dict: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Label all tickers in a universe.

        Args:
            ohlcv_dict: {ticker: ohlcv_df}

        Returns:
            DataFrame with columns [date, ticker, label].
        """
        all_rows = []

        for ticker, ohlcv in ohlcv_dict.items():
            ohlcv = self._normalize_columns(ohlcv)
            if len(ohlcv) < self.atr_period + self.max_days + 1:
                continue

            labels = self.label(ohlcv)
            valid = labels.notna()
            if valid.sum() == 0:
                continue

            df = pd.DataFrame({
                "date": ohlcv.index[valid],
                "ticker": ticker,
                "label": labels[valid].astype(int),
            })
            all_rows.append(df)

        if not all_rows:
            return pd.DataFrame(columns=["date", "ticker", "label"])

        result = pd.concat(all_rows, ignore_index=True)
        logger.info(
            f"Universe labels: {len(ohlcv_dict)} tickers, "
            f"{len(result)} total labeled samples"
        )
        return result

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        if any(c[0].isupper() for c in df.columns if isinstance(c, str)):
            df = df.copy()
            df.columns = [c.lower() if isinstance(c, str) else c for c in df.columns]
        return df
