"""
Factor Scorer — Momentum / Value / Quality / Low-Vol

Scores the 11 GICS sectors on four factors, weighted by the
current market regime. Higher composite score = higher allocation.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# GICS Sectors → ETFs
SECTOR_MAP = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financials": "XLF",
    "Consumer Discretionary": "XLY",
    "Communication Services": "XLC",
    "Industrials": "XLI",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Materials": "XLB",
}

# Regime-specific factor weights
REGIME_WEIGHTS = {
    "Bull": {"momentum": 0.40, "value": 0.15, "quality": 0.25, "low_vol": 0.20},
    "Bull_Volatile": {"momentum": 0.25, "value": 0.15, "quality": 0.30, "low_vol": 0.30},
    "Volatile": {"momentum": 0.10, "value": 0.20, "quality": 0.30, "low_vol": 0.40},
    "Bear": {"momentum": 0.10, "value": 0.30, "quality": 0.35, "low_vol": 0.25},
    "Bear_Mild": {"momentum": 0.20, "value": 0.30, "quality": 0.20, "low_vol": 0.30},
    "Sideways": {"momentum": 0.15, "value": 0.25, "quality": 0.25, "low_vol": 0.35},
    "Recovery": {"momentum": 0.30, "value": 0.35, "quality": 0.20, "low_vol": 0.15},
}


class FactorScorer:
    """
    Scores 11 GICS sectors on four factors with regime-adaptive weights.

    Factors:
        - Momentum: 3-month and 6-month relative returns
        - Value: Trailing P/E ratio relative ranking
        - Quality: ROE and profit margins
        - Low-Vol: Inverse of realized volatility
    """

    def __init__(self, lookback_months: int = 6):
        self.lookback_months = lookback_months

    def score_all_sectors(self, regime: str) -> List[Dict]:
        """
        Score all 11 sectors and return sorted by composite score.

        Args:
            regime: Current market regime (Bull/Volatile/Bear/Recovery)

        Returns:
            List of dicts sorted by composite_score descending
        """
        weights = REGIME_WEIGHTS.get(regime, REGIME_WEIGHTS["Bull"])
        results = []

        for sector_name, etf in SECTOR_MAP.items():
            try:
                scores = self._score_sector(etf)
                composite = (
                    weights["momentum"] * scores["momentum"]
                    + weights["value"] * scores["value"]
                    + weights["quality"] * scores["quality"]
                    + weights["low_vol"] * scores["low_vol"]
                )
                results.append({
                    "sector": sector_name,
                    "etf": etf,
                    "composite_score": composite,
                    "momentum_score": scores["momentum"],
                    "value_score": scores["value"],
                    "quality_score": scores["quality"],
                    "low_vol_score": scores["low_vol"],
                    "weights": weights,
                })
            except Exception as e:
                logger.error(f"Failed to score {sector_name} ({etf}): {e}")

        results.sort(key=lambda x: x["composite_score"], reverse=True)

        for i, r in enumerate(results):
            r["rank"] = i + 1

        logger.info(
            f"Sector rankings ({regime}): "
            + ", ".join(f"{r['rank']}.{r['etf']}" for r in results[:5])
        )
        return results

    def rank_sectors(self, regime: str, top_n: int = 5) -> List[Dict]:
        """Get top N sectors for the current regime."""
        return self.score_all_sectors(regime)[:top_n]

    def _score_sector(self, etf: str) -> Dict:
        """
        Calculate all four factor scores for a single sector ETF.

        Each score is normalized to [0, 1].
        """
        ticker = yf.Ticker(etf)
        hist = ticker.history(period=f"{self.lookback_months}mo")

        if hist.empty or len(hist) < 20:
            return {"momentum": 0.5, "value": 0.5, "quality": 0.5, "low_vol": 0.5}

        momentum = self._momentum_score(hist)
        value = self._value_score(ticker)
        quality = self._quality_score(ticker)
        low_vol = self._low_vol_score(hist)

        return {
            "momentum": momentum,
            "value": value,
            "quality": quality,
            "low_vol": low_vol,
        }

    def _momentum_score(self, hist: pd.DataFrame) -> float:
        """
        Momentum: blended 3M and 6M returns, normalized to [0, 1].
        Skips the most recent 5 days to avoid mean-reversion noise.
        """
        if len(hist) < 22:
            return 0.5

        close = hist["Close"]
        # 3-month return (skip last week)
        ret_3m = (close.iloc[-5] / close.iloc[-63] - 1) if len(close) >= 63 else 0
        # 6-month return (skip last week)
        ret_6m = (close.iloc[-5] / close.iloc[0] - 1) if len(close) >= 126 else ret_3m

        blended = 0.60 * ret_3m + 0.40 * ret_6m

        # Sigmoid normalization to [0, 1]
        score = 1 / (1 + np.exp(-blended * 10))
        return float(np.clip(score, 0, 1))

    def _value_score(self, ticker) -> float:
        """
        Value: inverse P/E percentile (lower P/E = higher value score).
        """
        info = ticker.info
        pe = info.get("trailingPE")
        if pe is None or pe <= 0:
            return 0.5

        # Lower PE = higher value. Normalize: PE of 10 → 0.9, PE of 30 → 0.3
        score = max(0, 1 - (pe - 5) / 40)
        return float(np.clip(score, 0, 1))

    def _quality_score(self, ticker) -> float:
        """
        Quality: blended ROE and profit margin.
        """
        info = ticker.info
        roe = info.get("returnOnEquity", 0) or 0
        margin = info.get("profitMargins", 0) or 0

        # ROE: 0.20 = good → 0.8 score
        roe_score = min(roe / 0.25, 1.0) if roe > 0 else 0.2
        # Margin: 0.20 = good → 0.8 score
        margin_score = min(margin / 0.25, 1.0) if margin > 0 else 0.2

        return float(np.clip(0.60 * roe_score + 0.40 * margin_score, 0, 1))

    def _low_vol_score(self, hist: pd.DataFrame) -> float:
        """
        Low Volatility: inverse of 30-day realized volatility.
        Lower vol = higher score.
        """
        returns = hist["Close"].pct_change().dropna()
        if len(returns) < 21:
            return 0.5

        rv = returns.tail(21).std() * np.sqrt(252)

        # RV of 0.10 → score 0.85, RV of 0.30 → score 0.35
        score = max(0, 1 - rv / 0.35)
        return float(np.clip(score, 0, 1))
