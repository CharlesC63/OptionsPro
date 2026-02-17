"""
Feature-to-Strategy Router — Maps a stock's feature profile to the optimal options strategy.

Uses ML features (squeeze, MACD, ATR, momentum) plus regime and IV rank to
decide which options strategy maximizes expected P&L for each stock on each day.

Decision tree combines:
  - Squeeze state (in/out/fired) → breakout vs consolidation plays
  - MACD direction → bullish vs bearish bias
  - ATR z-score → premium selling vs buying regime
  - IV rank → cheap vs expensive premium
  - Regime → macro overlay

Returns a strategy name that the backtester can execute, or None to skip.
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Strategies that have proven profitable on real Polygon data (v5.1 backtest)
ACTIVE_STRATEGIES = {
    "leaps_momentum",
    "bear_put_spreads",
    "atm_straddles",
    "bull_put_spreads",
    "vix_call_spreads",
    "risk_reversals",
    "bull_call_spreads",
    "long_calls",
    "bear_call_spreads",
    "iron_condors",
}


class StrategyRouter:
    """Routes stock feature profiles to optimal options strategies."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.iv_rank_cheap = cfg.get("iv_rank_cheap_threshold", 30)
        self.iv_rank_expensive = cfg.get("iv_rank_expensive_threshold", 60)
        self.allowed_strategies = set(cfg.get("allowed_strategies", ACTIVE_STRATEGIES))

    def route(
        self,
        features: Dict,
        regime: str,
        iv_rank: float = 50.0,
    ) -> Optional[str]:
        """Select the best strategy for a stock based on its feature profile.

        Args:
            features: Feature dict with keys from FeaturePipeline:
                sq_20_fired, sq_20_on, sq_20_level, sq_20_mom_lr,
                macd_cross_dir, atr_zscore, ret_21d, rsi_14
            regime: Current market regime (Bull, Bear, etc.)
            iv_rank: Current IV rank (0-100)

        Returns:
            Strategy name string, or None if no clear edge.
        """
        # Extract key features
        sq_fired = bool(features.get("sq_20_fired", 0))
        sq_on = bool(features.get("sq_20_on", 0))
        sq_level = int(features.get("sq_20_level", 0))
        mom_lr = float(features.get("sq_20_mom_lr", 0))
        macd_dir = float(features.get("macd_cross_dir", 0))
        atr_z = float(features.get("atr_zscore", 0))
        ret_21d = float(features.get("ret_21d", 0))
        rsi = float(features.get("rsi_14", 50))

        # ── 1. Bullish squeeze breakout ──
        if sq_fired and mom_lr > 0 and macd_dir > 0:
            if regime in ("Bull", "Bull_Volatile", "Recovery"):
                return self._filter("leaps_momentum")
            elif regime == "Bear_Mild":
                return self._filter("risk_reversals")
            return None  # No compatible bullish strategy in Bear/Sideways/Volatile

        # ── 2. Bearish squeeze breakout ──
        if sq_fired and mom_lr < 0 and macd_dir < 0:
            if regime in ("Bear", "Bear_Mild", "Volatile"):
                return self._filter("bear_put_spreads")
            return None  # No compatible bearish strategy in Bull/Sideways regimes

        # ── 3. High vol squeeze = explosive move expected ──
        if atr_z > 0.5 and sq_on and sq_level >= 2:
            if iv_rank < 40:
                return self._filter("atm_straddles")
            return None  # IV too expensive for long premium

        # ── 3b. Sideways high-IV squeeze = premium selling (iron condors) ──
        if sq_on and atr_z < 0.3 and iv_rank >= 40:
            if regime in ("Sideways", "Bull_Volatile"):
                return self._filter("iron_condors")

        # ── 4. Low vol, no squeeze — sell premium ──
        if atr_z < -0.5 and not sq_on:
            if macd_dir > 0:
                return self._filter("bull_put_spreads")
            elif regime in ("Bear", "Volatile"):
                return self._filter("bear_call_spreads")
            return None

        # ── 5. Strong bullish trend, no squeeze ──
        if mom_lr > 0 and macd_dir > 0 and not sq_on:
            if regime in ("Bull", "Bull_Volatile", "Recovery"):
                return self._filter("leaps_momentum")
            elif regime == "Bear_Mild":
                return self._filter("risk_reversals")
            return None

        # ── 6. Moderate bullish momentum (broader catch) ──
        if ret_21d > 0.03 and rsi > 50 and rsi < 75:
            if regime in ("Bull", "Bull_Volatile", "Recovery"):
                return self._filter("bull_call_spreads")
            elif regime == "Bear_Mild":
                return self._filter("risk_reversals")

        # ── 7. Directional long with strong momentum ──
        if ret_21d > 0.05 and macd_dir > 0 and regime in ("Bull", "Bull_Volatile"):
            return self._filter("long_calls")

        # ── 8. Bearish momentum in bear regimes ──
        if ret_21d < -0.03 and macd_dir < 0:
            if regime in ("Bear", "Bear_Mild", "Volatile"):
                return self._filter("bear_put_spreads")

        # ── 9. High VIX environment ──
        if iv_rank > 70 and regime in ("Bear", "Volatile", "Bull_Volatile"):
            return self._filter("vix_call_spreads")

        # ── No clear edge ──
        return None

    def route_universe(
        self,
        universe_features: Dict[str, Dict],
        regime: str,
        iv_ranks: Optional[Dict[str, float]] = None,
    ) -> Dict[str, str]:
        """Route all stocks in a universe to strategies.

        Args:
            universe_features: {ticker: features_dict}
            regime: Current regime
            iv_ranks: Optional {ticker: iv_rank}

        Returns:
            {ticker: strategy_name} for stocks with clear edge.
        """
        iv_ranks = iv_ranks or {}
        routes = {}

        for ticker, features in universe_features.items():
            iv_rank = iv_ranks.get(ticker, 50.0)
            strategy = self.route(features, regime, iv_rank)
            if strategy is not None:
                routes[ticker] = strategy

        return routes

    def _filter(self, strategy: str) -> Optional[str]:
        """Return strategy if it's in the allowed set, else None."""
        return strategy if strategy in self.allowed_strategies else None
