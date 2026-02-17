"""
Dynamic Strategy Router — Feature-to-Strategy Routing for Dynamic Tickers

Routes discovered tickers to simple directional strategies based on:
  - B3 Score direction (bull/bear)
  - IV rank (high/low → credit vs debit)
  - ADX strength (strong trend → naked options, moderate → spreads)

Replaces the static dynamic_allowed_strategies list and the old
B3-tiered squeeze_strategy_router.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DynamicStrategyRouter:
    """Routes dynamic tickers to simple directional strategies based on features."""

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.iv_threshold = cfg.get("iv_threshold", 40)
        self.b3_threshold = cfg.get("b3_threshold", 6)
        self.strong_adx = cfg.get("strong_adx", 25)

        # Configurable strategy mapping
        self.bull_low_iv_strong = cfg.get("bull_low_iv_strong", "long_calls")
        self.bull_low_iv_moderate = cfg.get("bull_low_iv_moderate", "bull_call_spreads")
        self.bull_high_iv = cfg.get("bull_high_iv", "bull_put_spreads")
        self.bear_low_iv_strong = cfg.get("bear_low_iv_strong", "long_puts")
        self.bear_low_iv_moderate = cfg.get("bear_low_iv_moderate", "bear_put_spreads")
        self.bear_high_iv = cfg.get("bear_high_iv", "bear_call_spreads")

    def route(
        self,
        b3_score: int,
        iv_rank: float,
        adx: float,
        squeeze_fired: bool = False,
        momentum: float = 0.0,
    ) -> Optional[str]:
        """
        Route a dynamic ticker to the optimal simple directional strategy.

        Args:
            b3_score: B3 Score (-15 to +15)
            iv_rank: IV rank percentile (0-100)
            adx: ADX trend strength (0-100)
            squeeze_fired: Whether squeeze just fired
            momentum: MACD histogram value

        Returns:
            Strategy name or None if no clear setup.
        """
        is_bull = b3_score >= self.b3_threshold
        is_bear = b3_score <= -self.b3_threshold
        high_iv = iv_rank >= self.iv_threshold
        strong_trend = adx >= self.strong_adx

        if is_bull:
            if not high_iv:
                if strong_trend:
                    return self.bull_low_iv_strong      # long_calls
                return self.bull_low_iv_moderate         # bull_call_spreads
            else:
                return self.bull_high_iv                 # bull_put_spreads

        if is_bear:
            if not high_iv:
                if strong_trend:
                    return self.bear_low_iv_strong       # long_puts
                return self.bear_low_iv_moderate          # bear_put_spreads
            else:
                return self.bear_high_iv                  # bear_call_spreads

        return None  # |B3| < threshold — no clear directional signal
