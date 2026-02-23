"""
Dynamic Strategy Router — Regime-Adaptive Multi-Strategy Routing for Dynamic Tickers

Routes discovered tickers to regime-appropriate strategies:
  BULL/BULL_VOLATILE/RECOVERY:
    - leaps_momentum: strong bull trend + low IV (the profit engine)
    - bull_call_spreads: moderate bull trend (defined-risk debit)
    - bull_put_spreads: bull + high IV (credit strategy benefits from elevated IV)
    - long_calls: very high conviction directional + squeeze fire

  BEAR/BEAR_MILD:
    - bear_put_spreads: strong bear trend + low IV
    - long_puts: very high conviction bearish
    - protective_puts: hedging in full Bear regime
    - vix_call_spreads: volatility spike plays when VIX elevated

  SIDEWAYS:
    - iron_condors: range-bound + elevated IV (defined-risk premium selling)
    - atm_straddles: cheap IV + squeeze building (volatility expansion)
"""

import logging
from typing import List

logger = logging.getLogger(__name__)

# Regime groupings
_BULL_REGIMES = {"Bull", "Bull_Volatile", "Recovery"}
_BEAR_REGIMES = {"Bear", "Bear_Mild"}
_SIDEWAYS_REGIMES = {"Sideways", "Volatile"}


class DynamicStrategyRouter:
    """Routes dynamic tickers to regime-appropriate strategies."""

    def __init__(self, config: dict = None):
        cfg = config or {}
        # Bull thresholds
        self.bull_b3_min = cfg.get("bull_b3_min", 6)
        self.bull_strong_adx = cfg.get("bull_strong_adx", 25)
        self.bull_moderate_adx = cfg.get("bull_moderate_adx", 15)
        self.bull_credit_b3 = cfg.get("bull_credit_b3", 8)
        self.bull_high_conviction_b3 = cfg.get("bull_high_conviction_b3", 10)

        # Bear thresholds
        self.bear_b3_max = cfg.get("bear_b3_max", -8)
        self.bear_strong_b3 = cfg.get("bear_strong_b3", -10)
        self.bear_min_adx = cfg.get("bear_min_adx", 20)
        self.bear_hedge_b3 = cfg.get("bear_hedge_b3", -6)

        # Sideways thresholds
        self.sideways_max_adx = cfg.get("sideways_max_adx", 22)
        self.premium_max_adx = cfg.get("premium_max_adx", 20)

        # IV thresholds by strategy direction
        self.debit_iv_max = cfg.get("debit_iv_max", 60)
        self.credit_iv_min = cfg.get("credit_iv_min", 35)
        self.premium_iv_min = cfg.get("premium_iv_min", 50)
        self.vol_buy_iv_max = cfg.get("vol_buy_iv_max", 55)
        self.leaps_iv_max = cfg.get("leaps_iv_max", 50)

        # VIX threshold for VIX call spreads
        self.vix_calls_min_vix = cfg.get("vix_calls_min_vix", 25)

    def route(
        self,
        b3_score: int,
        iv_rank: float,
        adx: float,
        regime: str,
        squeeze_fired: bool = False,
        momentum: float = 0.0,
        vix: float = None,
        regime_days: int = 1,
    ) -> List[str]:
        """
        Route a dynamic ticker to one or more regime-appropriate strategies.

        Returns list of strategy names (may be empty if no clear setup).
        """
        strategies = []

        if regime in _BULL_REGIMES:
            strategies = self._route_bull(
                b3_score, iv_rank, adx, squeeze_fired, momentum
            )
        elif regime in _BEAR_REGIMES:
            strategies = self._route_bear(
                b3_score, iv_rank, adx, regime, momentum, vix, regime_days
            )
        elif regime in _SIDEWAYS_REGIMES:
            strategies = self._route_sideways(
                b3_score, iv_rank, adx, squeeze_fired
            )

        if strategies:
            logger.debug(
                f"Dynamic route: B3={b3_score}, IV={iv_rank:.0f}, ADX={adx:.1f}, "
                f"regime={regime} → {strategies}"
            )
        return strategies

    def _route_bull(
        self, b3_score, iv_rank, adx, squeeze_fired, momentum
    ) -> List[str]:
        """Bull/Bull_Volatile/Recovery routing."""
        strategies = []
        is_bull = b3_score >= self.bull_b3_min

        if not is_bull:
            return []

        # Counter-momentum filter: reject if momentum strongly contradicts
        if momentum < -1.5:
            return []

        # LEAPS Momentum: strong trend + reasonable IV
        if adx >= self.bull_strong_adx and iv_rank < self.leaps_iv_max:
            # Squeeze firing boosts conviction
            if squeeze_fired and momentum > 0:
                strategies.append("leaps_momentum")
            elif adx >= self.bull_strong_adx:
                strategies.append("leaps_momentum")

        # Bull Call Spreads: moderate trend + reasonable IV
        if adx >= self.bull_moderate_adx and iv_rank < self.debit_iv_max:
            strategies.append("bull_call_spreads")

        # Bull Put Spreads (credit): bull + HIGH IV (benefits from elevated premium)
        if b3_score >= self.bull_credit_b3 and iv_rank >= self.credit_iv_min:
            strategies.append("bull_put_spreads")

        # Long Calls: very high conviction + squeeze firing
        if (
            b3_score >= self.bull_high_conviction_b3
            and adx >= self.bull_strong_adx
            and squeeze_fired
            and momentum > 0
            and iv_rank < self.debit_iv_max
        ):
            strategies.append("long_calls")

        return strategies

    def _route_bear(
        self, b3_score, iv_rank, adx, regime, momentum, vix, regime_days=1
    ) -> List[str]:
        """Bear/Bear_Mild routing."""
        strategies = []
        is_bear = b3_score <= self.bear_b3_max

        # Bear Put Spreads: very strong bear + confirmed Bear regime >=2 days
        # 2-day confirmation reduces false bear entries (WR 34.4% → targeting 40%+)
        if (
            is_bear
            and adx >= self.bear_min_adx
            and iv_rank < self.debit_iv_max
            and regime == "Bear"
            and regime_days >= 2
        ):
            strategies.append("bear_put_spreads")

        # Long Puts: very high conviction bearish
        if (
            b3_score <= self.bear_strong_b3
            and adx >= self.bull_strong_adx
            and iv_rank < self.debit_iv_max
            and momentum < 0
        ):
            strategies.append("long_puts")

        # Protective Puts: hedging in full Bear regime
        if b3_score <= self.bear_hedge_b3 and regime == "Bear":
            strategies.append("protective_puts")

        # VIX Call Spreads: elevated VIX in Bear regime
        if (
            b3_score <= self.bear_hedge_b3
            and regime == "Bear"
            and vix is not None
            and vix >= self.vix_calls_min_vix
        ):
            strategies.append("vix_call_spreads")

        return strategies

    def _route_sideways(
        self, b3_score, iv_rank, adx, squeeze_fired
    ) -> List[str]:
        """Sideways/Volatile routing — premium selling + vol expansion."""
        strategies = []

        # Iron Condors: range-bound + elevated IV + NEUTRAL B3 (no trending tickers)
        # Widened from <=4 to <=6 to allow more IC trades (only 2 trades in v8 was over-filtered)
        if adx < self.sideways_max_adx and iv_rank >= self.credit_iv_min and abs(b3_score) <= 6:
            strategies.append("iron_condors")

        # Short Premium: SKIPPED — naked short strangle (undefined risk)
        # if adx < self.premium_max_adx and iv_rank >= self.premium_iv_min:
        #     strategies.append("short_premium")

        # ATM Straddles: cheap IV + squeeze building → expect vol expansion
        if iv_rank < self.vol_buy_iv_max and squeeze_fired:
            strategies.append("atm_straddles")

        return strategies
