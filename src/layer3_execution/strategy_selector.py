"""
Strategy Selector — Regime → Strategy Mapping

Maps current regime + microstructure signals to the appropriate
strategy set. Instantiates and returns strategy objects ready
for order generation.
"""

import yaml
import logging
from typing import Dict, List

from src.layer3_execution.strategies.base_strategy import BaseStrategy
from src.layer3_execution.strategies.bucket_a.bull_call_spreads import BullCallSpreadStrategy
from src.layer3_execution.strategies.bucket_a.bull_put_spreads import BullPutSpreadStrategy
from src.layer3_execution.strategies.bucket_a.iron_condors import IronCondorStrategy
from src.layer3_execution.strategies.bucket_a.bear_put_spreads import BearPutSpreadStrategy
from src.layer3_execution.strategies.bucket_a.vix_call_spreads import VIXCallSpreadStrategy
from src.layer3_execution.strategies.bucket_b.leaps_momentum import LEAPSMomentumStrategy
from src.layer3_execution.strategies.bucket_b.diagonals import DiagonalSpreadStrategy
from src.layer3_execution.strategies.bucket_b.gamma_scalping import GammaScalpingStrategy
from src.layer3_execution.strategies.bucket_b.atm_straddles import ATMStraddleStrategy
from src.layer3_execution.strategies.bucket_a.risk_reversals import RiskReversalStrategy
from src.layer3_execution.strategies.bucket_a.short_premium import ShortPremiumStrategy
from src.layer3_execution.strategies.bucket_b.value_call_spreads import ValueCallSpreadStrategy
from src.layer3_execution.strategies.bucket_b.wide_iron_condors import WideIronCondorStrategy
from src.layer3_execution.strategies.bucket_b.protective_puts import ProtectivePutStrategy
from src.layer3_execution.strategies.bucket_b.bear_put_diagonals import BearPutDiagonalStrategy
from src.layer3_execution.strategies.bucket_a.long_calls import LongCallStrategy
from src.layer3_execution.strategies.bucket_a.long_puts import LongPutStrategy
from src.layer3_execution.strategies.bucket_a.bear_call_spreads import BearCallSpreadStrategy

logger = logging.getLogger(__name__)

# Master registry of all available strategies
STRATEGY_REGISTRY = {
    # Bucket A
    "bull_call_spreads": BullCallSpreadStrategy,
    "bull_put_spreads": BullPutSpreadStrategy,
    "iron_condors": IronCondorStrategy,
    "bear_put_spreads": BearPutSpreadStrategy,
    "vix_call_spreads": VIXCallSpreadStrategy,
    "risk_reversals": RiskReversalStrategy,
    "short_premium": ShortPremiumStrategy,
    "long_calls": LongCallStrategy,
    "long_puts": LongPutStrategy,
    "bear_call_spreads": BearCallSpreadStrategy,
    # Bucket B
    "leaps_momentum": LEAPSMomentumStrategy,
    "diagonals": DiagonalSpreadStrategy,
    "gamma_scalping": GammaScalpingStrategy,
    "atm_straddles": ATMStraddleStrategy,
    "value_call_spreads": ValueCallSpreadStrategy,
    "wide_iron_condors": WideIronCondorStrategy,
    "protective_puts": ProtectivePutStrategy,
    "bear_put_diagonals": BearPutDiagonalStrategy,
}


class StrategySelector:
    """
    Selects and instantiates strategies based on regime,
    microstructure, and configuration.
    """

    def __init__(self, config_path: str = "config/strategy_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.regime_strategies = self.config["regime_strategies"]

    def get_strategies_for_regime(self, regime: str) -> List[BaseStrategy]:
        """
        Get all strategies available for the current regime.

        Returns instantiated strategy objects for both Bucket A and B.
        """
        regime_config = self.regime_strategies.get(regime, {})
        bucket_a_names = regime_config.get("bucket_a", [])
        bucket_b_names = regime_config.get("bucket_b", [])

        strategies = []

        for name in bucket_a_names:
            cls = STRATEGY_REGISTRY.get(name)
            if cls:
                strat_config = self.config.get("strategies", {}).get(name, {})
                strat_config.update(self.config.get("bucket_a", {}))
                strategies.append(cls(strat_config))
            else:
                logger.warning(f"Strategy '{name}' not in registry")

        for name in bucket_b_names:
            cls = STRATEGY_REGISTRY.get(name)
            if cls:
                strat_config = self.config.get("strategies", {}).get(name, {})
                strat_config.update(self.config.get("bucket_b", {}))
                strategies.append(cls(strat_config))
            else:
                logger.warning(f"Strategy '{name}' not in registry")

        logger.info(
            f"Selected {len(strategies)} strategies for {regime}: "
            + ", ".join(s.strategy_name for s in strategies)
        )
        return strategies

    def filter_by_microstructure(
        self, strategies: List[BaseStrategy], synthesis: Dict
    ) -> List[BaseStrategy]:
        """
        Further filter strategies based on microstructure synthesis.

        If synthesis recommends specific strategies, prioritize those.
        """
        recommended = synthesis.get("strategies", [])
        if not recommended:
            return strategies

        # Prioritize recommended but keep others as fallback
        prioritized = []
        fallback = []

        for strat in strategies:
            if strat.strategy_name in recommended:
                prioritized.append(strat)
            else:
                fallback.append(strat)

        result = prioritized + fallback
        if prioritized:
            logger.info(
                f"Microstructure prioritized: "
                + ", ".join(s.strategy_name for s in prioritized)
            )
        return result
