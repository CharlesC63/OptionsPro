"""
Gamma Rules — Strategy Gating Based on Dealer Gamma

Provides specific rules for which strategies are permitted
or prohibited under each gamma regime.
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

# Strategy permissions by gamma regime
GAMMA_STRATEGY_RULES = {
    "POSITIVE_GAMMA": {
        "favored": [
            "iron_condors",
            "bull_put_spreads",  # Credit spreads benefit from pinning
            "diagonals",
        ],
        "permitted": [
            "bull_call_spreads",
            "bear_put_spreads",
            "value_call_spreads",
        ],
        "blocked": [
            "gamma_scalping",  # Low realized vol in positive gamma
        ],
        "description": "Mean-reverting, range-bound — sell premium",
    },
    "NEGATIVE_GAMMA": {
        "favored": [
            "gamma_scalping",
            "atm_straddles",
            "vix_call_spreads",  # Vol will expand
        ],
        "permitted": [
            "bull_call_spreads",
            "bear_put_spreads",
            "leaps_momentum",
        ],
        "blocked": [
            "iron_condors",  # Dangerous with amplified moves
        ],
        "description": "Trend-amplifying, volatile — buy premium / directional",
    },
    "NEUTRAL_GAMMA": {
        "favored": [],
        "permitted": [
            "bull_call_spreads",
            "bear_put_spreads",
            "iron_condors",
            "leaps_momentum",
            "diagonals",
            "value_call_spreads",
        ],
        "blocked": [],
        "description": "Transition zone — most strategies permitted, reduced sizing",
    },
}


def check_gamma_permission(
    strategy_name: str, gamma_regime: str
) -> Dict:
    """
    Check if a strategy is permitted under the current gamma regime.

    Returns:
        permitted: bool
        favored: bool (extra confidence boost)
        reason: str
    """
    rules = GAMMA_STRATEGY_RULES.get(gamma_regime, GAMMA_STRATEGY_RULES["NEUTRAL_GAMMA"])

    if strategy_name in rules["blocked"]:
        return {
            "permitted": False,
            "favored": False,
            "reason": f"{strategy_name} blocked in {gamma_regime}: {rules['description']}",
        }

    is_favored = strategy_name in rules["favored"]
    return {
        "permitted": True,
        "favored": is_favored,
        "reason": (
            f"{strategy_name} {'favored' if is_favored else 'permitted'} "
            f"in {gamma_regime}"
        ),
    }


def get_favored_strategies(gamma_regime: str) -> List[str]:
    """Get the list of favored strategies for a gamma regime."""
    rules = GAMMA_STRATEGY_RULES.get(gamma_regime, GAMMA_STRATEGY_RULES["NEUTRAL_GAMMA"])
    return rules["favored"]
