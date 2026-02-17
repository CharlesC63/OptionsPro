"""
Portfolio Builder — Final Allocation Constructor

Takes sector rankings from the rotator and builds the target
portfolio allocation split between Bucket A and Bucket B.
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

# Regime-based bucket allocation
BUCKET_SPLIT = {
    "Bull": {"bucket_a": 0.40, "bucket_b": 0.60},
    "Bull_Volatile": {"bucket_a": 0.45, "bucket_b": 0.55},
    "Volatile": {"bucket_a": 0.50, "bucket_b": 0.50},
    "Bear": {"bucket_a": 0.60, "bucket_b": 0.40},
    "Bear_Mild": {"bucket_a": 0.45, "bucket_b": 0.55},
    "Sideways": {"bucket_a": 0.50, "bucket_b": 0.50},
    "Recovery": {"bucket_a": 0.35, "bucket_b": 0.65},
}


class PortfolioBuilder:
    """
    Constructs target portfolio allocation across sectors,
    split between Bucket A (short-term) and Bucket B (medium-term).
    """

    def __init__(self, max_portfolio_heat: float = 0.80):
        self.max_heat = max_portfolio_heat

    def build_allocation(
        self,
        top_sectors: List[Dict],
        regime: str,
        available_capital: float,
        current_positions: int = 0,
        max_positions: int = 12,
    ) -> Dict:
        """
        Build target portfolio allocation.

        Args:
            top_sectors: Ranked sector list from SectorRotator
            regime: Current regime
            available_capital: Total portfolio value
            current_positions: Number of open positions
            max_positions: Maximum allowed positions

        Returns:
            allocation dict with per-sector, per-bucket targets
        """
        bucket_split = BUCKET_SPLIT.get(regime, BUCKET_SPLIT["Bull"])
        deployable = available_capital * self.max_heat

        remaining_slots = max_positions - current_positions
        if remaining_slots <= 0:
            logger.warning("Max positions reached, no new allocations")
            return {"allocations": [], "total_deployed": 0}

        allocations = []
        total_deployed = 0

        for sector in top_sectors:
            if len(allocations) >= remaining_slots:
                break

            weight = sector.get("allocation_weight", 0.20)
            sector_capital = deployable * weight

            bucket_a_capital = sector_capital * bucket_split["bucket_a"]
            bucket_b_capital = sector_capital * bucket_split["bucket_b"]

            allocation = {
                "sector": sector["sector"],
                "etf": sector["etf"],
                "composite_score": sector["composite_score"],
                "rank": sector["rank"],
                "total_capital": round(sector_capital, 2),
                "bucket_a": {
                    "capital": round(bucket_a_capital, 2),
                    "pct_of_portfolio": round(bucket_a_capital / available_capital, 4),
                },
                "bucket_b": {
                    "capital": round(bucket_b_capital, 2),
                    "pct_of_portfolio": round(bucket_b_capital / available_capital, 4),
                },
            }

            allocations.append(allocation)
            total_deployed += sector_capital

        result = {
            "regime": regime,
            "bucket_split": bucket_split,
            "allocations": allocations,
            "total_deployed": round(total_deployed, 2),
            "deployment_pct": round(total_deployed / available_capital, 4),
            "remaining_capital": round(available_capital - total_deployed, 2),
        }

        logger.info(
            f"Portfolio allocation ({regime}): "
            f"{len(allocations)} sectors, "
            f"${total_deployed:,.0f} deployed ({result['deployment_pct']:.0%})"
        )
        return result
