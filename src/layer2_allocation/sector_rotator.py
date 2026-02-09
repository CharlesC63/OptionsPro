"""
Sector Rotator — Regime-Driven Sector Selection

Selects top sectors based on factor scores, regime, and flow data.
Applies sector-level filters (earnings, correlation, concentration).
"""

import logging
from typing import Dict, List, Optional

from src.layer2_allocation.factor_scorer import FactorScorer

logger = logging.getLogger(__name__)


class SectorRotator:
    """
    Selects and rotates sectors based on regime-weighted factor scores,
    with optional flow confirmation from Unusual Whales.
    """

    def __init__(self, max_sectors: int = 5):
        self.scorer = FactorScorer()
        self.max_sectors = max_sectors
        self._current_sectors: List[Dict] = []

    def select_sectors(
        self,
        regime: str,
        flow_data: Optional[Dict] = None,
        exclude_sectors: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Select top sectors for the current regime.

        Args:
            regime: Current regime (Bull/Volatile/Bear/Recovery)
            flow_data: Optional sector flow from Unusual Whales
            exclude_sectors: Sectors to exclude (e.g., near-earnings)

        Returns:
            List of top sector dicts with scores and allocations
        """
        exclude = set(exclude_sectors or [])

        # Get all sector scores
        all_sectors = self.scorer.score_all_sectors(regime)

        # Filter exclusions
        eligible = [s for s in all_sectors if s["etf"] not in exclude]

        # Optional: boost/penalize based on flow data
        if flow_data and flow_data.get("available"):
            eligible = self._apply_flow_adjustment(eligible, flow_data)

        # Take top N
        top = eligible[: self.max_sectors]

        # Assign allocation weights (score-proportional)
        total_score = sum(s["composite_score"] for s in top)
        for s in top:
            s["allocation_weight"] = (
                s["composite_score"] / total_score if total_score > 0 else 1 / len(top)
            )

        self._current_sectors = top

        logger.info(
            f"Selected {len(top)} sectors for {regime}: "
            + ", ".join(
                f"{s['etf']}({s['allocation_weight']:.0%})" for s in top
            )
        )
        return top

    def _apply_flow_adjustment(
        self, sectors: List[Dict], flow_data: Dict
    ) -> List[Dict]:
        """
        Adjust sector scores based on institutional flow sentiment.

        Bullish sector flow: +10% score boost
        Bearish sector flow: -10% score penalty
        """
        sector_flows = flow_data.get("sectors", {})

        for s in sectors:
            etf = s["etf"]
            if etf in sector_flows:
                flow_score = sector_flows[etf].get("net_premium_score", 0)
                # +/- 10% adjustment
                adjustment = flow_score * 0.10
                s["composite_score"] *= 1 + adjustment
                s["flow_adjusted"] = True
                s["flow_score"] = flow_score

        # Re-sort after adjustment
        sectors.sort(key=lambda x: x["composite_score"], reverse=True)
        return sectors

    def get_current_sectors(self) -> List[Dict]:
        """Return the currently selected sectors."""
        return self._current_sectors

    def should_rotate(
        self,
        new_regime: str,
        current_regime: str,
        regime_confidence: float,
        min_confidence: float = 0.70,
    ) -> bool:
        """
        Determine if sector rotation is warranted.

        Rotation triggers:
            - Regime change with high confidence
            - Weekly rebalance (called externally)
        """
        if new_regime != current_regime and regime_confidence >= min_confidence:
            logger.info(
                f"Rotation triggered: {current_regime} → {new_regime} "
                f"(conf={regime_confidence:.2f})"
            )
            return True
        return False
