"""
Flow Sentiment Analyzer — Unusual Whales Integration

Analyzes institutional options flow to determine smart money
directional bias, urgency (sweeps), and trade confirmation.
"""

import logging
from typing import Dict

from src.data.unusual_whales_client import UnusualWhalesFlow

logger = logging.getLogger(__name__)


class FlowSentimentAnalyzer:
    """Analyzes institutional options flow using Unusual Whales."""

    def __init__(self):
        self.uw = UnusualWhalesFlow()

    def get_flow_signal(self, ticker: str) -> Dict:
        """
        Get institutional flow sentiment for a ticker.

        Returns:
            net_premium_score: -1 to +1
            flow_direction: bullish/bearish/neutral
            sweep_urgency: low/medium/high
            total_call_premium: total $ in calls
            total_put_premium: total $ in puts
        """
        flow = self.uw.get_flow_sentiment(ticker)

        score = flow["net_premium_score"]
        sweeps = flow["sweep_count"]

        # Classify flow direction
        if score > 0.5:
            direction = "bullish"
        elif score < -0.5:
            direction = "bearish"
        else:
            direction = "neutral"

        # Classify urgency (sweeps indicate urgency/conviction)
        if sweeps >= 10:
            urgency = "high"
        elif sweeps >= 5:
            urgency = "medium"
        else:
            urgency = "low"

        result = {
            "ticker": ticker,
            "net_premium_score": score,
            "flow_direction": direction,
            "sweep_urgency": urgency,
            "sweep_count": sweeps,
            "total_call_premium": flow["total_call_premium"],
            "total_put_premium": flow["total_put_premium"],
        }

        logger.info(
            f"Flow [{ticker}]: score={score:.2f}, "
            f"dir={direction}, urgency={urgency}, sweeps={sweeps}"
        )
        return result

    def confirms_direction(
        self, ticker: str, expected_direction: str, min_score: float = 0.5
    ) -> Dict:
        """
        Check if institutional flow confirms an expected direction.

        Args:
            ticker: Symbol to check
            expected_direction: 'bullish' or 'bearish'
            min_score: minimum |score| to confirm

        Returns:
            confirmed: bool
            score: net premium score
            reason: explanation
        """
        flow = self.get_flow_signal(ticker)
        score = flow["net_premium_score"]

        if expected_direction == "bullish":
            confirmed = score >= min_score
        elif expected_direction == "bearish":
            confirmed = score <= -min_score
        else:
            confirmed = abs(score) < min_score  # Confirm neutral

        return {
            "confirmed": confirmed,
            "score": score,
            "flow_direction": flow["flow_direction"],
            "reason": (
                f"Flow {'confirms' if confirmed else 'contradicts'} "
                f"{expected_direction} (score={score:.2f})"
            ),
        }

    def get_sector_flow_bias(self) -> Dict:
        """
        Get flow sentiment across sectors for allocation confirmation.
        """
        sector_data = self.uw.get_sector_flow()
        if not sector_data:
            return {"available": False, "sectors": {}}

        return {"available": True, "sectors": sector_data}
