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

    def get_enhanced_flow(self, ticker: str, minutes_back: int = 60) -> Dict:
        """
        Get enhanced flow data combining legacy sentiment with real-time alerts.

        Returns all fields from get_flow_signal() plus:
            alert_count: number of unusual activity alerts in the window
            total_alert_premium: total $ in unusual alerts
            sweep_ratio: fraction of alerts that are sweeps
            bull_bear_ratio: call alert premium / total alert premium
        """
        # Legacy sentiment (contract aggregation)
        base = self.get_flow_signal(ticker)

        # Real-time unusual activity alerts
        try:
            alerts = self.uw.get_flow_alerts(ticker, minutes_back=minutes_back)
        except Exception as e:
            logger.debug(f"Enhanced flow alerts failed for {ticker}: {e}")
            alerts = []

        if not alerts:
            base.update({
                "alert_count": 0,
                "total_alert_premium": 0.0,
                "sweep_ratio": 0.0,
                "bull_bear_ratio": 0.5,
            })
            return base

        alert_count = len(alerts)
        total_alert_premium = sum(
            float(a.get("total_premium", 0)) for a in alerts
        )
        sweep_alerts = sum(1 for a in alerts if a.get("has_sweep", False))
        sweep_ratio = sweep_alerts / alert_count if alert_count > 0 else 0.0

        call_premium = sum(
            float(a.get("total_premium", 0))
            for a in alerts
            if a.get("type", "").lower() == "call"
        )
        bull_bear_ratio = (
            call_premium / total_alert_premium
            if total_alert_premium > 0
            else 0.5
        )

        base.update({
            "alert_count": alert_count,
            "total_alert_premium": total_alert_premium,
            "sweep_ratio": round(sweep_ratio, 3),
            "bull_bear_ratio": round(bull_bear_ratio, 3),
        })

        logger.info(
            f"Enhanced flow [{ticker}]: {alert_count} alerts, "
            f"${total_alert_premium:,.0f} premium, "
            f"sweep_ratio={sweep_ratio:.2f}, bull/bear={bull_bear_ratio:.2f}"
        )
        return base

    def get_sector_flow_bias(self) -> Dict:
        """
        Get flow sentiment across sectors for allocation confirmation.
        """
        sector_data = self.uw.get_sector_flow()
        if not sector_data:
            return {"available": False, "sectors": {}}

        return {"available": True, "sectors": sector_data}
