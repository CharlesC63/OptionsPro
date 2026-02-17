"""
Event Calendar Module — FOMC, CPI, Earnings Awareness

Tracks high-impact economic events and earnings dates that
modify trading behavior (pause entries, reduce size, etc.).
"""

import requests
import os
import yaml
import logging
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


class EventCalendar:
    """Economic calendar and earnings date tracker."""

    def __init__(self, config_path: str = "config/api_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        self.finnhub_key = os.getenv("FINNHUB_API_KEY")
        if not self.finnhub_key:
            logger.warning("FINNHUB_API_KEY not set — event calendar will return defaults")
        self.high_impact_events = config["finnhub"]["high_impact_events"]
        self.event_actions = config["finnhub"]["event_actions"]
        self.base_url = config["finnhub"]["base_url"]

    def get_upcoming_events(self, days_ahead: int = 7) -> list[dict]:
        """Get high-impact economic events in next N days."""
        start = datetime.now().strftime("%Y-%m-%d")
        end = (datetime.now() + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

        try:
            resp = requests.get(
                f"{self.base_url}/calendar/economic",
                params={"from": start, "to": end, "token": self.finnhub_key},
                timeout=15,
            )
            resp.raise_for_status()
        except Exception as e:
            logger.error(f"Finnhub calendar fetch failed: {e}")
            return []

        events = []
        for event in resp.json().get("economicCalendar", []):
            event_name = event.get("event", "")
            if any(hi in event_name for hi in self.high_impact_events):
                events.append({
                    "date": event["date"],
                    "event": event_name,
                    "impact": event.get("impact", "medium"),
                    "country": event.get("country", "US"),
                })

        logger.info(f"Found {len(events)} high-impact events in next {days_ahead} days")
        return events

    def is_high_impact_day(self, target_date: Optional[datetime] = None) -> dict:
        """
        Check if a given day (default: today) is a high-impact event day.

        Returns:
            is_high_impact: bool
            events: list of events
            action: dict of trading modifications
        """
        target = target_date or datetime.now()
        target_str = target.strftime("%Y-%m-%d")
        events = self.get_upcoming_events(days_ahead=1)
        today_events = [e for e in events if e["date"] == target_str]

        if not today_events:
            return {"is_high_impact": False, "events": [], "action": "NORMAL"}

        # Find the most restrictive action for today's events
        actions = {}
        for event in today_events:
            for key in ["FOMC", "CPI", "NFP"]:
                if key in event["event"]:
                    event_actions = self.event_actions.get(key, {})
                    # Merge — keep the most restrictive
                    for k, v in event_actions.items():
                        if k not in actions:
                            actions[k] = v
                        elif isinstance(v, (int, float)):
                            actions[k] = min(actions[k], v)

        return {
            "is_high_impact": True,
            "events": today_events,
            "action": actions,
        }

    def get_earnings_dates(self, ticker: str) -> list[dict]:
        """Get upcoming earnings dates for a ticker."""
        try:
            resp = requests.get(
                f"{self.base_url}/calendar/earnings",
                params={"symbol": ticker, "token": self.finnhub_key},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json().get("earningsCalendar", [])
        except Exception as e:
            logger.error(f"Earnings fetch failed for {ticker}: {e}")
            return []

    def is_near_earnings(self, ticker: str, days_buffer: int = 7) -> bool:
        """Check if ticker has earnings within buffer period."""
        earnings = self.get_earnings_dates(ticker)
        now = datetime.now()

        for e in earnings:
            try:
                earnings_date = datetime.strptime(e["date"], "%Y-%m-%d")
                days_until = (earnings_date - now).days
                if 0 <= days_until <= days_buffer:
                    logger.info(f"{ticker} earnings in {days_until} days")
                    return True
            except (KeyError, ValueError):
                continue

        return False

    def get_event_position_modifier(self) -> float:
        """
        Get position size modifier based on today's events.
        Returns 1.0 for normal days, <1.0 for high-impact days.
        """
        status = self.is_high_impact_day()
        if not status["is_high_impact"]:
            return 1.0

        actions = status["action"]
        if isinstance(actions, dict):
            return actions.get("reduce_position_size", 0.70)
        return 0.70
