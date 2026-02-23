"""
Event Calendar Module — FOMC, CPI, Earnings Awareness

Tracks high-impact economic events and earnings dates that
modify trading behavior (pause entries, reduce size, etc.).

Uses yfinance for earnings dates and a static schedule for
FOMC/CPI/NFP (published in advance by the Fed and BLS).
"""

import logging
import yaml
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# 2026 scheduled dates (Fed, BLS publish these annually)
# Sources: federalreserve.gov/monetarypolicy/fomccalendars.htm
#          bls.gov/schedule/news_release/cpi.htm
#          bls.gov/schedule/news_release/empsit.htm
ECONOMIC_CALENDAR_2026 = [
    # FOMC decisions (2-day meetings, date = announcement day)
    {"date": "2026-01-28", "event": "FOMC Rate Decision", "type": "FOMC"},
    {"date": "2026-03-18", "event": "FOMC Rate Decision", "type": "FOMC"},
    {"date": "2026-05-06", "event": "FOMC Rate Decision", "type": "FOMC"},
    {"date": "2026-06-17", "event": "FOMC Rate Decision", "type": "FOMC"},
    {"date": "2026-07-29", "event": "FOMC Rate Decision", "type": "FOMC"},
    {"date": "2026-09-16", "event": "FOMC Rate Decision", "type": "FOMC"},
    {"date": "2026-11-04", "event": "FOMC Rate Decision", "type": "FOMC"},
    {"date": "2026-12-16", "event": "FOMC Rate Decision", "type": "FOMC"},
    # CPI releases (typically 2nd or 3rd week of month)
    {"date": "2026-01-14", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-02-11", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-03-11", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-04-14", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-05-12", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-06-10", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-07-14", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-08-12", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-09-11", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-10-13", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-11-12", "event": "CPI Report", "type": "CPI"},
    {"date": "2026-12-10", "event": "CPI Report", "type": "CPI"},
    # NFP (Non-Farm Payrolls, first Friday of month)
    {"date": "2026-01-09", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-02-06", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-03-06", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-04-03", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-05-08", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-06-05", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-07-02", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-08-07", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-09-04", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-10-02", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-11-06", "event": "NFP Jobs Report", "type": "NFP"},
    {"date": "2026-12-04", "event": "NFP Jobs Report", "type": "NFP"},
]


class EventCalendar:
    """Economic calendar and earnings date tracker."""

    def __init__(self, config_path: str = "config/api_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        self.high_impact_events = config["finnhub"]["high_impact_events"]
        self.event_actions = config["finnhub"]["event_actions"]

        # Build lookup set from static calendar
        self._events_by_date = {}
        for evt in ECONOMIC_CALENDAR_2026:
            d = evt["date"]
            self._events_by_date.setdefault(d, []).append(evt)

    def get_upcoming_events(self, days_ahead: int = 7) -> list[dict]:
        """Get high-impact economic events in next N days."""
        now = datetime.now()
        events = []
        for i in range(days_ahead + 1):
            date_str = (now + timedelta(days=i)).strftime("%Y-%m-%d")
            if date_str in self._events_by_date:
                for evt in self._events_by_date[date_str]:
                    events.append({
                        "date": evt["date"],
                        "event": evt["event"],
                        "impact": "high",
                        "country": "US",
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
        today_events = self._events_by_date.get(target_str, [])

        if not today_events:
            return {"is_high_impact": False, "events": [], "action": "NORMAL"}

        # Find the most restrictive action for today's events
        actions = {}
        for event in today_events:
            event_type = event.get("type", "")
            event_actions = self.event_actions.get(event_type, {})
            for k, v in event_actions.items():
                if k not in actions:
                    actions[k] = v
                elif isinstance(v, (int, float)):
                    actions[k] = min(actions[k], v)

        return {
            "is_high_impact": True,
            "events": [{"date": e["date"], "event": e["event"], "impact": "high", "country": "US"} for e in today_events],
            "action": actions,
        }

    def get_earnings_dates(self, ticker: str) -> list[dict]:
        """Get upcoming earnings dates for a ticker using yfinance."""
        try:
            t = yf.Ticker(ticker)
            cal = t.calendar
            if cal is None or (hasattr(cal, 'empty') and cal.empty):
                return []

            # yfinance returns calendar as dict with 'Earnings Date' key
            if isinstance(cal, dict):
                dates = cal.get("Earnings Date", [])
                if not isinstance(dates, list):
                    dates = [dates]
                return [{"date": str(d)[:10]} for d in dates]

            return []
        except Exception as e:
            logger.debug(f"Earnings fetch failed for {ticker}: {e}")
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
