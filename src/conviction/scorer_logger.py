"""Logs every conviction score for A/B analysis and backtesting."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


class ScorerLogger:
    """Append-only JSONL logger for conviction scoring audit trail."""

    def __init__(self, log_path: str = "data/conviction_log.jsonl"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, candidate: dict, result, action: str) -> None:
        """Append one line per scored candidate."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ticker": candidate.get("ticker"),
            "strategy": candidate.get("strategy_name"),
            "direction": candidate.get("direction"),
            "bucket": candidate.get("bucket"),
            "squeeze_state": candidate.get("squeeze_state"),
            "is_ideal_squeeze": candidate.get("is_ideal_squeeze", False),
            "b3_score": candidate.get("b3_score"),
            "conviction_score": result.score,
            "reason": result.reason,
            "latency_ms": round(result.latency_ms, 1),
            "model": result.model,
            "action": action,  # "boost" | "pass" | "reduce" | "skip"
        }
        try:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.debug(f"Conviction log write failed: {e}")
