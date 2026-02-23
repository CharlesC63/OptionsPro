"""
State Manager — Persistent State for Live Trading Bot

Saves and restores live trading state to enable crash recovery.
State includes positions, equity, breaker status, and heartbeat.

State file: data/state/live_state.json
Heartbeat file: data/state/heartbeat.json (updated every 5 min)
"""

import json
import logging
import os
import signal
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

STATE_DIR = Path("data/state")
STATE_FILE = STATE_DIR / "live_state.json"
HEARTBEAT_FILE = STATE_DIR / "heartbeat.json"


class StateManager:
    """
    Manages persistent state for the live trading bot.

    State is saved on every position open/close and on periodic heartbeats.
    On startup, state is loaded and reconciled with the broker.
    """

    def __init__(self):
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self._state: Dict[str, Any] = self._default_state()
        self._shutdown_handlers_installed = False

    def _default_state(self) -> Dict:
        return {
            "positions": [],
            "equity": 0.0,
            "peak_equity": 0.0,
            "initial_capital": 100000.0,
            "current_regime": "unknown",
            "regime_confidence": 0.0,
            "vix": 0.0,
            "breakers": {
                "portfolio": {},
                "strategy": {},
                "crash": {},
            },
            "last_drift_check": {},
            "last_heartbeat": None,
            "last_trade_at": None,
            "started_at": datetime.now().isoformat(),
        }

    def load(self) -> Dict:
        """Load state from disk. Returns state dict."""
        if not STATE_FILE.exists():
            logger.info("No saved state found, starting fresh")
            return self._state

        try:
            with open(STATE_FILE) as f:
                self._state = json.load(f)
            logger.info(
                f"State loaded: equity=${self._state.get('equity', 0):,.2f}, "
                f"{len(self._state.get('positions', []))} positions, "
                f"last heartbeat={self._state.get('last_heartbeat', 'never')}"
            )
        except Exception as e:
            logger.error(f"Failed to load state: {e}. Starting fresh.")
            self._state = self._default_state()

        return self._state

    def save(self) -> None:
        """Save current state to disk."""
        self._state["last_heartbeat"] = datetime.now().isoformat()
        try:
            # Atomic write: write to temp then rename
            tmp = STATE_FILE.with_suffix(".tmp")
            with open(tmp, "w") as f:
                json.dump(self._state, f, indent=2, default=str)
            tmp.rename(STATE_FILE)
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    @staticmethod
    def systemd_notify(state: str) -> None:
        """Send notification to systemd (no-op if not running under systemd)."""
        addr = os.environ.get("NOTIFY_SOCKET")
        if not addr:
            return
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            if addr[0] == "@":
                addr = "\0" + addr[1:]
            sock.sendto(state.encode(), addr)
            sock.close()
        except Exception:
            pass

    def heartbeat(self) -> None:
        """Update heartbeat file and ping systemd watchdog."""
        beat = {
            "timestamp": datetime.now().isoformat(),
            "equity": self._state.get("equity", 0),
            "positions": len(self._state.get("positions", [])),
            "regime": self._state.get("current_regime", "unknown"),
            "is_halted": self._state.get("breakers", {}).get("portfolio", {}).get("is_halted", False),
        }
        try:
            with open(HEARTBEAT_FILE, "w") as f:
                json.dump(beat, f, indent=2)
        except Exception as e:
            logger.error(f"Heartbeat write failed: {e}")

        self.systemd_notify("WATCHDOG=1")

    def update_positions(self, positions: List[Dict]) -> None:
        """Update position list and save."""
        self._state["positions"] = positions
        self._state["last_trade_at"] = datetime.now().isoformat()
        self.save()

    def update_equity(self, equity: float) -> None:
        """Update equity and peak tracking."""
        self._state["equity"] = equity
        if equity > self._state.get("peak_equity", 0):
            self._state["peak_equity"] = equity

    def update_regime(self, regime: str, confidence: float, vix: float) -> None:
        """Update current regime info."""
        self._state["current_regime"] = regime
        self._state["regime_confidence"] = confidence
        self._state["vix"] = vix

    def update_breakers(
        self,
        portfolio_status: Dict = None,
        strategy_status: Dict = None,
        crash_status: Dict = None,
    ) -> None:
        """Update circuit breaker status."""
        if portfolio_status is not None:
            self._state["breakers"]["portfolio"] = portfolio_status
        if strategy_status is not None:
            self._state["breakers"]["strategy"] = strategy_status
        if crash_status is not None:
            self._state["breakers"]["crash"] = crash_status

    def update_drift(self, drift_report: Dict) -> None:
        """Update last drift check results."""
        self._state["last_drift_check"] = {
            "mean_psi": drift_report.get("mean_psi", 0),
            "max_psi": drift_report.get("max_psi", 0),
            "ks_significant_fraction": drift_report.get("ks_significant_fraction", 0),
            "should_retrain": drift_report.get("should_retrain", False),
            "retrain_reason": drift_report.get("retrain_reason", ""),
            "top_drifted_features": drift_report.get("top_drifted_features", [])[:5],
            "checked_at": datetime.now().isoformat(),
        }

    @property
    def state(self) -> Dict:
        return self._state

    def install_shutdown_handler(self, callback=None) -> None:
        """Install SIGTERM/SIGINT handlers for graceful shutdown.

        Args:
            callback: Optional function to call before saving state (e.g., close positions)
        """
        if self._shutdown_handlers_installed:
            return

        def handler(signum, frame):
            sig_name = signal.Signals(signum).name
            logger.critical(f"Received {sig_name} — saving state and shutting down")
            if callback:
                try:
                    callback()
                except Exception as e:
                    logger.error(f"Shutdown callback failed: {e}")
            self.save()
            self.heartbeat()
            logger.info("State saved. Exiting.")
            sys.exit(0)

        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)
        self._shutdown_handlers_installed = True
        logger.info("Graceful shutdown handlers installed (SIGTERM, SIGINT)")
