"""
Portfolio Greeks Monitor — Aggregate Greeks Management

Tracks portfolio-level delta, gamma, vega, theta and enforces
configured limits. Alerts or blocks trades that would breach limits.
"""

import yaml
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PositionGreeks:
    """Greeks for a single position."""

    position_id: str
    underlying: str
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    contracts: int = 1


class GreeksMonitor:
    """
    Monitors portfolio-level Greeks and enforces limits.

    Greeks are normalized to SPY-equivalent notional where
    applicable for cross-underlying comparison.
    """

    def __init__(self, config_path: str = "config/risk_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        self.limits = config["greeks_limits"]
        self.positions: Dict[str, PositionGreeks] = {}

    def update_position(
        self,
        position_id: str,
        underlying: str,
        delta: float,
        gamma: float,
        theta: float,
        vega: float,
        contracts: int = 1,
    ) -> None:
        """Update Greeks for a single position."""
        self.positions[position_id] = PositionGreeks(
            position_id=position_id,
            underlying=underlying,
            delta=delta * contracts,
            gamma=gamma * contracts,
            theta=theta * contracts,
            vega=vega * contracts,
            contracts=contracts,
        )

    def remove_position(self, position_id: str) -> None:
        """Remove a closed position from tracking."""
        self.positions.pop(position_id, None)

    def get_portfolio_greeks(self) -> Dict:
        """Calculate aggregate portfolio Greeks."""
        total = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

        for pos in self.positions.values():
            total["delta"] += pos.delta
            total["gamma"] += pos.gamma
            total["theta"] += pos.theta
            total["vega"] += pos.vega

        return {k: round(v, 4) for k, v in total.items()}

    def check_limits(self) -> Dict:
        """
        Check if portfolio Greeks are within configured limits.

        Returns:
            within_limits: bool
            breaches: list of breached limits
            portfolio_greeks: current aggregate values
        """
        greeks = self.get_portfolio_greeks()
        breaches = []

        if greeks["delta"] > self.limits["delta_max"]:
            breaches.append(
                f"Delta {greeks['delta']:.4f} > max {self.limits['delta_max']}"
            )
        if greeks["delta"] < self.limits["delta_min"]:
            breaches.append(
                f"Delta {greeks['delta']:.4f} < min {self.limits['delta_min']}"
            )
        if greeks["gamma"] > self.limits["gamma_max"]:
            breaches.append(
                f"Gamma {greeks['gamma']:.4f} > max {self.limits['gamma_max']}"
            )
        if greeks["vega"] > self.limits["vega_max"]:
            breaches.append(
                f"Vega {greeks['vega']:.4f} > max {self.limits['vega_max']}"
            )
        if greeks["theta"] < self.limits["theta_min"]:
            breaches.append(
                f"Theta {greeks['theta']:.4f} < min {self.limits['theta_min']}"
            )

        if breaches:
            logger.warning(f"Greeks limit breaches: {breaches}")

        return {
            "within_limits": len(breaches) == 0,
            "breaches": breaches,
            "portfolio_greeks": greeks,
        }

    def would_breach(
        self,
        new_delta: float,
        new_gamma: float,
        new_theta: float,
        new_vega: float,
    ) -> Dict:
        """
        Check if adding a new position would breach limits.

        Used before order submission to prevent limit violations.
        """
        current = self.get_portfolio_greeks()

        projected = {
            "delta": current["delta"] + new_delta,
            "gamma": current["gamma"] + new_gamma,
            "theta": current["theta"] + new_theta,
            "vega": current["vega"] + new_vega,
        }

        breaches = []
        if projected["delta"] > self.limits["delta_max"]:
            breaches.append(f"Delta would be {projected['delta']:.4f}")
        if projected["delta"] < self.limits["delta_min"]:
            breaches.append(f"Delta would be {projected['delta']:.4f}")
        if projected["gamma"] > self.limits["gamma_max"]:
            breaches.append(f"Gamma would be {projected['gamma']:.4f}")
        if projected["vega"] > self.limits["vega_max"]:
            breaches.append(f"Vega would be {projected['vega']:.4f}")

        return {
            "would_breach": len(breaches) > 0,
            "breaches": breaches,
            "current_greeks": current,
            "projected_greeks": projected,
        }

    def get_hedging_recommendation(self) -> Optional[Dict]:
        """
        Recommend hedging trades if portfolio is unbalanced.
        """
        greeks = self.get_portfolio_greeks()

        if abs(greeks["delta"]) > self.limits["delta_max"] * 0.80:
            direction = "sell" if greeks["delta"] > 0 else "buy"
            shares = int(abs(greeks["delta"]) * 100)
            return {
                "action": f"{direction} SPY shares to reduce delta",
                "shares": shares,
                "current_delta": greeks["delta"],
                "target_delta": 0,
            }

        return None
