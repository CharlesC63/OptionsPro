"""
Kelly-VIX Position Sizing — Regime & Volatility Adjusted

Implements half-Kelly position sizing with VIX-based scaling.
Higher VIX = smaller position sizes (risk-off).
"""

import numpy as np
import yaml
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class PositionSizer:
    """
    Kelly-VIX hybrid position sizing.

    Kelly criterion provides optimal bet size based on edge and odds.
    VIX scaling reduces exposure during high-volatility environments.
    Event calendar further reduces sizing around FOMC/CPI.
    """

    def __init__(self, config_path: str = "config/risk_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        self.kelly_fraction = config["kelly"]["fraction"]
        self.min_edge = config["kelly"]["min_edge"]
        self.max_position_pct = config["kelly"]["max_position_pct"]
        self.vix_scaling = config["kelly"]["vix_scaling"]
        self.vix_thresholds = config["kelly"]["vix_thresholds"]
        self.position_limits = config["position_limits"]

    def calculate_position_size(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        portfolio_value: float,
        vix: float,
        bucket: str = "A",
        event_modifier: float = 1.0,
        current_drawdown: float = 0.0,
    ) -> Dict:
        """
        Calculate position size using Kelly criterion with VIX scaling.

        Args:
            win_rate: Historical win rate (0-1)
            avg_win: Average winning trade return
            avg_loss: Average losing trade return (positive number)
            portfolio_value: Total portfolio value
            vix: Current VIX level
            bucket: 'A' or 'B'
            event_modifier: Position size multiplier from event calendar (0-1)

        Returns:
            position_size: dollar amount to risk
            contracts: approximate number of contracts
            kelly_pct: raw Kelly percentage
            adjusted_pct: final adjusted percentage
        """
        # --- Kelly Criterion ---
        if avg_loss == 0:
            kelly_pct = 0
        else:
            b = avg_win / avg_loss  # Win/loss ratio
            p = win_rate
            q = 1 - p
            kelly_pct = (b * p - q) / b

        # Check minimum edge
        if kelly_pct < self.min_edge:
            return {
                "position_size": 0,
                "contracts": 0,
                "kelly_pct": kelly_pct,
                "adjusted_pct": 0,
                "reason": f"Edge {kelly_pct:.3f} below minimum {self.min_edge}",
            }

        # Apply half-Kelly
        half_kelly = kelly_pct * self.kelly_fraction

        # --- VIX Scaling ---
        vix_scale = self._get_vix_scale(vix)

        # --- Drawdown Scaling ---
        dd_scale = self._get_drawdown_scale(current_drawdown)

        # --- Bucket limits ---
        bucket_max = (
            self.position_limits["bucket_a_pct"]
            if bucket == "A"
            else self.position_limits["bucket_b_pct"]
        )

        # --- Final adjusted percentage ---
        adjusted_pct = min(
            half_kelly * vix_scale * event_modifier * dd_scale,
            bucket_max,
            self.max_position_pct,
        )

        position_size = portfolio_value * adjusted_pct

        # Guard against NaN from missing VIX or other data gaps
        if not np.isfinite(position_size) or position_size <= 0:
            return {
                "position_size": 0,
                "contracts": 0,
                "kelly_pct": kelly_pct if np.isfinite(kelly_pct) else 0,
                "adjusted_pct": 0,
                "reason": "Position size invalid (NaN or non-positive)",
            }

        return {
            "position_size": round(position_size, 2),
            "contracts": max(1, int(position_size / 500)),  # ~$500 per contract
            "kelly_pct": round(kelly_pct, 4),
            "half_kelly_pct": round(half_kelly, 4),
            "vix_scale": vix_scale,
            "dd_scale": dd_scale,
            "event_modifier": event_modifier,
            "adjusted_pct": round(adjusted_pct, 4),
            "reason": "Sized",
        }

    def _get_drawdown_scale(self, drawdown: float) -> float:
        """Granular position scaling based on current drawdown."""
        if drawdown < 0.05:
            return 1.0
        elif drawdown < 0.12:
            return 0.75
        elif drawdown < 0.18:
            return 0.50
        else:
            return 0.25

    def _get_vix_scale(self, vix: float) -> float:
        """Get position size multiplier based on VIX level."""
        if vix < self.vix_thresholds["low"]:
            return self.vix_scaling["low"]
        elif vix < self.vix_thresholds["medium"]:
            return self.vix_scaling["medium"]
        elif vix < self.vix_thresholds["high"]:
            return self.vix_scaling["high"]
        else:
            return self.vix_scaling["extreme"]

    def check_portfolio_heat(
        self,
        current_exposure: float,
        portfolio_value: float,
        new_position_size: float,
    ) -> Dict:
        """
        Check if adding a new position would exceed portfolio heat limits.
        """
        current_heat = current_exposure / portfolio_value if portfolio_value > 0 else 0
        new_heat = (current_exposure + new_position_size) / portfolio_value

        max_heat = self.position_limits["portfolio_heat"]

        return {
            "current_heat": round(current_heat, 4),
            "new_heat": round(new_heat, 4),
            "max_heat": max_heat,
            "approved": new_heat <= max_heat,
            "reason": (
                "OK" if new_heat <= max_heat
                else f"Heat {new_heat:.1%} would exceed max {max_heat:.1%}"
            ),
        }
