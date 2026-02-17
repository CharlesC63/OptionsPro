"""
VIX Call Spread — Bucket A (7-14 DTE)

Buys VIX call, sells higher VIX call. Volatility hedge
used in Bear/Volatile regimes when VIX is expected to spike.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class VIXCallSpreadStrategy(BaseStrategy):
    strategy_name = "vix_call_spreads"
    bucket = "A"
    allowed_regimes = ["Bear", "Bull_Volatile", "Volatile"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 7,
            "entry_dte_max": 14,
            "exit_dte_max": 3,
            "profit_target_pct": 0.60,
            "stop_loss_pct": 0.80,
            "long_strike_pct": 1.10,   # 10% above current VIX
            "short_strike_pct": 1.30,  # 30% above current VIX
            "max_debit_pct": 0.40,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        gamma_regime = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if flow_dir == "bullish":
            return False, "Bullish flow — VIX unlikely to spike"
        # Positive gamma = pinning/low vol — VIX unlikely to spike
        if gamma_regime == "POSITIVE_GAMMA":
            return False, "Positive gamma — suppressed vol, VIX spike unlikely"

        return True, "OK"

    def generate_orders(
        self,
        underlying: str,
        chain: pd.DataFrame,
        underlying_price: float,
        capital: float,
        regime: str,
        microstructure: Dict,
    ) -> List[TradeOrder]:
        """
        Generate VIX call spread. Note: underlying_price here
        is the VIX level, not SPY price.
        """
        if chain.empty:
            return []

        dte_min = self.config["entry_dte_min"]
        dte_max = self.config["entry_dte_max"]
        calls = chain[
            (chain["dte"] >= dte_min) & (chain["dte"] <= dte_max) & (chain["option_type"] == "call")
        ]
        if calls.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = calls.iloc[(calls["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        calls = calls[calls["dte"] == best_dte].sort_values("strike")

        # Long call: 10% above current VIX
        long_target = underlying_price * self.config["long_strike_pct"]
        long_leg = calls.iloc[(calls["strike"] - long_target).abs().argsort().iloc[0]]

        # Short call: 30% above current VIX
        short_target = underlying_price * self.config["short_strike_pct"]
        short_candidates = calls[calls["strike"] >= short_target]
        if short_candidates.empty:
            return []
        short_leg = short_candidates.iloc[0]

        debit = float(long_leg.get("mid", 0)) - float(short_leg.get("mid", 0))
        width = float(short_leg["strike"] - long_leg["strike"])
        max_profit = width - debit

        if debit <= 0 or max_profit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying="VIX",
            legs=[
                {
                    "symbol": str(long_leg.get("symbol", "")),
                    "strike": float(long_leg["strike"]),
                    "expiration": str(long_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(short_leg.get("symbol", "")),
                    "strike": float(short_leg["strike"]),
                    "expiration": str(short_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "SELL",
                    "quantity": 1,
                },
            ],
            order_type="net_debit",
            limit_price=round(debit, 2),
            bucket="A",
            dte=int(best_dte),
            max_loss=round(debit * 100, 2),
            max_profit=round(max_profit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"VIX call spread {long_leg['strike']}/{short_leg['strike']} "
                   f"for ${debit:.2f} debit, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
