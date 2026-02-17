"""
Bear Put Spread — Bucket A (7-14 DTE)

Buys ATM put, sells OTM put. Used in Bear regime
with bearish flow confirmation.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class BearPutSpreadStrategy(BaseStrategy):
    strategy_name = "bear_put_spreads"
    bucket = "A"
    allowed_regimes = ["Bear", "Bear_Mild", "Volatile"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 7,
            "entry_dte_max": 14,
            "exit_dte_max": 3,
            "profit_target_pct": 0.40,
            "stop_loss_pct": 0.50,
            "short_strike_otm_pct": 0.03,
            "width": 5,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")
        gamma_regime = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")

        if iv_rank > 70:
            return False, f"IV rank {iv_rank:.0f} too expensive for debit spread"
        if flow_dir == "bullish":
            return False, "Bullish flow contradicts bear put spread"
        # Positive gamma = mean-reverting — works against directional bear plays
        if gamma_regime == "POSITIVE_GAMMA":
            return False, "Positive gamma — mean-reversion opposes bear thesis"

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
        if chain.empty:
            return []

        dte_min = self.config["entry_dte_min"]
        dte_max = self.config["entry_dte_max"]
        puts = chain[
            (chain["dte"] >= dte_min) & (chain["dte"] <= dte_max) & (chain["option_type"] == "put")
        ]
        if puts.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = puts.iloc[(puts["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        puts = puts[puts["dte"] == best_dte].sort_values("strike", ascending=False)

        # Long put: ATM
        long_leg = puts.iloc[(puts["strike"] - underlying_price).abs().argsort().iloc[0]]

        # Short put: OTM
        target_short = underlying_price * (1 - self.config["short_strike_otm_pct"])
        short_candidates = puts[puts["strike"] <= target_short]
        if short_candidates.empty:
            return []
        short_leg = short_candidates.iloc[0]

        debit = float(long_leg.get("mid", long_leg.get("ask", 0))) - float(
            short_leg.get("mid", short_leg.get("bid", 0))
        )
        width = float(long_leg["strike"] - short_leg["strike"])
        max_profit = width - debit

        if debit <= 0 or max_profit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(long_leg.get("symbol", "")),
                    "strike": float(long_leg["strike"]),
                    "expiration": str(long_leg.get("expiration", "")),
                    "option_type": "put",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(short_leg.get("symbol", "")),
                    "strike": float(short_leg["strike"]),
                    "expiration": str(short_leg.get("expiration", "")),
                    "option_type": "put",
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
            reason=f"Bear put spread {long_leg['strike']}/{short_leg['strike']} "
                   f"for ${debit:.2f} debit, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
