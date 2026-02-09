"""
Diagonal Spread — Bucket B (30-60 DTE long, 5-10 DTE short)

Buys longer-dated call, sells shorter-dated OTM call against it.
Captures theta from the short leg while maintaining directional exposure.
Used in Bull/Recovery regimes.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class DiagonalSpreadStrategy(BaseStrategy):
    strategy_name = "diagonals"
    bucket = "B"
    allowed_regimes = ["Bull", "Recovery"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 30,
            "entry_dte_max": 60,
            "exit_dte_max": 14,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.40,
            "long_delta": 0.60,
            "short_delta": 0.30,
            "short_dte_min": 5,
            "short_dte_max": 10,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if flow_dir == "bearish":
            return False, "Bearish flow contradicts bullish diagonal"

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

        # Long leg: 30-60 DTE
        long_dte_min = self.config["entry_dte_min"]
        long_dte_max = self.config["entry_dte_max"]
        long_calls = chain[
            (chain["dte"] >= long_dte_min)
            & (chain["dte"] <= long_dte_max)
            & (chain["option_type"] == "call")
        ]

        # Short leg: 5-10 DTE
        short_dte_min = self.config["short_dte_min"]
        short_dte_max = self.config["short_dte_max"]
        short_calls = chain[
            (chain["dte"] >= short_dte_min)
            & (chain["dte"] <= short_dte_max)
            & (chain["option_type"] == "call")
        ]

        if long_calls.empty or short_calls.empty:
            return []

        # Long: ITM call (~0.60 delta)
        long_dte = long_calls["dte"].max()
        long_exp = long_calls[long_calls["dte"] == long_dte].sort_values("strike")
        long_target = underlying_price * 0.97  # Slightly ITM
        long_leg = long_exp.iloc[(long_exp["strike"] - long_target).abs().argsort().iloc[0]]

        # Short: OTM call (~0.30 delta)
        short_dte = short_calls["dte"].min()
        short_exp = short_calls[short_calls["dte"] == short_dte].sort_values("strike")
        short_target = underlying_price * 1.02  # ~2% OTM
        short_leg = short_exp.iloc[(short_exp["strike"] - short_target).abs().argsort().iloc[0]]

        long_debit = float(long_leg.get("mid", long_leg.get("ask", 0)))
        short_credit = float(short_leg.get("mid", short_leg.get("bid", 0)))
        net_debit = long_debit - short_credit

        if net_debit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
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
            limit_price=round(net_debit, 2),
            bucket="B",
            dte=int(long_dte),
            max_loss=round(net_debit * 100, 2),
            max_profit=0,  # Complex payoff
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Diagonal {long_leg['strike']}C({long_dte}d)/{short_leg['strike']}C({short_dte}d) "
                   f"for ${net_debit:.2f} net debit",
            metadata={"short_dte": int(short_dte), "long_dte": int(long_dte)},
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
