"""
Bear Call Spread (Credit) — Bucket A (7-14 DTE)

Sells OTM call, buys further OTM call for protection.
Profits from negative theta in Bear/Bear_Mild regime with high IV.
Mirror of bull_put_spreads for bearish setups.
Used by dynamic scanner router when B3 <= -6, IV >= 40.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class BearCallSpreadStrategy(BaseStrategy):
    strategy_name = "bear_call_spreads"
    bucket = "A"
    allowed_regimes = ["Bear", "Bear_Mild", "Volatile", "Sideways"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 7,
            "entry_dte_max": 14,
            "exit_dte_max": 3,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.10,
            "short_strike_otm_pct": 0.03,
            "width": 5,
            "min_credit_per_contract": 0.30,
            "min_credit_to_width_ratio": 0.06,
            "stop_loss_credit_multiplier": 1.5,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")
        gamma = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")

        if iv_rank < 30:
            return False, f"IV rank {iv_rank:.0f} too low for credit spread"
        if flow_dir == "bullish":
            return False, "Bullish flow contradicts bear call spread"
        if gamma == "POSITIVE_GAMMA":
            return False, "Positive gamma — upside risk elevated"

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
        calls = chain[
            (chain["dte"] >= dte_min) & (chain["dte"] <= dte_max) & (chain["option_type"] == "call")
        ]
        if calls.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = calls.iloc[(calls["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        calls = calls[calls["dte"] == best_dte].sort_values("strike")

        # Short call: OTM (above current price)
        target_short_strike = underlying_price * (1 + self.config["short_strike_otm_pct"])
        short_candidates = calls[calls["strike"] >= target_short_strike]
        if short_candidates.empty:
            return []
        short_leg = short_candidates.iloc[0]

        # Long call: further OTM (width above short)
        target_long_strike = short_leg["strike"] + self.config["width"]
        long_candidates = calls[calls["strike"] >= target_long_strike]
        if long_candidates.empty:
            return []
        long_leg = long_candidates.iloc[0]

        credit = float(short_leg.get("mid", short_leg.get("bid", 0))) - float(
            long_leg.get("mid", long_leg.get("ask", 0))
        )
        width = float(long_leg["strike"] - short_leg["strike"])
        max_loss = width - credit
        max_profit = credit

        if credit <= 0:
            return []

        # Minimum credit filter
        min_credit = self.config.get("min_credit_per_contract", 0.30)
        min_ratio = self.config.get("min_credit_to_width_ratio", 0.06)
        if credit < min_credit:
            return []
        if width > 0 and credit / width < min_ratio:
            return []

        # Credit-based stop
        credit_mult = self.config.get("stop_loss_credit_multiplier", 1.5)
        if max_loss > 0:
            stop_loss_pct = min((credit_mult * credit) / max_loss, 0.50)
        else:
            stop_loss_pct = self.config["stop_loss_pct"]

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(short_leg.get("symbol", "")),
                    "strike": float(short_leg["strike"]),
                    "expiration": str(short_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "SELL",
                    "quantity": 1,
                },
                {
                    "symbol": str(long_leg.get("symbol", "")),
                    "strike": float(long_leg["strike"]),
                    "expiration": str(long_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
            ],
            order_type="net_credit",
            limit_price=round(credit, 2),
            bucket="A",
            dte=int(best_dte),
            max_loss=round(max_loss * 100, 2),
            max_profit=round(max_profit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=stop_loss_pct,
            regime=regime,
            reason=f"Bear call spread {short_leg['strike']}/{long_leg['strike']} "
                   f"for ${credit:.2f} credit ({credit/width:.0%} of width), {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
