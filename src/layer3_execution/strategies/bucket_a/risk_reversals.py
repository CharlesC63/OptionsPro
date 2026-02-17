"""
Risk Reversal — Bucket A (7-14 DTE)

Sells OTM put, buys OTM call (bullish risk reversal).
Zero-cost or small credit structure. Used in Recovery regime
when market is expected to bounce with moderate IV.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class RiskReversalStrategy(BaseStrategy):
    strategy_name = "risk_reversals"
    bucket = "A"
    allowed_regimes = ["Bull_Volatile", "Bear_Mild", "Recovery", "Bull"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 7,
            "entry_dte_max": 14,
            "exit_dte_max": 3,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.50,
            "put_otm_pct": 0.03,   # sell 3% OTM put
            "call_otm_pct": 0.02,  # buy 2% OTM call
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if iv_rank > 80:
            return False, f"IV rank {iv_rank:.0f} too high — premium selling risky"
        if flow_dir == "bearish":
            return False, "Bearish flow contradicts bullish risk reversal"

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
        eligible = chain[(chain["dte"] >= dte_min) & (chain["dte"] <= dte_max)]
        if eligible.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = eligible.iloc[(eligible["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        exp_chain = eligible[eligible["dte"] == best_dte]

        calls = exp_chain[exp_chain["option_type"] == "call"].sort_values("strike")
        puts = exp_chain[exp_chain["option_type"] == "put"].sort_values("strike", ascending=False)

        if calls.empty or puts.empty:
            return []

        # Short put: OTM
        put_target = underlying_price * (1 - self.config["put_otm_pct"])
        short_put = puts.iloc[(puts["strike"] - put_target).abs().argsort().iloc[0]]

        # Long call: OTM
        call_target = underlying_price * (1 + self.config["call_otm_pct"])
        long_call = calls.iloc[(calls["strike"] - call_target).abs().argsort().iloc[0]]

        put_credit = float(short_put.get("mid", 0))
        call_debit = float(long_call.get("mid", 0))
        net = call_debit - put_credit  # Positive = net debit, negative = net credit

        # Max loss on short put: stock goes to 0, put assigned at strike price
        # Offset by any net credit received from the structure
        net_credit_received = max(0, put_credit - call_debit)
        max_loss = float(short_put["strike"]) * 100 - net_credit_received * 100

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(long_call.get("symbol", "")),
                    "strike": float(long_call["strike"]),
                    "expiration": str(long_call.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(short_put.get("symbol", "")),
                    "strike": float(short_put["strike"]),
                    "expiration": str(short_put.get("expiration", "")),
                    "option_type": "put",
                    "action": "SELL",
                    "quantity": 1,
                },
            ],
            order_type="net_debit" if net > 0 else "net_credit",
            limit_price=round(abs(net), 2),
            bucket="A",
            dte=int(best_dte),
            max_loss=round(max_loss, 2),
            max_profit=0,  # Unlimited upside on call
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Risk reversal -{short_put['strike']}P/+{long_call['strike']}C "
                   f"for ${net:.2f} {'debit' if net > 0 else 'credit'}, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
