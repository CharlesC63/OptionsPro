"""
LEAPS Momentum — Bucket B (30-60 DTE, or 180+ for true LEAPS)

Buys deep ITM calls (0.70-0.80 delta) on top momentum sectors.
Used in Bull regime with strong trend + bullish flow confirmation.
Acts as a leveraged equity proxy with defined risk.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class LEAPSMomentumStrategy(BaseStrategy):
    strategy_name = "leaps_momentum"
    bucket = "B"
    allowed_regimes = ["Bull", "Bull_Volatile", "Recovery"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 30,
            "entry_dte_max": 60,
            "exit_dte_max": 14,
            "profit_target_pct": 0.60,
            "stop_loss_pct": 0.35,
            "target_delta": 0.75,
            "min_delta": 0.70,
            "max_delta": 0.80,
            "max_debit_per_contract": 150.0,  # $150/share = $15K/contract cap
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if iv_rank > 70:
            return False, f"IV rank {iv_rank:.0f} too expensive for LEAPS"
        if flow_dir == "bearish":
            return False, "Bearish flow contradicts momentum LEAPS"
        # GEX: no hard block — LEAPS momentum benefits from trends in all
        # gamma regimes. Negative gamma amplifies moves (best), positive gamma
        # pins but doesn't prevent multi-day momentum.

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

        # Select longest available DTE within range
        best_dte = calls["dte"].max()
        calls = calls[calls["dte"] == best_dte].sort_values("strike")

        # Find strike with target delta (~0.75)
        has_delta = "delta" in calls.columns and calls["delta"].notna().any()
        if has_delta:
            target = self.config["target_delta"]
            valid = calls[calls["delta"].notna()].copy()
            valid["delta_diff"] = abs(valid["delta"] - target)
            best = valid.loc[valid["delta_diff"].idxmin()]
        else:
            # Approximate 0.75 delta ≈ slightly ITM
            target_strike = underlying_price * 0.95
            best = calls.iloc[(calls["strike"] - target_strike).abs().argsort().iloc[0]]

        debit = float(best.get("mid", best.get("ask", 0)))
        intrinsic = max(underlying_price - float(best["strike"]), 0)
        extrinsic = debit - intrinsic

        if debit <= 0:
            return []

        # v4.0: Cap per-contract cost — prevents oversized positions on
        # expensive underlyings (NVDA ~$440/share = $44K/contract)
        max_debit = self.config.get("max_debit_per_contract", 150.0)
        if debit > max_debit:
            logger.debug(
                f"LEAPS {underlying}: debit ${debit:.2f} exceeds "
                f"max ${max_debit:.2f} — skipping"
            )
            return []

        # v4.0: Require meaningful time value (>5% of debit).
        # Deep ITM calls with tiny extrinsic are just expensive stock proxies.
        if extrinsic < debit * 0.05:
            logger.debug(
                f"LEAPS {underlying}: extrinsic ${extrinsic:.2f} < 5% of "
                f"debit ${debit:.2f} — too deep ITM"
            )
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(best.get("symbol", "")),
                    "strike": float(best["strike"]),
                    "expiration": str(best.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
            ],
            order_type="limit",
            limit_price=round(debit, 2),
            bucket="B",
            dte=int(best_dte),
            max_loss=round(debit * 100, 2),
            max_profit=0,  # Unlimited upside
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"LEAPS momentum {best['strike']}C for ${debit:.2f}, "
                   f"{best_dte} DTE, extrinsic=${extrinsic:.2f}",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
