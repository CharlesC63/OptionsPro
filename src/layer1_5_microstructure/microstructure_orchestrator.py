"""
Microstructure Orchestrator — Unified Signal Synthesis

Combines SpotGamma (dealer gamma) + ORATS (IV environment) +
Unusual Whales (institutional flow) into a single actionable signal.
"""

import logging
from typing import Dict

from src.layer1_5_microstructure.spotgamma_integration import SpotGammaAnalyzer
from src.layer1_5_microstructure.iv_environment import IVEnvironmentAnalyzer
from src.layer1_5_microstructure.flow_sentiment import FlowSentimentAnalyzer

logger = logging.getLogger(__name__)


class MicrostructureOrchestrator:
    """
    Combines SpotGamma + ORATS + Unusual Whales into unified
    microstructure signal for strategy gating.
    """

    def __init__(self):
        self.spotgamma = SpotGammaAnalyzer()
        self.iv_analyzer = IVEnvironmentAnalyzer()
        self.flow_analyzer = FlowSentimentAnalyzer()

    def get_full_microstructure(
        self, ticker: str, current_price: float
    ) -> Dict:
        """
        Get complete microstructure analysis for a ticker.

        Returns unified signal combining all three data sources:
            gamma: dealer gamma regime and levels
            hiro: hedging impact orderflow
            iv: IV environment and pricing
            flow: institutional flow sentiment
            synthesis: unified action recommendation
        """
        # 1. SpotGamma: Dealer positioning
        gamma_levels = self.spotgamma.load_daily_levels()
        gamma_regime = self.spotgamma.interpret_gamma_regime(
            gamma_levels, current_price
        )
        hiro_signal = self.spotgamma.get_hiro_signal(gamma_levels)

        # 2. ORATS: IV environment
        iv_data = self.iv_analyzer.get_iv_environment(ticker)

        # 3. Unusual Whales: Institutional flow
        flow_data = self.flow_analyzer.get_flow_signal(ticker)

        # 4. Synthesize into unified signal
        synthesis = self._synthesize(gamma_regime, iv_data, flow_data)

        return {
            "gamma": gamma_regime,
            "hiro": hiro_signal,
            "iv": iv_data,
            "flow": flow_data,
            "synthesis": synthesis,
            "gamma_levels": gamma_levels,
        }

    def _synthesize(
        self, gamma: Dict, iv: Dict, flow: Dict
    ) -> Dict:
        """
        Combine signals into unified recommendation.

        Logic Matrix:
        ┌──────────────────┬───────────────┬──────────────┬──────────────────────┐
        │ Gamma Regime     │ IV Rank       │ Flow         │ Action               │
        ├──────────────────┼───────────────┼──────────────┼──────────────────────┤
        │ Positive         │ High (>50)    │ Neutral      │ SELL_PREMIUM         │
        │ Any              │ Low (<30)     │ Directional  │ BUY_DIRECTIONAL      │
        │ Any              │ Low (<40)     │ Neutral      │ BUY_VOLATILITY       │
        │ Not negative     │ Any           │ Bullish      │ BULL_SPREADS         │
        │ Not positive     │ Any           │ Bearish      │ BEAR_SPREADS         │
        │ Mixed signals    │ Mixed         │ Mixed        │ WAIT                 │
        └──────────────────┴───────────────┴──────────────┴──────────────────────┘
        """
        gamma_regime = gamma["gamma_regime"]
        iv_rank = iv["iv_rank"]
        flow_score = flow["net_premium_score"]

        # --- Sell premium conditions ---
        if (
            gamma_regime == "POSITIVE_GAMMA"
            and iv_rank > 50
            and abs(flow_score) < 0.5
        ):
            return {
                "primary_action": "SELL_PREMIUM",
                "confidence": 0.85,
                "strategies": ["iron_condors", "bull_put_spreads"],
                "reason": (
                    f"Positive gamma + IV rank {iv_rank:.0f} + neutral flow"
                ),
            }

        # --- Buy premium (directional) conditions ---
        if iv_rank < 30 and abs(flow_score) > 0.5:
            direction = "bullish" if flow_score > 0 else "bearish"
            strategies = (
                ["bull_call_spreads", "leaps_momentum"]
                if direction == "bullish"
                else ["bear_put_spreads"]
            )
            return {
                "primary_action": f"BUY_{direction.upper()}_PREMIUM",
                "confidence": 0.80,
                "strategies": strategies,
                "reason": (
                    f"IV rank {iv_rank:.0f} cheap + "
                    f"{direction} flow ({flow_score:.2f})"
                ),
            }

        # --- Gamma scalping / vol buying conditions ---
        if iv_rank < 40 and abs(flow_score) < 0.3:
            return {
                "primary_action": "BUY_VOLATILITY",
                "confidence": 0.70,
                "strategies": ["atm_straddles", "gamma_scalping"],
                "reason": f"IV rank {iv_rank:.0f} cheap + neutral flow",
            }

        # --- Directional with flow confirmation ---
        if flow_score > 0.5 and gamma_regime != "NEGATIVE_GAMMA":
            return {
                "primary_action": "BULL_SPREADS",
                "confidence": 0.75,
                "strategies": ["bull_call_spreads", "bull_put_spreads"],
                "reason": f"Bullish flow ({flow_score:.2f}) + stable gamma",
            }

        if flow_score < -0.5 and gamma_regime != "POSITIVE_GAMMA":
            return {
                "primary_action": "BEAR_SPREADS",
                "confidence": 0.75,
                "strategies": ["bear_put_spreads"],
                "reason": f"Bearish flow ({flow_score:.2f}) + unstable gamma",
            }

        # --- No clear edge ---
        return {
            "primary_action": "WAIT",
            "confidence": 0.50,
            "strategies": [],
            "reason": "Mixed signals, no clear edge",
        }
