"""
LLM Conviction Scorer — Pre-trade conviction scoring via Groq/Llama

Sits between StrategySelector output and RiskManager input.
Scores each trade candidate 0-100 using regime context + Unusual Whales
flow data, then maps the score to a position size multiplier.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, Optional

from groq import Groq

logger = logging.getLogger(__name__)


@dataclass
class ConvictionResult:
    score: int            # 0-100
    reason: str           # 1-sentence explanation
    latency_ms: float     # for monitoring
    model: str            # which model was used
    raw_response: str     # for debugging/audit


class ConvictionScorer:
    """
    Lightweight LLM-based conviction scoring for trade candidates.
    Uses Groq (Llama 3.3 70B) for sub-300ms inference.
    """

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        api_key = config.get("groq_api_key") or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")
        self.model = config.get("model", "llama-3.3-70b-versatile")
        self.timeout_s = config.get("timeout_ms", 2000) / 1000
        self.default_score = config.get("default_score", 65)

        # Thresholds
        self.boost_threshold = config.get("boost_threshold", 80)
        self.pass_threshold = config.get("pass_threshold", 50)
        self.reduce_threshold = config.get("reduce_threshold", 30)

        # Multipliers
        self.boost_multiplier = config.get("boost_multiplier", 1.25)
        self.reduce_multiplier = config.get("reduce_multiplier", 0.5)

        self.client = Groq(api_key=api_key, timeout=self.timeout_s)

    def _build_prompt(
        self, candidate: dict, regime: dict, portfolio: dict, flow: dict
    ) -> str:
        return f"""You are a senior options trader at a quantitative hedge fund.
Score this trade candidate from 0-100 based on conviction.

TRADE CANDIDATE:
- Ticker: {candidate.get('ticker', 'N/A')}
- Strategy: {candidate.get('strategy_name', 'N/A')}
- Direction: {candidate.get('direction', 'N/A')}
- Bucket: {candidate.get('bucket', 'N/A')}
- Squeeze State: {candidate.get('squeeze_state', 'unknown')}
- Ideal Squeeze: {candidate.get('is_ideal_squeeze', False)}
- B3 Score: {candidate.get('b3_score', 'N/A')}
- Sector: {candidate.get('sector', 'unknown')}

CURRENT CONTEXT:
- Regime: {regime.get('state', 'unknown')} (confidence: {regime.get('confidence', 0):.0%})
- VIX Level: {regime.get('vix', 'N/A')}
- Market Trend: {regime.get('trend', 'unknown')}

INSTITUTIONAL FLOW (Unusual Whales):
- Net Premium Score: {flow.get('net_premium_score', 0):.2f} (-1 bearish to +1 bullish)
- Flow Direction: {flow.get('flow_direction', 'unknown')}
- Sweep Urgency: {flow.get('sweep_urgency', 'unknown')}
- Unusual Alerts (1hr): {flow.get('alert_count', 0)}
- Alert Premium: ${flow.get('total_alert_premium', 0):,.0f}
- Sweep Ratio: {flow.get('sweep_ratio', 0):.0%}
- Bull/Bear Ratio: {flow.get('bull_bear_ratio', 0.5):.0%} calls

PORTFOLIO STATE:
- Open Positions: {portfolio.get('open_count', 0)}
- Portfolio Heat: {portfolio.get('heat', 0):.0%}
- Current Drawdown: {portfolio.get('drawdown', 0):.1%}

SCORE GUIDELINES:
90-100: Exceptional — regime, squeeze, flow ALL confirm. Sweeps align with direction.
70-89: Strong — most factors align, flow supportive or neutral.
50-69: Acceptable — standard signals, no flow contradiction.
30-49: Weak — flow contradicts direction, high portfolio heat, or regime mismatch.
0-29: Reject — material risk (flow strongly opposes, extreme crowding, regime contradicts).

Reply ONLY with valid JSON: {{"score": <int 0-100>, "reason": "<one sentence>"}}"""

    def score(
        self,
        candidate: dict,
        regime: dict,
        portfolio: dict,
        flow: Optional[dict] = None,
    ) -> ConvictionResult:
        """Score a single trade candidate. Returns default on timeout/error."""
        if not self.enabled:
            return ConvictionResult(
                score=self.default_score,
                reason="Scorer disabled",
                latency_ms=0,
                model="disabled",
                raw_response="",
            )

        flow = flow or {}
        start = time.monotonic()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": self._build_prompt(
                            candidate, regime, portfolio, flow
                        ),
                    }
                ],
                temperature=0.1,
                max_tokens=100,
            )

            raw = response.choices[0].message.content.strip()
            latency = (time.monotonic() - start) * 1000
            parsed = json.loads(raw)

            return ConvictionResult(
                score=max(0, min(100, int(parsed["score"]))),
                reason=parsed.get("reason", "No reason provided"),
                latency_ms=latency,
                model=self.model,
                raw_response=raw,
            )

        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            logger.warning(
                f"Conviction scorer error ({latency:.0f}ms): {e} — using default"
            )
            return ConvictionResult(
                score=self.default_score,
                reason=f"Fallback: {str(e)[:50]}",
                latency_ms=latency,
                model=self.model,
                raw_response=str(e),
            )

    def get_size_multiplier(self, score: int) -> float:
        """Convert conviction score to position size multiplier."""
        if score >= self.boost_threshold:
            return self.boost_multiplier
        elif score >= self.pass_threshold:
            return 1.0
        elif score >= self.reduce_threshold:
            return self.reduce_multiplier
        else:
            return 0.0  # skip trade
