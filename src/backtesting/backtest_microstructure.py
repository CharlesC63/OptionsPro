"""
Backtest Microstructure Provider — Historical Data Adapter

Replaces the live MicrostructureOrchestrator (which requires ORATS +
Unusual Whales APIs at init) with a backtesting-compatible adapter that
reads from cached ORATS data and derives flow/gamma/GEX from
option chain data (Polygon daily bars).

Returns the exact same dict format consumed by TimingOrchestrator and
BaseStrategy.should_enter().
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class BacktestMicrostructureProvider:
    """
    Adapter that provides microstructure signals from historical data.
    Replaces live SpotGamma + ORATS + Unusual Whales APIs.
    """

    def __init__(self):
        self._orats_data: dict = {}
        self._chain: pd.DataFrame = pd.DataFrame()
        self._price: float = 0.0
        self._last_gex: dict = None

    def set_daily_data(
        self,
        orats_data: dict,
        option_chain: pd.DataFrame,
        underlying_price: float,
    ) -> None:
        """
        Called by LocalBacktester at the start of each trading day.

        Args:
            orats_data: from BacktestDataLoader.get_orats_for_date()
            option_chain: from BacktestDataLoader.get_chain_for_date()
            underlying_price: SPY close for the day
        """
        self._orats_data = orats_data
        self._chain = option_chain
        self._price = underlying_price
        self._last_gex = None

    def get_full_microstructure(self, ticker: str, current_price: float) -> Dict:
        """
        Returns the same dict structure as MicrostructureOrchestrator.

        Keys: gamma, hiro, iv, flow, synthesis, gamma_levels
        """
        iv_data = self._get_iv_environment(ticker)
        flow_data = self._compute_flow_proxy()
        gamma_data = self._estimate_gamma_regime()
        hiro_data = self._get_hiro_signal()
        gamma_levels = self._get_gamma_levels()

        synthesis = self._synthesize(gamma_data, iv_data, flow_data)

        return {
            "gamma": gamma_data,
            "hiro": hiro_data,
            "iv": iv_data,
            "flow": flow_data,
            "synthesis": synthesis,
            "gamma_levels": gamma_levels,
        }

    # ------------------------------------------------------------------
    # IV Environment (from cached ORATS data)
    # ------------------------------------------------------------------

    def _get_iv_environment(self, ticker: str) -> dict:
        """Map ORATS historical data to the IVEnvironmentAnalyzer output format."""
        d = self._orats_data
        iv_rank = d.get("iv_rank_1y", 50)
        iv_mean = d.get("iv_mean_30d", 0.20)
        hv_forecast = d.get("hv_forecast_20d", 0.20)
        overpriced = iv_mean > hv_forecast

        if iv_rank >= 60:
            iv_env = "expensive"
        elif iv_rank <= 30:
            iv_env = "cheap"
        else:
            iv_env = "fair"

        return {
            "ticker": ticker,
            "iv_rank": iv_rank,
            "iv_percentile": d.get("iv_pct_1y", 50),
            "iv_30d": iv_mean,
            "hv_forecast": hv_forecast,
            "iv_environment": iv_env,
            "overpriced": overpriced,
            "sell_premium_signal": iv_rank >= 50 and overpriced,
            "buy_premium_signal": iv_rank <= 30 and not overpriced,
            "iv_hv_ratio": d.get("iv_hv_ratio", 1.0),
            "recommendation": "SELL_PREMIUM" if (iv_rank >= 50 and overpriced) else (
                "BUY_PREMIUM" if (iv_rank <= 30 and not overpriced) else "NEUTRAL"
            ),
            "confidence": min(abs(iv_mean - hv_forecast) / max(iv_mean, 0.01), 0.5),
        }

    # ------------------------------------------------------------------
    # Flow Proxy (from option chain put/call volume)
    # ------------------------------------------------------------------

    def _compute_flow_proxy(self) -> dict:
        """
        Approximate institutional flow from put/call volume ratio.
        Same approach as the QuantConnect backtester.
        """
        chain = self._chain
        if chain.empty or "volume" not in chain.columns:
            return self._neutral_flow()

        calls = chain[chain["option_type"] == "call"]
        puts = chain[chain["option_type"] == "put"]

        call_vol = float(calls["volume"].sum()) if not calls.empty else 0
        put_vol = float(puts["volume"].sum()) if not puts.empty else 0
        total = call_vol + put_vol

        if total == 0:
            return self._neutral_flow()

        net_premium_score = (call_vol - put_vol) / total  # -1 to +1

        if net_premium_score > 0.3:
            flow_dir = "bullish"
        elif net_premium_score < -0.3:
            flow_dir = "bearish"
        else:
            flow_dir = "neutral"

        # Estimate premium from volume × mid price
        call_premium = 0.0
        put_premium = 0.0
        if "mid" in chain.columns:
            call_premium = float((calls["volume"] * calls["mid"]).sum()) if not calls.empty else 0
            put_premium = float((puts["volume"] * puts["mid"]).sum()) if not puts.empty else 0

        return {
            "net_premium_score": round(net_premium_score, 3),
            "flow_direction": flow_dir,
            "total_call_premium": call_premium,
            "total_put_premium": put_premium,
            "sweep_count": 0,
            "sweep_urgency": "low",
            "recommendation": f"{flow_dir.upper()}_FLOW",
        }

    def _neutral_flow(self) -> dict:
        return {
            "net_premium_score": 0.0,
            "flow_direction": "neutral",
            "total_call_premium": 0,
            "total_put_premium": 0,
            "sweep_count": 0,
            "sweep_urgency": "low",
            "recommendation": "NEUTRAL_FLOW",
        }

    # ------------------------------------------------------------------
    # GEX (Gamma Exposure) — Real computation from option chain
    # ------------------------------------------------------------------

    def _compute_gex(self) -> dict:
        """
        Compute volume-weighted Gamma Exposure (GEX) from the option chain.

        Uses volume as proxy for OI (Polygon daily bars lack OI).
        Standard dealer model:
          - Dealers are typically short both calls and puts
          - Short calls = short gamma on calls (amplifying upside moves)
          - Short puts = long gamma on puts (dampening downside moves)
          - Net GEX = call_gex - put_gex
          - Positive net GEX -> dealers net long gamma -> mean-reverting
          - Negative net GEX -> dealers net short gamma -> trend-amplifying
        """
        chain = self._chain
        price = self._price

        if chain.empty or price <= 0:
            return self._empty_gex()

        # Filter to relevant contracts:
        # DTE 0-60, non-zero volume and gamma, not deep OTM
        mask = (
            (chain["dte"] >= 0) & (chain["dte"] <= 60)
            & (chain["volume"] > 0)
            & chain["gamma"].notna() & (chain["gamma"] > 0)
        )
        if "delta" in chain.columns:
            mask &= chain["delta"].notna() & (chain["delta"].abs() >= 0.05)

        filtered = chain.loc[mask]

        if len(filtered) < 5:
            return self._empty_gex()

        # Per-contract GEX: gamma × volume × 100 × spot
        contract_gex = filtered["gamma"] * filtered["volume"] * 100 * price

        # Split by option type
        is_call = filtered["option_type"] == "call"
        call_gex = contract_gex[is_call]
        put_gex = contract_gex[~is_call]

        total_call_gex = float(call_gex.sum()) if len(call_gex) > 0 else 0.0
        total_put_gex = float(put_gex.sum()) if len(put_gex) > 0 else 0.0

        # Net GEX (dealer model)
        net_gex = total_call_gex - total_put_gex
        abs_gex = total_call_gex + total_put_gex

        # Call wall: strike with highest call gamma×volume
        call_wall = price * 1.05
        if len(call_gex) > 0:
            call_strikes = filtered.loc[is_call, "strike"]
            call_gex_by_strike = pd.Series(
                call_gex.values, index=call_strikes.values
            ).groupby(level=0).sum()
            if not call_gex_by_strike.empty:
                call_wall = float(call_gex_by_strike.idxmax())

        # Put wall: strike with highest put gamma×volume
        put_wall = price * 0.95
        if len(put_gex) > 0:
            put_strikes = filtered.loc[~is_call, "strike"]
            put_gex_by_strike = pd.Series(
                put_gex.values, index=put_strikes.values
            ).groupby(level=0).sum()
            if not put_gex_by_strike.empty:
                put_wall = float(put_gex_by_strike.idxmax())

        # Zero gamma line
        zero_gamma = self._compute_zero_gamma_line(
            filtered.loc[is_call], filtered.loc[~is_call],
            contract_gex[is_call], contract_gex[~is_call],
        )

        # Normalized GEX: net_gex / spot^2 for cross-underlying comparability
        normalized_gex = net_gex / (price ** 2) if price > 0 else 0.0

        # Call/put GEX ratio: scale-invariant regime indicator
        # ratio > 0.5 → more call gamma (positive GEX territory)
        # ratio < 0.5 → more put gamma (negative GEX territory)
        gex_ratio = (
            total_call_gex / (total_call_gex + total_put_gex)
            if (total_call_gex + total_put_gex) > 0
            else 0.5
        )

        return {
            "net_gex": net_gex,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "zero_gamma": zero_gamma,
            "total_call_gex": total_call_gex,
            "total_put_gex": total_put_gex,
            "abs_gex": abs_gex,
            "normalized_gex": normalized_gex,
            "gex_ratio": gex_ratio,
            "contracts_used": len(filtered),
        }

    def _compute_zero_gamma_line(
        self,
        calls_df: pd.DataFrame,
        puts_df: pd.DataFrame,
        call_gex: pd.Series,
        put_gex: pd.Series,
    ) -> float:
        """
        Find price where cumulative call GEX equals cumulative put GEX.

        Walk strikes low→high, accumulate call GEX and decumulate put GEX.
        The crossing point is the zero gamma line.
        """
        price = self._price
        if calls_df.empty or puts_df.empty:
            return price

        # Aggregate GEX by strike
        call_by_strike = pd.Series(
            call_gex.values, index=calls_df["strike"].values
        ).groupby(level=0).sum().sort_index()
        put_by_strike = pd.Series(
            put_gex.values, index=puts_df["strike"].values
        ).groupby(level=0).sum().sort_index()

        all_strikes = sorted(set(call_by_strike.index) | set(put_by_strike.index))
        if len(all_strikes) < 2:
            return price

        cum_call = 0.0
        cum_put = float(put_by_strike.sum())
        prev_diff = None
        prev_strike = all_strikes[0]

        for strike in all_strikes:
            cum_call += float(call_by_strike.get(strike, 0.0))
            cum_put -= float(put_by_strike.get(strike, 0.0))

            diff = cum_call - cum_put
            if prev_diff is not None and prev_diff * diff < 0:
                # Linear interpolation at the crossing
                denom = abs(diff - prev_diff)
                if denom > 0:
                    frac = abs(prev_diff) / denom
                    return prev_strike + frac * (strike - prev_strike)
                return strike

            prev_diff = diff
            prev_strike = strike

        return price

    def _empty_gex(self) -> dict:
        return {
            "net_gex": 0.0,
            "call_wall": self._price * 1.05 if self._price > 0 else 0.0,
            "put_wall": self._price * 0.95 if self._price > 0 else 0.0,
            "zero_gamma": self._price,
            "total_call_gex": 0.0,
            "total_put_gex": 0.0,
            "abs_gex": 0.0,
            "normalized_gex": 0.0,
            "gex_ratio": 0.5,
            "contracts_used": 0,
        }

    # ------------------------------------------------------------------
    # Gamma Regime Classification (from computed GEX)
    # ------------------------------------------------------------------

    def _estimate_gamma_regime(self) -> dict:
        """
        Classify gamma regime using computed volume-weighted GEX.

        POSITIVE_GAMMA: net GEX > 0 and price above zero gamma line
            → dealers long gamma → mean-reverting, pinning
        NEGATIVE_GAMMA: net GEX < 0 or price well below zero gamma line
            → dealers short gamma → trend-amplifying
        NEUTRAL_GAMMA: near-zero or insufficient data
        """
        gex_data = self._compute_gex()
        self._last_gex = gex_data

        net_gex = gex_data["net_gex"]
        gex_ratio = gex_data["gex_ratio"]
        zero_gamma = gex_data["zero_gamma"]
        contracts = gex_data["contracts_used"]
        price = self._price

        if contracts < 10:
            return {
                "gamma_regime": "NEUTRAL_GAMMA",
                "description": f"Insufficient data ({contracts} contracts)",
                "current_price": price,
                "atm_ratio": 0.3,
                "gex": 0.0,
                "zero_gamma": price,
            }

        # Ratio-based thresholds (scale-invariant for volume-weighted GEX)
        # gex_ratio = call_gex / (call_gex + put_gex), range [0, 1]
        # > 0.55 = more call gamma → dealers net long gamma → mean-reverting
        # < 0.45 = more put gamma → dealers net short gamma → amplifying
        POSITIVE_RATIO = 0.55
        NEGATIVE_RATIO = 0.45

        if gex_ratio > POSITIVE_RATIO and price > zero_gamma:
            regime = "POSITIVE_GAMMA"
            desc = (
                f"Positive GEX (ratio={gex_ratio:.2f}) — dealers long gamma, "
                f"pinning near ${zero_gamma:.0f}"
            )
        elif gex_ratio < NEGATIVE_RATIO or (
            price < zero_gamma * 0.98 and net_gex < 0
        ):
            regime = "NEGATIVE_GAMMA"
            desc = (
                f"Negative GEX (ratio={gex_ratio:.2f}) — dealers short gamma, "
                f"amplified moves likely"
            )
        else:
            regime = "NEUTRAL_GAMMA"
            desc = f"Neutral GEX (ratio={gex_ratio:.2f}) — balanced positioning"

        atm_ratio = self._compute_atm_volume_ratio()

        logger.info(
            f"GEX regime: {regime} | ratio={gex_ratio:.3f} | "
            f"net_gex={net_gex:,.0f} | zero_gamma=${zero_gamma:.0f} | "
            f"price=${price:.2f} | contracts={contracts}"
        )

        return {
            "gamma_regime": regime,
            "description": desc,
            "current_price": price,
            "atm_ratio": round(atm_ratio, 3),
            "gex": net_gex,
            "zero_gamma": zero_gamma,
        }

    def _compute_atm_volume_ratio(self) -> float:
        """Compute ATM vs OTM volume ratio (vectorized)."""
        chain = self._chain
        price = self._price
        if chain.empty or price <= 0 or "volume" not in chain.columns:
            return 0.3

        valid = chain[chain["volume"] > 0]
        if valid.empty:
            return 0.3

        moneyness = (valid["strike"] - price).abs() / price
        atm_vol = float(valid.loc[moneyness < 0.02, "volume"].sum())
        otm_vol = float(valid.loc[moneyness > 0.05, "volume"].sum())
        total = atm_vol + otm_vol

        return atm_vol / total if total > 0 else 0.3

    # ------------------------------------------------------------------
    # Gamma Levels (from computed GEX)
    # ------------------------------------------------------------------

    def _get_gamma_levels(self) -> dict:
        """Return gamma levels from cached GEX computation."""
        gex_data = self._last_gex
        if gex_data is None:
            gex_data = self._compute_gex()

        return {
            "call_wall": gex_data["call_wall"],
            "put_wall": gex_data["put_wall"],
            "absolute_gamma": gex_data["abs_gex"],
            "zero_gamma": gex_data["zero_gamma"],
            "gamma_exposure": gex_data["net_gex"],
        }

    # ------------------------------------------------------------------
    # HIRO Signal (volume-weighted delta flow approximation)
    # ------------------------------------------------------------------

    def _get_hiro_signal(self) -> dict:
        """
        Approximate HIRO from volume-weighted delta flow.

        net_delta_volume = SUM(|call_delta| * call_volume)
                         - SUM(|put_delta| * put_volume)
        Positive = net call-side hedging flow (bullish)
        Negative = net put-side hedging flow (bearish)
        """
        chain = self._chain
        if chain.empty or "delta" not in chain.columns or "volume" not in chain.columns:
            return {"hiro_value": 0, "signal": "neutral",
                    "description": "HIRO: no chain data"}

        mask = (
            (chain["volume"] > 0)
            & chain["delta"].notna()
            & (chain["dte"] >= 0) & (chain["dte"] <= 30)
        )
        valid = chain.loc[mask]

        if valid.empty:
            return {"hiro_value": 0, "signal": "neutral",
                    "description": "HIRO: no valid contracts"}

        is_call = valid["option_type"] == "call"
        call_delta_vol = float((valid.loc[is_call, "delta"].abs() * valid.loc[is_call, "volume"]).sum())
        put_delta_vol = float((valid.loc[~is_call, "delta"].abs() * valid.loc[~is_call, "volume"]).sum())

        total = call_delta_vol + put_delta_vol
        if total == 0:
            return {"hiro_value": 0, "signal": "neutral",
                    "description": "HIRO: zero volume"}

        hiro = ((call_delta_vol - put_delta_vol) / total) * 100

        if hiro > 30:
            signal = "STRONG_BUY"
        elif hiro > 10:
            signal = "MILD_BUY"
        elif hiro < -30:
            signal = "STRONG_SELL"
        elif hiro < -10:
            signal = "MILD_SELL"
        else:
            signal = "NEUTRAL"

        return {
            "hiro_value": round(hiro, 1),
            "signal": signal,
            "description": f"HIRO={hiro:.0f} (vol-delta) -> {signal}",
        }

    # ------------------------------------------------------------------
    # Synthesis (combines gamma + IV + flow into unified recommendation)
    # ------------------------------------------------------------------

    def _synthesize(self, gamma: dict, iv: dict, flow: dict) -> dict:
        """
        Combine signals into unified recommendation.
        Replicates the logic from microstructure_orchestrator.py.
        """
        gamma_regime = gamma.get("gamma_regime", "NEUTRAL_GAMMA")
        iv_rank = iv.get("iv_rank", 50)
        flow_score = flow.get("net_premium_score", 0)
        gex_val = gamma.get("gex", 0)

        # Sell premium conditions
        if (
            gamma_regime == "POSITIVE_GAMMA"
            and iv_rank > 50
            and abs(flow_score) < 0.5
        ):
            return {
                "primary_action": "SELL_PREMIUM",
                "confidence": 0.85,
                "strategies": ["iron_condors", "credit_spreads"],
                "reason": f"Positive gamma (GEX={gex_val:,.0f}) + IV rank {iv_rank:.0f} + neutral flow",
            }

        # Buy premium (directional) conditions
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
                "reason": f"IV rank {iv_rank:.0f} cheap + {direction} flow ({flow_score:.2f})",
            }

        # Gamma scalping / vol buying conditions
        if iv_rank < 40 and abs(flow_score) < 0.3:
            return {
                "primary_action": "BUY_VOLATILITY",
                "confidence": 0.70,
                "strategies": ["atm_straddles", "gamma_scalping"],
                "reason": f"IV rank {iv_rank:.0f} cheap + neutral flow",
            }

        # Directional with flow confirmation
        if flow_score > 0.5 and gamma_regime != "NEGATIVE_GAMMA":
            return {
                "primary_action": "BULL_SPREADS",
                "confidence": 0.75,
                "strategies": ["bull_call_spreads", "bull_put_spreads"],
                "reason": f"Bullish flow ({flow_score:.2f}) + {gamma_regime}",
            }

        if flow_score < -0.5 and gamma_regime != "POSITIVE_GAMMA":
            return {
                "primary_action": "BEAR_SPREADS",
                "confidence": 0.75,
                "strategies": ["bear_put_spreads"],
                "reason": f"Bearish flow ({flow_score:.2f}) + {gamma_regime}",
            }

        # No clear edge
        return {
            "primary_action": "WAIT",
            "confidence": 0.50,
            "strategies": [],
            "reason": "Mixed signals, no clear edge",
        }
