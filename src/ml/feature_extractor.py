"""
Entry Feature Extractor — Computes ML features for candidate trade entries.

Extracts ~46 features from backtester runtime state for each candidate
entry point. Features are grouped into: squeeze, regime/macro, price action,
strategy-specific, microstructure, portfolio state, GEX, and chain quality.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Regime encoding
REGIME_MAP = {
    "Bull": 0, "Bull_Volatile": 1, "Bear": 2,
    "Bear_Mild": 3, "Sideways": 4, "Volatile": 5, "Recovery": 6,
}

STRATEGY_MAP = {
    "bull_call_spreads": 0, "risk_reversals": 1, "leaps_momentum": 2,
    "bear_put_spreads": 3, "iron_condors": 4, "short_premium": 5,
    "atm_straddles": 6, "value_call_spreads": 7, "vix_call_spreads": 8,
    "protective_puts": 9, "bull_put_spreads": 10,
}

HIRO_MAP = {
    "STRONG_BUY": 2, "MILD_BUY": 1, "NEUTRAL": 0,
    "MILD_SELL": -1, "STRONG_SELL": -2,
}


class EntryFeatureExtractor:
    """Computes features for ML entry classification."""

    def __init__(self):
        self._regime_history = []

    def compute_features(
        self,
        strategy_name: str,
        underlying: str,
        underlying_price: float,
        date: str,
        regime: str,
        confidence: float,
        squeeze_signal: Dict,
        adx_signal: Dict,
        micro_signals: Dict,
        sector_rank: int,
        vix: float,
        ohlcv: Optional[pd.DataFrame],
        portfolio_equity: float,
        open_positions: list,
        regime_history: list,
        chain: Optional[pd.DataFrame] = None,
        dte_at_entry: int = 0,
    ) -> Dict:
        """
        Compute all features for a candidate entry.

        Returns dict of {feature_name: value} ready for ML input.
        """
        f = {}

        # Group A: TTM Squeeze (7 features)
        f.update(self._squeeze_features(squeeze_signal))

        # Group B: Regime & Macro (8 features)
        f.update(self._regime_features(regime, confidence, vix, regime_history))

        # Group C: Price Action (7 features)
        f.update(self._price_action_features(ohlcv, date, underlying_price))

        # Group D: Strategy-Specific (5 features)
        f.update(self._strategy_features(strategy_name, underlying, sector_rank))

        # Group E: Microstructure (4 features)
        f.update(self._micro_features(micro_signals))

        # Group F: Portfolio State (4 features)
        f.update(self._portfolio_features(
            portfolio_equity, open_positions, underlying
        ))

        # Group G: GEX Features (5 features) — v8.0
        f.update(self._gex_features(micro_signals, underlying_price))

        # Group H: Chain Quality Features (6 features) — v8.0
        f.update(self._chain_quality_features(
            ohlcv, date, underlying_price, chain, dte_at_entry, regime_history
        ))

        return f

    def _squeeze_features(self, sq: Dict) -> Dict:
        return {
            "sq_on": int(sq.get("squeeze_on", False)),
            "sq_level": self._encode_squeeze_level(sq.get("squeeze_level", "none")),
            "sq_bars": sq.get("squeeze_bars", 0),
            "sq_fire": int(sq.get("squeeze_fire", False)),
            "sq_momentum": sq.get("momentum", 0.0),
            "sq_mom_rising": int(sq.get("momentum_direction", "") == "bullish"),
            "sq_mom_norm": sq.get("momentum_norm", 0.0),
        }

    def _regime_features(
        self, regime: str, confidence: float, vix: float,
        regime_history: list,
    ) -> Dict:
        regime_code = REGIME_MAP.get(regime, -1)

        # Regime stability: how many days in current regime
        days_in_regime = 0
        if regime_history:
            for i in range(len(regime_history) - 1, -1, -1):
                if regime_history[i][1] == regime:
                    days_in_regime += 1
                else:
                    break

        # Regime transitions in last 30 entries
        transitions_30d = 0
        recent = regime_history[-30:] if len(regime_history) >= 30 else regime_history
        for i in range(1, len(recent)):
            if recent[i][1] != recent[i - 1][1]:
                transitions_30d += 1

        return {
            "regime": regime_code,
            "regime_conf": confidence,
            "regime_days": min(days_in_regime, 60),
            "regime_transitions_30d": transitions_30d,
            "vix": vix,
            "vix_bucket": self._vix_bucket(vix),
            "is_bull_regime": int(regime in ("Bull", "Bull_Volatile", "Recovery")),
            "is_bear_regime": int(regime in ("Bear", "Bear_Mild")),
        }

    def _price_action_features(
        self, ohlcv: Optional[pd.DataFrame], date: str,
        underlying_price: float,
    ) -> Dict:
        defaults = {
            "rsi_14": 50.0,
            "price_vs_20sma": 0.0,
            "price_vs_50sma": 0.0,
            "rv_10d": 0.20,
            "rv_21d": 0.20,
            "adx": 20.0,
            "volume_ratio": 1.0,
        }

        if ohlcv is None or ohlcv.empty or underlying_price <= 0:
            return defaults

        try:
            dt = pd.Timestamp(date)
            close_col = "close" if "close" in ohlcv.columns else "Close"
            vol_col = "volume" if "volume" in ohlcv.columns else "Volume"
            hist = ohlcv.loc[:dt]

            if len(hist) < 50:
                return defaults

            close = hist[close_col].values.astype(float)

            # RSI-14
            deltas = np.diff(close[-15:])
            gains = np.maximum(deltas, 0)
            losses = np.maximum(-deltas, 0)
            avg_gain = np.mean(gains) if len(gains) > 0 else 0
            avg_loss = np.mean(losses) if len(losses) > 0 else 1e-9
            rs = avg_gain / max(avg_loss, 1e-9)
            rsi = 100 - (100 / (1 + rs))

            # SMA ratios
            sma_20 = np.mean(close[-20:])
            sma_50 = np.mean(close[-50:])
            price_vs_20 = (underlying_price / sma_20 - 1) * 100
            price_vs_50 = (underlying_price / sma_50 - 1) * 100

            # Realized vol
            returns = np.diff(np.log(close))
            rv_10d = np.std(returns[-10:]) * np.sqrt(252) if len(returns) >= 10 else 0.20
            rv_21d = np.std(returns[-21:]) * np.sqrt(252) if len(returns) >= 21 else 0.20

            # ADX (simple approximation from price action)
            high_col = "high" if "high" in ohlcv.columns else "High"
            low_col = "low" if "low" in ohlcv.columns else "Low"
            if high_col in hist.columns and low_col in hist.columns:
                highs = hist[high_col].values[-14:].astype(float)
                lows = hist[low_col].values[-14:].astype(float)
                atr = np.mean(highs - lows)
                price_range = close[-1] - close[-14] if len(close) >= 14 else 0
                adx_proxy = min(abs(price_range) / max(atr, 1e-9) * 10, 50)
            else:
                adx_proxy = 20.0

            # Volume ratio
            if vol_col in hist.columns:
                vol = hist[vol_col].values[-21:].astype(float)
                if len(vol) >= 21 and np.mean(vol[:-1]) > 0:
                    volume_ratio = vol[-1] / np.mean(vol[:-1])
                else:
                    volume_ratio = 1.0
            else:
                volume_ratio = 1.0

            return {
                "rsi_14": round(rsi, 1),
                "price_vs_20sma": round(price_vs_20, 2),
                "price_vs_50sma": round(price_vs_50, 2),
                "rv_10d": round(rv_10d, 4),
                "rv_21d": round(rv_21d, 4),
                "adx": round(adx_proxy, 1),
                "volume_ratio": round(volume_ratio, 2),
            }
        except Exception:
            return defaults

    def _strategy_features(
        self, strategy_name: str, underlying: str, sector_rank: int,
    ) -> Dict:
        is_debit = strategy_name in (
            "bull_call_spreads", "bear_put_spreads", "leaps_momentum",
            "vix_call_spreads", "protective_puts",
        )
        is_credit = strategy_name in (
            "iron_condors", "short_premium", "bull_put_spreads",
            "wide_iron_condors",
        )
        is_index = underlying in ("SPY", "QQQ", "IWM")

        return {
            "strategy": STRATEGY_MAP.get(strategy_name, -1),
            "is_debit": int(is_debit),
            "is_credit": int(is_credit),
            "is_index_etf": int(is_index),
            "sector_rank": sector_rank,
        }

    def _micro_features(self, micro: Dict) -> Dict:
        iv = micro.get("iv", {})
        flow = micro.get("flow", {})
        gamma = micro.get("gamma", {})

        flow_dir = flow.get("flow_direction", "neutral")
        flow_score = 0
        if flow_dir == "bullish":
            flow_score = 1
        elif flow_dir == "bearish":
            flow_score = -1

        gamma_regime = gamma.get("gamma_regime", "NEUTRAL_GAMMA")
        gamma_score = 0
        if gamma_regime == "POSITIVE_GAMMA":
            gamma_score = 1
        elif gamma_regime == "NEGATIVE_GAMMA":
            gamma_score = -1

        return {
            "iv_rank": iv.get("iv_rank", 50),
            "flow_score": flow_score,
            "gamma_score": gamma_score,
            "iv_hv_ratio": iv.get("iv_hv_ratio", 1.0),
        }

    def _gex_features(self, micro: Dict, underlying_price: float) -> Dict:
        """Group G: GEX-derived features (5 features) — v8.0."""
        gamma = micro.get("gamma", {})
        gamma_levels = micro.get("gamma_levels", {})
        hiro = micro.get("hiro", {})

        # GEX ratio (scale-invariant gamma regime indicator)
        gex_ratio = gamma.get("gex_ratio", 0.5)

        # GEX regime as numeric
        gamma_regime = gamma.get("gamma_regime", "NEUTRAL_GAMMA")
        gex_regime_num = 0
        if gamma_regime == "POSITIVE_GAMMA":
            gex_regime_num = 1
        elif gamma_regime == "NEGATIVE_GAMMA":
            gex_regime_num = -1

        # HIRO signal numeric
        hiro_signal = hiro.get("signal", "NEUTRAL")
        hiro_signal_num = HIRO_MAP.get(hiro_signal, 0)

        # Price vs gamma levels
        zero_gamma = gamma_levels.get("zero_gamma", gamma.get("zero_gamma", 0))
        call_wall = gamma_levels.get("call_wall", 0)

        price_vs_zero_gamma = 0.0
        if zero_gamma > 0 and underlying_price > 0:
            price_vs_zero_gamma = round(
                (underlying_price - zero_gamma) / underlying_price, 4
            )

        price_vs_call_wall = 0.0
        if call_wall > 0 and underlying_price > 0:
            price_vs_call_wall = round(
                (underlying_price - call_wall) / underlying_price, 4
            )

        return {
            "gex_ratio": round(gex_ratio, 4),
            "gex_regime_num": gex_regime_num,
            "hiro_signal_num": hiro_signal_num,
            "price_vs_zero_gamma": price_vs_zero_gamma,
            "price_vs_call_wall": price_vs_call_wall,
        }

    def _chain_quality_features(
        self,
        ohlcv: Optional[pd.DataFrame],
        date: str,
        underlying_price: float,
        chain: Optional[pd.DataFrame],
        dte_at_entry: int,
        regime_history: list,
    ) -> Dict:
        """Group H: Chain quality & context features (6 features) — v8.0."""
        defaults = {
            "underlying_return_5d": 0.0,
            "underlying_return_21d": 0.0,
            "dte_at_entry": dte_at_entry,
            "days_since_regime_change": 0,
            "put_call_vol_ratio": 1.0,
            "atm_iv_level": 0.20,
        }

        # Underlying returns from OHLCV
        if ohlcv is not None and not ohlcv.empty and underlying_price > 0:
            try:
                dt = pd.Timestamp(date)
                close_col = "close" if "close" in ohlcv.columns else "Close"
                hist = ohlcv.loc[:dt]
                close = hist[close_col].values.astype(float)

                if len(close) >= 6:
                    defaults["underlying_return_5d"] = round(
                        (close[-1] / close[-6] - 1) * 100, 2
                    )
                if len(close) >= 22:
                    defaults["underlying_return_21d"] = round(
                        (close[-1] / close[-22] - 1) * 100, 2
                    )
            except Exception:
                pass

        # Days since regime change (from regime_history)
        if regime_history and len(regime_history) >= 2:
            current_regime = regime_history[-1][1]
            days = 0
            for i in range(len(regime_history) - 1, -1, -1):
                if regime_history[i][1] == current_regime:
                    days += 1
                else:
                    break
            defaults["days_since_regime_change"] = min(days, 60)

        # Chain-derived features
        if chain is not None and not chain.empty and underlying_price > 0:
            try:
                # Put/call volume ratio
                calls = chain[chain["option_type"] == "call"]
                puts = chain[chain["option_type"] == "put"]
                call_vol = calls["volume"].sum() if "volume" in chain.columns else 0
                put_vol = puts["volume"].sum() if "volume" in chain.columns else 0
                if call_vol > 0:
                    defaults["put_call_vol_ratio"] = round(
                        put_vol / call_vol, 3
                    )

                # ATM IV level (25-45 DTE calls near the money)
                if "iv" in chain.columns:
                    atm_mask = (
                        (chain["dte"] >= 25) & (chain["dte"] <= 45) &
                        (chain["option_type"] == "call") &
                        (chain["iv"] > 0) &
                        (abs(chain["strike"] - underlying_price) / underlying_price < 0.03)
                    )
                    atm_ivs = chain.loc[atm_mask, "iv"]
                    if not atm_ivs.empty:
                        defaults["atm_iv_level"] = round(
                            float(atm_ivs.median()), 4
                        )
            except Exception:
                pass

        return defaults

    def _portfolio_features(
        self, equity: float, open_positions: list, underlying: str,
    ) -> Dict:
        total_exposure = sum(abs(p.entry_price) for p in open_positions)
        heat = total_exposure / max(equity, 1) if equity > 0 else 0
        same_und = sum(1 for p in open_positions if p.underlying == underlying)

        return {
            "portfolio_heat": round(heat, 3),
            "open_positions": len(open_positions),
            "same_underlying_count": same_und,
            "equity_vs_initial": round(equity / 100_000, 3),
        }

    @staticmethod
    def _encode_squeeze_level(level) -> int:
        if isinstance(level, str):
            mapping = {"none": 0, "low": 1, "mid": 2, "high": 3}
            return mapping.get(level.lower(), 0)
        return int(level) if level else 0

    @staticmethod
    def _vix_bucket(vix: float) -> int:
        if vix < 15:
            return 0
        elif vix < 25:
            return 1
        elif vix < 35:
            return 2
        return 3
