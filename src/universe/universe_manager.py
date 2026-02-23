"""
Universe Manager — B3 Score Dynamic Universe Scanner

Scans all optionable US stocks through B3 Score (15-factor trend
confluence) to discover A+ bull/bear setups on dynamic tickers.

Two-tier architecture:
  Tier 1 (Hardcoded): 8 tickers (SPY/QQQ/IWM + Mag 5) — always active
  Tier 2 (Dynamic): Up to ~50/day from B3 >= 10 + squeeze + EMA21 proximity

B3 scores are pre-computed at backtest init for O(1) daily lookups.
"""

import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

from src.universe.b3_score import B3ScoreCalculator, B3Result
from src.layer1_75_timing.squeeze_ultra import SqueezeUltra

logger = logging.getLogger(__name__)


# Keep SqueezeState for backward compatibility with existing code
class SqueezeState(Enum):
    NO_SQUEEZE = "no_squeeze"
    LOW = "low"
    MID = "mid"
    HIGH = "high"
    FIRING_BULL = "firing_bull"
    FIRING_BEAR = "firing_bear"


@dataclass
class ScanResult:
    """Result of analyzing one ticker through the B3 pipeline."""
    ticker: str
    squeeze_state: SqueezeState
    squeeze_bars: int
    momentum: float
    momentum_increasing: bool
    adx: float
    iv_rank: Optional[float]
    sector: str
    is_hardcoded: bool
    squeeze_level: str  # 'high', 'mid', 'low', 'none', 'firing'

    # B3 Score fields (new)
    b3_score: int = 0
    bull_score: int = 0
    bear_score: int = 0
    aplus_bull: bool = False
    aplus_bear: bool = False
    atrs_from_ema21: float = 0.0
    atr_trail: float = 0.0
    atr_state: int = 0
    close: float = 0.0
    ema21: float = 0.0
    volume_ratio: float = 1.0
    sma200_pct: float = 0.0
    b3_data: Optional[dict] = None  # Raw B3 data dict for ML features

    # v3 Setup fields
    v3_setup: bool = False          # All v3 criteria met
    ema_stacked: bool = False       # EMA8 > EMA21 > EMA34
    squeeze_dot_count: int = 0      # Consecutive squeeze bars
    squeeze_momentum: float = 0.0   # Close - KC midline
    sq_mom_up_2d: bool = False      # Squeeze momentum rising 2+ days
    sq_mom_down_2d: bool = False    # Squeeze momentum falling 2+ days
    macd_increasing: bool = False   # MACD histogram rising

    # v9 Squeeze Ultra fields
    ultra_squeeze_type: int = 0         # 0=none, 1=low, 2=mid, 3=high
    ultra_ideal_bull: bool = False      # Bullish ideal squeeze
    ultra_ideal_bear: bool = False      # Bearish ideal squeeze
    ultra_momentum: float = 0.0        # Ultra momentum (linreg)
    ultra_momentum_slope: float = 0.0  # Ultra momentum acceleration
    ultra_squeeze_bars: int = 0        # Ultra consecutive squeeze bars
    ultra_fired: bool = False          # Ultra squeeze fired (ON→OFF)


class UniverseManager:
    """
    Daily universe scanner. Uses B3 Score for dynamic ticker discovery.

    Hardcoded tickers always included (compute B3 for supplemental routing).
    Dynamic tickers only included if B3 >= threshold AND squeeze active.

    B3 scores pre-computed at init for all tickers (vectorized over full
    history). Daily scan is O(tickers) lookups, not O(tickers × bars).
    """

    MAG_5 = ["AAPL", "MSFT", "NVDA", "META", "GOOGL"]
    INDEX_ETFS = ["SPY", "QQQ", "IWM"]
    HARDCODED = MAG_5 + INDEX_ETFS

    def __init__(self, config: dict):
        self.config = config

        # B3 Score calculator (replaces TTM squeeze-only analysis)
        b3_cfg = config.get("b3_scanner", config.get("b3", {}))
        scoring_cfg = b3_cfg.get("scoring", {})
        squeeze_cfg = b3_cfg.get("squeeze", {})
        macd_cfg = b3_cfg.get("macd", {})
        atr_cfg = b3_cfg.get("atr_trail", {})

        self.b3_calculator = B3ScoreCalculator({
            "bull_threshold": scoring_cfg.get("bull_threshold", 10),
            "bear_threshold": scoring_cfg.get("bear_threshold", -10),
            "bb_length": squeeze_cfg.get("bb_length", 20),
            "bb_mult": squeeze_cfg.get("bb_mult", 2.0),
            "kc_length": squeeze_cfg.get("kc_length", 20),
            "kc_mult": squeeze_cfg.get("kc_mult", 1.75),
            "macd_fast": macd_cfg.get("fast", 24),
            "macd_slow": macd_cfg.get("slow", 52),
            "macd_signal": macd_cfg.get("signal", 9),
            "atr_period": atr_cfg.get("period", 9),
            "atr_factor": atr_cfg.get("factor", 2.4),
        })

        self.bull_threshold = scoring_cfg.get("bull_threshold", 10)
        self.bear_threshold = scoring_cfg.get("bear_threshold", -10)

        # v5: Continuous dynamic filter (replaces strict v3_setup AND-gate)
        dynamic_cfg = b3_cfg.get("dynamic_filter", {})
        self.dynamic_b3_threshold = dynamic_cfg.get("b3_threshold", 6)
        self.dynamic_adx_min = dynamic_cfg.get("adx_min", 15)

        # Entry proximity filter (v2: widened to 2.0 ATRs)
        entry_cfg = b3_cfg.get("entry", {})
        self.max_atrs_from_ema21 = entry_cfg.get("max_atrs_from_ema21", 2.0)

        # Liquidity filters (from universe_config)
        liq = config.get("liquidity", config.get("dynamic_scan", {}).get("liquidity", {}))
        self.min_market_cap = liq.get("min_market_cap", 2_000_000_000)
        self.min_price = liq.get("min_stock_price", 10)
        self.min_options_vol = liq.get("min_avg_options_volume", 10000)

        # Legacy TTM squeeze params (for squeeze_level compat in ScanResult)
        sq_cfg = config.get("ttm_squeeze", config.get("dynamic_scan", {}).get("ttm_squeeze", {}))
        self.length = sq_cfg.get("length", 20)
        self.nBB = sq_cfg.get("nBB", 2.0)
        self.nK_high = sq_cfg.get("nK_high", 1.0)
        self.nK_mid = sq_cfg.get("nK_mid", 1.5)
        self.nK_low = sq_cfg.get("nK_low", 2.0)

        # v9: Squeeze Ultra engine
        ultra_cfg = config.get("squeeze_ultra", {})
        self._ultra_enabled = ultra_cfg.get("enabled", False)
        self.squeeze_ultra = SqueezeUltra(ultra_cfg) if self._ultra_enabled else None

        self._precomputed = False

    def precompute_b3(
        self,
        all_ohlcv: Dict[str, pd.DataFrame],
        metadata: Optional[pd.DataFrame] = None,
    ) -> None:
        """
        Pre-compute B3 scores for all tickers at backtest init.
        Called once — subsequent scan_universe() calls are O(1) lookups.
        """
        self.b3_calculator.precompute(all_ohlcv, metadata)
        # v9: Pre-compute Squeeze Ultra alongside B3
        if self.squeeze_ultra is not None:
            self.squeeze_ultra.precompute(all_ohlcv)
        self._precomputed = True
        self._metadata = metadata

    # ------------------------------------------------------------------
    # Main scan
    # ------------------------------------------------------------------

    def scan_universe(
        self,
        date: str,
        all_ohlcv: Dict[str, pd.DataFrame],
        metadata: Optional[pd.DataFrame] = None,
    ) -> Dict[str, ScanResult]:
        """
        Run B3-based scan for a single trading day.

        If B3 scores are pre-computed, uses O(1) lookups.
        Otherwise falls back to per-day computation (slower).
        """
        universe = {}
        meta = metadata if metadata is not None else getattr(self, '_metadata', None)

        # Stage 0: Hardcoded tickers (always included)
        for ticker in self.HARDCODED:
            result = self._analyze_ticker_b3(ticker, date, all_ohlcv, meta, is_hardcoded=True)
            if result:
                universe[ticker] = result

        # Stage 1 + 2: Dynamic tickers (liquidity → B3 filter)
        for ticker in all_ohlcv:
            if ticker in self.HARDCODED:
                continue

            # Liquidity filter
            if not self._passes_liquidity(ticker, meta):
                continue

            result = self._analyze_ticker_b3(ticker, date, all_ohlcv, meta, is_hardcoded=False)
            if result is None:
                continue

            # v5: Continuous B3/ADX threshold (replaces strict v3_setup AND-gate)
            b3_abs = abs(result.b3_score)
            if b3_abs >= self.dynamic_b3_threshold and result.adx >= self.dynamic_adx_min:
                universe[ticker] = result

        n_hardcoded = sum(1 for s in universe.values() if s.is_hardcoded)
        n_dynamic = len(universe) - n_hardcoded
        logger.info(
            f"[{date}] Universe scan: {len(universe)} tickers "
            f"({n_hardcoded} hardcoded, {n_dynamic} dynamic)"
        )

        return universe

    # ------------------------------------------------------------------
    # Per-ticker B3 analysis
    # ------------------------------------------------------------------

    def _analyze_ticker_b3(
        self,
        ticker: str,
        date: str,
        all_ohlcv: Dict[str, pd.DataFrame],
        metadata: Optional[pd.DataFrame],
        is_hardcoded: bool,
    ) -> Optional[ScanResult]:
        """Analyze one ticker using pre-computed B3 scores."""
        try:
            b3_data = self.b3_calculator.get_score(ticker, date)
            if b3_data is None:
                return None

            # Get sector from metadata
            sector = "Unknown"
            if metadata is not None and not metadata.empty:
                row = metadata[metadata["ticker"] == ticker]
                if not row.empty:
                    sector = row.iloc[0].get("sector", "Unknown")

            # Map B3 state to legacy SqueezeState for compatibility
            squeeze_state, squeeze_level = self._b3_to_squeeze_state(b3_data)

            # Compute squeeze bars from B3 squeeze history
            squeeze_bars = self._count_squeeze_bars(ticker, date)

            # IV rank proxy from B3 data (not used for gating, just for ScanResult compat)
            ohlcv = all_ohlcv.get(ticker)
            iv_rank = self._compute_iv_rank_proxy(ohlcv, date) if ohlcv is not None else 50.0

            # v9: Squeeze Ultra lookup
            ultra = (
                self.squeeze_ultra.get_signal(ticker, date)
                if self.squeeze_ultra is not None
                else SqueezeUltra.default_signal()
            )

            return ScanResult(
                ticker=ticker,
                squeeze_state=squeeze_state,
                squeeze_bars=squeeze_bars,
                momentum=b3_data.get("momentum", 0.0),
                momentum_increasing=False,  # Not needed for B3 routing
                adx=b3_data.get("adx", 15.0),
                iv_rank=iv_rank,
                sector=sector,
                is_hardcoded=is_hardcoded,
                squeeze_level=squeeze_level,
                # B3 fields
                b3_score=b3_data.get("b3_score", 0),
                bull_score=b3_data.get("bull_score", 0),
                bear_score=b3_data.get("bear_score", 0),
                aplus_bull=b3_data.get("aplus_bull", False),
                aplus_bear=b3_data.get("aplus_bear", False),
                atrs_from_ema21=b3_data.get("atrs_from_ema21", 99.0),
                atr_trail=b3_data.get("atr_trail", 0.0),
                atr_state=b3_data.get("atr_state", 0),
                close=b3_data.get("close", 0.0),
                ema21=b3_data.get("ema21", 0.0),
                volume_ratio=b3_data.get("volume_ratio", 1.0),
                sma200_pct=b3_data.get("sma200_pct", 0.0),
                b3_data=b3_data,
                # v3 setup fields
                v3_setup=b3_data.get("v3_setup", False),
                ema_stacked=b3_data.get("ema_stacked", False),
                squeeze_dot_count=b3_data.get("squeeze_dot_count", 0),
                squeeze_momentum=b3_data.get("squeeze_momentum", 0.0),
                sq_mom_up_2d=b3_data.get("sq_mom_up_2d", False),
                sq_mom_down_2d=b3_data.get("sq_mom_down_2d", False),
                macd_increasing=b3_data.get("macd_increasing", False),
                # v9: Squeeze Ultra fields
                ultra_squeeze_type=ultra.get("ultra_squeeze_type", 0),
                ultra_ideal_bull=ultra.get("ultra_ideal_bull", False),
                ultra_ideal_bear=ultra.get("ultra_ideal_bear", False),
                ultra_momentum=ultra.get("ultra_momentum", 0.0),
                ultra_momentum_slope=ultra.get("ultra_momentum_slope", 0.0),
                ultra_squeeze_bars=ultra.get("ultra_squeeze_bars", 0),
                ultra_fired=ultra.get("ultra_fired", False),
            )
        except Exception as e:
            logger.debug(f"B3 analysis failed for {ticker}: {e}")
            return None

    def _b3_to_squeeze_state(self, b3_data: dict) -> tuple:
        """Map B3 data to legacy SqueezeState enum for backward compatibility."""
        squeeze = b3_data.get("squeeze", False)
        b3 = b3_data.get("b3_score", 0)

        if not squeeze:
            # Check if momentum suggests recent firing
            if b3 >= self.bull_threshold:
                return SqueezeState.FIRING_BULL, "firing"
            elif b3 <= self.bear_threshold:
                return SqueezeState.FIRING_BEAR, "firing"
            return SqueezeState.NO_SQUEEZE, "none"

        # In squeeze with high B3 → treat as "high" squeeze
        if abs(b3) >= 12:
            return SqueezeState.HIGH, "high"
        elif abs(b3) >= 8:
            return SqueezeState.MID, "mid"
        else:
            return SqueezeState.LOW, "low"

    def _count_squeeze_bars(self, ticker: str, date: str) -> int:
        """Count consecutive squeeze bars ending at date from pre-computed data."""
        df = self.b3_calculator._cache.get(ticker)
        if df is None:
            return 0
        dt = pd.Timestamp(date)
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        mask = idx <= dt
        if not mask.any():
            return 0
        subset = df.iloc[mask.values] if hasattr(mask, 'values') else df.loc[mask]
        if "squeeze" not in subset.columns:
            return 0

        # Count backwards from date
        squeeze_vals = subset["squeeze"].values
        count = 0
        for i in range(len(squeeze_vals) - 1, -1, -1):
            if squeeze_vals[i]:
                count += 1
            else:
                break
        return count

    # ------------------------------------------------------------------
    # Liquidity filter (unchanged)
    # ------------------------------------------------------------------

    def _passes_liquidity(
        self, ticker: str, metadata: Optional[pd.DataFrame]
    ) -> bool:
        """Check if a ticker passes minimum liquidity requirements."""
        if metadata is None or metadata.empty:
            return False
        row = metadata[metadata["ticker"] == ticker]
        if row.empty:
            return False
        row = row.iloc[0]
        return (
            row.get("market_cap", 0) >= self.min_market_cap
            and row.get("price", 0) >= self.min_price
            and row.get("avg_options_volume", 0) >= self.min_options_vol
        )

    # ------------------------------------------------------------------
    # IV rank proxy (unchanged from original)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_iv_rank_proxy(
        ohlcv: pd.DataFrame, date: str,
        short_window: int = 21, long_window: int = 252,
    ) -> float:
        """Approximate IV rank using realized vol percentile."""
        try:
            dt = pd.Timestamp(date)
            close_col = "close" if "close" in ohlcv.columns else "Close"
            ohlcv_idx = ohlcv.copy()
            if ohlcv_idx.index.tz is not None:
                ohlcv_idx.index = ohlcv_idx.index.tz_localize(None)
            hist = ohlcv_idx.loc[:dt][close_col].values.astype(float)

            if len(hist) < long_window + short_window:
                return 50.0

            returns = np.diff(np.log(hist))
            current_rv = np.std(returns[-short_window:]) * np.sqrt(252) * 100

            rv_series = []
            for i in range(long_window):
                end = len(returns) - i
                start = end - short_window
                if start < 0:
                    break
                rv = np.std(returns[start:end]) * np.sqrt(252) * 100
                rv_series.append(rv)

            if not rv_series:
                return 50.0

            rank = sum(1 for rv in rv_series if rv <= current_rv) / len(rv_series) * 100
            return round(rank, 1)
        except Exception:
            return 50.0
