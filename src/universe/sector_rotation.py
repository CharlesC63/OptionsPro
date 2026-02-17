"""
Sector Rotation Engine — Multi-Timeframe Relative Strength vs SPY

Ranks 11 GICS sectors by weighted relative strength (1m: 50%, 3m: 30%, 6m: 20%).
Only stocks in the top N sectors with positive relative AND absolute momentum
are eligible for dynamic trading.

Provides sector-weighted position sizing: #1 sector gets larger positions,
#4 sector gets smaller positions.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Sector ETF → GICS sector name mapping
SECTOR_ETFS = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLE": "Energy",
    "XLI": "Industrials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLB": "Materials",
    "XLU": "Utilities",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
}

# Reverse mapping: sector name → ETF
SECTOR_TO_ETF = {v: k for k, v in SECTOR_ETFS.items()}


class SectorRotationEngine:
    """
    Ranks sectors by multi-timeframe relative strength vs SPY.

    Only stocks in the top-ranked sectors with positive momentum
    are eligible for dynamic B3 trading. Sector rank also determines
    position size multiplier.
    """

    def __init__(self, config: dict = None):
        cfg = config or {}
        sr_cfg = cfg.get("sector_rotation", cfg.get("b3_scanner", {}).get("sector_rotation", {}))

        self.weights = sr_cfg.get("scoring_weights", {"1m": 0.50, "3m": 0.30, "6m": 0.20})
        self.top_n_sectors = sr_cfg.get("top_n_sectors", 4)
        self.require_positive_absolute = sr_cfg.get("require_positive_absolute", True)

        # Sector-weighted sizing multipliers by rank position
        size_cfg = sr_cfg.get("sector_size_multipliers", {1: 0.70, 2: 0.60, 3: 0.50, 4: 0.40})
        self.size_multipliers = {int(k): v for k, v in size_cfg.items()}

        # Cache: date_str → rankings list (avoid recomputing for same day)
        self._cache: Dict[str, List[dict]] = {}
        self._allowed_cache: Dict[str, List[str]] = {}

    def rank_sectors(
        self, date: str, sector_etf_data: Dict[str, pd.DataFrame],
        spy_data: Optional[pd.DataFrame] = None,
    ) -> List[dict]:
        """
        Rank sectors by relative strength vs SPY.

        Args:
            date: Trading date string
            sector_etf_data: {ETF_ticker: OHLCV DataFrame} for sector ETFs
            spy_data: SPY OHLCV DataFrame (if None, tries to find in sector_etf_data)

        Returns:
            Sorted list of dicts: [{sector, etf, score, ret_1m, ret_3m, ret_6m, abs_ret_1m}, ...]
        """
        date_key = str(date)
        if date_key in self._cache:
            return self._cache[date_key]

        spy = spy_data
        if spy is None:
            spy = sector_etf_data.get("SPY")
        if spy is None or spy.empty:
            return []

        dt = pd.Timestamp(date)
        rankings = []

        # Normalize SPY column names
        spy_close = self._get_close_series(spy)
        if spy_close is None:
            return []

        spy_hist = spy_close.loc[:dt]
        if len(spy_hist) < 126:
            return []

        for etf, sector in SECTOR_ETFS.items():
            df = sector_etf_data.get(etf)
            if df is None or df.empty:
                continue

            etf_close = self._get_close_series(df)
            if etf_close is None:
                continue

            etf_hist = etf_close.loc[:dt]
            if len(etf_hist) < 126:
                continue

            # Align to common dates
            spy_vals = spy_hist.values
            etf_vals = etf_hist.values

            if len(spy_vals) < 126 or len(etf_vals) < 126:
                continue

            # Relative returns vs SPY at 1m/3m/6m lookbacks
            try:
                ret_1m_etf = etf_vals[-1] / etf_vals[-21] - 1
                ret_1m_spy = spy_vals[-1] / spy_vals[-21] - 1
                ret_1m = ret_1m_etf - ret_1m_spy

                ret_3m_etf = etf_vals[-1] / etf_vals[-63] - 1
                ret_3m_spy = spy_vals[-1] / spy_vals[-63] - 1
                ret_3m = ret_3m_etf - ret_3m_spy

                ret_6m_etf = etf_vals[-1] / etf_vals[-126] - 1
                ret_6m_spy = spy_vals[-1] / spy_vals[-126] - 1
                ret_6m = ret_6m_etf - ret_6m_spy

                abs_ret_1m = ret_1m_etf  # Absolute 1-month return (not relative)
            except (IndexError, ZeroDivisionError):
                continue

            # Weighted relative strength score
            w = self.weights
            score = (
                w.get("1m", 0.50) * ret_1m
                + w.get("3m", 0.30) * ret_3m
                + w.get("6m", 0.20) * ret_6m
            )

            # Bonus for positive absolute momentum
            if abs_ret_1m > 0:
                score += 0.02

            rankings.append({
                "sector": sector,
                "etf": etf,
                "score": round(float(score), 4),
                "ret_1m": round(float(ret_1m), 4),
                "ret_3m": round(float(ret_3m), 4),
                "ret_6m": round(float(ret_6m), 4),
                "abs_ret_1m": round(float(abs_ret_1m), 4),
            })

        rankings.sort(key=lambda x: x["score"], reverse=True)

        # Assign rank
        for i, r in enumerate(rankings):
            r["rank"] = i + 1

        self._cache[date_key] = rankings
        return rankings

    def get_allowed_sectors(
        self, date: str, sector_etf_data: Dict[str, pd.DataFrame],
        spy_data: Optional[pd.DataFrame] = None,
    ) -> List[str]:
        """
        Return sector names allowed for dynamic trading on this date.

        Only top N sectors with positive relative AND absolute momentum qualify.
        """
        date_key = str(date)
        if date_key in self._allowed_cache:
            return self._allowed_cache[date_key]

        rankings = self.rank_sectors(date, sector_etf_data, spy_data)

        allowed = []
        for r in rankings[:self.top_n_sectors]:
            if self.require_positive_absolute:
                if r["score"] > 0 and r["abs_ret_1m"] > 0:
                    allowed.append(r["sector"])
            else:
                if r["score"] > 0:
                    allowed.append(r["sector"])

        self._allowed_cache[date_key] = allowed
        return allowed

    def get_sector_rank(self, sector: str, date: str, sector_etf_data: Dict[str, pd.DataFrame],
                        spy_data: Optional[pd.DataFrame] = None) -> int:
        """Get the rank (1-11) of a sector on a given date."""
        rankings = self.rank_sectors(date, sector_etf_data, spy_data)
        for r in rankings:
            if r["sector"] == sector:
                return r["rank"]
        return 99  # Unknown sector

    def get_sector_multiplier(self, sector: str, rankings: List[dict]) -> float:
        """
        Position size multiplier based on sector rank.

        #1 sector: 0.70x, #2: 0.60x, #3: 0.50x, #4: 0.40x
        Not in top N: 0.0 (should be filtered out before reaching here)
        """
        for r in rankings:
            if r["sector"] == sector:
                rank = r["rank"]
                return self.size_multipliers.get(rank, 0.0)
        return 0.0

    @staticmethod
    def _get_close_series(df: pd.DataFrame) -> Optional[pd.Series]:
        """Extract close price series from DataFrame with flexible column names."""
        for col in ["close", "Close", "CLOSE"]:
            if col in df.columns:
                return df[col]
        return None
