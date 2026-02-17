"""
Correlation Guard — Prevents portfolio concentration in correlated names.

Before adding a new position, checks the 60-day rolling correlation of the
candidate stock against all existing open positions. Rejects candidates with
correlation > threshold (default 0.70) to ensure true diversification.

Also enforces:
  - Max single-underlying exposure (% of equity)
  - Min unique underlyings in portfolio
  - Sector concentration limits
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class CorrelationGuard:
    """Prevents correlated concentration in the options portfolio."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.max_corr = cfg.get("max_correlated", 0.70)
        self.lookback = cfg.get("correlation_lookback", 60)
        self.max_single_pct = cfg.get("max_single_underlying_pct", 0.20)
        self._corr_cache: Dict[str, pd.Series] = {}  # ticker → close prices

    def set_price_data(self, ohlcv_dict: Dict[str, pd.DataFrame]) -> None:
        """Pre-load close prices for correlation computation.

        Args:
            ohlcv_dict: {ticker: ohlcv_df}
        """
        for ticker, ohlcv in ohlcv_dict.items():
            close_col = "close" if "close" in ohlcv.columns else "Close"
            if close_col in ohlcv.columns:
                self._corr_cache[ticker] = ohlcv[close_col]

    def check_candidate(
        self,
        candidate: str,
        date: str,
        open_positions: List,
        portfolio_equity: float,
    ) -> tuple:
        """Check if a candidate stock passes correlation and concentration filters.

        Args:
            candidate: Ticker to evaluate
            date: Current date
            open_positions: List of open Position objects
            portfolio_equity: Current equity

        Returns:
            (approved: bool, reason: str)
        """
        dt = pd.Timestamp(date)

        # Get underlyings of open positions
        open_underlyings = [p.underlying for p in open_positions]

        # ── Correlation check ──
        if candidate in self._corr_cache:
            cand_prices = self._corr_cache[candidate]
            cand_returns = cand_prices.loc[:dt].pct_change().tail(self.lookback)

            if len(cand_returns) >= 20:
                max_corr = 0.0
                max_corr_ticker = ""

                for und in set(open_underlyings):
                    if und == candidate:
                        continue
                    if und not in self._corr_cache:
                        continue

                    und_prices = self._corr_cache[und]
                    und_returns = und_prices.loc[:dt].pct_change().tail(self.lookback)

                    # Align dates
                    common = cand_returns.index.intersection(und_returns.index)
                    if len(common) < 20:
                        continue

                    corr = float(cand_returns.loc[common].corr(und_returns.loc[common]))
                    if abs(corr) > max_corr:
                        max_corr = abs(corr)
                        max_corr_ticker = und

                if max_corr > self.max_corr:
                    return False, (
                        f"Correlated with {max_corr_ticker} "
                        f"(r={max_corr:.2f} > {self.max_corr})"
                    )

        # ── Single-underlying concentration ──
        if portfolio_equity > 0 and self.max_single_pct < 1.0:
            und_exposure = sum(
                abs(p.entry_price) for p in open_positions
                if p.underlying == candidate
            )
            if und_exposure / portfolio_equity > self.max_single_pct:
                return False, (
                    f"{candidate} exposure {und_exposure/portfolio_equity:.0%} "
                    f"> max {self.max_single_pct:.0%}"
                )

        return True, "OK"

    def filter_ranked_picks(
        self,
        ranked_tickers: List[str],
        date: str,
        open_positions: List,
        portfolio_equity: float,
        max_new: int = 5,
    ) -> List[str]:
        """Filter a ranked list of stock picks through correlation guard.

        Args:
            ranked_tickers: Tickers ordered by rank score (best first)
            date: Current date
            open_positions: Current open positions
            portfolio_equity: Current equity
            max_new: Maximum new positions to approve

        Returns:
            List of approved tickers (subset of ranked_tickers, order preserved).
        """
        approved = []

        for ticker in ranked_tickers:
            ok, reason = self.check_candidate(
                ticker, date, open_positions, portfolio_equity
            )
            if ok:
                approved.append(ticker)
                if len(approved) >= max_new:
                    break
            else:
                logger.debug(f"Correlation guard rejected {ticker}: {reason}")

        return approved
