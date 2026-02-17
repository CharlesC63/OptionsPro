"""
Database Module — PostgreSQL Trade Journal & Analytics

Manages the trading database for:
    - Trade journal (entries, exits, P&L)
    - Daily performance snapshots
    - Position history
    - System state persistence
"""

import os
import logging
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class TradingDatabase:
    """PostgreSQL interface for the trading journal and analytics."""

    def __init__(self, connection_url: Optional[str] = None):
        try:
            from sqlalchemy import create_engine, text
            from sqlalchemy.pool import QueuePool
        except ImportError:
            raise ImportError(
                "sqlalchemy is required for database features. "
                "Install with: pip install sqlalchemy"
            )

        self._text = text  # Store for use in methods

        url = connection_url or os.getenv("DATABASE_URL")
        if not url:
            raise ValueError(
                "DATABASE_URL environment variable not set — database features disabled"
            )
        self.engine = create_engine(
            url,
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=10,
        )
        logger.info("Database connection established")

    def initialize_schema(self) -> None:
        """Create all required tables if they don't exist."""
        schema = """
        CREATE TABLE IF NOT EXISTS trades (
            id SERIAL PRIMARY KEY,
            position_id VARCHAR(20) UNIQUE NOT NULL,
            strategy_name VARCHAR(50) NOT NULL,
            underlying VARCHAR(10) NOT NULL,
            bucket VARCHAR(1) NOT NULL,
            regime VARCHAR(20) NOT NULL,
            entry_date TIMESTAMP NOT NULL,
            exit_date TIMESTAMP,
            entry_price DECIMAL(10,2) NOT NULL,
            exit_price DECIMAL(10,2),
            pnl DECIMAL(10,2),
            pnl_pct DECIMAL(8,4),
            max_profit DECIMAL(10,2),
            max_loss DECIMAL(10,2),
            dte_at_entry INTEGER,
            dte_at_exit INTEGER,
            exit_reason VARCHAR(100),
            legs JSONB,
            microstructure JSONB,
            timing_signal JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS daily_performance (
            id SERIAL PRIMARY KEY,
            date DATE UNIQUE NOT NULL,
            portfolio_value DECIMAL(12,2) NOT NULL,
            daily_pnl DECIMAL(10,2),
            daily_pnl_pct DECIMAL(8,4),
            drawdown_pct DECIMAL(8,4),
            peak_equity DECIMAL(12,2),
            regime VARCHAR(20),
            open_positions INTEGER,
            trades_opened INTEGER DEFAULT 0,
            trades_closed INTEGER DEFAULT 0,
            win_rate DECIMAL(5,2),
            vix DECIMAL(6,2),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS positions (
            id SERIAL PRIMARY KEY,
            position_id VARCHAR(20) UNIQUE NOT NULL,
            strategy_name VARCHAR(50) NOT NULL,
            underlying VARCHAR(10) NOT NULL,
            bucket VARCHAR(1) NOT NULL,
            status VARCHAR(20) NOT NULL DEFAULT 'open',
            entry_date TIMESTAMP NOT NULL,
            entry_price DECIMAL(10,2) NOT NULL,
            current_value DECIMAL(10,2),
            current_pnl DECIMAL(10,2),
            dte_remaining INTEGER,
            legs JSONB,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS regime_history (
            id SERIAL PRIMARY KEY,
            date DATE NOT NULL,
            regime VARCHAR(20) NOT NULL,
            confidence DECIMAL(5,4),
            vix DECIMAL(6,2),
            spy_price DECIMAL(8,2),
            gamma_regime VARCHAR(30),
            iv_rank DECIMAL(5,2),
            flow_score DECIMAL(5,4),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_trades_date ON trades(entry_date);
        CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy_name);
        CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_performance(date);
        CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
        """

        with self.engine.begin() as conn:
            for statement in schema.split(";"):
                statement = statement.strip()
                if statement:
                    conn.execute(self._text(statement))

        logger.info("Database schema initialized")

    def log_trade(self, trade: Dict) -> None:
        """Log a trade entry or exit to the journal."""
        with self.engine.begin() as conn:
            conn.execute(
                self._text("""
                    INSERT INTO trades (
                        position_id, strategy_name, underlying, bucket,
                        regime, entry_date, entry_price, max_profit, max_loss,
                        dte_at_entry, legs, microstructure, timing_signal
                    ) VALUES (
                        :position_id, :strategy_name, :underlying, :bucket,
                        :regime, :entry_date, :entry_price, :max_profit, :max_loss,
                        :dte_at_entry, :legs::jsonb, :microstructure::jsonb,
                        :timing_signal::jsonb
                    )
                    ON CONFLICT (position_id) DO UPDATE SET
                        exit_date = COALESCE(:exit_date, trades.exit_date),
                        exit_price = COALESCE(:exit_price, trades.exit_price),
                        pnl = COALESCE(:pnl, trades.pnl),
                        pnl_pct = COALESCE(:pnl_pct, trades.pnl_pct),
                        exit_reason = COALESCE(:exit_reason, trades.exit_reason),
                        dte_at_exit = COALESCE(:dte_at_exit, trades.dte_at_exit)
                """),
                trade,
            )

    def log_daily_performance(self, snapshot: Dict) -> None:
        """Log daily portfolio performance snapshot."""
        with self.engine.begin() as conn:
            conn.execute(
                self._text("""
                    INSERT INTO daily_performance (
                        date, portfolio_value, daily_pnl, daily_pnl_pct,
                        drawdown_pct, peak_equity, regime, open_positions,
                        trades_opened, trades_closed, win_rate, vix
                    ) VALUES (
                        :date, :portfolio_value, :daily_pnl, :daily_pnl_pct,
                        :drawdown_pct, :peak_equity, :regime, :open_positions,
                        :trades_opened, :trades_closed, :win_rate, :vix
                    )
                    ON CONFLICT (date) DO UPDATE SET
                        portfolio_value = :portfolio_value,
                        daily_pnl = :daily_pnl,
                        daily_pnl_pct = :daily_pnl_pct,
                        drawdown_pct = :drawdown_pct
                """),
                snapshot,
            )

    def get_trade_history(
        self, start: str = None, end: str = None, strategy: str = None
    ) -> pd.DataFrame:
        """Query trade history with optional filters."""
        query = "SELECT * FROM trades WHERE 1=1"
        params = {}

        if start:
            query += " AND entry_date >= :start"
            params["start"] = start
        if end:
            query += " AND entry_date <= :end"
            params["end"] = end
        if strategy:
            query += " AND strategy_name = :strategy"
            params["strategy"] = strategy

        query += " ORDER BY entry_date DESC"

        with self.engine.connect() as conn:
            return pd.read_sql(self._text(query), conn, params=params)

    def get_performance_summary(self, days: int = 30) -> Dict:
        """Get performance summary for the last N days."""
        with self.engine.connect() as conn:
            result = conn.execute(
                self._text("""
                    SELECT
                        COUNT(*) as total_trades,
                        SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                        SUM(pnl) as total_pnl,
                        AVG(pnl) as avg_pnl,
                        MIN(pnl) as worst_trade,
                        MAX(pnl) as best_trade
                    FROM trades
                    WHERE exit_date >= CURRENT_DATE - :days
                    AND exit_date IS NOT NULL
                """),
                {"days": days},
            )
            row = result.fetchone()

            if not row or row[0] == 0:
                return {"total_trades": 0, "win_rate": 0}

            return {
                "total_trades": row[0],
                "wins": row[1],
                "win_rate": round(row[1] / row[0] * 100, 1) if row[0] > 0 else 0,
                "total_pnl": float(row[2] or 0),
                "avg_pnl": float(row[3] or 0),
                "worst_trade": float(row[4] or 0),
                "best_trade": float(row[5] or 0),
            }
