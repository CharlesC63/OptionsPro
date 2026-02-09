-- ═══════════════════════════════════════════════════════════
-- OptionsPro — Database Schema
-- ═══════════════════════════════════════════════════════════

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

-- Indexes
CREATE INDEX IF NOT EXISTS idx_trades_date ON trades(entry_date);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy_name);
CREATE INDEX IF NOT EXISTS idx_trades_underlying ON trades(underlying);
CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_performance(date);
CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
CREATE INDEX IF NOT EXISTS idx_regime_date ON regime_history(date);
