"""
OptionsPro Monitoring Dashboard — Paper Trading Health Check

Usage:
    python scripts/monitor.py              # Full dashboard
    python scripts/monitor.py --summary    # Quick metrics only
    python scripts/monitor.py --positions  # Open positions
    python scripts/monitor.py --model      # ML model health
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def print_header(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def show_summary() -> None:
    """Show 30-day performance summary from database."""
    print_header("PERFORMANCE SUMMARY (30 days)")

    try:
        from src.utils.database import TradingDatabase
        db = TradingDatabase()
        summary = db.get_performance_summary(days=30)

        if summary.get("total_trades", 0) == 0:
            print("  No closed trades in the last 30 days")
            return

        print(f"  Total Trades:   {summary['total_trades']:>6d}")
        print(f"  Wins:           {summary.get('wins', 0):>6d}")
        print(f"  Win Rate:       {summary.get('win_rate', 0):>5.1f}%")
        print(f"  Total P&L:      ${summary.get('total_pnl', 0):>10,.2f}")
        print(f"  Avg P&L/Trade:  ${summary.get('avg_pnl', 0):>10,.2f}")
        print(f"  Best Trade:     ${summary.get('best_trade', 0):>10,.2f}")
        print(f"  Worst Trade:    ${summary.get('worst_trade', 0):>10,.2f}")

    except Exception as e:
        print(f"  Database unavailable: {e}")
        print("  Set DATABASE_URL env var to enable database features")


def show_positions() -> None:
    """Show current open positions."""
    print_header("OPEN POSITIONS")

    try:
        from src.utils.database import TradingDatabase
        db = TradingDatabase()

        import pandas as pd
        with db.engine.connect() as conn:
            df = pd.read_sql(
                db._text("SELECT * FROM positions WHERE status = 'open' ORDER BY entry_date"),
                conn,
            )

        if df.empty:
            print("  No open positions")
            return

        for _, row in df.iterrows():
            pnl = row.get("current_pnl", 0) or 0
            print(
                f"  {row['position_id']:<12s} "
                f"{row['strategy_name']:<20s} "
                f"{row['underlying']:<6s} "
                f"DTE: {row.get('dte_remaining', '?'):>3s}  "
                f"P&L: ${pnl:>8,.2f}"
            )

    except Exception as e:
        print(f"  Database unavailable: {e}")


def show_model_health() -> None:
    """Show ML model health status."""
    print_header("ML MODEL HEALTH")

    model_path = Path("models/entry_classifier.pkl")

    if not model_path.exists():
        print("  Model file: NOT FOUND")
        print("  Status: No trained model available")
        print("  Action: Run 'python scripts/train_entry_classifier.py'")
        return

    # File stats
    stat = model_path.stat()
    age_days = (time.time() - stat.st_mtime) / 86400
    size_kb = stat.st_size / 1024
    mod_time = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")

    print(f"  Model file:     {model_path}")
    print(f"  Size:           {size_kb:.1f} KB")
    print(f"  Last trained:   {mod_time}")
    print(f"  Age:            {age_days:.0f} days")

    # Staleness check
    if age_days > 45:
        print(f"  Status:         STALE (>{45} days old)")
        print("  Action: Retrain with 'python scripts/train_entry_classifier.py'")
    elif age_days > 30:
        print(f"  Status:         WARNING (approaching staleness)")
    else:
        print(f"  Status:         OK")

    # Try to load and inspect
    try:
        from src.ml.entry_classifier import EntryClassifier
        clf = EntryClassifier()
        clf.load()

        if clf.model is not None:
            n_features = clf.model.n_features_
            print(f"  Features:       {n_features}")

        if clf.feature_importance is not None and not clf.feature_importance.empty:
            top = clf.feature_importance.head(5)
            print("  Top features:")
            for _, row in top.iterrows():
                print(f"    {row['feature']:<25s} importance: {row['importance']:.3f}")

        print(f"  Thresholds:     {len(clf.strategy_thresholds)} strategies configured")

    except Exception as e:
        print(f"  Load check:     FAILED ({e})")


def show_circuit_breakers() -> None:
    """Show circuit breaker status."""
    print_header("CIRCUIT BREAKERS")

    state_path = Path("data/state/live_state.json")
    if not state_path.exists():
        print("  No state file found (bot not running or no state persisted)")
        return

    try:
        import json
        with open(state_path) as f:
            state = json.load(f)

        breakers = state.get("breakers", {})
        portfolio = breakers.get("portfolio", {})
        strategy = breakers.get("strategy", {})
        crash = breakers.get("crash", {})

        # Portfolio breakers
        if portfolio.get("is_halted"):
            print(f"  PORTFOLIO:  HALTED")
            for b in portfolio.get("active_breakers", []):
                print(f"    - {b}")
        else:
            print(f"  PORTFOLIO:  OK (modifier: {portfolio.get('position_size_modifier', 1.0):.0%})")

        # Strategy breakers
        disabled = strategy.get("disabled_strategies", {})
        if disabled:
            print(f"  STRATEGIES: {len(disabled)} DISABLED")
            for s, reason in disabled.items():
                print(f"    - {s}: {reason}")
        else:
            print(f"  STRATEGIES: All active")

        # Crash breaker
        if crash.get("is_triggered"):
            print(f"  CRASH:      TRIGGERED (SPY open: ${crash.get('spy_open', 0):.2f})")
        else:
            print(f"  CRASH:      OK")

    except Exception as e:
        print(f"  Error reading state: {e}")


def show_drawdown() -> None:
    """Show current drawdown status."""
    print_header("DRAWDOWN MONITOR")

    state_path = Path("data/state/live_state.json")
    if not state_path.exists():
        print("  No state file available")
        return

    try:
        import json
        with open(state_path) as f:
            state = json.load(f)

        equity = state.get("equity", 0)
        peak = state.get("peak_equity", equity)
        initial = state.get("initial_capital", 100000)

        dd_pct = (peak - equity) / peak * 100 if peak > 0 else 0
        total_return = (equity - initial) / initial * 100 if initial > 0 else 0

        print(f"  Current Equity:   ${equity:>12,.2f}")
        print(f"  Peak Equity:      ${peak:>12,.2f}")
        print(f"  Initial Capital:  ${initial:>12,.2f}")
        print(f"  Total Return:     {total_return:>11.1f}%")
        print(f"  Current DD:       {dd_pct:>11.1f}%")

        if dd_pct > 15:
            print(f"  Status:           DANGER (DD > 15%)")
        elif dd_pct > 10:
            print(f"  Status:           WARNING (DD > 10%)")
        else:
            print(f"  Status:           OK")

    except Exception as e:
        print(f"  Error: {e}")


def show_data_freshness() -> None:
    """Show data source freshness."""
    print_header("DATA FRESHNESS")

    sources = {
        "Polygon API key": ("POLYGON_API_KEY", None),
        "Equity cache": (None, "data/cache/backtest/"),
        "Model file": (None, "models/entry_classifier.pkl"),
        "Feature ref": (None, "models/feature_reference.pkl"),
        "State file": (None, "data/state/live_state.json"),
    }

    for name, (env_var, file_path) in sources.items():
        if env_var:
            is_set = bool(os.getenv(env_var))
            status = "CONFIGURED" if is_set else "MISSING"
            print(f"  {name:<20s} {status}")
        elif file_path:
            p = Path(file_path)
            if p.exists():
                age = (time.time() - p.stat().st_mtime)
                if age < 3600:
                    age_str = f"{age/60:.0f}m ago"
                elif age < 86400:
                    age_str = f"{age/3600:.1f}h ago"
                else:
                    age_str = f"{age/86400:.0f}d ago"
                print(f"  {name:<20s} {age_str}")
            else:
                print(f"  {name:<20s} NOT FOUND")


def show_drift_status() -> None:
    """Show feature drift detection status."""
    print_header("MODEL DRIFT")

    ref_path = Path("models/feature_reference.pkl")
    if not ref_path.exists():
        print("  No feature reference saved (run training first)")
        return

    age = (time.time() - ref_path.stat().st_mtime) / 86400
    print(f"  Reference age:    {age:.0f} days")

    # Check if drift report exists in state
    state_path = Path("data/state/live_state.json")
    if state_path.exists():
        try:
            import json
            with open(state_path) as f:
                state = json.load(f)
            drift = state.get("last_drift_check", {})
            if drift:
                print(f"  Mean PSI:         {drift.get('mean_psi', 0):.4f}")
                print(f"  Max PSI:          {drift.get('max_psi', 0):.4f}")
                print(f"  KS sig fraction:  {drift.get('ks_significant_fraction', 0):.0%}")
                print(f"  Should retrain:   {'YES' if drift.get('should_retrain') else 'No'}")
                top = drift.get("top_drifted_features", [])[:5]
                if top:
                    print("  Top drifted features:")
                    for f in top:
                        print(f"    {f['feature']:<25s} PSI: {f['psi']:.4f}")
            else:
                print("  No drift check results in state file")
        except Exception:
            print("  Could not read drift status")
    else:
        print("  No state file (drift check runs during live trading)")


def show_full_dashboard() -> None:
    """Show full monitoring dashboard."""
    print_header("OPTIONSPRO MONITORING DASHBOARD")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"  Timestamp: {now}")

    show_summary()
    show_positions()
    show_drawdown()
    show_circuit_breakers()
    show_model_health()
    show_drift_status()
    show_data_freshness()

    # Env var status
    print_header("ENVIRONMENT")
    env_vars = [
        ("ALPACA_API_KEY", True),
        ("ALPACA_SECRET_KEY", True),
        ("POLYGON_API_KEY", True),
        ("DATABASE_URL", False),
        ("SLACK_WEBHOOK_URL", False),
        ("TWILIO_ACCOUNT_SID", False),
        ("SNS_TOPIC_ARN", False),
    ]
    for var, required in env_vars:
        is_set = bool(os.getenv(var))
        status = "SET" if is_set else ("MISSING" if required else "not set")
        marker = "OK" if is_set else ("!!" if required else "--")
        print(f"  [{marker}] {var:<25s} {status}")

    print()


def main():
    parser = argparse.ArgumentParser(description="OptionsPro Monitoring Dashboard")
    parser.add_argument("--summary", action="store_true", help="Quick metrics only")
    parser.add_argument("--positions", action="store_true", help="Open positions")
    parser.add_argument("--model", action="store_true", help="ML model health")
    parser.add_argument("--breakers", action="store_true", help="Circuit breaker status")
    parser.add_argument("--drawdown", action="store_true", help="Drawdown monitor")
    parser.add_argument("--drift", action="store_true", help="Model drift status")
    args = parser.parse_args()

    if args.summary:
        show_summary()
    elif args.positions:
        show_positions()
    elif args.model:
        show_model_health()
    elif args.breakers:
        show_circuit_breakers()
    elif args.drawdown:
        show_drawdown()
    elif args.drift:
        show_drift_status()
    else:
        show_full_dashboard()


if __name__ == "__main__":
    main()
