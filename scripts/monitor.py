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


def show_full_dashboard() -> None:
    """Show full monitoring dashboard."""
    print_header("OPTIONSPRO MONITORING DASHBOARD")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"  Timestamp: {now}")

    show_summary()
    show_positions()
    show_model_health()

    # Env var status
    print_header("ENVIRONMENT")
    env_vars = [
        ("ALPACA_API_KEY", True),
        ("ALPACA_SECRET_KEY", True),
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
    args = parser.parse_args()

    if args.summary:
        show_summary()
    elif args.positions:
        show_positions()
    elif args.model:
        show_model_health()
    else:
        show_full_dashboard()


if __name__ == "__main__":
    main()
