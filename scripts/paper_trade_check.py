"""
OptionsPro Pre-Flight Check — Validates all components before paper trading.

Usage:
    python scripts/paper_trade_check.py

Checks:
    1. Required env vars (Alpaca credentials)
    2. Optional env vars (DB, Slack, Twilio)
    3. ML model: exists, loads, can predict
    4. Data sources: yfinance connectivity
    5. Broker: Alpaca paper account connection
    6. Database: connection + schema (optional)
    7. Core imports: all layers load without errors
"""

import os
import sys
import time
from pathlib import Path

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


class CheckResult:
    def __init__(self, name: str, required: bool = True):
        self.name = name
        self.required = required
        self.passed = False
        self.message = ""

    def pass_(self, msg: str = "OK"):
        self.passed = True
        self.message = msg

    def fail(self, msg: str):
        self.passed = False
        self.message = msg

    def __str__(self):
        status = "PASS" if self.passed else ("FAIL" if self.required else "SKIP")
        marker = {"PASS": "+", "FAIL": "!", "SKIP": "-"}[status]
        return f"  [{marker}] {self.name:<35s} {status:<5s} {self.message}"


def check_env_vars() -> list:
    """Check required and optional environment variables."""
    results = []

    required = [
        ("ALPACA_API_KEY", "Alpaca API key for broker connection"),
        ("ALPACA_SECRET_KEY", "Alpaca secret key for broker connection"),
    ]
    optional = [
        ("DATABASE_URL", "PostgreSQL connection for trade journal"),
        ("SLACK_WEBHOOK_URL", "Slack webhook for alerts"),
        ("TWILIO_ACCOUNT_SID", "Twilio for SMS alerts"),
        ("SNS_TOPIC_ARN", "AWS SNS for push alerts"),
    ]

    for var, desc in required:
        r = CheckResult(f"ENV: {var}", required=True)
        if os.getenv(var):
            r.pass_()
        else:
            r.fail(f"Not set — {desc}")
        results.append(r)

    for var, desc in optional:
        r = CheckResult(f"ENV: {var}", required=False)
        if os.getenv(var):
            r.pass_()
        else:
            r.fail(f"Not set — {desc}")
        results.append(r)

    return results


def check_ml_model() -> list:
    """Check ML model exists, loads, and can make predictions."""
    results = []

    # File exists
    r = CheckResult("ML model file exists")
    model_path = Path("models/entry_classifier.pkl")
    if model_path.exists():
        age_days = (time.time() - model_path.stat().st_mtime) / 86400
        r.pass_(f"{model_path.stat().st_size / 1024:.0f}KB, {age_days:.0f} days old")
    else:
        r.fail("models/entry_classifier.pkl not found")
    results.append(r)

    # Model loads
    r = CheckResult("ML model loads")
    try:
        from src.ml.entry_classifier import EntryClassifier
        clf = EntryClassifier()
        clf.load()
        if clf.is_trained:
            r.pass_(f"{clf.model.n_features_} features")
        else:
            r.fail("Model loaded but not trained")
    except Exception as e:
        r.fail(str(e)[:60])
    results.append(r)

    # Dummy prediction
    r = CheckResult("ML model predicts")
    try:
        from src.ml.entry_classifier import EntryClassifier, FEATURE_COLUMNS
        clf = EntryClassifier()
        clf.load()
        if clf.is_trained:
            dummy = {col: 0 for col in FEATURE_COLUMNS}
            prob = clf.predict_proba(dummy)
            r.pass_(f"p={prob:.3f}")
        else:
            r.fail("Model not trained")
    except Exception as e:
        r.fail(str(e)[:60])
    results.append(r)

    return results


def check_data_sources() -> list:
    """Check yfinance connectivity."""
    results = []

    r = CheckResult("yfinance: SPY price")
    try:
        import yfinance as yf
        t = yf.Ticker("SPY")
        price = float(t.fast_info["lastPrice"])
        if price > 0:
            r.pass_(f"${price:.2f}")
        else:
            r.fail("Price returned 0")
    except Exception as e:
        r.fail(str(e)[:60])
    results.append(r)

    return results


def check_broker() -> list:
    """Check Alpaca paper account connection."""
    results = []

    r = CheckResult("Alpaca paper account")
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        r.fail("Credentials not set")
        results.append(r)
        return results

    try:
        from alpaca.trading.client import TradingClient
        client = TradingClient(api_key, secret_key, paper=True)
        account = client.get_account()
        value = float(account.portfolio_value)
        r.pass_(f"${value:,.2f} ({account.status})")
    except Exception as e:
        r.fail(str(e)[:60])
    results.append(r)

    return results


def check_database() -> list:
    """Check database connection and schema."""
    results = []

    r = CheckResult("Database connection", required=False)
    if not os.getenv("DATABASE_URL"):
        r.fail("DATABASE_URL not set")
        results.append(r)
        return results

    try:
        from src.utils.database import TradingDatabase
        db = TradingDatabase()
        r.pass_("Connected")
    except Exception as e:
        r.fail(str(e)[:60])
        results.append(r)
        return results
    results.append(r)

    r = CheckResult("Database schema", required=False)
    try:
        db.initialize_schema()
        r.pass_("Tables verified")
    except Exception as e:
        r.fail(str(e)[:60])
    results.append(r)

    return results


def check_core_imports() -> list:
    """Check that all core modules import without error."""
    results = []

    modules = [
        ("main", "LiveTradingBot orchestrator"),
        ("src.layer1_regime.full_kmrf_detector", "Full KMRF detector"),
        ("src.layer1_75_timing.timing_orchestrator", "Timing orchestrator"),
        ("src.layer3_execution.strategy_selector", "Strategy selector"),
        ("src.risk.kelly_vix_sizing", "Kelly position sizer"),
        ("src.utils.notifications", "Notification manager"),
    ]

    for module, desc in modules:
        r = CheckResult(f"Import: {module.split('.')[-1]}")
        try:
            __import__(module)
            r.pass_()
        except Exception as e:
            r.fail(str(e)[:60])
        results.append(r)

    return results


def main():
    print()
    print("=" * 60)
    print("  OPTIONSPRO PRE-FLIGHT CHECK")
    print("=" * 60)

    all_results = []

    sections = [
        ("ENVIRONMENT VARIABLES", check_env_vars),
        ("ML MODEL", check_ml_model),
        ("DATA SOURCES", check_data_sources),
        ("BROKER CONNECTION", check_broker),
        ("DATABASE", check_database),
        ("CORE IMPORTS", check_core_imports),
    ]

    for title, check_fn in sections:
        print(f"\n  --- {title} ---")
        results = check_fn()
        for r in results:
            print(r)
        all_results.extend(results)

    # Summary
    required_checks = [r for r in all_results if r.required]
    optional_checks = [r for r in all_results if not r.required]
    required_passed = sum(1 for r in required_checks if r.passed)
    optional_passed = sum(1 for r in optional_checks if r.passed)

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Required: {required_passed}/{len(required_checks)} passed")
    print(f"  Optional: {optional_passed}/{len(optional_checks)} passed")

    if required_passed == len(required_checks):
        print("\n  STATUS: READY FOR PAPER TRADING")
    else:
        failed = [r for r in required_checks if not r.passed]
        print(f"\n  STATUS: NOT READY — {len(failed)} required check(s) failed")
        for r in failed:
            print(f"    - {r.name}: {r.message}")

    print()
    return 0 if required_passed == len(required_checks) else 1


if __name__ == "__main__":
    sys.exit(main())
