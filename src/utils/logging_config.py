"""
Logging Configuration — Structured Logging for All Modules

Provides consistent logging across the entire system with
file rotation, structured formatting, and module-level control.
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path
from datetime import datetime


def setup_logging(
    level: str = "INFO",
    log_dir: str = "logs",
    log_to_file: bool = True,
    log_to_console: bool = True,
) -> logging.Logger:
    """
    Configure structured logging for the trading system.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_dir: Directory for log files
        log_to_file: Enable file logging with rotation
        log_to_console: Enable console output

    Returns:
        Root logger configured for the system
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Clear existing handlers
    root_logger.handlers.clear()

    # Formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)-35s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    if log_to_console:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        console.setLevel(logging.INFO)
        root_logger.addHandler(console)

    # File handler with rotation
    if log_to_file:
        today = datetime.now().strftime("%Y-%m-%d")
        file_handler = logging.handlers.RotatingFileHandler(
            filename=os.path.join(log_dir, f"trading_{today}.log"),
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=30,
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.DEBUG)
        root_logger.addHandler(file_handler)

        # Separate error log
        error_handler = logging.handlers.RotatingFileHandler(
            filename=os.path.join(log_dir, f"errors_{today}.log"),
            maxBytes=5 * 1024 * 1024,
            backupCount=30,
        )
        error_handler.setFormatter(formatter)
        error_handler.setLevel(logging.ERROR)
        root_logger.addHandler(error_handler)

    # Reduce noise from third-party libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("hmmlearn").setLevel(logging.WARNING)
    logging.getLogger("alpaca").setLevel(logging.WARNING)

    root_logger.info(f"Logging configured: level={level}, file={log_to_file}")
    return root_logger
