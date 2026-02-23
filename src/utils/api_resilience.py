"""
API Resilience — Retry Decorator with Exponential Backoff

Provides a decorator for wrapping API calls with automatic retry,
exponential backoff, and jitter for production resilience.

Usage:
    @retry_api(max_retries=3, base_delay=2.0)
    def fetch_data():
        return requests.get(url)
"""

import functools
import logging
import random
import time
from typing import Callable, Optional, Tuple, Type

logger = logging.getLogger(__name__)

# Default retryable exceptions
RETRYABLE_EXCEPTIONS: Tuple[Type[Exception], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
)

try:
    import requests
    RETRYABLE_EXCEPTIONS = RETRYABLE_EXCEPTIONS + (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
    )
except ImportError:
    pass

try:
    import urllib3
    RETRYABLE_EXCEPTIONS = RETRYABLE_EXCEPTIONS + (
        urllib3.exceptions.ProtocolError,
        urllib3.exceptions.ReadTimeoutError,
    )
except ImportError:
    pass


def retry_api(
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
    jitter: float = 0.5,
    retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
    on_retry: Optional[Callable] = None,
):
    """
    Decorator: retry with exponential backoff + jitter.

    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds (doubles each retry)
        max_delay: Maximum delay cap in seconds
        jitter: Random jitter factor (0-1)
        retryable_exceptions: Tuple of exception types to retry on
        on_retry: Optional callback(attempt, exception) called before each retry
    """
    if retryable_exceptions is None:
        retryable_exceptions = RETRYABLE_EXCEPTIONS

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        logger.error(
                            f"{func.__name__} failed after {max_retries + 1} attempts: {e}"
                        )
                        raise

                    delay = min(base_delay * (2 ** attempt), max_delay)
                    delay += random.uniform(0, jitter * delay)

                    logger.warning(
                        f"{func.__name__} attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )

                    if on_retry:
                        on_retry(attempt, e)

                    time.sleep(delay)

            raise last_exception

        return wrapper
    return decorator


class APIHealthTracker:
    """
    Tracks API call success/failure rates for health monitoring.

    Provides rolling window error rates that can feed into
    circuit breaker decisions.
    """

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self._results: list = []  # (timestamp, success: bool)
        self._error_counts: dict = {}  # source -> error count

    def record_success(self, source: str = "default") -> None:
        """Record a successful API call."""
        self._results.append((time.time(), True))
        self._trim()

    def record_failure(self, source: str = "default", error: str = "") -> None:
        """Record a failed API call."""
        self._results.append((time.time(), False))
        self._error_counts[source] = self._error_counts.get(source, 0) + 1
        self._trim()

    def error_rate(self, window_seconds: float = 300) -> float:
        """Get error rate in the last N seconds."""
        cutoff = time.time() - window_seconds
        recent = [(t, s) for t, s in self._results if t > cutoff]
        if not recent:
            return 0.0
        failures = sum(1 for _, s in recent if not s)
        return failures / len(recent)

    def recent_errors(self, window_seconds: float = 300) -> int:
        """Count errors in the last N seconds."""
        cutoff = time.time() - window_seconds
        return sum(1 for t, s in self._results if t > cutoff and not s)

    def _trim(self) -> None:
        """Keep only the last window_size entries."""
        if len(self._results) > self.window_size:
            self._results = self._results[-self.window_size:]
