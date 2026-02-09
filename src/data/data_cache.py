"""
Data Cache Module — Parquet-Based Local Caching

Reduces API calls by caching market data locally in Parquet format.
Supports TTL-based expiration and cache invalidation.
"""

import pandas as pd
import os
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Callable

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = "data/cache"


class DataCache:
    """Parquet-based local data cache with TTL expiration."""

    def __init__(self, cache_dir: str = DEFAULT_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, key: str) -> Path:
        """Generate cache file path from key."""
        safe_key = key.replace("/", "_").replace(":", "_").replace(" ", "_")
        return self.cache_dir / f"{safe_key}.parquet"

    def get(
        self, key: str, ttl_hours: int = 24
    ) -> Optional[pd.DataFrame]:
        """
        Retrieve cached data if it exists and is not expired.

        Args:
            key: Cache key
            ttl_hours: Time-to-live in hours

        Returns:
            DataFrame if cache hit, None if miss or expired
        """
        path = self._cache_path(key)
        if not path.exists():
            return None

        # Check TTL
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        if datetime.now() - mtime > timedelta(hours=ttl_hours):
            logger.debug(f"Cache expired: {key}")
            return None

        try:
            df = pd.read_parquet(path)
            logger.debug(f"Cache hit: {key} ({len(df)} rows)")
            return df
        except Exception as e:
            logger.warning(f"Cache read failed for {key}: {e}")
            return None

    def put(self, key: str, df: pd.DataFrame) -> None:
        """Store DataFrame in cache."""
        if df.empty:
            return

        path = self._cache_path(key)
        try:
            df.to_parquet(path, index=True)
            logger.debug(f"Cached: {key} ({len(df)} rows)")
        except Exception as e:
            logger.warning(f"Cache write failed for {key}: {e}")

    def get_or_fetch(
        self,
        key: str,
        fetch_fn: Callable[[], pd.DataFrame],
        ttl_hours: int = 24,
    ) -> pd.DataFrame:
        """
        Get from cache or fetch and cache.

        Args:
            key: Cache key
            fetch_fn: Callable that returns a DataFrame
            ttl_hours: Cache TTL

        Returns:
            DataFrame from cache or fresh fetch
        """
        cached = self.get(key, ttl_hours)
        if cached is not None:
            return cached

        df = fetch_fn()
        self.put(key, df)
        return df

    def invalidate(self, key: str) -> None:
        """Remove a specific cache entry."""
        path = self._cache_path(key)
        if path.exists():
            path.unlink()
            logger.info(f"Cache invalidated: {key}")

    def clear_all(self) -> int:
        """Clear all cached data. Returns count of files removed."""
        count = 0
        for f in self.cache_dir.glob("*.parquet"):
            f.unlink()
            count += 1
        logger.info(f"Cache cleared: {count} files removed")
        return count

    def clear_expired(self, ttl_hours: int = 24) -> int:
        """Remove expired cache entries."""
        count = 0
        cutoff = datetime.now() - timedelta(hours=ttl_hours)
        for f in self.cache_dir.glob("*.parquet"):
            if datetime.fromtimestamp(f.stat().st_mtime) < cutoff:
                f.unlink()
                count += 1
        logger.info(f"Cleared {count} expired cache entries")
        return count

    def stats(self) -> dict:
        """Get cache statistics."""
        files = list(self.cache_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in files)
        return {
            "entries": len(files),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self.cache_dir),
        }
