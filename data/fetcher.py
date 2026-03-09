"""
CoinbaseDataFetcher — paginates Coinbase Advanced Trade API to fetch up to 2 years
of OHLCV candle data, caches to parquet, and handles rate limiting.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import settings

logger = logging.getLogger(__name__)

# Coinbase candle granularity map: label -> (api_value, seconds_per_bar)
GRANULARITY_MAP: dict[str, tuple[str, int]] = {
    "1m": ("ONE_MINUTE", 60),
    "5m": ("FIVE_MINUTE", 300),
    "15m": ("FIFTEEN_MINUTE", 900),
    "1h": ("ONE_HOUR", 3600),
    "6h": ("SIX_HOUR", 21600),
    "1d": ("ONE_DAY", 86400),
}

MAX_CANDLES_PER_REQUEST = 300


class DataFetchError(Exception):
    pass


def _patch_jwt_for_ed25519():
    """Monkey-patch coinbase SDK to support Ed25519 (EdDSA) keys.

    The SDK v1.8.2 only supports ES256 (ECDSA) keys. Coinbase CDP now
    generates Ed25519 keys by default. This patch detects Ed25519 keys
    and uses the EdDSA algorithm instead of ES256.
    """
    import coinbase.jwt_generator as jg
    _original_build_jwt = jg.build_jwt

    def _patched_build_jwt(key_var, secret_var, uri=None):
        try:
            return _original_build_jwt(key_var, secret_var, uri)
        except Exception:
            pass
        # Fall back to Ed25519 handling
        import jwt as pyjwt
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        raw_bytes = base64.b64decode(secret_var)
        # Ed25519 seed is first 32 bytes
        private_key = Ed25519PrivateKey.from_private_bytes(raw_bytes[:32])

        jwt_data = {
            "sub": key_var,
            "iss": "cdp",
            "nbf": int(time.time()),
            "exp": int(time.time()) + 120,
        }
        if uri:
            jwt_data["uri"] = uri

        return pyjwt.encode(
            jwt_data,
            private_key,
            algorithm="EdDSA",
            headers={"kid": key_var, "nonce": secrets.token_hex()},
        )

    jg.build_jwt = _patched_build_jwt


class CoinbaseDataFetcher:
    """
    Fetches historical OHLCV data from Coinbase Advanced Trade API.

    Caches results to parquet files for fast reloads. Pagination handles
    the 300-candle API limit by making multiple requests with sliding windows.
    """

    def __init__(self, granularity: str = "1h") -> None:
        if granularity not in GRANULARITY_MAP:
            raise ValueError(f"Unsupported granularity '{granularity}'. Choose from: {list(GRANULARITY_MAP)}")
        self.granularity = granularity
        self.api_granularity, self.bar_seconds = GRANULARITY_MAP[granularity]
        self._client = self._init_client()

    def _init_client(self):
        """Initialise Coinbase SDK client. Returns None if keys not configured.

        Supports three auth modes (tried in order):
        1. CDP JSON key file (CDP_KEY_FILE env var — Ed25519 or EC keys)
        2. CDP env vars (CDP_API_KEY_NAME + CDP_API_KEY_PRIVATE_KEY)
        3. Legacy env vars (COINBASE_API_KEY + COINBASE_API_SECRET)
        """
        try:
            from coinbase.rest import RESTClient
        except ImportError:
            logger.error("coinbase-advanced-py not installed. Run: pip install coinbase-advanced-py")
            return None

        _patch_jwt_for_ed25519()

        # Mode 1: JSON key file (best for Ed25519 keys)
        key_file = os.getenv("CDP_KEY_FILE", "")
        if key_file and Path(key_file).exists():
            logger.info("Using CDP key file for authentication.")
            with open(key_file) as f:
                kf = json.load(f)
            # JSON may use "name" or "id" for the key identifier
            api_key = kf.get("name", kf.get("id", ""))
            api_secret = kf.get("privateKey", "")
            if api_key and api_secret:
                return RESTClient(api_key=api_key, api_secret=api_secret)

        # Mode 2: CDP env vars
        cdp_name = settings.cdp_api_key_name
        cdp_private = settings.cdp_api_key_private_key
        if cdp_name and cdp_private:
            logger.info("Using CDP API key env vars for authentication.")
            return RESTClient(api_key=cdp_name, api_secret=cdp_private)

        # Mode 3: Legacy env vars
        api_key = settings.coinbase_api_key
        api_secret = settings.coinbase_api_secret
        if api_key and api_secret:
            return RESTClient(api_key=api_key, api_secret=api_secret)

        logger.warning("Coinbase API keys not configured — fetcher in offline mode.")
        return None

    def _cache_path(self, pair: str) -> Path:
        safe_pair = pair.replace("-", "_")
        return settings.cache_dir / f"{safe_pair}_{self.granularity}.parquet"

    def fetch(self, pair: str, days: int = 365) -> pd.DataFrame:
        """
        Fetch `days` of OHLCV data for `pair`. Returns from cache if fresh.
        Falls back to cached data if API is unavailable.
        """
        cache_path = self._cache_path(pair)

        if cache_path.exists():
            cached = self._load_cache(cache_path)
            if not cached.empty and self._is_fresh(cached, max_age_hours=1):
                logger.info(f"Cache hit: {pair} {self.granularity} ({len(cached)} bars)")
                return cached
            # Partial refresh: only fetch missing bars
            logger.info(f"Refreshing stale cache for {pair}...")
            if not cached.empty:
                last_ts = cached.index[-1]
                new_data = self._paginate(pair, start=last_ts, days=1)
                if not new_data.empty:
                    combined = pd.concat([cached, new_data]).drop_duplicates().sort_index()
                    self._save_cache(combined, cache_path)
                    return combined
            return cached

        logger.info(f"Fetching {days} days of {pair} {self.granularity} data from Coinbase...")
        df = self._paginate(pair, days=days)
        if not df.empty:
            self._save_cache(df, cache_path)
        return df

    def refresh_if_stale(self, pair: str, max_age_hours: int = 1) -> pd.DataFrame:
        """Force refresh if cache is older than max_age_hours."""
        cache_path = self._cache_path(pair)
        if cache_path.exists():
            df = self._load_cache(cache_path)
            if not self._is_fresh(df, max_age_hours):
                return self.fetch(pair, days=1)
            return df
        return self.fetch(pair)

    def _paginate(
        self,
        pair: str,
        start: Optional[datetime] = None,
        days: int = 365,
    ) -> pd.DataFrame:
        """Page through Coinbase's 300-candle limit to fetch full history."""
        if self._client is None:
            logger.warning("No API client — returning empty DataFrame.")
            return pd.DataFrame()

        end_ts = datetime.now(timezone.utc)
        start_ts = start or (end_ts - timedelta(days=days))

        all_candles: list[dict] = []
        window_end = end_ts
        max_window_seconds = MAX_CANDLES_PER_REQUEST * self.bar_seconds

        attempts = 0
        while window_end > start_ts:
            window_start = max(start_ts, window_end - timedelta(seconds=max_window_seconds))
            candles = self._fetch_with_retry(
                pair=pair,
                start=int(window_start.timestamp()),
                end=int(window_end.timestamp()),
            )
            if candles:
                all_candles.extend(candles)
            window_end = window_start
            attempts += 1
            if attempts > 1:
                time.sleep(0.25)  # Gentle rate limiting

        if not all_candles:
            logger.warning(f"No candles returned for {pair}")
            return pd.DataFrame()

        return self._to_dataframe(all_candles)

    def _fetch_with_retry(self, pair: str, start: int, end: int, max_retries: int = 3) -> list:
        """Fetch candles with exponential backoff on rate limit / transient errors."""
        for attempt in range(max_retries):
            try:
                response = self._client.get_candles(
                    product_id=pair,
                    start=start,
                    end=end,
                    granularity=self.api_granularity,
                )
                candles = getattr(response, "candles", [])
                return [
                    {
                        "timestamp": int(c.start),
                        "open": float(c.open),
                        "high": float(c.high),
                        "low": float(c.low),
                        "close": float(c.close),
                        "volume": float(c.volume),
                    }
                    for c in candles
                ]
            except Exception as e:
                wait = 2 ** attempt
                logger.warning(f"Fetch attempt {attempt+1} failed for {pair}: {e}. Retrying in {wait}s...")
                time.sleep(wait)
        logger.error(f"All retries exhausted for {pair}")
        return []

    def _to_dataframe(self, candles: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(candles)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        df = df.set_index("timestamp").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])
        self._validate_integrity(df)
        return df

    def _validate_integrity(self, df: pd.DataFrame) -> None:
        """Warn on gaps or suspicious values."""
        if df.empty:
            return
        expected_freq = timedelta(seconds=self.bar_seconds)
        diffs = df.index.to_series().diff().dropna()
        large_gaps = diffs[diffs > expected_freq * 2]
        if not large_gaps.empty:
            logger.warning(f"Data integrity: {len(large_gaps)} gap(s) larger than 2x bar width found.")
        if (df[["open", "high", "low", "close"]] <= 0).any().any():
            logger.warning("Data integrity: non-positive price values detected.")

    def _is_fresh(self, df: pd.DataFrame, max_age_hours: int) -> bool:
        if df.empty:
            return False
        last_bar = df.index[-1]
        age = datetime.now(timezone.utc) - last_bar.to_pydatetime()
        return age.total_seconds() < max_age_hours * 3600

    def _save_cache(self, df: pd.DataFrame, path: Path) -> None:
        df.to_parquet(path, engine="pyarrow")
        logger.info(f"Cached {len(df)} bars to {path}")

    def _load_cache(self, path: Path) -> pd.DataFrame:
        try:
            return pd.read_parquet(path, engine="pyarrow")
        except Exception as e:
            logger.error(f"Failed to load cache {path}: {e}")
            return pd.DataFrame()
