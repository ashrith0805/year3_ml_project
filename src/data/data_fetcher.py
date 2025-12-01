from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr

from src.utils.logger import setup_logger


class DataFetcher:
    """Fetch and cache historical OHLCV data from Yahoo Finance."""

    def __init__(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        cache_dir: str = "data/raw",
        max_retries: int = 3,
        retry_backoff: float = 1.5,
        log_file: Optional[str] = None,
        log_level: str = "INFO",
        use_fallback: bool = True,
    ) -> None:
        self.symbols = symbols
        self.start_date = start_date
        self.end_date = end_date
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.use_fallback = use_fallback
        self.logger = setup_logger(__name__, log_file, log_level)

    def _cache_path(self, symbol: str) -> Path:
        safe_symbol = symbol.replace("/", "-")
        fname = f"{safe_symbol}_{self.start_date}_{self.end_date}.csv"
        return self.cache_dir / fname

    def fetch_data(self, symbol: str, force_refresh: bool = False, use_fallback: Optional[bool] = None) -> Optional[pd.DataFrame]:
        """Fetch historical OHLCV for a symbol, returning None on failure."""
        cache_path = self._cache_path(symbol)
        if cache_path.exists() and not force_refresh:
            self.logger.info("Loading %s from cache %s", symbol, cache_path)
            return self._validate_data(pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date"), symbol)

        attempt = 0
        last_error: Optional[Exception] = None
        while attempt < self.max_retries:
            attempt += 1
            try:
                self.logger.info("Downloading %s (attempt %s/%s)", symbol, attempt, self.max_retries)
                df = yf.download(
                    symbol,
                    start=self.start_date,
                    end=self.end_date,
                    progress=False,
                    auto_adjust=False,
                    rounding=True,
                )
                if df.empty:
                    raise ValueError(f"No data returned for {symbol}")

                df = df.reset_index().rename(columns=str.title)  # Ensure Date col exists
                df = df[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]
                df = df.set_index("Date").sort_index()

                # Validate and cache
                df_validated = self._validate_data(df, symbol)
                df_validated.to_csv(cache_path)
                self.logger.info("Cached %s rows for %s at %s", len(df_validated), symbol, cache_path)
                return df_validated
            except Exception as err:  # broad to catch network/api errors
                last_error = err
                wait_time = self.retry_backoff ** attempt
                self.logger.warning("Fetch failed for %s (%s). Retrying in %.2fs", symbol, err, wait_time)
                time.sleep(wait_time)

        use_fb = self.use_fallback if use_fallback is None else use_fallback
        if use_fb:
            self.logger.info("Attempting fallback source (stooq) for %s", symbol)
            fallback_df = self._fallback_stooq(symbol)
            if fallback_df is not None:
                fallback_df.to_csv(cache_path)
                self.logger.info("Cached %s rows for %s via fallback at %s", len(fallback_df), symbol, cache_path)
                return fallback_df

        self.logger.error("All retries failed for %s: %s", symbol, last_error)
        return None

    def fetch_all(self, force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """Fetch data for all configured symbols. Uses cache first, then batch download to reduce rate limits."""
        data: Dict[str, pd.DataFrame] = {}
        missing: List[str] = []

        for symbol in self.symbols:
            cache_path = self._cache_path(symbol)
            if cache_path.exists() and not force_refresh:
                self.logger.info("Loading %s from cache %s", symbol, cache_path)
                cached = self._validate_data(pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date"), symbol)
                data[symbol] = cached
            else:
                missing.append(symbol)

        if missing:
            self.logger.info("Attempting batch download for: %s", missing)
            batch_data = self._batch_download(missing)
            for symbol, df in batch_data.items():
                data[symbol] = df

            # Fill any still missing symbols with per-symbol retry path
            for symbol in missing:
                if symbol not in data:
                    df = self.fetch_data(symbol, force_refresh=force_refresh)
                    if df is not None:
                        data[symbol] = df
                    else:
                        self.logger.error("Skipping %s due to fetch errors", symbol)

        return data

    def _batch_download(self, symbols: Sequence[str]) -> Dict[str, pd.DataFrame]:
        """Attempt a single multi-symbol download to reduce API calls."""
        downloaded: Dict[str, pd.DataFrame] = {}
        try:
            df = yf.download(
                tickers=list(symbols),
                start=self.start_date,
                end=self.end_date,
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                rounding=True,
                threads=True,
            )
            if df.empty:
                self.logger.warning("Batch download returned empty DataFrame")
                return downloaded

            if isinstance(df.columns, pd.MultiIndex):
                for symbol in symbols:
                    if symbol not in df.columns.get_level_values(0):
                        continue
                    sub = df.xs(symbol, axis=1, level=0)
                    sub = sub.reset_index().rename(columns=str.title)
                    sub = sub[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]
                    sub = sub.set_index("Date").sort_index()
                    validated = self._validate_data(sub, symbol)
                    cache_path = self._cache_path(symbol)
                    validated.to_csv(cache_path)
                    self.logger.info("Cached %s rows for %s at %s (batch)", len(validated), symbol, cache_path)
                    downloaded[symbol] = validated
            else:
                # Single symbol case (yfinance sometimes returns flat columns)
                only_symbol = symbols[0] if symbols else None
                if only_symbol:
                    tmp = df.reset_index().rename(columns=str.title)
                    tmp = tmp[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]
                    tmp = tmp.set_index("Date").sort_index()
                    validated = self._validate_data(tmp, only_symbol)
                    cache_path = self._cache_path(only_symbol)
                    validated.to_csv(cache_path)
                    self.logger.info("Cached %s rows for %s at %s (batch-flat)", len(validated), only_symbol, cache_path)
                    downloaded[only_symbol] = validated
        except Exception as err:
            self.logger.warning("Batch download failed: %s", err)
        return downloaded

    def _fallback_stooq(self, symbol: str) -> Optional[pd.DataFrame]:
        """Fallback to stooq via pandas_datareader (may have limited history)."""
        try:
            df = pdr.DataReader(symbol, "stooq")
            if df.empty:
                return None
            df = df.rename(columns={"Open": "Open", "High": "High", "Low": "Low", "Close": "Close", "Volume": "Volume"})
            df["Adj Close"] = df["Close"]
            df = df.reset_index().rename(columns={"Date": "Date"})
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date").sort_index()
            df = df.loc[pd.to_datetime(self.start_date) : pd.to_datetime(self.end_date)]
            if df.empty:
                return None
            return self._validate_data(df, symbol)
        except Exception as err:
            self.logger.warning("Fallback stooq failed for %s: %s", symbol, err)
            return None

    def _validate_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Basic validation and cleaning: drop duplicates, check missing, forward-fill small gaps."""
        original_len = len(df)
        df = df[~df.index.duplicated(keep="first")].copy()
        if len(df) != original_len:
            self.logger.warning("%s: dropped %s duplicate rows", symbol, original_len - len(df))

        # Handle missing values: forward/back-fill small gaps; log remaining
        missing_before = df.isna().sum().sum()
        if missing_before:
            self.logger.info("%s: filling %s missing values", symbol, missing_before)
            df = df.sort_index()
            df = df.fillna(method="ffill").fillna(method="bfill")

        missing_after = df.isna().sum().sum()
        if missing_after:
            self.logger.warning("%s: still %s missing values after fill", symbol, missing_after)

        if df.empty:
            raise ValueError(f"{symbol} data empty after validation")

        # Ensure datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(f"{symbol} index must be DatetimeIndex")

        return df
