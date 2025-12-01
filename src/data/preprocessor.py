from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.utils.logger import setup_logger


@dataclass
class SplitConfig:
    train_end: str
    val_end: str


class DataPreprocessor:
    """Clean, enrich, and persist OHLCV datasets."""

    def __init__(
        self,
        processed_dir: str = "data/processed",
        metadata_dir: str = "data/metadata",
        log_file: Optional[str] = None,
        log_level: str = "INFO",
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.metadata_dir = Path(metadata_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger(__name__, log_file, log_level)

    def process(self, raw_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Process all symbols: clean, add indicators, save outputs."""
        processed: Dict[str, pd.DataFrame] = {}
        for symbol, df in raw_data.items():
            self.logger.info("Processing %s", symbol)
            processed_df = self._prepare_dataframe(df.copy())
            processed[symbol] = processed_df
            self._save_processed(symbol, processed_df)
            self._save_metadata(symbol, processed_df)
        return processed

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort, add returns/indicators, handle outliers."""
        df = df.sort_index()

        # Returns
        df["Daily_Return"] = df["Adj Close"].pct_change()

        # Moving averages
        for window in (10, 20, 50, 200):
            df[f"SMA_{window}"] = df["Adj Close"].rolling(window=window, min_periods=window).mean()
        for window in (12, 26):
            df[f"EMA_{window}"] = df["Adj Close"].ewm(span=window, adjust=False).mean()

        # MACD
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        # Bollinger Bands
        rolling20 = df["Adj Close"].rolling(window=20, min_periods=20)
        df["BB_Mid"] = rolling20.mean()
        bb_std = rolling20.std()
        df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
        df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std

        # RSI
        df["RSI_14"] = self._rsi(df["Adj Close"], window=14)

        # Momentum / ROC
        df["ROC_20"] = df["Adj Close"].pct_change(periods=20)

        # Volume indicators
        df["Volume_MA_20"] = df["Volume"].rolling(window=20, min_periods=20).mean()
        df["OBV"] = self._on_balance_volume(df)

        # Cap extreme returns to reduce outlier impact during preprocessing
        df["Daily_Return"] = self._clip_outliers(df["Daily_Return"])

        df = df.dropna()
        return df

    def _clip_outliers(self, series: pd.Series, z_thresh: float = 5.0) -> pd.Series:
        """Clip extreme values based on z-score threshold."""
        if series.std(ddof=0) == 0 or series.isna().all():
            return series
        zscores = (series - series.mean()) / series.std(ddof=0)
        return series.where(zscores.abs() <= z_thresh, series.clip(lower=series.quantile(0.01), upper=series.quantile(0.99)))

    def _rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Relative Strength Index without lookahead (uses shifted gains/losses)."""
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=window, min_periods=window).mean()
        avg_loss = loss.rolling(window=window, min_periods=window).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _on_balance_volume(self, df: pd.DataFrame) -> pd.Series:
        """Compute On-Balance Volume."""
        obv = [0]
        closes = df["Adj Close"]
        volumes = df["Volume"]
        for i in range(1, len(df)):
            if closes.iloc[i] > closes.iloc[i - 1]:
                obv.append(obv[-1] + volumes.iloc[i])
            elif closes.iloc[i] < closes.iloc[i - 1]:
                obv.append(obv[-1] - volumes.iloc[i])
            else:
                obv.append(obv[-1])
        return pd.Series(obv, index=df.index)

    def _save_processed(self, symbol: str, df: pd.DataFrame) -> None:
        path = self.processed_dir / f"{symbol}_processed.csv"
        df.to_csv(path, index=True)
        self.logger.info("Saved processed %s to %s", symbol, path)

    def _save_metadata(self, symbol: str, df: pd.DataFrame) -> None:
        stats = {
            "start": df.index.min().strftime("%Y-%m-%d"),
            "end": df.index.max().strftime("%Y-%m-%d"),
            "rows": len(df),
            "columns": list(df.columns),
            "describe": df.describe().to_dict(),
        }
        path = self.metadata_dir / f"{symbol}_metadata.json"
        with path.open("w") as f:
            json.dump(stats, f, indent=2)
        self.logger.info("Saved metadata for %s to %s", symbol, path)


class DataSplitter:
    """Chronological data splitter to avoid lookahead bias."""

    def __init__(self, split_config: SplitConfig, log_file: Optional[str] = None, log_level: str = "INFO") -> None:
        self.split_config = split_config
        self.logger = setup_logger(__name__, log_file, log_level)

    def split(self, data: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Return dict[symbol][split] for train/val/test."""
        splits: Dict[str, Dict[str, pd.DataFrame]] = {}
        train_end = pd.to_datetime(self.split_config.train_end)
        val_end = pd.to_datetime(self.split_config.val_end)
        val_start = train_end + pd.Timedelta(days=1)
        test_start = val_end + pd.Timedelta(days=1)

        for symbol, df in data.items():
            train = df.loc[:train_end]
            val = df.loc[val_start:val_end]
            test = df.loc[test_start:]

            if any(part.empty for part in (train, val, test)):
                self.logger.warning("%s: one or more splits empty (train %s, val %s, test %s)", symbol, len(train), len(val), len(test))

            splits[symbol] = {"train": train, "val": val, "test": test}

        return splits
