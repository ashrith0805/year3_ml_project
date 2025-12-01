from __future__ import annotations

import pandas as pd


class MovingAverageCrossover:
    """Simple moving average crossover strategy."""

    def __init__(self, short_window: int = 20, long_window: int = 50) -> None:
        if short_window >= long_window:
            raise ValueError("short_window must be less than long_window")
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Return Series of BUY/SELL/HOLD signals aligned to df index.

        Signal on day t is executed at next day's open in the backtester to avoid lookahead.
        """
        data = df.copy()
        data["SMA_short"] = data["Adj Close"].rolling(window=self.short_window, min_periods=self.short_window).mean()
        data["SMA_long"] = data["Adj Close"].rolling(window=self.long_window, min_periods=self.long_window).mean()

        buy = (data["SMA_short"] > data["SMA_long"]) & (data["SMA_short"].shift(1) <= data["SMA_long"].shift(1))
        sell = (data["SMA_short"] < data["SMA_long"]) & (data["SMA_short"].shift(1) >= data["SMA_long"].shift(1))

        signals = pd.Series("HOLD", index=data.index)
        signals.loc[buy] = "BUY"
        signals.loc[sell] = "SELL"
        return signals
