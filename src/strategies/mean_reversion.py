from __future__ import annotations

import pandas as pd


class MeanReversionRSI:
    """RSI-based mean reversion: buy oversold, sell overbought."""

    def __init__(self, rsi_period: int = 14, oversold: float = 30.0, overbought: float = 70.0) -> None:
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        data = df.copy()
        if "RSI_14" not in data.columns:
            # compute RSI if missing
            delta = data["Adj Close"].diff()
            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)
            avg_gain = gain.rolling(window=self.rsi_period, min_periods=self.rsi_period).mean()
            avg_loss = loss.rolling(window=self.rsi_period, min_periods=self.rsi_period).mean()
            rs = avg_gain / avg_loss.replace(0, pd.NA)
            data["RSI_14"] = 100 - (100 / (1 + rs))

        buy = (data["RSI_14"] < self.oversold) & (data["RSI_14"].shift(1) >= self.oversold)
        sell = (data["RSI_14"] > self.overbought) & (data["RSI_14"].shift(1) <= self.overbought)

        signals = pd.Series("HOLD", index=data.index)
        signals.loc[buy] = "BUY"
        signals.loc[sell] = "SELL"
        return signals
