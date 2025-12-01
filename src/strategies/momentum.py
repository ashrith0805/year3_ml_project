from __future__ import annotations

import pandas as pd


class MomentumROC:
    """Rate-of-change momentum strategy with thresholds."""

    def __init__(self, roc_period: int = 20, entry_threshold: float = 0.05, exit_threshold: float = 0.0) -> None:
        self.roc_period = roc_period
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        data = df.copy()
        if "ROC_20" not in data.columns:
            data["ROC_20"] = data["Adj Close"].pct_change(periods=self.roc_period)

        buy = data["ROC_20"] > self.entry_threshold
        sell = data["ROC_20"] < self.exit_threshold

        signals = pd.Series("HOLD", index=data.index)
        signals.loc[buy] = "BUY"
        signals.loc[sell] = "SELL"
        return signals
