from __future__ import annotations

import math
from typing import Dict, List, Optional

import pandas as pd

from src.utils.logger import setup_logger


class BacktestEngine:
    """Deterministic long-only backtesting engine with commission and slippage."""

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission: float = 0.001,
        slippage: float = 0.0005,
        log_file: Optional[str] = None,
        log_level: str = "INFO",
    ) -> None:
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.logger = setup_logger(__name__, log_file, log_level)
        self.reset()

    def reset(self) -> None:
        self.cash: float = self.initial_capital
        self.positions: Dict[str, int] = {}
        self.trade_log: List[Dict] = []
        self.portfolio_history: List[Dict] = []

    def _execution_price(self, action: str, price: float) -> float:
        if action == "BUY":
            return price * (1 + self.slippage)
        return price * (1 - self.slippage)

    def execute_order(self, date: pd.Timestamp, symbol: str, action: str, price: float, target_shares: int) -> None:
        """Execute a buy/sell order, updating cash and positions."""
        if target_shares <= 0:
            return

        fill_price = self._execution_price(action, price)
        trade_value = fill_price * target_shares
        fee = trade_value * self.commission

        if action == "BUY":
            total_cost = trade_value + fee
            if total_cost > self.cash:
                affordable = math.floor(self.cash / (fill_price * (1 + self.commission)))
                if affordable <= 0:
                    self.logger.debug("%s %s: insufficient cash for buy", date.date(), symbol)
                    return
                target_shares = affordable
                trade_value = fill_price * target_shares
                fee = trade_value * self.commission
                total_cost = trade_value + fee
            self.cash -= total_cost
            self.positions[symbol] = self.positions.get(symbol, 0) + target_shares
        elif action == "SELL":
            held = self.positions.get(symbol, 0)
            if held <= 0:
                return
            shares_to_sell = min(target_shares, held)
            trade_value = fill_price * shares_to_sell
            fee = trade_value * self.commission
            proceeds = trade_value - fee
            self.cash += proceeds
            remaining = held - shares_to_sell
            if remaining <= 0:
                self.positions.pop(symbol, None)
            else:
                self.positions[symbol] = remaining
        else:
            raise ValueError(f"Unknown action {action}")

        self.trade_log.append(
            {
                "date": date,
                "symbol": symbol,
                "action": action,
                "price": fill_price,
                "shares": target_shares,
                "commission": fee,
                "cash_after": self.cash,
            }
        )

    def _portfolio_value(self, price: float, symbol: str) -> float:
        return self.positions.get(symbol, 0) * price

    def run_backtest(self, df: pd.DataFrame, strategy, symbol: str) -> Dict:
        """Run backtest for a single symbol DataFrame."""
        if df.empty or len(df) < 2:
            self.logger.warning("%s: not enough data to backtest", symbol)
            return {}

        self.reset()
        df = df.sort_index()
        signals = strategy.generate_signals(df).reindex(df.index).fillna("HOLD")

        dates = list(df.index)
        for i in range(1, len(dates)):
            prev_date = dates[i - 1]
            curr_date = dates[i]

            signal = signals.loc[prev_date]
            open_price = df.loc[curr_date, "Open"]

            if signal == "BUY":
                max_affordable = math.floor(self.cash / (self._execution_price("BUY", open_price) * (1 + self.commission)))
                if max_affordable > 0:
                    self.execute_order(curr_date, symbol, "BUY", open_price, max_affordable)
            elif signal == "SELL":
                held = self.positions.get(symbol, 0)
                if held > 0:
                    self.execute_order(curr_date, symbol, "SELL", open_price, held)

            close_price = df.loc[curr_date, "Close"]
            holdings_value = self._portfolio_value(close_price, symbol)
            total_value = self.cash + holdings_value
            self.portfolio_history.append(
                {
                    "date": curr_date,
                    "cash": self.cash,
                    "holdings": holdings_value,
                    "total": total_value,
                    "position": self.positions.get(symbol, 0),
                    "close": close_price,
                }
            )

        result = {
            "portfolio_history": pd.DataFrame(self.portfolio_history).set_index("date"),
            "trade_log": pd.DataFrame(self.trade_log),
        }
        return result
