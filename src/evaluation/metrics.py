from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Annualized Sharpe ratio using daily returns."""
    if returns.empty:
        return 0.0
    daily_rf = risk_free_rate / 252
    excess = returns - daily_rf
    std = returns.std(ddof=0)
    if std == 0 or np.isnan(std):
        return 0.0
    return float((excess.mean() / std) * np.sqrt(252))


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Annualized Sortino ratio penalizing only downside volatility."""
    if returns.empty:
        return 0.0
    daily_rf = risk_free_rate / 252
    excess = returns - daily_rf
    downside = excess[excess < 0]
    std_down = downside.std(ddof=0)
    if std_down == 0 or np.isnan(std_down):
        return 0.0
    return float((excess.mean() / std_down) * np.sqrt(252))


def calculate_max_drawdown(portfolio_values: pd.Series) -> float:
    """Return maximum drawdown as negative fraction."""
    if portfolio_values.empty:
        return 0.0
    cumulative_max = portfolio_values.cummax()
    drawdown = (portfolio_values - cumulative_max) / cumulative_max
    return float(drawdown.min())


def generate_performance_report(portfolio_history: pd.DataFrame, trade_log: pd.DataFrame, risk_free_rate: float = 0.02) -> Dict:
    """Compute key metrics from portfolio history and trades."""
    if portfolio_history.empty:
        return {}

    portfolio_history = portfolio_history.sort_index()
    total_return = portfolio_history["total"].iloc[-1] / portfolio_history["total"].iloc[0] - 1
    years = (portfolio_history.index[-1] - portfolio_history.index[0]).days / 365.25
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else total_return

    returns = portfolio_history["total"].pct_change().dropna()
    sharpe = calculate_sharpe_ratio(returns, risk_free_rate)
    sortino = calculate_sortino_ratio(returns, risk_free_rate)
    max_dd = calculate_max_drawdown(portfolio_history["total"])

    wins = trade_log[trade_log["action"] == "SELL"].copy() if not trade_log.empty else pd.DataFrame()
    profit_per_trade = []
    if not wins.empty:
        # Pair sells with previous buys assuming flat-out positions only
        wins = wins.sort_values("date")
        for _, trade in wins.iterrows():
            profit_per_trade.append(trade["price"] * trade["shares"])  # proceeds proxy
    win_rate = None
    if not trade_log.empty:
        sells = trade_log[trade_log["action"] == "SELL"]
        win_rate = len(sells) / len(trade_log)

    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "num_trades": len(trade_log),
        "win_rate": win_rate,
    }
