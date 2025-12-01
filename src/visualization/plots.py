from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.dates import DateFormatter


def _setup_plot_style() -> None:
    """Apply consistent styling to all plots."""
    sns.set_style("whitegrid")
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["legend.fontsize"] = 10


def plot_equity_curves(results_dict: Dict[str, Dict], output_path: str) -> bool:
    """Plot portfolio value over time for each strategy of each symbol."""
    _setup_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        palette = sns.color_palette("colorblind")
        for symbol, strategies in results_dict.items():
            fig, ax = plt.subplots(figsize=(12, 6))
            plotted = False

            for i, (name, result) in enumerate(strategies.items()):
                hist = result.get("portfolio_history")
                metrics = result.get("metrics", {})
                if hist is None or hist.empty:
                    continue
                hist = hist.sort_index()
                ax.plot(hist.index, hist["total"], label=f"{name} ({metrics.get('total_return', 0)*100:.1f}%)", color=palette[i % len(palette)])
                plotted = True

            if not plotted:
                plt.close(fig)
                continue

            # horizontal line at initial capital (use first available total)
            first_val = None
            for res in strategies.values():
                hist = res.get("portfolio_history")
                if hist is not None and not hist.empty:
                    first_val = hist["total"].iloc[0]
                    break
            if first_val is not None:
                ax.axhline(first_val, color="gray", linestyle="--", linewidth=1, label="Initial Capital")

            ax.set_title(f"Portfolio Value Over Time - {symbol}")
            ax.set_xlabel("Date")
            ax.set_ylabel("Portfolio Value ($)")
            ax.legend()
            ax.grid(True, alpha=0.4)
            ax.xaxis.set_major_formatter(DateFormatter("%Y-%m-%d"))
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False


def plot_drawdown_chart(results_dict: Dict[str, Dict], output_path: str) -> bool:
    """Plot drawdown curves for each strategy of each symbol."""
    _setup_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        palette = sns.color_palette("colorblind")
        for symbol, strategies in results_dict.items():
            fig, ax = plt.subplots(figsize=(12, 6))
            plotted = False

            for i, (name, result) in enumerate(strategies.items()):
                hist = result.get("portfolio_history")
                if hist is None or hist.empty:
                    continue
                hist = hist.sort_index()
                cummax = hist["total"].cummax()
                drawdown = (hist["total"] - cummax) / cummax * 100
                ax.fill_between(hist.index, drawdown, step="mid", alpha=0.3, color=palette[i % len(palette)], label=f"{name} (min {drawdown.min():.1f}%)")
                plotted = True

            if not plotted:
                plt.close(fig)
                continue

            ax.set_title(f"Drawdown Analysis - {symbol}")
            ax.set_xlabel("Date")
            ax.set_ylabel("Drawdown (%)")
            ax.legend()
            ax.grid(True, alpha=0.4)
            ax.invert_yaxis()
            ax.xaxis.set_major_formatter(DateFormatter("%Y-%m-%d"))
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False


def plot_returns_distribution(results_dict: Dict[str, Dict], output_path: str) -> bool:
    """Plot histogram + KDE of daily returns for each strategy of each symbol."""
    _setup_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        palette = sns.color_palette("colorblind")
        for symbol, strategies in results_dict.items():
            fig, ax = plt.subplots(figsize=(12, 6))
            plotted = False

            for i, (name, result) in enumerate(strategies.items()):
                hist = result.get("portfolio_history")
                if hist is None or hist.empty:
                    continue
                returns = hist["total"].pct_change().dropna() * 100
                if returns.empty:
                    continue
                sns.histplot(
                    returns,
                    kde=True,
                    stat="density",
                    bins=30,
                    alpha=0.5,
                    color=palette[i % len(palette)],
                    label=name,
                    ax=ax,
                )
                plotted = True

            if not plotted:
                plt.close(fig)
                continue

            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set_title(f"Daily Returns Distribution - {symbol}")
            ax.set_xlabel("Daily Return (%)")
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(True, alpha=0.4)
            fig.tight_layout()
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False


def create_comparison_table(all_results: Dict[str, Dict], output_path: str) -> bool:
    """Create sortable HTML comparison table across symbols and strategies."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        rows = []
        for symbol, strategies in all_results.items():
            for name, result in strategies.items():
                m = result.get("metrics", {})
                rows.append(
                    {
                        "Symbol": symbol,
                        "Strategy": name,
                        "Return": m.get("total_return", 0) * 100,
                        "Annual": m.get("annual_return", 0) * 100,
                        "Sharpe": m.get("sharpe_ratio", 0),
                        "Sortino": m.get("sortino_ratio", 0),
                        "Max DD": m.get("max_drawdown", 0) * 100,
                        "Trades": m.get("num_trades", 0),
                    }
                )

        if not rows:
            return False

        df = pd.DataFrame(rows)

        # Determine best values
        best = {
            "Return": df["Return"].max(),
            "Annual": df["Annual"].max(),
            "Sharpe": df["Sharpe"].max(),
            "Sortino": df["Sortino"].max(),
            "Max DD": df["Max DD"].max(),  # less negative is better
            "Trades": df["Trades"].max(),
        }

        def fmt(val: float, col: str) -> str:
            if col in {"Return", "Annual", "Max DD"}:
                return f"{val:.1f}%"
            if col in {"Sharpe", "Sortino"}:
                return f"{val:.2f}"
            if col == "Trades":
                return f"{int(val)}"
            return str(val)

        # Build HTML
        headers = ["Symbol", "Strategy", "Return", "Annual", "Sharpe", "Sortino", "Max DD", "Trades"]
        table_rows = []
        for _, row in df.iterrows():
            cells = []
            for col in headers:
                val = row[col]
                display = fmt(val, col)
                is_best = np.isclose(val, best.get(col, np.nan))
                if is_best and col != "Trades":
                    display = f"<strong>{display}</strong>"
                cells.append(f"<td>{display}</td>")
            table_rows.append(f"<tr>{''.join(cells)}</tr>")

        css = """
        <style>
            table { border-collapse: collapse; width: 100%; font-family: Arial, sans-serif; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }
            th { background-color: #f2f2f2; cursor: pointer; }
            tr:nth-child(even) { background-color: #fafafa; }
        </style>
        """
        # Simple JS sorter
        script = """
        <script>
        document.addEventListener('DOMContentLoaded', () => {
          document.querySelectorAll('th').forEach((th, idx) => {
            th.addEventListener('click', () => {
              const tbody = th.closest('table').querySelector('tbody');
              Array.from(tbody.querySelectorAll('tr'))
                .sort((a, b) => {
                  const tda = a.children[idx].innerText.replace('%','');
                  const tdb = b.children[idx].innerText.replace('%','');
                  return parseFloat(tdb) - parseFloat(tda);
                })
                .forEach(tr => tbody.appendChild(tr));
            });
          });
        });
        </script>
        """

        html = [
            "<html><head>",
            css,
            "</head><body>",
            "<table>",
            "<thead><tr>",
        ]
        html.extend([f"<th>{h}</th>" for h in headers])
        html.append("</tr></thead><tbody>")
        html.extend(table_rows)
        html.append("</tbody></table>")
        html.append(script)
        html.append("</body></html>")

        path.write_text("\n".join(html))
        return True
    except Exception:
        return False


def plot_trade_analysis(trade_log: pd.DataFrame, output_path: str) -> bool:
    """Visualize trade markers on price and monthly trade frequency."""
    _setup_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if trade_log is None or trade_log.empty:
        return False

    try:
        df = trade_log.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        symbol = df["symbol"].iloc[0] if "symbol" in df.columns else ""

        fig, (ax_price, ax_freq) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

        ax_price.plot(df["date"], df["price"], label="Price", color="black", linewidth=1.2)

        buys = df[df["action"] == "BUY"]
        sells = df[df["action"] == "SELL"]
        if not buys.empty:
            ax_price.scatter(buys["date"], buys["price"], marker="^", color="green", label="Buy", zorder=5)
        if not sells.empty:
            ax_price.scatter(sells["date"], sells["price"], marker="v", color="red", label="Sell", zorder=5)

        ax_price.set_ylabel("Price")
        ax_price.set_title(f"Trade Log - {symbol}")
        ax_price.legend()
        ax_price.grid(True, alpha=0.4)

        df["cash_flow"] = np.where(df["action"] == "BUY", -(df["price"] * df["shares"] + df["commission"]), df["price"] * df["shares"] - df["commission"])
        df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
        freq = df.groupby("month").agg({"action": "count", "cash_flow": "sum"}).rename(columns={"action": "trades"})
        if not freq.empty:
            colors = ["green" if cf >= 0 else "red" for cf in freq["cash_flow"]]
            ax_freq.bar(freq.index, freq["trades"], color=colors, width=20)
        ax_freq.set_ylabel("Trades")
        ax_freq.set_xlabel("Date")
        ax_freq.grid(True, alpha=0.4)
        ax_freq.xaxis.set_major_formatter(DateFormatter("%Y-%m"))

        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False
