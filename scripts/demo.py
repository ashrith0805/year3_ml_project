"""
Demonstration script: end-to-end pipeline (fetch -> preprocess -> split -> backtest -> visualize).

Usage:
    python scripts/demo.py

Outputs:
    - Per-symbol/strategy portfolio + trade CSVs in outputs/results/
    - Summary metrics in outputs/results/summary.txt
    - Equity/drawdown/returns plots in outputs/plots/
    - Comparison table HTML in outputs/reports/
    - Trade analysis plot for the first symbol/strategy
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict
import sys

# Ensure project root is on PYTHONPATH when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.backtest_engine import BacktestEngine
from src.data.data_fetcher import DataFetcher
from src.data.preprocessor import DataPreprocessor, DataSplitter, SplitConfig
from src.evaluation.metrics import generate_performance_report
from src.strategies.mean_reversion import MeanReversionRSI
from src.strategies.momentum import MomentumROC
from src.strategies.moving_average_crossover import MovingAverageCrossover
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.visualization.plots import (
    create_comparison_table,
    plot_drawdown_chart,
    plot_equity_curves,
    plot_returns_distribution,
    plot_trade_analysis,
)


def build_strategies(cfg: Dict) -> Dict[str, object]:
    """Instantiate baseline strategies from config."""
    strat_cfg = cfg.get("strategies", {})
    return {
        "ma_crossover": MovingAverageCrossover(
            short_window=strat_cfg.get("moving_average_crossover", {}).get("short_window", 20),
            long_window=strat_cfg.get("moving_average_crossover", {}).get("long_window", 50),
        ),
        "mean_reversion": MeanReversionRSI(
            rsi_period=strat_cfg.get("mean_reversion", {}).get("rsi_period", 14),
            oversold=strat_cfg.get("mean_reversion", {}).get("oversold_threshold", 30),
            overbought=strat_cfg.get("mean_reversion", {}).get("overbought_threshold", 70),
        ),
        "momentum": MomentumROC(
            roc_period=strat_cfg.get("momentum", {}).get("roc_period", 20),
            entry_threshold=strat_cfg.get("momentum", {}).get("entry_threshold", 0.05),
            exit_threshold=strat_cfg.get("momentum", {}).get("exit_threshold", 0.0),
        ),
    }


def run_backtests(cfg: Dict, logger) -> Dict[str, Dict]:
    """Run backtests for all symbols/strategies on test splits."""
    fetcher = DataFetcher(
        symbols=cfg["data"]["symbols"],
        start_date=cfg["data"]["start_date"],
        end_date=cfg["data"]["end_date"],
        cache_dir=cfg["data"].get("cache_dir", "data/raw"),
        max_retries=cfg["data"].get("max_retries", 3),
        retry_backoff=cfg["data"].get("retry_backoff", 1.5),
        use_fallback=cfg["data"].get("use_stooq_fallback", True),
        log_file=cfg["logging"].get("file"),
        log_level=cfg["logging"].get("level", "INFO"),
    )
    raw_data = fetcher.fetch_all()
    if not raw_data:
        logger.error("No data fetched; aborting.")
        return {}

    preprocessor = DataPreprocessor(
        processed_dir=cfg["output"]["processed_dir"],
        metadata_dir=cfg["output"]["metadata_dir"],
        log_file=cfg["logging"].get("file"),
        log_level=cfg["logging"].get("level", "INFO"),
    )
    processed_data = preprocessor.process(raw_data)

    split_config = SplitConfig(train_end=cfg["split"]["train_end"], val_end=cfg["split"]["val_end"])
    splitter = DataSplitter(split_config, log_file=cfg["logging"].get("file"), log_level=cfg["logging"].get("level", "INFO"))
    splits = splitter.split(processed_data)

    strategies = build_strategies(cfg)
    results: Dict[str, Dict] = {}
    results_dir = Path(cfg["output"].get("results_dir", "outputs/results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    for symbol, split in splits.items():
        test_df = split.get("test")
        if test_df is None or test_df.empty:
            logger.warning("%s: empty test split, skipping", symbol)
            continue

        for name, strat in strategies.items():
            engine = BacktestEngine(
                initial_capital=cfg["backtest"]["initial_capital"],
                commission=cfg["backtest"]["commission"],
                slippage=cfg["backtest"]["slippage"],
                log_file=cfg["logging"].get("file"),
                log_level=cfg["logging"].get("level", "INFO"),
            )
            result = engine.run_backtest(test_df, strat, symbol=symbol)
            if not result:
                logger.warning("%s/%s: empty result", symbol, name)
                continue

            metrics = generate_performance_report(
                result["portfolio_history"], result["trade_log"], risk_free_rate=cfg["backtest"]["risk_free_rate"]
            )
            results.setdefault(symbol, {})[name] = {
                "portfolio_history": result["portfolio_history"],
                "trade_log": result["trade_log"],
                "metrics": metrics,
            }

            result["portfolio_history"].to_csv(results_dir / f"{symbol}_{name}_portfolio.csv")
            result["trade_log"].to_csv(results_dir / f"{symbol}_{name}_trades.csv", index=False)
            logger.info(
                "%s | %s | Total Return: %.2f%% | Sharpe: %.2f | Max DD: %.2f%%",
                symbol,
                name,
                metrics.get("total_return", 0) * 100,
                metrics.get("sharpe_ratio", 0),
                metrics.get("max_drawdown", 0) * 100,
            )

    summary_path = results_dir / "summary.txt"
    summary_path.write_text(str({s: {k: v["metrics"] for k, v in res.items()} for s, res in results.items()}))
    return results


def generate_plots(cfg: Dict, results: Dict[str, Dict]) -> None:
    """Generate equity, drawdown, returns distribution, comparison table, and trade analysis plots."""
    plots_dir = Path(cfg["output"].get("plots_dir", "outputs/plots"))
    reports_dir = Path("outputs/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # For each symbol generate equity/drawdown/returns charts
    for symbol in results.keys():
        symbol_results = {symbol: results[symbol]}
        plot_equity_curves(symbol_results, plots_dir / f"equity_curves_{symbol}.png")
        plot_drawdown_chart(symbol_results, plots_dir / f"drawdown_{symbol}.png")
        plot_returns_distribution(symbol_results, plots_dir / f"returns_{symbol}.png")

    # Comparison table across all symbols/strategies
    create_comparison_table(results, reports_dir / "comparison_table.html")

    # Trade analysis for the first available symbol/strategy
    first_trade = None
    for symbol, strat_map in results.items():
        for name, data in strat_map.items():
            trade_log = data.get("trade_log")
            if trade_log is not None and not trade_log.empty:
                plot_trade_analysis(trade_log, plots_dir / f"trade_analysis_{symbol}_{name}.png")
                first_trade = True
                break
        if first_trade:
            break


def main() -> None:
    cfg = load_config("config.yaml")
    logger = setup_logger("demo", cfg["logging"].get("file"), cfg["logging"].get("level", "INFO"))

    results = run_backtests(cfg, logger)
    if not results:
        logger.error("No results to visualize.")
        return

    generate_plots(cfg, results)
    logger.info("Demo complete. Results in outputs/results, plots in outputs/plots, comparison HTML in outputs/reports/")


if __name__ == "__main__":
    main()
