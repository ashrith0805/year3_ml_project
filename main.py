from __future__ import annotations

from pathlib import Path

from src.data.data_fetcher import DataFetcher
from src.data.preprocessor import DataPreprocessor, DataSplitter, SplitConfig
from src.backtest.backtest_engine import BacktestEngine
from src.evaluation.metrics import generate_performance_report
from src.strategies.moving_average_crossover import MovingAverageCrossover
from src.strategies.mean_reversion import MeanReversionRSI
from src.strategies.momentum import MomentumROC
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger


def main() -> None:
    config = load_config("config.yaml")
    logger = setup_logger("main", config["logging"].get("file"), config["logging"].get("level", "INFO"))

    symbols = config["data"]["symbols"]
    start_date = config["data"]["start_date"]
    end_date = config["data"]["end_date"]
    cache_dir = config["data"].get("cache_dir", "data/raw")

    logger.info("Fetching data for %s from %s to %s", symbols, start_date, end_date)
    fetcher = DataFetcher(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        cache_dir=cache_dir,
        max_retries=config["data"].get("max_retries", 3),
        retry_backoff=config["data"].get("retry_backoff", 1.5),
        use_fallback=config["data"].get("use_stooq_fallback", True),
        log_file=config["logging"].get("file"),
        log_level=config["logging"].get("level", "INFO"),
    )
    raw_data = fetcher.fetch_all()
    if not raw_data:
        logger.error("No data fetched. Exiting.")
        return

    preprocessor = DataPreprocessor(
        processed_dir=config["output"]["processed_dir"],
        metadata_dir=config["output"]["metadata_dir"],
        log_file=config["logging"].get("file"),
        log_level=config["logging"].get("level", "INFO"),
    )
    processed_data = preprocessor.process(raw_data)

    split_config = SplitConfig(
        train_end=config["split"]["train_end"],
        val_end=config["split"]["val_end"],
    )
    splitter = DataSplitter(split_config, log_file=config["logging"].get("file"), log_level=config["logging"].get("level", "INFO"))
    splits = splitter.split(processed_data)

    # Persist split info for visibility
    split_summary = {
        symbol: {k: len(v) for k, v in part.items()} for symbol, part in splits.items()
    }
    logger.info("Split sizes (rows): %s", split_summary)

    # Save split sizes to metadata dir
    split_path = Path(config["output"]["metadata_dir"]) / "split_sizes.txt"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(str(split_summary))
    logger.info("Saved split summary to %s", split_path)

    # Build strategies
    strat_cfg = config.get("strategies", {})
    strategies = {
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

    results_dir = Path(config["output"].get("results_dir", "outputs/results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for symbol, split in splits.items():
        test_df = split.get("test")
        if test_df is None or test_df.empty:
            logger.warning("%s: empty test split, skipping backtest", symbol)
            continue

        for strat_name, strat in strategies.items():
            engine = BacktestEngine(
                initial_capital=config["backtest"]["initial_capital"],
                commission=config["backtest"]["commission"],
                slippage=config["backtest"]["slippage"],
                log_file=config["logging"].get("file"),
                log_level=config["logging"].get("level", "INFO"),
            )
            result = engine.run_backtest(test_df, strat, symbol=symbol)
            if not result:
                logger.warning("%s/%s: backtest returned empty result", symbol, strat_name)
                continue

            report = generate_performance_report(
                result["portfolio_history"], result["trade_log"], risk_free_rate=config["backtest"]["risk_free_rate"]
            )
            summaries.setdefault(symbol, {})[strat_name] = report

            # Persist raw outputs
            result["portfolio_history"].to_csv(results_dir / f"{symbol}_{strat_name}_portfolio.csv")
            result["trade_log"].to_csv(results_dir / f"{symbol}_{strat_name}_trades.csv", index=False)
            logger.info(
                "%s | %s | Total Return: %.2f%% | Sharpe: %.2f | Max DD: %.2f%%",
                symbol,
                strat_name,
                report.get("total_return", 0) * 100,
                report.get("sharpe_ratio", 0),
                report.get("max_drawdown", 0) * 100,
            )

    summaries_path = results_dir / "summary.txt"
    summaries_path.write_text(str(summaries))
    logger.info("Saved summary metrics to %s", summaries_path)


if __name__ == "__main__":
    main()
