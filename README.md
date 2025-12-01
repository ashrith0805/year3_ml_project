# Algorithmic Trading Strategy Comparison (Prototype)

Baseline framework for fair comparison of rule-based, ML, and RL trading strategies. Current focus: data pipeline and baseline backtesting components for December prototype.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python main.py
```

## Configuration
Edit `config.yaml` to adjust symbols, date range, costs, and paths. Default symbols: AAPL, GOOGL, AMZN (2020–2024).

## Layout
- `src/data` — fetching, validation, preprocessing, splitting
- `src/backtest` — backtesting engine
- `src/strategies` — rule-based strategies (MA crossover, RSI mean reversion, ROC momentum)
- `src/evaluation` — metrics and reports
- `scripts` — helper scripts
- `data` — cached and processed datasets (ignored in git)

## Status
- Data fetcher with caching, validation, retries ✅
- Preprocessor + chronological splitter ✅
- Backtest engine + baseline strategies + metrics ✅
- Visualisations/ML/RL: pending 🚧

## Troubleshooting
- Yahoo Finance can rate-limit; batch download reduces calls. If downloads fail, rerun after a pause or adjust `max_retries`/`retry_backoff` in `config.yaml`. Cached CSVs in `data/raw/` are reused automatically. A stooq fallback is enabled by default to keep the pipeline moving (may have shorter history).

## Notes
Prototype keeps everything reproducible: chronological splits, cached raw downloads, logging via `src/utils/logger.py`.
