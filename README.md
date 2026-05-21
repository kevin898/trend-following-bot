# Trend Following Bot

AI-driven trend-following trading bot for XAU/USD (Gold) on MetaTrader 5.

## Phase 1 — Project Skeleton + MT5 Data Collector

This phase delivers:
- Project scaffolding (config, logging, DB schema)
- MT5 connection wrapper
- Historical OHLCV data collector → Parquet

## Setup

```bash
# Create venv
python -m venv .venv
.venv\Scripts\activate     # PowerShell
pip install -e ".[dev]"

# Copy secrets
copy config\secrets.env.example config\secrets.env
# Edit secrets.env with your MT5 credentials
```

## Usage

```bash
# Download historical OHLCV
python scripts/download_history.py --symbol XAUUSD --years 5

# Run tests
pytest
```

## Project Layout

See [docs/superpowers/specs/](docs/superpowers/specs/) for design.
See [docs/superpowers/plans/](docs/superpowers/plans/) for implementation plans.

## Phase Status

- ✅ Phase 1: Skeleton + MT5 collector (tagged: `phase1-complete`)
- 🚧 Phase 2: Feature engineering + HMM regime (next)
