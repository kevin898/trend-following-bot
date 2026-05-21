# Phase 1 Runbook — Manual Smoke Test

## Prerequisites
- Windows machine with MetaTrader 5 terminal installed
- MT5 demo account (FTMO, Exness, IC Markets, or similar — needs M15/H1/H4 history for XAUUSD)
- Python 3.11+ venv set up (see README)

## Steps

### 1. Configure credentials

```powershell
cd "C:\Trend following"
copy config\secrets.env.example config\secrets.env
notepad config\secrets.env
```

Fill in real `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`. Save and close.

### 2. Set environment variables (PowerShell session)

```powershell
$env:MT5_LOGIN = "your_login"
$env:MT5_PASSWORD = "your_password"
$env:MT5_SERVER = "your_server"
```

(Or load via dotenv — out of Phase 1 scope.)

### 3. Open MT5 terminal manually

Launch MT5, log in to the demo account, leave it running. The Python `MetaTrader5` library connects to a running terminal.

### 4. Run the downloader (small slice first)

```powershell
.venv\Scripts\Activate.ps1
python scripts/download_history.py --symbol XAUUSD --years 1
```

Expected output (loguru, colored):
```
... INFO ... MT5 initialize (server=..., login=...)
... INFO ... MT5 connected: account=... server=... balance=...
... INFO ... fetch_bars symbol=XAUUSD tf=Timeframe.M15 from=... to=...
... INFO ... fetched ~35040 bars
... INFO ... saved ... to data/raw/XAUUSD_M15.parquet
... (repeat for H1, H4)
... INFO ... download complete
```

### 5. Verify outputs

```powershell
dir data\raw
```

Expected files:
- `XAUUSD_M15.parquet` (~1-3 MB for 1 year)
- `XAUUSD_H1.parquet` (~200-500 KB)
- `XAUUSD_H4.parquet` (~50-150 KB)

### 6. Sanity-check the data in Python

```powershell
python -c "import pandas as pd; df = pd.read_parquet('data/raw/XAUUSD_M15.parquet'); print(df.head()); print(df.tail()); print('rows:', len(df)); print('range:', df['timestamp'].min(), '->', df['timestamp'].max())"
```

Verify:
- Timestamps are timezone-aware UTC
- Prices look reasonable (XAU ~$1800-2500 range over recent years)
- No huge gaps (weekends OK)
- Volume is positive integers

### 7. Scale up to 5 years (production data)

Once 1-year works, run the full pull:

```powershell
python scripts/download_history.py --symbol XAUUSD --years 5
```

Expected: ~5-10 minutes runtime, parquet files 5-10x larger.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `initialize failed (-10005)` | MT5 terminal not running | Open MT5 first |
| `login failed (-6)` | Bad credentials | Re-check secrets.env |
| `no bars returned` | Symbol not in Market Watch | Right-click symbols -> Show All in MT5 |
| Empty parquet | Date range before broker history | Reduce `--years` |
| `ModuleNotFoundError: MetaTrader5` | Not pip-installed | `pip install MetaTrader5` |
