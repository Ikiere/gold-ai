# Exness MT5 Gold Trading Bot (XAUUSD)

A MetaTrader 5 research, backtesting, and execution bot restricted to Gold (**XAUUSD**). `SYMBOLS` accepts Gold aliases and broker suffixes (such as `XAUUSD`, `XAUUSDm`, `GOLD`); non-Gold symbols are filtered out by the runtime allowlist.

> **Important:** This is **not a proven profitable strategy**. The included XAUUSD evaluation results are negative, and the validation split contains no trades. Keep `DRY_RUN=true` and do not use real funds until historical data and evaluations are reconciled, out-of-sample results are positive after costs, and the bot has been thoroughly demo-traded.

---

## Features

- **Gold-Only Symbol Resolution**: Scans configured Gold aliases and resolves them to your broker's active Market Watch symbol.
- **Multi-Mode Engine**: Supports `SCALPING`, `INTRADAY` (default), and `DAY_TRADING`, each with its own magic number, timeframes, R:R bounds, and hold limits.
- **Smart Money Concepts & Confluence Scoring**: Combines higher-timeframe bias, market regime (ADX), Fair Value Gaps (FVG), liquidity sweeps, Market Structure Shifts (MSS), and tick volume confirmation on a 100-point scoring scale.
- **Historical Intelligence**: Optional precomputed setup-cluster evaluation (`data/history.db`) that boosts, penalizes, or rejects setups based on historical win rate, profit factor, and expectancy.
- **Strict Risk & Safety Guards**:
  - Startup requires `MIN_ACCOUNT_BALANCE` (default `$10.00`); new entries stop if equity falls below `MIN_OPERATING_BALANCE_FRACTION` (default `0.70`, i.e., `$7.00`).
  - Hard per-trade dollar risk cap (`MAX_RISK_DOLLARS`, default `$3.00`) enforced against actual contract specs, spread, slippage, and commission.
  - Aggregate open-risk and daily loss limits (`MAX_DAILY_LOSS_DOLLARS`, default `$6.00`) plus consecutive-loss cooldown (`MAX_CONSECUTIVE_LOSSES`, default `2`).
  - Market-data freshness, tick staleness, spread limits, and clock-drift checks before order submission.
- **Session, Rollover & News Filters**:
  - Confines trading to liquid London & New York hours (`07:00-19:00 UTC` by default).
  - Pauses during daily rollover (`20:55-23:05 UTC` by default) when spreads spike.
  - Fetches ForexFactory high-impact USD calendar events and blocks entries 15 minutes before and after releases.
- **Automated Position Management**:
  - **Naked Position Protection**: Immediately attaches an emergency stop loss or closes a position if the broker leaves `SL == 0`.
  - **Auto Break-Even & Trailing Stop**: Moves SL to break-even + lock points and trails once profit reaches the configured R multiple.
  - **Stale Trade Expiry**: Closes stagnant trades exceeding the active mode's `maximum_hold_minutes`.
- **SQLite Trade Journal & Diagnostics**: Logs entries, initial vs. modified stops, exits, hold duration, and P/L to `data/trades.db`, and prints periodic scan diagnostics every 20 cycles.

---

## Requirements

- **OS**: Windows (required by the official `MetaTrader5` Python package)
- **MetaTrader 5**: Installed from your broker and logged into a demo (or live) account with Gold (`XAUUSD` / `XAUUSDm`) visible in **Market Watch**
- **Python**: 3.11+

---

## Installation & Setup

1. Open PowerShell in the project root:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

3. Edit `.env` with your settings:
   - Keep `DRY_RUN=true` while testing.
   - Set `SYMBOLS` to match your broker's Market Watch name (e.g., `XAUUSD` or `XAUUSDm`).
   - Optionally fill in `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, and `MT5_PATH` if your terminal is not already logged in or auto-detected. **Never commit `.env` to Git.**

---

## Running the Bot

### Dry-Run Mode (Default)

Start the bot using the module entrypoint or the helper scripts:

```powershell
python -m bot.main
```

Or on Windows / Git Bash:

```powershell
.\run_dry.bat
```

```bash
./run_dry.sh
```

In dry-run mode (`DRY_RUN=true`), the bot connects to MT5, scans candles on every `LOOP_INTERVAL_SEC` (default `15` seconds), runs all 5 strategy/risk/filter steps, and logs `SIGNAL=WAIT ...` or `DRY RUN: <SYMBOL> <ACTION> not sent. Set DRY_RUN=false to trade live.` without placing orders.

### Live / Demo Execution

1. Ensure your MT5 terminal has **Algo Trading** enabled.
2. Set `DRY_RUN=false` in `.env`.
3. Start the bot with `python -m bot.main`.

> Always validate on a **demo account** first and inspect `data/trades.db` before considering live capital.

---

## Trading Modes

Set `TRADING_MODE` in `.env` to one of the following modes defined in [config.py](config.py):

| Mode | Magic Number | Entry TF | Context TF | Min Score | R:R Range | Max Hold | HTF Bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SCALPING` | `26001001` | `M1`, `M5` | `M5`, `M15` | `60` | `1.2 – 2.0` | `10 min` | Off |
| `INTRADAY` *(default)* | `26001002` | `M5` | `M15`, `H1` | `60` | `1.5 – 2.5` | `45 min` | On |
| `DAY_TRADING` | `26001007` | `M5` | `M15`, `H1`, `H4` | `65` | `1.8 – 3.0` | `90 min` | On |

---

## Configuration Reference (`.env`)

All defaults live in [config.py](config.py) and [.env.example](.env.example):

### Core & Account Risk

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DRY_RUN` | `true` | If `true`, simulates signals without sending MT5 orders |
| `SYMBOLS` | `XAUUSD` | Comma-separated Gold symbols/aliases to scan |
| `TRADING_MODE` | `INTRADAY` | `SCALPING`, `INTRADAY`, or `DAY_TRADING` |
| `LOOP_INTERVAL_SEC` | `15` | Seconds between scan cycles |
| `MIN_ACCOUNT_BALANCE` | `10.0` | Minimum balance required at startup |
| `MIN_OPERATING_BALANCE_FRACTION` | `0.70` | Stops opening new trades below this fraction of startup minimum |
| `FIXED_LOT` | `0.01` | Base lot size |
| `MAX_RISK_DOLLARS` | `3.00` | Hard per-trade dollar risk cap |
| `MAX_DAILY_LOSS_DOLLARS` | `6.00` | Daily loss limit (scales dynamically when `AUTO_COMPOUND=true`) |
| `USE_PERCENT_RISK` | `false` | Size risk as `RISK_PERCENT` of balance (still capped by `MAX_RISK_DOLLARS`) |
| `RISK_PERCENT` | `2.0` | Percent risk per trade when `USE_PERCENT_RISK=true` |
| `AUTO_COMPOUND` | `true` | Dynamic risk ladder across account balance tiers |
| `MAX_OPEN_POSITIONS` | `2` | Maximum concurrent open positions |
| `MAX_POSITIONS_PER_SYMBOL` | `1` | Maximum concurrent positions per symbol |
| `MAX_CONSECUTIVE_LOSSES` | `2` | Circuit breaker threshold for consecutive losses |

### Filters & Position Management

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_SESSION_FILTER` | `true` | Restrict entries to `ALLOWED_SESSIONS_UTC` |
| `ALLOWED_SESSIONS_UTC` | `07:00-19:00` | Active trading window (UTC) |
| `ROLLOVER_BLACKOUT_UTC` | `20:55-23:05` | Rollover blackout window (UTC) |
| `USE_NEWS_FILTER` | `true` | Block entries around high-impact USD ForexFactory news |
| `NEWS_BLACKOUT_MINS` | `15` | Minutes before and after news events to pause entries |
| `USE_REGIME_FILTER` | `true` | Require trending market conditions (`ADX_THRESHOLD`, default `20.0`) |
| `USE_BREAK_EVEN` | `true` | Move SL to break-even + lock points at `BREAK_EVEN_TRIGGER_RR` (`1.0`) |
| `USE_TRAILING_STOP` | `true` | Trail SL after `TRAILING_STOP_TRIGGER_RR` (`1.0`) |

### Per-Symbol Overrides

You can override risk/profile defaults for a symbol using `<SYMBOL>_*` environment variables (e.g., `XAUUSD_MIN_SL_POINTS`, `XAUUSD_MAX_SL_POINTS`, `XAUUSD_MAX_SPREAD`, `XAUUSD_BE_LOCK_POINTS`, `XAUUSD_MIN_SCORE`, `XAUUSD_SCALP_MIN_ATR`). Default `XAUUSD` SL bounds are `1.50–2.60` price units with `max_spread=0.35`.

---

## Historical Data, Backtesting & Research

### Historical Market-Data Engine (`bot.history`)

Requires an active MT5 connection for `download` and `update`:

```powershell
# Download up to 10 years of historical candles into data/history.db
python -m bot.history download --symbols XAUUSDm --timeframes H4,H1,M15,M5 --years 10

# Incrementally update with the latest closed candles
python -m bot.history update --symbols XAUUSDm --timeframes H4,H1,M15,M5

# Inspect data quality, duplicates, and gaps (writes data/data_quality_report.md)
python -m bot.history inspect --symbols XAUUSDm --timeframes H4,H1,M15,M5

# Export SQLite tables to gzipped CSVs under data/historical/
python -m bot.history export --symbols XAUUSDm --timeframes H4,H1,M15,M5

# Build or view Historical Intelligence setup clusters
python -m bot.history intel --symbols XAUUSDm --build
python -m bot.history intel --symbols XAUUSDm
```

For a quick snapshot download of recent bars directly to `data/historical/`:

```powershell
python -m bot.downloader
```

### Backtester & Experiments

```powershell
# Run the $10 Gold-only baseline backtest
python -m bot.backtest

# Run split evaluation & parameter sensitivity study (writes data/historical/split_evaluation_results.csv)
python -m bot.experiments
```

---

## Running Tests

Run the full unit test suite (does not require a live MT5 connection):

```powershell
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
gold-ai/
├── config.py                  # ModeSettings, SymbolProfile, Config & risk ladder
├── requirements.txt           # Python dependencies
├── .env.example               # Environment configuration template
├── run_dry.bat / run_dry.sh   # Quick-start dry-run launchers
├── bot/
│   ├── main.py                # Main scan, execution, and position-management loop
│   ├── strategy.py            # 5-step SMC/confluence analysis & scoring
│   ├── risk.py                # Position sizing, contract audit & hard risk guards
│   ├── execution.py           # MT5 order submission, SL modification & close
│   ├── mt5_client.py          # MetaTrader 5 wrapper & Gold symbol resolution
│   ├── session.py             # London/NY session & rollover blackout filter
│   ├── news.py                # ForexFactory USD high-impact news filter
│   ├── regime.py              # Market regime / ADX filter
│   ├── structure.py           # Swing structure & liquidity take-profit calculation
│   ├── indicators.py          # ATR, EMA, RSI, ADX helpers
│   ├── journal.py             # SQLite trade journal (data/trades.db)
│   ├── diagnostics.py         # Scan cycle & rejection diagnostics
│   ├── market_data.py         # Candle & tick freshness validation
│   ├── backtest.py            # Deterministic backtester & multi-mode benchmark
│   ├── experiments.py         # Split evaluation & ablation studies
│   ├── history.py             # CLI for historical download, update, inspect, export, intel
│   ├── history_db.py          # SQLite historical candle & intelligence store
│   ├── history_collector.py   # Chunked MT5 historical downloader
│   ├── history_updater.py     # Incremental closed-candle updater
│   ├── history_inspector.py   # Data quality & gap analyzer
│   ├── historical_intelligence.py # Setup cluster scoring & qualification
│   ├── research_pipeline.py   # Research & walk-forward helpers
│   └── downloader.py          # Simple gzipped CSV historical downloader
├── data/
│   └── historical/            # Exported CSVs and evaluation results
└── tests/                     # Unit tests for strategy, risk, journal & modes
```
