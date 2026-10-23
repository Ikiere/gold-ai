# Exness Small Account Multi-Symbol Trading Bot (XAUUSD & GBPJPY)

A safety-first algorithmic trading bot engineered for MetaTrader 5, tuned for small accounts ($10 Exness Standard account) trading Gold (**XAUUSD**) and Forex (**GBPJPY**).

## Features

- **Multi-Symbol Engine**: Scans both `XAUUSD` and `GBPJPY`, dynamically selecting the highest-scoring setup or falling back to GBPJPY when gold is unavailable or markets are closed.
- **Micro-Account Risk Protection ($10 Account)**:
  - Fixed 0.01 lot execution.
  - Maximum risk strictly capped at **$1.80** per trade (18% of account).
  - Stop Loss bounded per symbol: XAUUSD (1.20 - 1.80 pts), GBPJPY (0.15 - 0.28 pts / 15-28 pips).
  - **Consecutive Loss Circuit Breaker**: Halts trading for 4 hours if 2 consecutive losses occur in a day.
  - **Daily loss lock**: Halts trading if daily drawdown reaches $3.00.
  - **Spread filter**: Blocks entries during high-spread periods.
- **Session & Rollover Blackout Filter**:
  - Confines trading to liquid London & New York hours (`07:00-19:00 UTC`).
  - Automatically pauses during Exness daily rollover (`20:55-23:05 UTC`) when spreads spike.
- **Economic News Blackout Filter**:
  - Automatically fetches ForexFactory high-impact calendar events for USD, GBP, and JPY.
  - Blocks trade execution 15 minutes before and after high-impact news releases.
- **Automated Trade & Position Management**:
  - **Naked Position Protection**: Guaranteed emergency close if broker rejects post-fill stops.
  - **Auto Break-Even**: Shifts SL into profit (+0.10 pts for Gold, +2 pips for GBPJPY) at +0.6R milestone.
  - **Dynamic Trailing Stop**: Trails behind M5 EMA20 / ATR swing levels once profit surpasses 1.0R.
  - **Stale Trade Expiry**: Automatically closes stagnant trades open for > 90 minutes.
- **Smart Money Concepts & Strategy Confluence**:
  - **HTF Trend Veto**: Blocks counter-trend trades against strong H4 trends.
  - **Fair Value Gaps (FVG)**: Awards +15 confluence points when price tests active 3-candle imbalances.
  - **Liquidity Sweeps & MSS**: Detects false-breakout sweeps and Market Structure Shifts.
  - **Tick Volume Confirmation**: Confirms setups with volume surges > 1.2x 20-period moving average.
- **Full Transparency & Step-by-Step Thinking**:
  - Logs the complete 5-step institutional reasoning for every scan cycle on every pair.
- **SQLite Trade Journal**:
  - Automatically records trade entries, exits, hold duration, and net P/L into `data/trades.db`.

## Important

This is **not a proven profitable strategy**. The strategy rules are a research starting point. Do not put real money behind it until it has been backtested, walk-forward tested and demo traded.

## Windows setup

1. Install MetaTrader 5 from your broker and log into a demo account.
2. Open Market Watch and make sure gold/XAUUSD is visible.
3. Install Python 3.11+.
4. Open PowerShell in this project folder.
5. Create an environment:

   `python -m venv .venv`

6. Activate it:

   `.venv\Scripts\Activate.ps1`

7. Install packages:

   `pip install -r requirements.txt`

8. Copy `.env.example` to `.env`.
9. Fill in `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER` if your terminal requires them. `MT5_PATH` can be left blank when the Python package can find your installed terminal.
10. Keep:

   `DRY_RUN=true`

11. Start the bot:

   `python -m bot.main`

## First test

The terminal should print something like:

`Connected. Gold symbol: XAUUSD`

and then repeatedly print:

`SIGNAL=WAIT ...`

or a BUY/SELL candidate with score, entry, SL and TP.

## Before live trading

The next development stage should add:

- historical-data downloader
- deterministic backtester
- spread/slippage model
- daily loss lock
- session/news filters
- trade journal database
- walk-forward validation
- machine-learning feature dataset
- ML probability filter
- demo-trading report
- proper broker-specific filling mode and order validation

Only after those steps should live execution be considered.
