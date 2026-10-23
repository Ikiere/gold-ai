import os
import time
from datetime import datetime, timezone
import MetaTrader5 as mt5
import pandas as pd

TIMEFRAMES = {
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
}

class MT5Client:
    def __init__(self, path=None):
        self.path = path or os.getenv("MT5_PATH") or None

    def connect(self, retries=2, retry_delay=2.0):
        kwargs = {}
        login = os.getenv("MT5_LOGIN")
        password = os.getenv("MT5_PASSWORD")
        server = os.getenv("MT5_SERVER")

        if login:
            kwargs["login"] = int(login)
        if password:
            kwargs["password"] = password
        if server:
            kwargs["server"] = server

        for attempt in range(1, retries + 1):
            ok = mt5.initialize(self.path, **kwargs) if self.path else mt5.initialize(**kwargs)
            if ok:
                return

            err = mt5.last_error()
            if attempt < retries:
                mt5.shutdown()
                time.sleep(retry_delay)
                continue

            if isinstance(err, tuple) and err[0] == -6:
                raise RuntimeError(
                    f"MT5 initialize failed: {err}. "
                    "The MT5 terminal is not logged into an active trade account. "
                    "Please log into a Demo account in MetaTrader 5 (File -> Login to Trade Account) "
                    "or set MT5_LOGIN, MT5_PASSWORD, and MT5_SERVER in .env."
                )
            if isinstance(err, tuple) and err[0] == -10005:
                raise RuntimeError(
                    f"MT5 initialize failed: {err} (IPC timeout). "
                    "The MetaTrader 5 desktop application is not running or not responding. "
                    "Please open MetaTrader 5 on your desktop, verify you are logged into your account "
                    "(Exness Trial 81776745), and re-run the bot."
                )
            raise RuntimeError(f"MT5 initialize failed: {err}")

    def shutdown(self):
        mt5.shutdown()

    def resolve_symbol(self, preferred):
        """
        Resolve a user-friendly symbol name (e.g. 'XAUUSD', 'GBPJPY') to the
        broker's actual symbol (e.g. 'XAUUSDm', 'GBPJPYm').
        Returns None if the symbol is not available on this broker.
        """
        symbols = mt5.symbols_get()
        if symbols is None:
            raise RuntimeError(f"Could not read MT5 symbols: {mt5.last_error()}")

        names = [s.name for s in symbols]

        # 1. Exact match
        if preferred in names:
            name = preferred
        else:
            # 2. Search for symbols starting with the preferred name (handles suffixes)
            base = preferred.upper()
            candidates = [n for n in names if n.upper().startswith(base)]

            # 3. Special case: XAUUSD may be listed as "GOLD"
            if not candidates and "XAUUSD" in base:
                candidates = [n for n in names if "GOLD" in n.upper()]

            if not candidates:
                return None

            name = candidates[0]

        if not mt5.symbol_select(name, True):
            return None
        return name

    def candles(self, symbol, timeframe, count=500, max_retries=3):
        tf = TIMEFRAMES[timeframe]
        tf_seconds = {"M5": 300, "M15": 900, "H1": 3600, "H4": 14400}.get(timeframe, 300)

        for attempt in range(1, max_retries + 1):
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
            if rates is None:
                if attempt < max_retries:
                    time.sleep(0.3)
                    continue
                raise RuntimeError(f"copy_rates failed: {mt5.last_error()}")

            df = pd.DataFrame(rates)
            if df.empty:
                if attempt < max_retries:
                    time.sleep(0.3)
                    continue
                raise RuntimeError(f"No candle data for {symbol} {timeframe}")

            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)

            # Broker freshness verification: verify newest candle is not lagging broker server tick
            if attempt < max_retries:
                t = mt5.symbol_info_tick(symbol)
                if t and getattr(t, "time", 0) > 0:
                    tick_dt = pd.to_datetime(t.time, unit="s", utc=True)
                    newest_candle_dt = df["time"].iloc[-1]
                    lag_sec = (tick_dt - newest_candle_dt).total_seconds()
                    # If newest candle is more than 2 bar intervals behind tick, MT5 terminal cache is syncing
                    if lag_sec > (tf_seconds * 2):
                        time.sleep(0.4)
                        continue

            return df

    def tick(self, symbol):
        t = mt5.symbol_info_tick(symbol)
        if t is None:
            raise RuntimeError(f"Could not read tick: {mt5.last_error()}")
        return t

    def account(self):
        info = mt5.account_info()
        if info is None:
            raise RuntimeError(f"Could not read account: {mt5.last_error()}")
        return info

    def positions(self, symbol=None):
        positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        return [] if positions is None else list(positions)
