import os
import time
from datetime import datetime, timezone
import MetaTrader5 as mt5
import pandas as pd

TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
}

import logging
import threading

logger = logging.getLogger(__name__)

class MT5ConnectionError(RuntimeError):
    """Raised when an MT5 IPC or terminal connection error occurs."""
    pass

def is_ipc_error(err) -> bool:
    """Detects whether an error tuple, exception, or string represents an MT5 IPC failure."""
    if err is None:
        return False
    if isinstance(err, tuple) and len(err) > 0:
        if err[0] in (-10004, -10005, -10001, -10002):
            return True
    err_str = str(err).lower()
    ipc_markers = ["-10004", "-10005", "-10001", "-10002", "no ipc connection", "ipc timeout", "ipc connection", "ipc failure", "no ipc"]
    return any(marker in err_str for marker in ipc_markers)

class MT5Client:
    _lock = threading.RLock()
    _is_connected = False
    _connection_count = 0

    def __init__(self, path=None):
        self.path = path or os.getenv("MT5_PATH") or None

    def is_connected(self) -> bool:
        with self._lock:
            if not self._is_connected:
                return False
            try:
                term = mt5.terminal_info()
                connected = bool(term and getattr(term, "connected", False))
                if not connected:
                    self._is_connected = False
                return connected
            except Exception:
                self._is_connected = False
                return False

    def is_ipc_error(self, err) -> bool:
        return is_ipc_error(err)

    def connect(self, retries=3, retry_delay=1.0, backoff_factor=2.0):
        with self._lock:
            if self._is_connected:
                term = mt5.terminal_info()
                if term and getattr(term, "connected", False):
                    self._connection_count += 1
                    return
                # Reset stale state
                self._is_connected = False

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

            delay = retry_delay
            for attempt in range(1, retries + 1):
                try:
                    ok = mt5.initialize(self.path, **kwargs) if self.path else mt5.initialize(**kwargs)
                except Exception:
                    ok = False

                if ok:
                    self._is_connected = True
                    self._connection_count += 1
                    logger.info("MT5 initialized successfully (connection ref count: %d)", self._connection_count)
                    return

                err = mt5.last_error()
                logger.warning("MT5 initialize attempt %d/%d failed: %s", attempt, retries, err)
                if attempt < retries:
                    try:
                        mt5.shutdown()
                    except Exception:
                        pass
                    time.sleep(delay)
                    delay *= backoff_factor
                    continue

                if isinstance(err, tuple) and err[0] == -6:
                    raise RuntimeError(
                        f"MT5 initialize failed: {err}. "
                        "The MT5 terminal is not logged into an active trade account. "
                        "Please log into a Demo account in MetaTrader 5 (File -> Login to Trade Account) "
                        "or set MT5_LOGIN, MT5_PASSWORD, and MT5_SERVER in .env."
                    )
                if isinstance(err, tuple) and err[0] == -10005:
                    raise MT5ConnectionError(
                        f"MT5 initialize failed: {err} (IPC timeout). "
                        "The MetaTrader 5 desktop application is not running or not responding. "
                        "Please open MetaTrader 5 on your desktop, verify you are logged into your account "
                        "(Exness Trial 81776745), and re-run the bot."
                    )
                if is_ipc_error(err):
                    raise MT5ConnectionError(f"MT5 initialize failed due to IPC error: {err}")
                raise RuntimeError(f"MT5 initialize failed: {err}")

    def reconnect(self, max_retries=3, base_delay=1.0, backoff_factor=2.0) -> bool:
        """
        Controlled reconnection with bounded retries and exponential backoff.
        Cleans up existing state before reconnecting.
        """
        with self._lock:
            logger.info("Initiating MT5 terminal reconnection (max_retries=%d)...", max_retries)
            try:
                mt5.shutdown()
            except Exception as e:
                logger.warning("Error during pre-reconnect shutdown: %s", e)
            self._is_connected = False
            self._connection_count = 0

            delay = base_delay
            for attempt in range(1, max_retries + 1):
                try:
                    self.connect(retries=1, retry_delay=0.1)
                    if self._is_connected:
                        logger.info("MT5 reconnection succeeded on attempt %d", attempt)
                        return True
                except Exception as e:
                    logger.warning("MT5 reconnect attempt %d/%d failed: %s", attempt, max_retries, e)

                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= backoff_factor

            logger.error("MT5 reconnection failed after %d attempts.", max_retries)
            return False

    def shutdown(self, force=False):
        with self._lock:
            if force:
                logger.info("Forced MT5 shutdown.")
                self._connection_count = 0
                self._is_connected = False
                mt5.shutdown()
                return

            if self._connection_count > 1:
                self._connection_count -= 1
                logger.debug("MT5 connection released (remaining references: %d)", self._connection_count)
                return

            self._connection_count = 0
            self._is_connected = False
            logger.info("Shutting down MT5 terminal connection.")
            mt5.shutdown()

    def resolve_symbol(self, preferred):
        """
        Resolve a user-friendly Gold symbol name (e.g. 'XAUUSD') to the
        broker's actual symbol (e.g. 'XAUUSDm').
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
        tf_seconds = {"M1": 60, "M5": 300, "M15": 900, "H1": 3600, "H4": 14400}.get(timeframe, 300)

        for attempt in range(1, max_retries + 1):
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
            if rates is None:
                err = mt5.last_error()
                if is_ipc_error(err):
                    with self._lock:
                        self._is_connected = False
                    raise MT5ConnectionError(f"copy_rates failed: {err}")
                if attempt < max_retries:
                    time.sleep(0.3)
                    continue
                raise RuntimeError(f"copy_rates failed: {err}")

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
            err = mt5.last_error()
            if is_ipc_error(err):
                with self._lock:
                    self._is_connected = False
                raise MT5ConnectionError(f"Could not read tick: {err}")
            raise RuntimeError(f"Could not read tick: {err}")
        return t

    def account(self):
        info = mt5.account_info()
        if info is None:
            err = mt5.last_error()
            if is_ipc_error(err):
                with self._lock:
                    self._is_connected = False
                raise MT5ConnectionError(f"Could not read account: {err}")
            raise RuntimeError(f"Could not read account: {err}")
        return info

    def positions(self, symbol=None):
        positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        return [] if positions is None else list(positions)
