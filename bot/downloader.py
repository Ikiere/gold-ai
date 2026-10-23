import os
import logging
import pandas as pd
from datetime import datetime, timezone
import MetaTrader5 as mt5
from bot.mt5_client import MT5Client

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

def download_historical_data(symbols=("XAUUSDm", "GBPJPYm"), count=5000, output_dir="data/historical"):
    os.makedirs(output_dir, exist_ok=True)
    client = MT5Client()
    client.connect()

    timeframes = ["M5", "M15", "H1", "H4"]

    try:
        for sym in symbols:
            resolved = client.resolve_symbol(sym)
            if not resolved:
                logging.warning("Could not resolve symbol %s", sym)
                continue

            for tf in timeframes:
                logging.info("Downloading %s %s (%d bars)...", resolved, tf, count)
                try:
                    df = client.candles(resolved, tf, count=count)
                    if df is not None and not df.empty:
                        clean_sym = resolved.replace(".", "_")
                        file_path = os.path.join(output_dir, f"{clean_sym}_{tf}.csv.gz")
                        df.to_csv(file_path, index=False, compression="gzip")
                        logging.info("Saved %d rows to %s (Range: %s to %s)", len(df), file_path, df["time"].iloc[0], df["time"].iloc[-1])
                except Exception as e:
                    logging.error("Failed to download %s %s: %s", resolved, tf, e)
    finally:
        client.shutdown()

if __name__ == "__main__":
    download_historical_data()
