import sys
import os
import argparse
import logging

from bot.history_db import HistoryDB
from bot.history_collector import HistoryCollector
from bot.history_updater import HistoryUpdater
from bot.history_inspector import HistoryInspector

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("bot.history")

def cmd_download(args):
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    timeframes = [tf.strip() for tf in args.timeframes.split(",") if tf.strip()]
    years = int(args.years)

    logger.info("Initializing Historical Data Collection...")
    logger.info("Target Symbols: %s | Timeframes: %s | Target Years: %d", symbols, timeframes, years)

    db = HistoryDB(args.db_path)
    collector = HistoryCollector(db=db)

    def on_progress(sym, tf, chunk_idx, total_chunks, inserted):
        pct = (chunk_idx / total_chunks) * 100.0
        if chunk_idx % 5 == 0 or chunk_idx == total_chunks:
            logger.info("Progress [%s %s]: Chunk %d/%d (%.1f%%) | %d candles stored", sym, tf, chunk_idx, total_chunks, pct, inserted)

    summary = collector.collect(symbols=symbols, timeframes=timeframes, years=years, progress_callback=on_progress)

    print("\n" + "=" * 80)
    print("HISTORICAL DOWNLOAD COMPLETE — SUMMARY")
    print("=" * 80)
    for key, stats in summary.items():
        print(f"[{key}] Status: {stats.get('status')} | Coverage: {stats.get('coverage')}")
        print(f"       Range: {stats.get('actual_earliest')} to {stats.get('actual_latest')}")
        print(f"       Inserted: {stats.get('candles_inserted'):,} | Total in DB: {stats.get('total_in_db'):,}")
        if stats.get("errors"):
            print(f"       Errors: {len(stats['errors'])} chunk warnings logged.")
    print("=" * 80 + "\n")

def cmd_update(args):
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    timeframes = [tf.strip() for tf in args.timeframes.split(",") if tf.strip()]

    logger.info("Running Incremental Update for %s across %s...", symbols, timeframes)
    db = HistoryDB(args.db_path)
    updater = HistoryUpdater(db=db)
    summary = updater.update(symbols=symbols, timeframes=timeframes)

    print("\n" + "=" * 80)
    print("INCREMENTAL UPDATE COMPLETE — SUMMARY")
    print("=" * 80)
    for key, stats in summary.items():
        print(f"[{key}] Status: {stats.get('status')}")
        print(f"       Inserted: {stats.get('inserted', 0):,} new bars | Updated: {stats.get('updated', 0):,} verified")
        print(f"       Latest Stored Candle: {stats.get('latest_candle')}")
    print("=" * 80 + "\n")

def cmd_inspect(args):
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    timeframes = [tf.strip() for tf in args.timeframes.split(",") if tf.strip()]

    logger.info("Running Data-Quality & Coverage Audit on %s...", args.db_path)
    db = HistoryDB(args.db_path)
    inspector = HistoryInspector(db=db)
    reports = inspector.inspect(symbols=symbols, timeframes=timeframes)

    md_report = inspector.generate_markdown_report(reports)
    print("\n" + md_report + "\n")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(md_report)
        logger.info("Saved inspection report to %s", args.output)

def cmd_export(args):
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    timeframes = [tf.strip() for tf in args.timeframes.split(",") if tf.strip()]
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    db = HistoryDB(args.db_path)
    logger.info("Exporting SQLite candles to compressed CSVs in %s...", out_dir)

    for sym in symbols:
        for tf in timeframes:
            df = db.load_candles(sym, tf)
            clean_sym = sym.replace(".", "_")
            out_file = os.path.join(out_dir, f"{clean_sym}_{tf}.csv.gz")
            df.to_csv(out_file, index=False, compression="gzip")
            logger.info("Exported %s %s: %d bars to %s", sym, tf, len(df), out_file)

def cmd_intel(args):
    from bot.historical_intelligence import HistoricalIntelligence
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    db_path = args.db_path
    intel = HistoricalIntelligence(db_path=db_path)

    if args.build:
        logger.info("Building Historical Intelligence clusters from %s...", db_path)
        stats = intel.build_intelligence_index(symbols=symbols, sample_limit=args.sample_limit)
        print("\n" + "=" * 80)
        print("HISTORICAL INTELLIGENCE INDEX BUILT")
        print("=" * 80)
        print(f"Outcomes Stored: {stats.get('outcomes_stored', 0):,}")
        print(f"Clusters Precomputed: {stats.get('clusters_precomputed', 0):,}")
        print("=" * 80 + "\n")
    else:
        clusters = intel.db.load_all_setup_intelligence()
        print("\n" + "=" * 80)
        print(f"HISTORICAL INTELLIGENCE REPORT ({len(clusters)} clusters precomputed)")
        print("=" * 80)
        print(f"{'Symbol':<10} {'Dir':<5} {'Tier':<12} {'Key':<32} {'N':<6} {'WR%':<6} {'PF':<6} {'Exp($)':<8}")
        print("-" * 80)
        for c in clusters[:25]:
            print(f"{c['symbol']:<10} {c['direction']:<5} {c['tier']:<12} {c['feature_key'][:30]:<32} {c['sample_size']:<6} {c['win_rate']:<6.1f} {c['profit_factor']:<6.2f} ${c['expectancy_dollars']:<8.2f}")
        if len(clusters) > 25:
            print(f"... and {len(clusters) - 25} more clusters.")
        print("=" * 80 + "\n")

def main():
    parser = argparse.ArgumentParser(description="MT5 Historical Market-Data Engine CLI")
    subparsers = parser.add_subparsers(dest="command", help="Action to execute")

    # Download
    p_dl = subparsers.add_parser("download", help="Download historical data chunk-by-chunk from MT5")
    p_dl.add_argument("--symbols", default="XAUUSDm", help="Comma-separated symbols (Gold only)")
    p_dl.add_argument("--timeframes", default="H4,H1,M15,M5", help="Comma-separated timeframes")
    p_dl.add_argument("--years", default=10, type=int, help="Target historical years (default: 10)")
    p_dl.add_argument("--db-path", default="data/history.db", help="Path to SQLite database")

    # Update
    p_up = subparsers.add_parser("update", help="Incrementally update database with latest closed candles")
    p_up.add_argument("--symbols", default="XAUUSDm", help="Comma-separated symbols (Gold only)")
    p_up.add_argument("--timeframes", default="H4,H1,M15,M5", help="Comma-separated timeframes")
    p_up.add_argument("--db-path", default="data/history.db", help="Path to SQLite database")

    # Inspect
    p_in = subparsers.add_parser("inspect", help="Inspect historical data quality, duplicates, and gaps")
    p_in.add_argument("--symbols", default="XAUUSDm", help="Comma-separated symbols (Gold only)")
    p_in.add_argument("--timeframes", default="H4,H1,M15,M5", help="Comma-separated timeframes")
    p_in.add_argument("--db-path", default="data/history.db", help="Path to SQLite database")
    p_in.add_argument("--output", default="data/data_quality_report.md", help="Path to save markdown report")

    # Export
    p_ex = subparsers.add_parser("export", help="Export SQLite tables to compressed CSVs")
    p_ex.add_argument("--symbols", default="XAUUSDm", help="Comma-separated symbols (Gold only)")
    p_ex.add_argument("--timeframes", default="H4,H1,M15,M5", help="Comma-separated timeframes")
    p_ex.add_argument("--db-path", default="data/history.db", help="Path to SQLite database")
    p_ex.add_argument("--out-dir", default="data/historical", help="Output directory")

    # Intel
    p_it = subparsers.add_parser("intel", help="Build or view Historical Intelligence setup clusters")
    p_it.add_argument("--symbols", default="XAUUSDm", help="Comma-separated symbols (Gold only)")
    p_it.add_argument("--db-path", default="data/history.db", help="Path to SQLite database")
    p_it.add_argument("--build", action="store_true", help="Simulate and precompute intelligence index")
    p_it.add_argument("--sample-limit", type=int, default=None, help="Limit trades for fast testing")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "download":
        cmd_download(args)
    elif args.command == "update":
        cmd_update(args)
    elif args.command == "inspect":
        cmd_inspect(args)
    elif args.command == "export":
        cmd_export(args)
    elif args.command == "intel":
        cmd_intel(args)

if __name__ == "__main__":
    main()
