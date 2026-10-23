import os
import logging
from dataclasses import dataclass
import pandas as pd
from config import Config
from bot.backtest import Backtester, BacktestResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

def run_split_evaluation(symbols=("XAUUSDm", "GBPJPYm")):
    """
    Evaluates strategy across Train, Validation, and Out-of-Sample Test splits.
    Train: 2026-07-07 to 2026-09-08 (60%)
    Val:   2026-09-08 to 2026-10-01 (20%)
    Test:  2026-10-01 to 2026-10-23 (20% - Out of Sample)
    """
    splits = [
        ("Train (60%)", "2026-07-07", "2026-09-08"),
        ("Validation (20%)", "2026-09-08", "2026-10-01"),
        ("OOS Test (20%)", "2026-10-01", "2026-10-23"),
        ("Full Sample", None, None),
    ]

    bt = Backtester()
    records = []

    for sym in symbols:
        for split_name, start_d, end_d in splits:
            logging.info("Running %s for %s (%s to %s)...", split_name, sym, start_d or "start", end_d or "end")
            res = bt.run(sym, start_date=start_d, end_date=end_d)
            records.append({
                "Symbol": sym,
                "Split": split_name,
                "Trades": res.total_trades,
                "Win Rate (%)": res.win_rate,
                "Net Profit ($)": res.net_profit,
                "Profit Factor": res.profit_factor,
                "Expectancy ($)": res.expectancy,
                "Max DD ($)": res.max_drawdown_dollars,
                "Max DD (%)": res.max_drawdown_pct,
                "Long WR (%)": res.long_win_rate,
                "Short WR (%)": res.short_win_rate,
            })

    df = pd.DataFrame(records)
    print("\n" + "=" * 90)
    print("STRATEGY PERFORMANCE ACROSS TIME SPLITS (TRAIN / VAL / TEST)")
    print("=" * 90)
    print(df.to_string(index=False))
    return df

def run_parameter_sensitivity(symbols=("XAUUSDm", "GBPJPYm")):
    """
    Tests sensitivity of key parameters:
    1. Entry Score Thresholds (55, 60, 65, 70)
    2. Break-Even Trigger R:R (0.6R, 1.0R, 1.2R, None)
    3. Session Filter (Enabled vs Disabled)
    """
    base_cfg = Config()
    records = []

    for sym in symbols:
        # 1. Entry Threshold Sensitivity
        for threshold in [55, 60, 65, 70]:
            cfg = Config(min_score=threshold)
            bt = Backtester(cfg=cfg)
            res = bt.run(sym)
            records.append({
                "Symbol": sym,
                "Parameter": "MIN_SCORE",
                "Value": str(threshold),
                "Trades": res.total_trades,
                "Win Rate (%)": res.win_rate,
                "Net Profit ($)": res.net_profit,
                "PF": res.profit_factor,
                "Expectancy ($)": res.expectancy,
                "Max DD ($)": res.max_drawdown_dollars,
            })

        # 2. Break-Even Sensitivity
        for be_trigger in [0.6, 1.0, 1.2]:
            cfg = Config(break_even_trigger_rr=be_trigger, use_break_even=True)
            bt = Backtester(cfg=cfg)
            res = bt.run(sym)
            records.append({
                "Symbol": sym,
                "Parameter": "BE_TRIGGER_RR",
                "Value": f"{be_trigger}R",
                "Trades": res.total_trades,
                "Win Rate (%)": res.win_rate,
                "Net Profit ($)": res.net_profit,
                "PF": res.profit_factor,
                "Expectancy ($)": res.expectancy,
                "Max DD ($)": res.max_drawdown_dollars,
            })

        # BE Disabled
        cfg_no_be = Config(use_break_even=False)
        bt_no_be = Backtester(cfg=cfg_no_be)
        res_no_be = bt_no_be.run(sym)
        records.append({
            "Symbol": sym,
            "Parameter": "BE_TRIGGER_RR",
            "Value": "DISABLED",
            "Trades": res_no_be.total_trades,
            "Win Rate (%)": res_no_be.win_rate,
            "Net Profit ($)": res_no_be.net_profit,
            "PF": res_no_be.profit_factor,
            "Expectancy ($)": res_no_be.expectancy,
            "Max DD ($)": res_no_be.max_drawdown_dollars,
        })

    df = pd.DataFrame(records)
    print("\n" + "=" * 90)
    print("PARAMETER SENSITIVITY & ABLATION STUDY")
    print("=" * 90)
    print(df.to_string(index=False))
    return df

if __name__ == "__main__":
    split_df = run_split_evaluation()
    split_df.to_csv("data/historical/split_evaluation_results.csv", index=False)
    logging.info("Saved split evaluation results to data/historical/split_evaluation_results.csv")
