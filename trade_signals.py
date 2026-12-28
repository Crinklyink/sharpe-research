"""
Fast Standalone CLI Order Ticket & Portfolio Position Sizer (GPU-Accelerated).

Usage:
    python trade_signals.py                                    # Default $10,000, Buy>=2.0 / Hold>=1.5
    python trade_signals.py --capital 25000 --sharpe-limit 2.0 --hold-limit 1.5 --stop-pct 0.15
    python trade_signals.py --capital 50000 --sharpe-limit 2.5 --hold-limit 1.9 --top-n 10
    python trade_signals.py --refresh-api                      # Pull today's bars from Massive API first
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from accelerator import detect_accelerator
from backtest_engine import DEFAULT_ANNUAL_RF, TRADING_DAYS, compute_signal_library
from data_client import MassiveDataClient, build_eligibility_mask
from sharpe_optimizer import (
    BHSConfig,
    build_extended_signal_bank,
    generate_live_buy_hold_sell_board,
    run_bhs_strategy,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Actionable BUY / HOLD / SELL Order Ticket & Share Sizer")
    p.add_argument("--capital", type=float, default=10_000.0, help="Total portfolio value ($)")
    p.add_argument("--sharpe-limit", type=float, default=2.0, help="Minimum 12m-1m Sharpe to BUY (e.g. 1.0, 2.0, 2.5, 3.0)")
    p.add_argument("--hold-limit", type=float, default=1.5, help="Minimum Sharpe floor to HOLD before SELL")
    p.add_argument("--top-n", type=int, default=5, help="Target number of active positions")
    p.add_argument("--hold-buffer", type=int, default=7, help="Rank buffer to avoid premature churn")
    p.add_argument("--vol-target", type=float, default=0.20, help="Downside semi-vol target (e.g. 0.20; 0 to disable)")
    p.add_argument("--stop-pct", type=float, default=0.15, help="Reference trailing stop-loss percentage (default 15%)")
    p.add_argument("--max-pos-weight", type=float, default=0.30, help="Max weight cap per single stock")
    p.add_argument("--refresh-api", action="store_true", help="Pull latest trading days from Massive API first")
    p.add_argument("--out-csv", type=str, default="reports/today_order_ticket.csv", help="Path to export order ticket CSV")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    acc = detect_accelerator()
    print("=" * 94)
    print("  LIVE SHARPE-LIMIT BUY / HOLD / SELL ORDER TICKET & POSITION SIZER")
    print(f"  Compute Backend: {acc.summary}")
    print("=" * 94)

    client = MassiveDataClient()
    closes, volumes, audit = client.load_market_data(refresh_api=args.refresh_api)
    rets = closes.pct_change(fill_method=None)
    vol_60 = rets.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS)
    clean_mask = build_eligibility_mask(closes, volumes, rets, exclude_etfs=False)
    signals = compute_signal_library(closes, rets)
    bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, clean_mask)

    cfg = BHSConfig(
        name=f"Live_Limit_{args.sharpe_limit:.1f}",
        tier_label=f">= {args.sharpe_limit:.1f}",
        objective="Max Sharpe",
        gate_signal="SkipSharpe_12m1m",
        ranker="Sharpe2_x_Ret12",
        buy_sharpe_min=args.sharpe_limit,
        hold_sharpe_min=args.hold_limit,
        rebalance_days=21,
        top_n=args.top_n,
        hold_rank_buffer=args.hold_buffer,
        weighting="InvVol",
        max_pos_weight=args.max_pos_weight,
        vol_target=args.vol_target,
        vol_mode="downside",
        n_tranches=4,
        initial_capital=args.capital,
    )
    res = run_bhs_strategy(closes, rets, vol_60, bank, lr12, lr6, clean_mask, cfg, align_start_date=closes.index[252 + 16])

    board = generate_live_buy_hold_sell_board(
        closes, vol_60, bank, lr12, clean_mask, res,
        buy_limit=args.sharpe_limit, hold_limit=args.hold_limit,
        top_n=args.top_n, hold_rank_buffer=args.hold_buffer,
        trailing_stop_pct=args.stop_pct,
    )

    # Compute current portfolio Downside Semi-Vol exposure scaling factor!
    recent_20 = res.daily_returns.tail(20).values
    down_rv = float(np.sqrt(np.mean(np.minimum(recent_20, 0.0) ** 2) * 2.0 * TRADING_DAYS))
    vol_scale = min(1.0, args.vol_target / down_rv) if (args.vol_target > 0 and down_rv > 1e-6) else 1.0

    # Size BUY and HOLD positions using Inverse-Vol weighting capped at max_pos_weight * vol_scale
    active_mask = board["Action"].isin(["STRONG BUY", "BUY", "HOLD (CORE)", "HOLD"])
    active = board[active_mask].copy()

    board["Target_Weight"] = 0.0
    board["Target_Dollars"] = 0.0
    board["Est_Shares"] = 0

    if not active.empty:
        vols = active["Ann_Vol_60d"].fillna(0.35).clip(0.12, 1.50).values
        iv = (1.0 / vols) / np.sum(1.0 / vols)
        gross_cap = min(1.0, len(active) * args.max_pos_weight)
        w = np.minimum(iv * gross_cap, args.max_pos_weight) * vol_scale
        board.loc[active.index, "Target_Weight"] = np.round(w, 4)
        dollars = w * args.capital
        board.loc[active.index, "Target_Dollars"] = np.round(dollars, 2)
        prices = active["Price"].replace(0, np.nan).values
        board.loc[active.index, "Est_Shares"] = np.floor(np.nan_to_num(dollars / prices, nan=0.0)).astype(int)

    total_invested = float(board["Target_Dollars"].sum())
    cash_reserve = max(0.0, args.capital - total_invested)
    as_of = closes.index[-1].strftime("%Y-%m-%d")

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.to_csv(out_path, index=False)

    print(f"  As-Of Date:          {as_of}   |   Portfolio Capital: ${args.capital:,.2f}")
    print(f"  Sharpe Rules:        BUY >= {args.sharpe_limit:.2f}  |  HOLD >= {args.hold_limit:.2f} (Top {args.hold_buffer})  |  SELL otherwise")
    print(f"  Downside Vol Check:  20d Downside Semi-Vol = {down_rv:.1%}  ->  Equity Scale = {vol_scale:.1%}")
    print(f"  Target Allocation:   Stocks ${total_invested:,.2f} ({total_invested/args.capital:.1%})  |  T-Bill Cash (SGOV/BIL) ${cash_reserve:,.2f} ({cash_reserve/args.capital:.1%})")
    print("-" * 94)

    disp = board.head(16)[
        ["Action", "Ticker", "Price", "Target_Weight", "Target_Dollars", "Est_Shares", "Stop_Price_15pct", "Sharpe_12m1m", "Return_12m1m", "Signal_Reason"]
    ].copy()
    disp["Target_Weight"] = disp["Target_Weight"].map(lambda x: f"{x:.1%}" if x > 0 else "-")
    disp["Target_Dollars"] = disp["Target_Dollars"].map(lambda x: f"${x:,.0f}" if x > 0 else "-")
    disp["Return_12m1m"] = disp["Return_12m1m"].map(lambda x: f"{x:+.0%}" if pd.notna(x) else "-")
    print(disp.to_string(index=False))
    print("-" * 94)
    print(f"Saved order ticket CSV -> {out_path}")


if __name__ == "__main__":
    main()
