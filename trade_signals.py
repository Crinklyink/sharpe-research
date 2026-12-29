"""
Fast Standalone CLI Order Ticket & Portfolio Position Sizer (v9.0 High-Calmar 5.0+ & 11-Kernel GPU Suite).

Usage:
    python trade_signals.py --ensemble turbo6-shield --capital 25000                  # v9.0 Cash: 1.98 Sh, +57.0% CAGR, 4.86 Cal, -11.7% DD!
    python trade_signals.py --ensemble turbo6-shield --capital 25000 --leverage 1.66  # v9.0 Margin: +97.6% CAGR, 1.94 Sh, 5.05 Cal, -19.3% DD!
    python trade_signals.py --ensemble turbo4-shield --capital 25000                  # v9.0 Cash: +65.3% CAGR, 1.93 Sh, 4.97 Cal, -13.2% DD!
    python trade_signals.py --ensemble turbo4-shield --capital 25000 --leverage 1.48  # v9.0 Margin: +99.7% CAGR, 1.91 Sh, 5.06 Cal, -19.7% DD!
    python trade_signals.py --ensemble drp --capital 25000                            # ZERO-OPT DUAL (0 fitted wts, 1.92 Sh, -11.1% DD!)
    python trade_signals.py --ensemble crash-shield --capital 25000                   # CRASH-SHIELD v8.0 (5d Asym Brake, -10.4% DD!)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from accelerator import detect_accelerator
from backtest_engine import DEFAULT_ANNUAL_RF, TRADING_DAYS, compute_signal_library
from data_client import MassiveDataClient, build_eligibility_mask
from ensemble_engine import (
    DYNAMIC_ENSEMBLE_SPECS,
    MACRO_TREND_ETFS,
    PRODUCTION_ENSEMBLE_SPECS,
    SAFE_HAVEN_ETFS,
    build_live_ensemble_order_ticket,
    get_six_distinct_sleeves,
    run_dynamic_downside_risk_parity,
    run_macro_etf_trend_sleeve,
)
from sharpe_optimizer import (
    BHSConfig,
    build_extended_signal_bank,
    generate_live_buy_hold_sell_board,
    run_bhs_strategy,
)


ENSEMBLE_ALIAS_MAP = {
    "drp": "ZERO-OPT DUAL v7.0 (7+SafeHaven 1.92 Sh!)",
    "dual": "ZERO-OPT DUAL v7.0 (7+SafeHaven 1.92 Sh!)",
    "adapt": "ZERO-OPT DUAL v7.0 (7+SafeHaven 1.92 Sh!)",
    "crash-shield": "ZERO-OPT CRASH-SHIELD v8.0 (5d Asym Brake -10.4% DD)",
    "drp8": "ZERO-OPT DUAL v7.0 (8-Sleeve -10% DD Shield)",
    "adapt8": "ZERO-OPT DUAL v7.0 (8-Sleeve -10% DD Shield)",
    "apex-drp": "APEX-DUAL v7.0 DYNAMIC SUPER-ENSEMBLE (Balanced)",
    "apex-dual": "APEX-DUAL v7.0 DYNAMIC SUPER-ENSEMBLE (Balanced)",
    "turbo-drp": "TURBO-DUAL v7.0 DYNAMIC GROWTH (High-Return)",
    "turbo-dual": "TURBO-DUAL v7.0 DYNAMIC GROWTH (High-Return)",
    "turbo6-shield": "TURBO-6 SHIELD v9.0 (S1-5+S7 VT18%, 1.98 Sh / 4.86 Cal!)",
    "turbo6": "TURBO-6 SHIELD v9.0 (S1-5+S7 VT18%, 1.98 Sh / 4.86 Cal!)",
    "turbo4-shield": "TURBO-4 SHIELD v9.0 (S1-3+S7 VT20%, 1.93 Sh / 4.97 Cal!)",
    "turbo4": "TURBO-4 SHIELD v9.0 (S1-3+S7 VT20%, 1.93 Sh / 4.97 Cal!)",
    "turbo3": "TURBO-3 EQUAL-VAR v7.0 (0-Opt Max-Return 1.0x)",
    "v6-drp": "v6.0 ZERO-OPT ADAPTIVE (Baseline 1.85 Sh)",
    "v5-drp": "v5.0 ZERO-OPT DYN-DRP (Baseline 1.69 Sh)",
    "apex": "APEX SUPER-ENSEMBLE (Balanced Static AC)",
    "turbo": "TURBO MAX-RETURN ENSEMBLE (1.0x Unlevered AC)",
    "fortress": "FORTRESS ALL-WEATHER ENSEMBLE (Low Drawdown)",
    "equal": "EQUAL-WEIGHT 8-SLEEVE ENSEMBLE (Zero Weight Opt)",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Actionable BUY / HOLD / SELL Order Ticket & Share Sizer")
    p.add_argument("--ensemble", type=str, choices=list(ENSEMBLE_ALIAS_MAP.keys()), default=None,
                   help="Run v5.0 Multi-Asset GPU Super-Ensemble ticket (drp | drp8 | apex-drp | turbo-drp | apex | turbo | fortress | equal)")
    p.add_argument("--capital", type=float, default=10_000.0, help="Total portfolio value ($)")
    p.add_argument("--leverage", type=float, default=1.0, help="Portfolio gross leverage multiplier (1.0=Cash Account, e.g. 1.25/1.50 margin)")
    p.add_argument("--sharpe-limit", type=float, default=2.0, help="Single-tier mode: Minimum 12m-1m Sharpe to BUY (e.g. 1.0, 2.0, 2.5, 3.0)")
    p.add_argument("--hold-limit", type=float, default=1.5, help="Single-tier mode: Minimum Sharpe floor to HOLD before SELL")
    p.add_argument("--top-n", type=int, default=5, help="Single-tier mode: Target number of active positions")
    p.add_argument("--hold-buffer", type=int, default=7, help="Single-tier mode: Rank buffer to avoid premature churn")
    p.add_argument("--vol-target", type=float, default=0.20, help="Single-tier mode: Downside semi-vol target (e.g. 0.20; 0 to disable)")
    p.add_argument("--stop-pct", type=float, default=0.15, help="Reference trailing stop-loss percentage (default 15%)")
    p.add_argument("--max-pos-weight", type=float, default=0.30, help="Single-tier mode: Max weight cap per single stock")
    p.add_argument("--refresh-api", action="store_true", help="Pull latest trading days from Massive API first")
    p.add_argument("--out-csv", type=str, default="reports/today_order_ticket.csv", help="Path to export order ticket CSV")
    return p.parse_args()


def _run_ensemble_ticket(
    args: argparse.Namespace,
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    vol_60: pd.DataFrame,
    bank: dict[str, pd.DataFrame],
    lr12: pd.DataFrame,
    lr6: pd.DataFrame,
    clean_mask: pd.DataFrame,
) -> None:
    full_name = ENSEMBLE_ALIAS_MAP[args.ensemble]
    sleeve_cfgs = get_six_distinct_sleeves(initial_capital=args.capital, annual_rf=DEFAULT_ANNUAL_RF)
    align_dt = closes.index[252 + 31]

    s7 = run_macro_etf_trend_sleeve(
        closes, rets, "S7_SafeHaven_Crisis_21d", "0-Equity Crisis Alpha",
        SAFE_HAVEN_ETFS, top_n=2, max_w=0.55, min_sh=0.80, min_mom=0.03,
        initial_capital=args.capital, annual_rf=DEFAULT_ANNUAL_RF, align_start_date=align_dt,
    )
    s8 = run_macro_etf_trend_sleeve(
        closes, rets, "S8_Macro_ETF_Trend_21d", "Multi-Asset Macro ETF Trend",
        MACRO_TREND_ETFS, top_n=3, max_w=0.45, min_sh=0.80, min_mom=0.04,
        initial_capital=args.capital, annual_rf=DEFAULT_ANNUAL_RF, align_start_date=align_dt,
    )
    etf_sleeves = {s7.name: s7, s8.name: s8}
    all_names = [c.name for c in sleeve_cfgs] + [s7.name, s8.name]

    sleeve_results = {
        cfg.name: run_bhs_strategy(closes, rets, vol_60, bank, lr12, lr6, clean_mask, cfg, align_start_date=align_dt)
        for cfg in sleeve_cfgs
    }

    if full_name in DYNAMIC_ENSEMBLE_SPECS:
        desc, lb, pwr, reb_d, priors_list, s_win, s_pow, db, p_vt, r_mode, dual_s = DYNAMIC_ENSEMBLE_SPECS[full_name]
        ret_df = pd.DataFrame({**{c.name: sleeve_results[c.name].daily_returns for c in sleeve_cfgs}, s7.name: s7.daily_returns, s8.name: s8.daily_returns})[all_names].dropna()
        cash_df = pd.DataFrame({**{c.name: sleeve_results[c.name].cash_weight for c in sleeve_cfgs}, s7.name: s7.cash_weight, s8.name: s8.cash_weight})[all_names].reindex(ret_df.index).ffill().fillna(0.0)
        priors_arr = np.array(priors_list, dtype=np.float64)
        priors_arr = priors_arr / priors_arr.sum()
        _sr, _cw, w_hist = run_dynamic_downside_risk_parity(
            ret_df, cash_df, lookback=lb, power=pwr, rebal_days=reb_d, base_priors=priors_arr,
            sortino_window=s_win, sortino_power=s_pow, deadband=db, port_vol_target=p_vt,
            risk_mode=r_mode, dual_sortino=dual_s,
            brake_check_days=5 if "CRASH-SHIELD" in full_name else 0,
        )
        live_w = w_hist.iloc[-1].values
        w_dict = {all_names[j]: float(live_w[j]) for j in range(len(all_names))}
        live_mix = ", ".join(f"{all_names[j].split('_')[0]}:{live_w[j]:.0%}" for j in range(len(all_names)) if live_w[j] >= 0.03)
        cash_brake = max(0.0, 1.0 - float(live_w.sum()))
        if cash_brake >= 0.02:
            live_mix += f", T-BillBrake:{cash_brake:.0%}"
        desc = f"{desc}\n  Live Adaptive Weights:{' '}{live_mix}"
    else:
        desc, w_list = PRODUCTION_ENSEMBLE_SPECS[full_name]
        w_dict = {all_names[j]: float(w_list[j]) for j in range(len(all_names))}

    eff_capital = args.capital * args.leverage
    ticket = build_live_ensemble_order_ticket(
        closes, rets, vol_60, bank, lr12, lr6, clean_mask,
        sleeve_cfgs, sleeve_results, ensemble_weights=w_dict,
        capital=eff_capital, stop_pct=args.stop_pct, etf_sleeves=etf_sleeves,
    )
    if args.leverage != 1.0 and not ticket.empty:
        ticket["Target_Weight"] = np.round(ticket["Target_Weight"] * args.leverage, 4)

    total_invested = float(ticket["Target_Dollars"].sum()) if not ticket.empty else 0.0
    net_cash = args.capital - total_invested
    as_of = closes.index[-1].strftime("%Y-%m-%d")

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ticket.to_csv(out_path, index=False)

    print(f"  Mode:                6-SLEEVE GPU SUPER-ENSEMBLE  ->  {full_name}")
    print(f"  Sleeve Mix:          {desc}")
    print(f"  As-Of Date:          {as_of}   |   Account Equity: ${args.capital:,.2f}   |   Leverage: {args.leverage:.2f}x")
    if net_cash >= 0:
        print(f"  Target Allocation:   Stocks ${total_invested:,.2f} ({total_invested/args.capital:.1%})  |  T-Bill Cash (SGOV/BIL) ${net_cash:,.2f} ({net_cash/args.capital:.1%})")
    else:
        print(f"  Target Allocation:   Stocks ${total_invested:,.2f} ({total_invested/args.capital:.1%})  |  Margin Borrowed ${abs(net_cash):,.2f} (~6.5%/yr borrow cost)")
    print("-" * 102)

    if not ticket.empty:
        disp = ticket[
            ["Action", "Ticker", "Sleeve_Votes", "Sleeves", "Price", "Target_Weight", "Target_Dollars", "Est_Shares", "Stop_Price_15pct", "Sharpe_12m1m", "Sortino_12m1m", "Return_12m1m"]
        ].copy()
        disp["Target_Weight"] = disp["Target_Weight"].map(lambda x: f"{x:.1%}" if x > 0 else "-")
        disp["Target_Dollars"] = disp["Target_Dollars"].map(lambda x: f"${x:,.0f}" if x > 0 else "-")
        disp["Return_12m1m"] = disp["Return_12m1m"].map(lambda x: f"{x:+.0%}" if pd.notna(x) else "-")
        print(disp.to_string(index=False))
    else:
        print("  All sleeves are currently 100% in T-Bill Cash (no stocks clear active Sharpe limits).")
    print("-" * 102)
    print(f"Saved unified ensemble order ticket CSV -> {out_path}")


def main() -> None:
    args = parse_args()
    acc = detect_accelerator()
    print("=" * 102)
    print("  LIVE SHARPE-LIMIT & 6-SLEEVE GPU SUPER-ENSEMBLE ORDER TICKET / POSITION SIZER")
    print(f"  Compute Backend: {acc.summary}")
    print("=" * 102)

    client = MassiveDataClient()
    closes, volumes, audit = client.load_market_data(refresh_api=args.refresh_api)
    rets = closes.pct_change(fill_method=None)
    vol_60 = rets.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS)
    clean_mask = build_eligibility_mask(closes, volumes, rets, exclude_etfs=False)
    signals = compute_signal_library(closes, rets)
    bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, clean_mask, vol_60=vol_60)

    if args.ensemble is not None:
        _run_ensemble_ticket(args, closes, rets, vol_60, bank, lr12, lr6, clean_mask)
        return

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
    print("-" * 102)

    disp = board.head(16)[
        ["Action", "Ticker", "Price", "Target_Weight", "Target_Dollars", "Est_Shares", "Stop_Price_15pct", "Sharpe_12m1m", "Return_12m1m", "Signal_Reason"]
    ].copy()
    disp["Target_Weight"] = disp["Target_Weight"].map(lambda x: f"{x:.1%}" if x > 0 else "-")
    disp["Target_Dollars"] = disp["Target_Dollars"].map(lambda x: f"${x:,.0f}" if x > 0 else "-")
    disp["Return_12m1m"] = disp["Return_12m1m"].map(lambda x: f"{x:+.0%}" if pd.notna(x) else "-")
    print(disp.to_string(index=False))
    print("-" * 102)
    print(f"Saved order ticket CSV -> {out_path}")
    print("Tip: Run `python trade_signals.py --ensemble apex --capital 25000` (or --ensemble turbo) for the 6-Sleeve GPU Super-Ensemble ticket!")


if __name__ == "__main__":
    main()
