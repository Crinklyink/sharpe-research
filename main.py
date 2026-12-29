"""
Sharpe Momentum Research, Buy/Hold/Sell Sharpe-Limit Optimizer, Compounding & Held-vs-Not-Held Suite.

Usage:
    python main.py                                          # Fast full run from Parquet cache
    python main.py --sharpe-limit 2.0 --hold-limit 1.5      # Customize Buy/Hold Sharpe thresholds for live board
    python main.py --run-sweep                              # Re-run 16-core Numba parallel sweep live
    python main.py --refresh-api --fetch-metadata           # Pull new trading days + CS/ETF types from Massive API
    python main.py --capital 25000 --monthly-dca 1000 --slippage-bps 5 --lag 1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from accelerator import detect_accelerator, gpu_rolling_metric
from backtest_engine import (
    DEFAULT_ANNUAL_RF,
    TRADING_DAYS,
    BacktestConfig,
    compute_performance_metrics,
    compute_signal_library,
    run_backtest,
)
from compound_and_timing import (
    compute_compound_breakdown,
    compute_held_vs_post_exit_analysis,
    compute_monthly_returns_matrix,
    compute_rolling_horizon_stats,
    compute_signal_half_life,
    find_top_missed_opportunities,
    run_block_bootstrap_monte_carlo,
    run_dca_schedule_comparison,
    run_held_vs_not_held_buckets,
    run_leave_one_out_variations,
    run_lookback_holding_grid,
    run_rebalance_offset_dispersion,
)
from data_client import MassiveDataClient, build_eligibility_mask
from ensemble_engine import run_gpu_ensemble_suite
from sharpe_optimizer import (
    build_extended_signal_bank,
    generate_live_buy_hold_sell_board,
    run_or_load_parallel_sweep,
    run_sharpe_limit_suite,
)
from visualizations import build_interactive_html_dashboard, generate_all_static_charts

REPORTS_DIR = Path("reports")
CHARTS_DIR = REPORTS_DIR / "charts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upgraded Massive Sharpe Research, Buy/Hold/Sell & Compounding Backtester")
    parser.add_argument("--refresh-api", action="store_true", help="Incrementally pull new trading days from Massive API")
    parser.add_argument("--fetch-metadata", action="store_true", help="Fetch /v3/reference/tickers CS/ETF metadata from Massive API")
    parser.add_argument("--run-sweep", action="store_true", help="Re-run the 16-core Numba parallel strategy sweep live")
    parser.add_argument("--sharpe-limit", type=float, default=2.0, help="Primary BUY Sharpe limit for Live Signal Board (e.g. 1.0, 2.0, 2.5, 3.0)")
    parser.add_argument("--hold-limit", type=float, default=1.5, help="HOLD/SELL Sharpe floor for Live Signal Board")
    parser.add_argument("--capital", type=float, default=10_000.0, help="Initial starting capital ($)")
    parser.add_argument("--monthly-dca", type=float, default=500.0, help="Monthly DCA contribution ($) for compounding & Monte Carlo")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="Execution slippage per side in basis points")
    parser.add_argument("--lag", type=int, default=1, help="Execution lag in trading days (0=MOC, 1=next trading day)")
    parser.add_argument("--rf", type=float, default=DEFAULT_ANNUAL_RF, help="Annual risk-free yield on cash (default 4.45%)")
    parser.add_argument("--no-charts", action="store_true", help="Skip generating PNG charts and HTML dashboard")
    return parser.parse_args()


def main() -> None:
    t_start = time.time()
    args = parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Hardware accelerator check + load market data via upgraded Parquet + Massive API client
    acc = detect_accelerator()
    print("=" * 84)
    print("  SHARPE RESEARCH, BUY/HOLD/SELL SHARPE-LIMIT OPTIMIZER & COMPOUNDING SUITE")
    print(f"  [Compute] {acc.summary}")
    print("=" * 84)
    client = MassiveDataClient()
    if args.fetch_metadata:
        client.fetch_ticker_metadata()

    closes, volumes, audit = client.load_market_data(refresh_api=args.refresh_api)
    print(f"[Data] Loaded {audit.total_days:,} days ({audit.start_date} -> {audit.end_date}) in {audit.load_seconds:.2f}s [{audit.cache_source}]")
    print(f"[Data] Universe: {audit.raw_tickers:,} raw -> {audit.clean_symbol_tickers:,} clean symbols -> {audit.active_liquid_tickers:,} active liquid tickers")
    print(f"[Audit] Flagged {audit.extreme_price_tickers_flagged:,} reverse-split >$50k tickers | {audit.low_vol_bond_ma_days_filtered:,} ultra-low-vol bond/M&A days")

    if "SPY" not in closes.columns:
        raise RuntimeError("SPY benchmark not found in market data.")

    # 2. Precompute returns, GPU 60d volatility (exact min_periods=60 match to Pandas), hygiene masks & signal bank
    rets = closes.pct_change(fill_method=None)
    gpu_v60 = gpu_rolling_metric(rets.values, lookback=60, skip_days=0, min_periods=60, daily_rf=0.0, mode="vol")
    vol_60 = pd.DataFrame(gpu_v60, index=closes.index, columns=closes.columns) if gpu_v60 is not None else rets.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS)

    clean_mask = build_eligibility_mask(closes, volumes, rets, exclude_etfs=False)
    pure_stock_mask = build_eligibility_mask(closes, volumes, rets, exclude_etfs=True)
    raw_legacy_mask = build_eligibility_mask(
        closes, volumes, rets,
        min_ann_vol=None, max_ann_vol=None, max_single_day_move=None, max_price=1e15, exclude_etfs=False,
    )

    print("[Signals] Computing Sharpe, Skip-Sharpe, Sortino, Pullback-in-Uptrend, Beta-Hedged IdioAlpha & Low-Vol signal bank...")
    signals = compute_signal_library(closes, rets, annual_rf=args.rf)
    signal_bank, log_r12, log_r6 = build_extended_signal_bank(closes, rets, signals, clean_mask, vol_60=vol_60, annual_rf=args.rf)
    core_signal = signals["SkipSharpe_252_21"]
    raw_legacy_signal = signals["Sharpe_60d"]
    start_idx = 252

    # 3. BUY / HOLD / SELL Sharpe-Limit Suite (>=1.0, >=2.0, >=2.5, >=3.0 — Max-Sharpe & Max-Return)
    print("[Optimizer] Running 4-Tranche Buy/Hold/Sell Champions across Sharpe Limits (>=1.0, >=2.0, >=2.5, >=3.0)...")
    tier_results, tier_summary = run_sharpe_limit_suite(
        closes, rets, vol_60, signal_bank, log_r12, log_r6, clean_mask,
        initial_capital=args.capital, slippage_bps=args.slippage_bps,
        execution_lag=args.lag, annual_rf=args.rf,
    )
    grand_champ_key = "Limit >= 2.0 | GRAND CHAMPION Max-Sharpe (4T Skip12-1 + Downside VT20%)"
    grand_champ = tier_results[grand_champ_key]

    # 3B. v8.0 MULTI-ASSET 8-SLEEVE DUAL-HORIZON ADAPTIVE, CRASH-SHIELD & 11-KERNEL GPU DISCOVERY
    print("[Ensemble] Running v8.0 8-Sleeve Dual-Horizon Adaptive, Crash-Shield, Kernel 11 Blind Q-WF & 550M GPU Discovery...")
    ensemble_bundle = run_gpu_ensemble_suite(
        closes, rets, vol_60, signal_bank, log_r12, log_r6, clean_mask,
        initial_capital=args.capital, slippage_bps=args.slippage_bps,
        execution_lag=args.lag, annual_rf=args.rf, n_gpu_ensembles=500_000_000, n_gpu_dyn_policies=50_000_000,
    )
    apex_res = ensemble_bundle["ensembles"][ensemble_bundle["turbo_drp_key"]]
    turbo_res = ensemble_bundle["ensembles"][ensemble_bundle["turbo3_key"]]

    # Load or run GPU / 16-Core Parallel Research Sweep (40,500 strategies)
    sweep_df = run_or_load_parallel_sweep(
        closes, rets, vol_60, signal_bank, log_r12, log_r6, clean_mask,
        cache_csv=REPORTS_DIR / "massive_parallel_research_sweep.csv",
        force_rerun=args.run_sweep,
        slippage_bps=args.slippage_bps, execution_lag=args.lag, annual_rf=args.rf,
    )

    # Generate Live Actionable BUY / HOLD / WATCH / SELL Signal Board as of latest market day
    live_board = generate_live_buy_hold_sell_board(
        closes, vol_60, signal_bank, log_r12, clean_mask, grand_champ,
        buy_limit=args.sharpe_limit, hold_limit=args.hold_limit,
    )

    # 4. Held vs Not-Held Selection Rank Buckets + Legacy & Benchmarks
    print("[Backtest] Running Held vs Not-Held selection buckets & strategy comparisons...")
    bucket_results, bucket_summary = run_held_vs_not_held_buckets(
        closes=closes,
        rets=rets,
        core_signal=core_signal,
        clean_mask=clean_mask,
        pure_stock_mask=pure_stock_mask,
        raw_legacy_signal=raw_legacy_signal,
        raw_legacy_mask=raw_legacy_mask,
        vol_60=vol_60,
        start_idx=start_idx,
        slippage_bps=args.slippage_bps,
        execution_lag=args.lag,
        initial_capital=args.capital,
    )

    core_key = "Held: Top 10 (SkipSharpe 12-1 EW) [CORE]"
    vol_key = "Held: Top 10 Risk-Managed (20% VolTgt)"
    pure_key = "Held: Top 10 Pure Common Stocks (No ETFs)"
    top20_key = "Held: Top 20 Diversified Inv-Vol (#1-#20)"
    legacy_key = "Legacy main.py (Raw 60d Top 1, 5d Rebal)"
    core_result = bucket_results[core_key]

    ref_idx = core_result.daily_returns.index
    spy_rets = rets["SPY"].reindex(ref_idx).fillna(0.0)
    qqq_rets = rets["QQQ"].reindex(ref_idx).fillna(0.0) if "QQQ" in rets.columns else spy_rets
    spy_eq = (1.0 + spy_rets).cumprod()
    spy_dollar = spy_eq * args.capital
    qqq_dollar = (1.0 + qqq_rets).cumprod() * args.capital
    spy_dd = spy_eq / spy_eq.cummax() - 1.0
    spy_metrics = compute_performance_metrics(spy_rets, spy_returns=spy_rets, annual_rf=args.rf, initial_capital=args.capital)

    # 5. Best Possible Time of Return: Lookback x Holding Grid, Half-Life, Rolling Windows, Offsets
    print("[Timing] Running Lookback x Holding Period optimization grid & Signal Half-Life event study...")
    lookback_keys = [
        ("Sharpe_20d", "Sharpe 20d"),
        ("Sharpe_60d", "Sharpe 60d (Orig)"),
        ("Sharpe_126d", "Sharpe 126d"),
        ("Sharpe_252d", "Sharpe 252d"),
        ("SkipSharpe_126_10", "SkipSharpe 6m-2w"),
        ("SkipSharpe_252_21", "SkipSharpe 12m-1m"),
        ("FIP_SkipSharpe_252_21", "FIP SkipSharpe 12-1"),
        ("Sortino_252d", "Sortino 252d"),
    ]
    rebalance_horizons = [3, 5, 10, 15, 21, 42, 63, 126]
    lookback_holding_grid = run_lookback_holding_grid(
        closes, rets, signals, clean_mask, lookback_keys, rebalance_horizons,
        top_n=10, slippage_bps=args.slippage_bps, execution_lag=args.lag,
        start_idx=start_idx, initial_capital=args.capital,
    )

    half_life_skip = compute_signal_half_life(closes, core_signal, clean_mask, top_n=10, start_idx=start_idx, execution_lag=args.lag)
    half_life_raw = compute_signal_half_life(closes, raw_legacy_signal, clean_mask, top_n=10, start_idx=start_idx, execution_lag=args.lag)
    rolling_horizons = compute_rolling_horizon_stats(apex_res.equity_curve, spy_eq)
    monthly_returns_matrix = compute_monthly_returns_matrix(apex_res.daily_returns)
    rebalance_offset_dispersion = run_rebalance_offset_dispersion(closes, rets, core_signal, clean_mask, core_result.config, vol_df=vol_60)

    # 6. Compound Interest, Monthly DCA, Slippage Drag & 10-Year GPU Monte Carlo (on APEX Super-Ensemble!)
    print("[Compounding] Computing Compound Interest, DCA & 2,000,000-Path GPU Monte Carlo (APEX Super-Ensemble)...")
    compound_breakdown = compute_compound_breakdown(apex_res.daily_returns, initial_capital=args.capital, monthly_contribution=0.0)
    dca_amounts = sorted(set([0.0, 250.0, float(args.monthly_dca), 1_000.0]))
    dca_curves, dca_summary = run_dca_schedule_comparison(apex_res.daily_returns, spy_rets, initial_capital=args.capital, monthly_amounts=dca_amounts)
    spy_dca_ref = compute_compound_breakdown(spy_rets.reindex(apex_res.daily_returns.index).fillna(0.0), initial_capital=args.capital, monthly_contribution=args.monthly_dca)

    mc_raw, mc_cons = run_block_bootstrap_monte_carlo(
        apex_res.daily_returns,
        initial_capital=args.capital,
        monthly_contribution=args.monthly_dca,
        years=10,
        n_sims=2_000_000,
        block_size=10,
        haircut_annual=0.25,
    )

    slip_rows = []
    for bps in (0.0, 5.0, 15.0, 30.0):
        scfg = BacktestConfig(
            name=f"Core_Slip_{int(bps)}bps",
            rebalance_days=21, top_n=10, slippage_bps=bps,
            execution_lag=args.lag, start_idx=start_idx, annual_rf=args.rf, initial_capital=args.capital,
        )
        sres = run_backtest(closes, rets, core_signal, clean_mask, scfg, track_attribution=False)
        slip_rows.append({
            "Slippage_Bps": bps,
            "Final_Dollars": round(sres.metrics["Final_Dollars"], 2),
            "Total_Return": sres.metrics["Total_Return"],
            "CAGR": sres.metrics["CAGR"],
            "Sharpe": sres.metrics["Sharpe"],
            "Max_Drawdown": sres.metrics["Max_Drawdown"],
        })
    slippage_sensitivity = pd.DataFrame(slip_rows)

    # 7. Held vs Not-Held Counterfactuals: Leave-One-Out, Post-Exit Audit, Missed Winners
    print("[Attribution] Running Leave-One-Out counterfactuals, Post-Exit audit & Never-Held missed winners scan...")
    loo_curves, loo_summary = run_leave_one_out_variations(closes, rets, core_signal, clean_mask, core_result, vol_60)
    post_exit_df = compute_held_vs_post_exit_analysis(closes, core_result)
    missed_opportunities = find_top_missed_opportunities(closes, rets, core_signal, clean_mask, core_result, top_k=25)

    # 8. Save all structured CSV reports
    ensemble_bundle["ensemble_summary"].to_csv(REPORTS_DIR / "ensemble_champions.csv", index=False)
    ensemble_bundle["sleeve_summary"].to_csv(REPORTS_DIR / "ensemble_sleeves.csv", index=False)
    ensemble_bundle["margin_scaling"].to_csv(REPORTS_DIR / "ensemble_margin_scaling.csv", index=False)
    ensemble_bundle["drp_ticket"].to_csv(REPORTS_DIR / "live_drp_ensemble_ticket.csv", index=False)
    ensemble_bundle["apex_ticket"].to_csv(REPORTS_DIR / "live_apex_ensemble_ticket.csv", index=False)
    ensemble_bundle["turbo_ticket"].to_csv(REPORTS_DIR / "live_turbo_ensemble_ticket.csv", index=False)
    drp7_w = ensemble_bundle["ensembles"][ensemble_bundle["drp7_key"]].dynamic_weights_df
    if drp7_w is not None:
        drp7_w.to_csv(REPORTS_DIR / "ensemble_dyn_drp_weights.csv")
    tier_summary.to_csv(REPORTS_DIR / "sharpe_limit_tier_champions.csv", index=False)
    grand_champ.events_df.to_csv(REPORTS_DIR / "buy_hold_sell_trade_log.csv", index=False)
    live_board.to_csv(REPORTS_DIR / "live_buy_hold_sell_signals.csv", index=False)
    bucket_summary.to_csv(REPORTS_DIR / "held_vs_not_held_buckets.csv", index=False)
    lookback_holding_grid.to_csv(REPORTS_DIR / "lookback_holding_grid.csv", index=False)
    half_life_skip.to_csv(REPORTS_DIR / "signal_half_life.csv", index=False)
    rolling_horizons.to_csv(REPORTS_DIR / "rolling_holding_horizons.csv", index=False)
    dca_summary.to_csv(REPORTS_DIR / "compound_dca_summary.csv", index=False)
    pd.concat([mc_raw, mc_cons], ignore_index=True).to_csv(REPORTS_DIR / "monte_carlo_10y.csv", index=False)
    loo_summary.to_csv(REPORTS_DIR / "leave_one_out_exclusions.csv", index=False)
    core_result.stock_pnl_df.to_csv(REPORTS_DIR / "held_stock_attribution.csv", index=False)
    post_exit_df.to_csv(REPORTS_DIR / "held_vs_post_exit_episodes.csv", index=False)
    missed_opportunities.to_csv(REPORTS_DIR / "missed_never_held_winners.csv", index=False)
    core_result.trades_df.to_csv("massive_sharpe_backtest_trades.csv", index=False)

    # 9. Build all 12 Charts + 8-Tab Interactive HTML Dashboard
    bundle = {
        "accelerator": acc,
        "audit": audit,
        "initial_capital": args.capital,
        "monthly_dca": args.monthly_dca,
        "sharpe_limit": args.sharpe_limit,
        "hold_limit": args.hold_limit,
        "ensemble_bundle": ensemble_bundle,
        "grand_champ_key": grand_champ_key,
        "grand_champ": grand_champ,
        "tier_results": tier_results,
        "tier_summary": tier_summary,
        "sweep_df": sweep_df,
        "live_board": live_board,
        "core_key": core_key,
        "vol_key": vol_key,
        "pure_key": pure_key,
        "top20_key": top20_key,
        "legacy_key": legacy_key,
        "core_result": core_result,
        "bucket_results": bucket_results,
        "bucket_summary": bucket_summary,
        "spy_dollar": spy_dollar,
        "qqq_dollar": qqq_dollar,
        "spy_dd": spy_dd,
        "spy_metrics": spy_metrics,
        "lookback_holding_grid": lookback_holding_grid,
        "half_life_skip": half_life_skip,
        "half_life_raw": half_life_raw,
        "rolling_horizons": rolling_horizons,
        "monthly_returns_matrix": monthly_returns_matrix,
        "rebalance_offset_dispersion": rebalance_offset_dispersion,
        "compound_breakdown": compound_breakdown,
        "dca_curves": dca_curves,
        "dca_summary": dca_summary,
        "spy_dca_ref": spy_dca_ref,
        "mc_raw": mc_raw,
        "mc_cons": mc_cons,
        "slippage_sensitivity": slippage_sensitivity,
        "loo_curves": loo_curves,
        "loo_summary": loo_summary,
        "post_exit_df": post_exit_df,
        "missed_opportunities": missed_opportunities,
    }

    if not args.no_charts:
        print("[Charts] Generating 16 high-DPI research PNGs & 9-tab interactive Plotly HTML dashboard...")
        chart_paths = generate_all_static_charts(bundle, CHARTS_DIR)
        dash_path = build_interactive_html_dashboard(bundle, REPORTS_DIR / "sharpe_research_dashboard.html")
        print(f"[Charts] Saved {len(chart_paths)} PNGs in {CHARTS_DIR}/ and dashboard at {dash_path}")

    # 10. Print Executive Console Summary
    print("\n" + "=" * 106)
    print(
        f"  v8.0 INSTITUTIONAL-VERIFIED DUAL-HORIZON ADAPTIVE & 11-KERNEL GPU DISCOVERY "
        f"({ensemble_bundle['gpu_n_evaluated']/1e6:.0f}M Static + {ensemble_bundle.get('gpu_dyn_n_evaluated', 0)/1e6:.0f}M Dynamic + Kernel 11 Q-WF)"
    )
    print("=" * 106)
    print(f"{'Ensemble':<56} | {'$10k End':>9} | {'CAGR':>6} | {'Sharpe':>6} | {'Sort':>5} | {'MDD':>6} | {'IS/OOS':>11} | {'Cash':>4}")
    print("-" * 104)
    for _, r in ensemble_bundle["ensemble_summary"].iterrows():
        print(
            f"{r['Ensemble'][:56]:<56} | ${r['Final_Dollars']:>8,.0f} | {r['CAGR']:>5.1%} | "
            f"{r['Sharpe']:>6.2f} | {r['Sortino']:>5.2f} | {r['Max_Drawdown']:>5.1%} | "
            f"{r['IS_Sharpe']:>5.2f}/{r['OOS_Sharpe']:<5.2f} | {r['Avg_Cash_Pct']:>3.0%}"
        )

    print("\n--- MARGIN-COST-ADJUSTED SCALING (Net of 6.5%/yr Borrow Cost on Borrowed Portion) ---")
    ms_disp = ensemble_bundle["margin_scaling"].copy()
    ms_disp["Final_Dollars"] = ms_disp["Final_Dollars"].map(lambda x: f"${x:,.0f}")
    ms_disp["CAGR"] = ms_disp["CAGR"].map(lambda x: f"{x:+.1%}")
    ms_disp["Max_Drawdown"] = ms_disp["Max_Drawdown"].map(lambda x: f"{x:.1%}")
    ms_disp["Sharpe"] = ms_disp["Sharpe"].map(lambda x: f"{x:.2f}")
    ms_disp["Sortino"] = ms_disp["Sortino"].map(lambda x: f"{x:.2f}")
    ms_disp["Calmar"] = ms_disp["Calmar"].map(lambda x: f"{x:.2f}")
    ms_disp["IS_Sharpe"] = ms_disp["IS_Sharpe"].map(lambda x: f"{x:.2f}")
    ms_disp["OOS_Sharpe"] = ms_disp["OOS_Sharpe"].map(lambda x: f"{x:.2f}")
    print(ms_disp.to_string(index=False))

    print("\n" + "=" * 96)
    print("  4-TRANCHE VERIFIED SHARPE-LIMIT TIER CHAMPIONS (>= 1.0 | >= 2.0 | >= 2.5 | >= 3.0)")
    print("=" * 96)
    print(f"{'Strategy':<56} | {'$10k End':>9} | {'CAGR':>6} | {'Sharpe':>6} | {'Sort':>5} | {'MDD':>6} | {'IS/OOS':>11} | {'Cash':>4}")
    print("-" * 96)
    for _, r in tier_summary.iterrows():
        print(
            f"{r['Strategy'][:56]:<56} | ${r['Final_Dollars']:>8,.0f} | {r['CAGR']:>5.1%} | "
            f"{r['Sharpe']:>6.2f} | {r['Sortino']:>5.2f} | {r['Max_Drawdown']:>5.1%} | "
            f"{r['IS_Sharpe']:>5.2f}/{r['OOS_Sharpe']:<5.2f} | {r['Avg_Cash_Pct']:>3.0%}"
        )

    print(f"\n--- v7.0 TURBO-DUAL COMPOUND INTEREST BREAKDOWN ($10k Start, $0/mo DCA) ---")
    cb = compound_breakdown.iloc[-1]
    print(f"  Initial Principal:               ${cb['Principal']:>10,.2f}")
    print(f"  + Simple (Non-Compounded) Gain:  ${cb['Simple_Gain']:>10,.2f}")
    print(f"  + Pure Compound Interest Bonus:  ${cb['Compound_Bonus_Dollars']:>10,.2f}  <-- Growth-on-Growth!")
    print(f"  = Ending Compounded Wealth:      ${cb['Compounded_Balance']:>10,.2f}  (Sharpe {apex_res.metrics['Sharpe']:.2f} | Sortino {apex_res.metrics['Sortino']:.2f})")

    print("\n--- v7.0 TURBO-DUAL MONTHLY DCA COMPOUNDING SUMMARY ---")
    print(dca_summary.to_string(index=False))

    drp7_sh = ensemble_bundle["ensembles"][ensemble_bundle["drp7_key"]].metrics["Sharpe"]
    print(f"\n--- UNIFIED LIVE ZERO-OPT DUAL v7.0 ({drp7_sh:.2f} Sh!) MULTI-ASSET ORDER TICKET (As of {closes.index[-1].strftime('%Y-%m-%d')} | ${args.capital:,.0f}) ---")
    at_disp = ensemble_bundle["drp_ticket"][
        ["Action", "Ticker", "Sleeve_Votes", "Sleeves", "Price", "Target_Weight", "Target_Dollars", "Est_Shares", "Stop_Price_15pct", "Sharpe_12m1m"]
    ].head(18).copy()
    if not at_disp.empty:
        at_disp["Target_Weight"] = at_disp["Target_Weight"].map(lambda x: f"{x:.1%}" if x > 0 else "-")
        at_disp["Target_Dollars"] = at_disp["Target_Dollars"].map(lambda x: f"${x:,.0f}" if x > 0 else "-")
        print(at_disp.to_string(index=False))

    print(f"\nCompleted full upgraded v8.0 Institutional-Verified 11-Kernel GPU pipeline in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
