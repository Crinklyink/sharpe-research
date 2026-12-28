"""
Compound Interest, Best Time-of-Return, and Held-vs-Not-Held Counterfactual Analytics.

Answers three core research questions quantitatively:
1. Best Possible Time of Return:
   - Lookback x Holding-Period 2D optimization heatmap (Full, IS, OOS Sharpe & CAGR)
   - Event-Study Signal Half-Life / Forward Return Decay (Day +1 to Day +252)
   - Rolling Holding-Duration Return Distributions & Win Probabilities (1M to 3Y)
   - Monthly Calendar Seasonality & Rebalance-Offset Timing-Luck Dispersion
2. Compound Interest & DCA Lab:
   - Exact breakdown: Contributed Principal vs Simple Return vs Compound Growth-on-Growth
   - Monthly DCA compounding schedules ($0, $250, $500, $1,000 / month)
   - Slippage / Fee-Drag compounding sensitivity (0, 5, 15, 30 bps)
   - Block-Bootstrap Monte Carlo Future Wealth Projections (1Y to 10Y percentile fan)
3. Held vs Not-Held Compounded Return Variations:
   - Selection Rank Buckets: Top 1, Top 5, Top 10, Vol-Targeted Top 10, Pure Stocks, Top 20,
     vs Not-Held Runner-Ups (#2-11, #11-20, #21-50, #51-100), Bottom-10 Sharpe, Equal-Weight
     Eligible Universe, SPY, QQQ, and Legacy main.py Baseline
   - Leave-One-Out (Jackknife) Stock Exclusions: Excluding Top 1/3/5/10 winners, Worst 1/3 losers,
     and individual top winners one-by-one
   - Per-Stock Held vs Post-Exit ("Sold Too Early vs Dodged a Bullet") Counterfactual
   - Top Never-Held Missed Opportunities in the Liquid Universe
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from backtest_engine import (
    DEFAULT_ANNUAL_RF,
    TRADING_DAYS,
    BacktestConfig,
    BacktestResult,
    compute_performance_metrics,
    run_backtest,
)


# ---------------------------------------------------------------------------
# 1. BEST POSSIBLE TIME OF RETURN ANALYTICS
# ---------------------------------------------------------------------------


def run_lookback_holding_grid(
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    signals: dict[str, pd.DataFrame],
    mask_df: pd.DataFrame,
    lookback_keys: list[tuple[str, str]],
    rebalance_horizons: list[int],
    top_n: int = 10,
    slippage_bps: float = 5.0,
    execution_lag: int = 1,
    start_idx: int = 252,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Evaluate a 2D grid of (Signal/Lookback x Rebalance Holding Period)."""
    rows = []
    for sig_key, sig_label in lookback_keys:
        sig_df = signals[sig_key]
        for h in rebalance_horizons:
            cfg = BacktestConfig(
                name=f"{sig_label}_H{h}",
                rebalance_days=h,
                top_n=top_n,
                slippage_bps=slippage_bps,
                execution_lag=execution_lag,
                start_idx=start_idx,
                initial_capital=initial_capital,
            )
            res = run_backtest(closes, rets, sig_df, mask_df, cfg, track_attribution=False)
            m = res.metrics
            rows.append({
                "Signal_Key": sig_key,
                "Signal_Label": sig_label,
                "Holding_Days": h,
                "CAGR": m["CAGR"],
                "Total_Return": m["Total_Return"],
                "Final_Dollars": m["Final_Dollars"],
                "Sharpe": m["Sharpe"],
                "Sortino": m["Sortino"],
                "Max_Drawdown": m["Max_Drawdown"],
                "IS_Sharpe": m["IS_Sharpe"],
                "OOS_Sharpe": m["OOS_Sharpe"],
                "Ann_Turnover": m["Ann_Turnover"],
            })
    return pd.DataFrame(rows)


def compute_signal_half_life(
    closes: pd.DataFrame,
    score_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    horizons: list[int] = [1, 2, 3, 5, 10, 15, 21, 42, 63, 90, 126, 189, 252],
    top_n: int = 10,
    start_idx: int = 252,
    sample_step: int = 5,
    execution_lag: int = 1,
) -> pd.DataFrame:
    """
    Event-study forward return decay curve: after entering Top-N Sharpe stocks on Day 0
    (with execution_lag), measure cumulative return, annualized return, SPY excess alpha,
    win rate, and annualized Information Ratio at every forward horizon H.
    """
    dates = closes.index
    max_h = max(horizons)
    masked = score_df.where(mask_df)
    sample_idxs = list(range(start_idx, len(dates) - max_h - execution_lag - 1, sample_step))

    picks_map: dict[int, list[str]] = {}
    for i in sample_idxs:
        s = masked.iloc[i].dropna()
        s = s[s > 0]
        if len(s) >= top_n:
            picks_map[i] = s.nlargest(top_n).index.tolist()

    rows = []
    spy_vals = closes["SPY"].values if "SPY" in closes.columns else None
    for h in horizons:
        port_rets, spy_rets = [], []
        for i, tickers in picks_map.items():
            ent_i = i + execution_lag
            ext_i = ent_i + h
            p_ent = closes.iloc[ent_i][tickers]
            p_ext = closes.iloc[ext_i][tickers]
            r = (p_ext / p_ent - 1.0).dropna()
            if len(r) > 0:
                port_rets.append(float(r.mean()))
                if spy_vals is not None:
                    spy_rets.append(float(spy_vals[ext_i] / spy_vals[ent_i] - 1.0))

        p_arr = np.array(port_rets)
        s_arr = np.array(spy_rets) if spy_rets else np.zeros_like(p_arr)
        cum = float(p_arr.mean())
        med = float(np.median(p_arr))
        ann = float((1.0 + cum) ** (TRADING_DAYS / h) - 1.0) if cum > -0.99 else -1.0
        spy_cum = float(s_arr.mean())
        alpha = cum - spy_cum
        ann_alpha = float((1.0 + alpha) ** (TRADING_DAYS / h) - 1.0) if alpha > -0.99 else -1.0
        diff = p_arr - s_arr
        ir = float((diff.mean() / diff.std(ddof=1)) * np.sqrt(TRADING_DAYS / h)) if diff.std(ddof=1) > 0 else 0.0

        rows.append({
            "Horizon_Days": h,
            "Num_Cohorts": len(p_arr),
            "Mean_Cum_Return": cum,
            "Median_Cum_Return": med,
            "Annualized_Return": ann,
            "SPY_Cum_Return": spy_cum,
            "Excess_Alpha": alpha,
            "Ann_Excess_Alpha": ann_alpha,
            "Win_Rate": float((p_arr > 0).mean()),
            "Beat_SPY_Rate": float((p_arr > s_arr).mean()),
            "Info_Ratio": ir,
        })
    return pd.DataFrame(rows)


def compute_rolling_horizon_stats(
    equity_curve: pd.Series,
    spy_equity: pd.Series,
    windows: dict[str, int] = {
        "1 Week (5d)": 5,
        "1 Month (21d)": 21,
        "3 Months (63d)": 63,
        "6 Months (126d)": 126,
        "1 Year (252d)": 252,
        "2 Years (504d)": 504,
        "3 Years (756d)": 756,
    },
) -> pd.DataFrame:
    """Compute rolling holding-window return statistics & probability of profit."""
    rows = []
    spy_a = spy_equity.reindex(equity_curve.index, method="ffill")
    for label, w in windows.items():
        if len(equity_curve) <= w + 5:
            continue
        roll_strat = equity_curve / equity_curve.shift(w) - 1.0
        roll_spy = spy_a / spy_a.shift(w) - 1.0
        valid = roll_strat.dropna()
        valid_spy = roll_spy.reindex(valid.index).dropna()
        common = valid.index.intersection(valid_spy.index)
        vs = valid.loc[common]
        vb = valid_spy.loc[common]

        best_end = vs.idxmax()
        worst_end = vs.idxmin()
        rows.append({
            "Holding_Window": label,
            "Trading_Days": w,
            "Num_Periods": len(vs),
            "Mean_Return": float(vs.mean()),
            "Median_Return": float(vs.median()),
            "Min_Return": float(vs.min()),
            "Max_Return": float(vs.max()),
            "Pct_Positive": float((vs > 0).mean()),
            "Pct_Beat_SPY": float((vs > vb).mean()),
            "SPY_Mean_Return": float(vb.mean()),
            "Best_Window_End": best_end.strftime("%Y-%m-%d"),
            "Worst_Window_End": worst_end.strftime("%Y-%m-%d"),
        })
    return pd.DataFrame(rows)


def compute_monthly_returns_matrix(daily_returns: pd.Series) -> pd.DataFrame:
    """Build Year x Month compounded return table (+ full Year column)."""
    monthly = (1.0 + daily_returns).resample("ME").prod() - 1.0
    df = monthly.to_frame("Ret")
    df["Year"] = df.index.year
    df["Month"] = df.index.month
    piv = df.pivot(index="Year", columns="Month", values="Ret")
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    piv = piv.rename(columns=month_names)
    for m in month_names.values():
        if m not in piv.columns:
            piv[m] = np.nan
    piv = piv[list(month_names.values())]
    # Add compounded Annual return per year and drop stub years (<5 trading days)
    day_counts = daily_returns.groupby(daily_returns.index.year).size()
    ann_by_yr = (1.0 + daily_returns).groupby(daily_returns.index.year).prod() - 1.0
    piv["Annual"] = ann_by_yr
    valid_years = day_counts[day_counts >= 5].index
    piv = piv.loc[piv.index.intersection(valid_years)]
    return piv


def run_rebalance_offset_dispersion(
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    score_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    base_config: BacktestConfig,
    vol_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Test EVERY starting day offset (0 .. rebalance_days-1) to quantify rebalance-day
    timing luck vs genuine strategy edge.
    """
    rows = []
    for off in range(base_config.rebalance_days):
        cfg = BacktestConfig(
            name=f"{base_config.name}_off{off}",
            rebalance_days=base_config.rebalance_days,
            top_n=base_config.top_n,
            weighting=base_config.weighting,
            slippage_bps=base_config.slippage_bps,
            execution_lag=base_config.execution_lag,
            start_idx=base_config.start_idx,
            rebalance_offset=off,
            annual_rf=base_config.annual_rf,
            min_score=base_config.min_score,
            vol_target=base_config.vol_target,
            initial_capital=base_config.initial_capital,
        )
        res = run_backtest(closes, rets, score_df, mask_df, cfg, vol_df=vol_df, track_attribution=False)
        m = res.metrics
        rows.append({
            "Offset_Day": off,
            "CAGR": m["CAGR"],
            "Total_Return": m["Total_Return"],
            "Final_Dollars": m["Final_Dollars"],
            "Sharpe": m["Sharpe"],
            "Max_Drawdown": m["Max_Drawdown"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. COMPOUND INTEREST, DCA & MONTE CARLO ENGINE
# ---------------------------------------------------------------------------


def compute_compound_breakdown(
    daily_returns: pd.Series,
    initial_capital: float = 10_000.0,
    monthly_contribution: float = 0.0,
) -> pd.DataFrame:
    """
    Simulate exact daily compounding with optional monthly DCA contributions,
    and decompose ending wealth into:
      1. Contributed Principal
      2. Simple (Non-Compounded) Return on Principal
      3. Pure Compound Interest ("Interest-on-Interest" multiplier effect!)
    """
    dates = daily_returns.index
    r = daily_returns.values
    n = len(dates)

    comp_balance = np.zeros(n, dtype=np.float64)
    simple_balance = np.zeros(n, dtype=np.float64)
    principal = np.zeros(n, dtype=np.float64)

    cur_comp = float(initial_capital)
    cur_simple = float(initial_capital)
    cur_principal = float(initial_capital)
    prev_month = dates[0].month

    for i in range(n):
        # Add monthly DCA contribution on the first trading day of each new month
        if i > 0 and monthly_contribution > 0 and dates[i].month != prev_month:
            cur_comp += monthly_contribution
            cur_simple += monthly_contribution
            cur_principal += monthly_contribution
            prev_month = dates[i].month

        # Compounded growth applies return to entire accumulated balance
        cur_comp *= 1.0 + r[i]
        # Simple (non-compounded) growth applies return ONLY to contributed principal
        cur_simple += cur_principal * r[i]

        comp_balance[i] = cur_comp
        simple_balance[i] = cur_simple
        principal[i] = cur_principal

    df = pd.DataFrame({
        "Principal": principal,
        "Simple_Balance": simple_balance,
        "Compounded_Balance": comp_balance,
        "Simple_Gain": simple_balance - principal,
        "Compound_Bonus_Dollars": comp_balance - simple_balance,
        "Total_Compounded_Gain": comp_balance - principal,
    }, index=dates)
    return df


def run_dca_schedule_comparison(
    daily_returns: pd.Series,
    spy_returns: pd.Series,
    initial_capital: float = 10_000.0,
    monthly_amounts: list[float] = [0.0, 250.0, 500.0, 1_000.0],
) -> tuple[dict[float, pd.DataFrame], pd.DataFrame]:
    """Compare compounded balances across monthly contribution levels vs SPY."""
    spy_a = spy_returns.reindex(daily_returns.index).fillna(0.0)
    curves: dict[float, pd.DataFrame] = {}
    rows = []
    for amt in monthly_amounts:
        df_s = compute_compound_breakdown(daily_returns, initial_capital, amt)
        df_b = compute_compound_breakdown(spy_a, initial_capital, amt)
        curves[amt] = df_s
        rows.append({
            "Monthly_DCA": amt,
            "Total_Principal": round(float(df_s["Principal"].iloc[-1]), 2),
            "Strat_Simple_End": round(float(df_s["Simple_Balance"].iloc[-1]), 2),
            "Strat_Compounded_End": round(float(df_s["Compounded_Balance"].iloc[-1]), 2),
            "Compound_Bonus_Dollars": round(float(df_s["Compound_Bonus_Dollars"].iloc[-1]), 2),
            "Strat_Wealth_Multiple": round(float(df_s["Compounded_Balance"].iloc[-1] / df_s["Principal"].iloc[-1]), 2),
            "SPY_Compounded_End": round(float(df_b["Compounded_Balance"].iloc[-1]), 2),
            "Outperformance_Dollars": round(float(df_s["Compounded_Balance"].iloc[-1] - df_b["Compounded_Balance"].iloc[-1]), 2),
        })
    return curves, pd.DataFrame(rows)


def run_block_bootstrap_monte_carlo(
    daily_returns: pd.Series,
    initial_capital: float = 10_000.0,
    monthly_contribution: float = 500.0,
    years: int = 10,
    n_sims: int = 1000,
    block_size: int = 10,
    haircut_annual: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Circular block-bootstrap Monte Carlo simulation projecting compounded wealth over `years`.

    Includes BOTH:
    - Raw Historical Bootstrap (bootstrapping observed daily return blocks)
    - Conservative Haircut Bootstrap (applies `haircut_annual` shrinkage to mean excess return
      to reflect live alpha decay / regime uncertainty!)
    """
    rng = np.random.default_rng(seed)
    r = daily_returns.dropna().values
    n_obs = len(r)
    total_days = years * TRADING_DAYS
    n_blocks = int(np.ceil(total_days / block_size))

    # Build circular block index lookup
    def _simulate(ret_arr: np.ndarray) -> np.ndarray:
        starts = rng.integers(0, n_obs, size=(n_sims, n_blocks))
        offsets = np.arange(block_size)[None, None, :]
        idx = (starts[:, :, None] + offsets) % n_obs
        sim_rets = ret_arr[idx].reshape(n_sims, -1)[:, :total_days]

        # Compound paths with monthly contribution every 21 trading days
        wealth = np.full(n_sims, float(initial_capital), dtype=np.float64)
        snapshots = np.zeros((n_sims, years + 1), dtype=np.float64)
        snapshots[:, 0] = initial_capital

        for d in range(total_days):
            if d > 0 and monthly_contribution > 0 and d % 21 == 0:
                wealth += monthly_contribution
            wealth *= 1.0 + sim_rets[:, d]
            if (d + 1) % TRADING_DAYS == 0:
                yr = (d + 1) // TRADING_DAYS
                snapshots[:, yr] = wealth
        return snapshots

    raw_paths = _simulate(r)

    # Conservative alpha-haircut version: shrink daily mean return toward SPY/market (~10% ann)
    daily_mean = float(r.mean())
    target_mean = daily_mean * (1.0 - haircut_annual)
    r_conservative = r - (daily_mean - target_mean)
    cons_paths = _simulate(r_conservative)

    yr_grid = np.arange(years + 1)
    principal_grid = initial_capital + monthly_contribution * 12 * yr_grid

    def _summarize(paths: np.ndarray, label: str) -> pd.DataFrame:
        return pd.DataFrame({
            "Year": yr_grid,
            "Scenario": label,
            "Principal": principal_grid,
            "P10": np.percentile(paths, 10, axis=0),
            "P25": np.percentile(paths, 25, axis=0),
            "P50_Median": np.percentile(paths, 50, axis=0),
            "P75": np.percentile(paths, 75, axis=0),
            "P90": np.percentile(paths, 90, axis=0),
            "Mean": paths.mean(axis=0),
        })

    df_raw = _summarize(raw_paths, "Historical_Bootstrap")
    df_cons = _summarize(cons_paths, f"Conservative_{int((1-haircut_annual)*100)}pct_Alpha")
    return df_raw, df_cons


# ---------------------------------------------------------------------------
# 3. HELD VS NOT-HELD COMPOUNDED VARIATIONS & COUNTERFACTUALS
# ---------------------------------------------------------------------------


def run_held_vs_not_held_buckets(
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    core_signal: pd.DataFrame,
    clean_mask: pd.DataFrame,
    pure_stock_mask: pd.DataFrame,
    raw_legacy_signal: pd.DataFrame,
    raw_legacy_mask: pd.DataFrame,
    vol_60: pd.DataFrame,
    start_idx: int = 252,
    slippage_bps: float = 5.0,
    execution_lag: int = 1,
    initial_capital: float = 10_000.0,
) -> tuple[dict[str, BacktestResult], pd.DataFrame]:
    """
    Compare compounded returns across HELD portfolios vs NOT-HELD runner-up rank slices,
    eligible universe, bottom-Sharpe stocks, benchmarks, and the legacy main.py strategy.
    """
    specs: list[tuple[str, pd.DataFrame, pd.DataFrame, BacktestConfig, str]] = [
        # --- HELD CORE & CONCENTRATION VARIATIONS ---
        (
            "Held: Top 10 (SkipSharpe 12-1 EW) [CORE]",
            core_signal, clean_mask,
            BacktestConfig("Held_Top10_Core", rebalance_days=21, top_n=10, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Held (Core)",
        ),
        (
            "Held: Top 10 Risk-Managed (20% VolTgt)",
            core_signal, clean_mask,
            BacktestConfig("Held_Top10_VolTgt20", rebalance_days=21, top_n=10, vol_target=0.20, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Held (Risk-Managed)",
        ),
        (
            "Held: Top 10 Pure Common Stocks (No ETFs)",
            core_signal, pure_stock_mask,
            BacktestConfig("Held_Top10_PureStocks", rebalance_days=21, top_n=10, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Held (No ETFs)",
        ),
        (
            "Held: Top 1 Concentrated (#1 Highest)",
            core_signal, clean_mask,
            BacktestConfig("Held_Top1", rebalance_days=21, top_n=1, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Held (Concentrated)",
        ),
        (
            "Held: Top 5 High-Conviction (#1-#5)",
            core_signal, clean_mask,
            BacktestConfig("Held_Top5", rebalance_days=21, top_n=5, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Held (Concentrated)",
        ),
        (
            "Held: Top 20 Diversified Inv-Vol (#1-#20)",
            core_signal, clean_mask,
            BacktestConfig("Held_Top20_InvVol", rebalance_days=21, top_n=20, weighting="inv_vol", slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Held (Diversified)",
        ),
        # --- NOT-HELD RUNNER-UPS & EXCLUSION BUCKETS ---
        (
            "Not Held (#1 Dropped): Ranks #2-#11",
            core_signal, clean_mask,
            BacktestConfig("NotHeld_Ranks_2_11", rebalance_days=21, rank_start=1, rank_end=11, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Not Held (Runner-Up)",
        ),
        (
            "Not Held (Runner-Ups): Ranks #11-#20",
            core_signal, clean_mask,
            BacktestConfig("NotHeld_Ranks_11_20", rebalance_days=21, rank_start=10, rank_end=20, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Not Held (Runner-Up)",
        ),
        (
            "Not Held (Next Tier): Ranks #21-#50",
            core_signal, clean_mask,
            BacktestConfig("NotHeld_Ranks_21_50", rebalance_days=21, rank_start=20, rank_end=50, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Not Held (Runner-Up)",
        ),
        (
            "Not Held (Mid-Pack): Ranks #51-#100",
            core_signal, clean_mask,
            BacktestConfig("NotHeld_Ranks_51_100", rebalance_days=21, rank_start=50, rank_end=100, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Not Held (Runner-Up)",
        ),
        (
            "Not Held (All Eligible Liquid EW)",
            core_signal, clean_mask,
            BacktestConfig("NotHeld_All_Eligible_EW", rebalance_days=21, equal_weight_all=True, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Not Held (Universe)",
        ),
        (
            "Avoid List: Bottom-10 Lowest Sharpe",
            core_signal, clean_mask,
            BacktestConfig("Avoid_Bottom10_Sharpe", rebalance_days=21, top_n=10, select_bottom=True, min_score=None, slippage_bps=slippage_bps, execution_lag=execution_lag, start_idx=start_idx, initial_capital=initial_capital),
            "Not Held (Bottom)",
        ),
        # --- LEGACY BASELINE ---
        (
            "Legacy main.py (Raw 60d Top 1, 5d Rebal)",
            raw_legacy_signal, raw_legacy_mask,
            BacktestConfig("Legacy_Main_Baseline", rebalance_days=5, top_n=1, slippage_bps=slippage_bps, execution_lag=0, start_idx=start_idx, min_score=None, initial_capital=initial_capital),
            "Legacy Baseline",
        ),
    ]

    results: dict[str, BacktestResult] = {}
    rows = []
    for label, sig, msk, cfg, category in specs:
        track = label.startswith("Held: Top 10")
        res = run_backtest(closes, rets, sig, msk, cfg, vol_df=vol_60, track_attribution=track)
        results[label] = res
        m = res.metrics
        rows.append({
            "Strategy": label,
            "Category": category,
            "Final_Dollars": round(m["Final_Dollars"], 2),
            "Total_Return": m["Total_Return"],
            "Simple_Return": m["Simple_Total_Return"],
            "Compound_Bonus": m["Compound_Bonus_Return"],
            "CAGR": m["CAGR"],
            "Ann_Vol": m["Ann_Vol"],
            "Sharpe": m["Sharpe"],
            "Sortino": m["Sortino"],
            "Max_Drawdown": m["Max_Drawdown"],
            "IS_Sharpe": m["IS_Sharpe"],
            "OOS_Sharpe": m["OOS_Sharpe"],
            "Alpha_SPY": m["Alpha_SPY"],
            "Beta_SPY": m["Beta_SPY"],
            "Avg_Turnover": m["Avg_Rebal_Turnover"],
        })

    # Add SPY & QQQ Buy-and-Hold Benchmarks aligned to exact same start date
    ref_idx = next(iter(results.values())).daily_returns.index
    for bm in ("SPY", "QQQ"):
        if bm in rets.columns:
            bm_r = rets[bm].reindex(ref_idx).fillna(0.0)
            bm_m = compute_performance_metrics(bm_r, spy_returns=rets.get("SPY"), initial_capital=initial_capital)
            rows.append({
                "Strategy": f"Benchmark: {bm} Buy & Hold",
                "Category": "Benchmark",
                "Final_Dollars": round(bm_m["Final_Dollars"], 2),
                "Total_Return": bm_m["Total_Return"],
                "Simple_Return": bm_m["Simple_Total_Return"],
                "Compound_Bonus": bm_m["Compound_Bonus_Return"],
                "CAGR": bm_m["CAGR"],
                "Ann_Vol": bm_m["Ann_Vol"],
                "Sharpe": bm_m["Sharpe"],
                "Sortino": bm_m["Sortino"],
                "Max_Drawdown": bm_m["Max_Drawdown"],
                "IS_Sharpe": bm_m["IS_Sharpe"],
                "OOS_Sharpe": bm_m["OOS_Sharpe"],
                "Alpha_SPY": bm_m["Alpha_SPY"],
                "Beta_SPY": bm_m["Beta_SPY"],
                "Avg_Turnover": 0.0,
            })

    summary_df = pd.DataFrame(rows).sort_values("Final_Dollars", ascending=False).reset_index(drop=True)
    return results, summary_df


def run_leave_one_out_variations(
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    core_signal: pd.DataFrame,
    clean_mask: pd.DataFrame,
    core_result: BacktestResult,
    vol_60: pd.DataFrame,
) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """
    Leave-One-Out / Stock Exclusion Counterfactuals:
    Re-runs the exact backtest while banning specific stocks (so capital naturally rotates into
    the next-ranked replacement stock!) to show true compounded dependence on held vs replaced names.
    """
    pnl = core_result.stock_pnl_df
    if pnl.empty:
        return {}, pd.DataFrame()

    top_winners = pnl["Ticker"].head(10).tolist()
    top_losers = pnl.sort_values("Compounded_Dollar_PnL", ascending=True)["Ticker"].head(5).tolist()

    exclusion_scenarios: list[tuple[str, set[str], str]] = [
        ("Full Portfolio (All Held Stocks)", set(), "Baseline"),
        (f"Exclude #1 Winner ({top_winners[0]})", {top_winners[0]}, "Drop Winners"),
        (f"Exclude Top 3 Winners ({', '.join(top_winners[:3])})", set(top_winners[:3]), "Drop Winners"),
        (f"Exclude Top 5 Winners ({', '.join(top_winners[:5])})", set(top_winners[:5]), "Drop Winners"),
        ("Exclude Top 10 Winners", set(top_winners[:10]), "Drop Winners"),
        (f"Exclude #1 Worst Loser ({top_losers[0]})", {top_losers[0]}, "Drop Losers"),
        (f"Exclude Worst 3 Losers ({', '.join(top_losers[:3])})", set(top_losers[:3]), "Drop Losers"),
    ]
    # Also test dropping each of the top 5 winners individually
    for sym in top_winners[1:5]:
        exclusion_scenarios.append((f"Without {sym} only", {sym}, "Single Stock LOO"))

    base_cfg = core_result.config
    curves: dict[str, pd.Series] = {}
    rows = []

    for label, excl, group in exclusion_scenarios:
        if not excl:
            res = core_result
        else:
            cfg = BacktestConfig(
                name=label,
                rebalance_days=base_cfg.rebalance_days,
                top_n=base_cfg.top_n,
                weighting=base_cfg.weighting,
                slippage_bps=base_cfg.slippage_bps,
                execution_lag=base_cfg.execution_lag,
                start_idx=base_cfg.start_idx,
                annual_rf=base_cfg.annual_rf,
                min_score=base_cfg.min_score,
                vol_target=base_cfg.vol_target,
                exclude_tickers=excl,
                initial_capital=base_cfg.initial_capital,
            )
            res = run_backtest(closes, rets, core_signal, clean_mask, cfg, vol_df=vol_60, track_attribution=False)

        curves[label] = res.dollar_equity
        m = res.metrics
        delta_dollars = m["Final_Dollars"] - core_result.metrics["Final_Dollars"]
        rows.append({
            "Scenario": label,
            "Group": group,
            "Excluded_Count": len(excl),
            "Final_Dollars": round(m["Final_Dollars"], 2),
            "Delta_vs_Core_Dollars": round(delta_dollars, 2),
            "Total_Return": m["Total_Return"],
            "CAGR": m["CAGR"],
            "Sharpe": m["Sharpe"],
            "Max_Drawdown": m["Max_Drawdown"],
        })

    return curves, pd.DataFrame(rows)


def compute_held_vs_post_exit_analysis(
    closes: pd.DataFrame,
    core_result: BacktestResult,
) -> pd.DataFrame:
    """
    For every exited position episode, compare:
      - Actual compounded return WHILE HELD
      - Counterfactual return AFTER SOLD (21d, 63d, and to end of backtest)
    Categorizes every exit into: Optimal Exit, Sold Too Early, Dodged Bullet, or Whipsaw.
    """
    ep = core_result.holding_intervals_df.copy()
    if ep.empty:
        return ep

    close_mat = closes.values
    n_days = len(closes)

    post_21, post_63, post_end = [], [], []
    for _, row in ep.iterrows():
        ex_i = int(row["exit_idx"])
        c_i = int(row["col_idx"])
        p_exit = row["exit_price"]
        if np.isnan(p_exit) or p_exit <= 0 or row.get("delisted", False) or row.get("still_open", False):
            post_21.append(np.nan)
            post_63.append(np.nan)
            post_end.append(np.nan)
            continue

        def _fwd(h: int) -> float:
            target = ex_i + h
            if target >= n_days:
                return np.nan
            p_t = close_mat[target, c_i]
            if np.isnan(p_t):
                return np.nan
            return float(p_t / p_exit - 1.0)

        post_21.append(_fwd(21))
        post_63.append(_fwd(63))
        p_last = close_mat[-1, c_i]
        post_end.append(float(p_last / p_exit - 1.0) if not np.isnan(p_last) else np.nan)

    ep["post_exit_21d"] = post_21
    ep["post_exit_63d"] = post_63
    ep["post_exit_to_end"] = post_end

    def _classify(r: pd.Series) -> str:
        hr = r["held_return"]
        pr = r["post_exit_21d"]
        if pd.isna(pr):
            return "Open/End"
        if hr >= 0 and pr < 0:
            return "Optimal Exit (Gain -> Drop)"
        if hr >= 0 and pr >= 0:
            return "Sold Early (Gain -> More Gain)"
        if hr < 0 and pr < 0:
            return "Dodged Bullet (Loss -> Deeper Loss)"
        return "Whipsaw (Loss -> Rebound)"

    ep["Exit_Outcome"] = ep.apply(_classify, axis=1)
    return ep


def find_top_missed_opportunities(
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    core_signal: pd.DataFrame,
    clean_mask: pd.DataFrame,
    core_result: BacktestResult,
    top_k: int = 25,
) -> pd.DataFrame:
    """
    Identify the biggest compounding winners in the eligible liquid universe that the core
    strategy NEVER held — along with their full-window return, realized Sharpe, days eligible,
    and best Sharpe rank achieved (explaining WHY they weren't held!).
    """
    start = core_result.config.start_idx
    held_tickers = set(core_result.stock_pnl_df["Ticker"].tolist()) if not core_result.stock_pnl_df.empty else set()

    sub_closes = closes.iloc[start:]
    sub_rets = rets.iloc[start:]
    sub_mask = clean_mask.iloc[start:]
    sub_sig = core_signal.iloc[start:].where(sub_mask)
    # Cross-sectional rank (1 = highest Sharpe on each day)
    daily_ranks = sub_sig.rank(axis=1, ascending=False, method="min")

    daily_rf = (1.0 + DEFAULT_ANNUAL_RF) ** (1.0 / TRADING_DAYS) - 1.0
    n_years = max((sub_closes.index[-1] - sub_closes.index[0]).days / 365.25, 0.5)

    rows = []
    for sym in closes.columns:
        if sym in held_tickers:
            continue
        elig_days = int(sub_mask[sym].sum())
        if elig_days < 126:
            continue
        s = sub_closes[sym].dropna()
        if len(s) < 252:
            continue
        tot_ret = float(s.iloc[-1] / s.iloc[0] - 1.0)
        if tot_ret <= 0.50:
            continue
        sr = sub_rets[sym].dropna()
        ex = sr - daily_rf
        sh = float((ex.mean() / ex.std(ddof=1)) * np.sqrt(TRADING_DAYS)) if ex.std(ddof=1) > 0 else 0.0
        vol = float(sr.std(ddof=1) * np.sqrt(TRADING_DAYS))
        cagr = float((1.0 + tot_ret) ** (1.0 / n_years) - 1.0)
        best_rank = float(daily_ranks[sym].min()) if daily_ranks[sym].notna().any() else np.nan
        max_sharpe_sig = float(sub_sig[sym].max()) if sub_sig[sym].notna().any() else np.nan

        if np.isnan(best_rank):
            reason = "Never passed volatility/glitch filter"
        elif best_rank <= 25:
            reason = f"Close runner-up (peaked at Rank #{int(best_rank)})"
        elif vol > 0.70:
            reason = f"High vol ({vol:.0%}) lowered Sharpe (Rank #{int(best_rank)})"
        else:
            reason = f"Outranked by stronger Sharpe leaders (Rank #{int(best_rank)})"

        rows.append({
            "Ticker": sym,
            "Full_Window_Return": tot_ret,
            "CAGR": cagr,
            "Ending_10k_Value": round(10_000.0 * (1.0 + tot_ret), 2),
            "Realized_Sharpe": round(sh, 2),
            "Ann_Vol": vol,
            "Days_Eligible": elig_days,
            "Best_Sharpe_Rank": int(best_rank) if not np.isnan(best_rank) else None,
            "Peak_Signal_Sharpe": round(max_sharpe_sig, 2) if not np.isnan(max_sharpe_sig) else None,
            "Why_Not_Held": reason,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("Full_Window_Return", ascending=False).head(top_k).reset_index(drop=True)
