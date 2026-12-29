"""
High-CAGR / Low-Downside Research & Anti-Overfit Torture Lab (Target: ~100% CAGR, MDD <= -20%, Calmar >= 5.0).

Key Discovery from Round 1:
  - Naive daily CPPI (m=12, floor=18%) starts selling on tiny -2% dips, causing cash-lock whipsaw
    (crushing Sharpe 1.86 -> 1.40 and CAGR +107% -> +52%).
  - Smooth Monthly/Bi-Weekly Moreira-Muir (2017) Downside-Vol-Managed Scaling
    `scale(t) = min(L_max, port_vol_target / realized_downside_vol_20d(t-lag))`
    avoids whipsaw, automatically runs 1.5x-2.0x in low-vol bull markets (net 6.5%/yr borrow!),
    and automatically drops BELOW 1.0x into T-bills during volatility spikes & crashes!

Tests BOTH:
  Track 1: Strictly 1.00x Unlevered Cash Account (ZERO Margin!)
  Track 2: Moreira-Muir Vol-Managed Reg-T Scaling (<= 2.00x Max Gross, Net 6.5%/yr Borrow, Exact Slippage!)
  Track 3: Brutal 9-Point Execution, Capacity, Deletion, Plateau, 2022 Bear & 20-Year Crash Torture!

Usage:
    python high_cagr_low_dd_lab.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from accelerator import detect_accelerator, gpu_rolling_metric
from backtest_engine import DEFAULT_ANNUAL_RF, TRADING_DAYS, compute_performance_metrics, compute_signal_library
from data_client import MassiveDataClient, build_eligibility_mask
from ensemble_engine import (
    MACRO_TREND_ETFS,
    SAFE_HAVEN_ETFS,
    get_six_distinct_sleeves,
    run_dynamic_downside_risk_parity,
    run_macro_etf_trend_sleeve,
)
from institutional_torture_lab import run_realistic_fill_sleeve
from sharpe_optimizer import BHSConfig, build_extended_signal_bank, run_bhs_strategy


def run_vol_managed_dual_allocator(
    ret_df: pd.DataFrame,
    cash_df: pd.DataFrame,
    base_priors: np.ndarray,
    lookback: int = 20,
    power: float = 1.5,
    rebal_days: int = 21,
    sortino_power: float = 1.0,
    deadband: float = 0.12,
    port_vol_target: float = 0.28,    # Target portfolio downside semi-vol!
    max_leverage: float = 2.00,       # 1.00 = Cash Account; up to 2.00 = US Reg-T Margin!
    risk_mode: str = "total",         # "total" | "downside"
    dual_sortino: bool = True,
    brake_check_days: int = 5,        # Mid-month asymmetric de-risk-only crash check (0=off)
    tail_dd_trigger: float = 0.0,     # Optional deep-tail guard (e.g. 0.12 = only trims if DD > 12%!)
    annual_borrow: float = 0.065,     # Realistic 6.5%/yr margin interest on borrowed portion
    slippage_bps: float = 5.0,
    execution_lag: int = 1,
    annual_rf: float = DEFAULT_ANNUAL_RF,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """
    Zero-Lookahead Moreira-Muir (2017) Downside-Vol-Managed Dual-Horizon Allocator.
    - When `max_leverage = 1.00`: identical to our verified cash-account engine.
    - When `max_leverage > 1.00` (Reg-T margin <= 2.00x): smoothly scales gross exposure up to
      `min(max_leverage, port_vol_target / realized_downside_vol_20d)` ONLY in calm uptrends,
      automatically drops below `1.00x` into T-bills during crashes, deducts exact `6.5%/yr`
      margin borrow on every dollar > `1.00x`, credits `4.45%` T-bills on cash < `1.00x`, and
      deducts exact L1 turnover slippage on every stock/sleeve/leverage rebalance!
    """
    daily_rf = (1.0 + annual_rf) ** (1.0 / TRADING_DAYS) - 1.0
    daily_borrow = (1.0 + annual_borrow) ** (1.0 / TRADING_DAYS) - 1.0
    M = ret_df.shape[1]
    priors = np.asarray(base_priors, dtype=np.float64)
    priors = priors / priors.sum()

    mp_r = max(10, min(12, lookback // 2))
    if risk_mode == "total":
        rvol = ret_df.rolling(lookback, min_periods=mp_r).std(ddof=1) * np.sqrt(TRADING_DAYS)
    else:
        rvol = np.sqrt((ret_df.clip(upper=0.0) ** 2).rolling(lookback, min_periods=mp_r).mean() * 2.0 * TRADING_DAYS)
    rvol = rvol.shift(execution_lag).clip(lower=0.055, upper=1.20).ffill().bfill()

    def _sm(win: int) -> pd.DataFrame:
        ex = ret_df - daily_rf
        mp = max(15, win // 3)
        so = (ex.rolling(win, min_periods=mp).mean() * TRADING_DAYS) / np.sqrt(
            (ex.clip(upper=0.0) ** 2).rolling(win, min_periods=mp).mean() * TRADING_DAYS
        ).clip(lower=0.06)
        return 0.35 + so.clip(-0.2, 4.0) * 0.45

    if dual_sortino and sortino_power > 0.0:
        mm = (0.5 * _sm(42) + 0.5 * _sm(126)).shift(execution_lag).clip(0.25, 2.50).ffill().bfill().values
        tilt = mm ** sortino_power
    else:
        tilt = np.ones_like(rvol.values)

    raw_inv = (priors[None, :] * tilt) / (rvol.values ** power)
    target_w_all = raw_inv / np.clip(raw_inv.sum(axis=1, keepdims=True), 1e-9, None)

    T = len(ret_df)
    R = ret_df.values
    w_curr = target_w_all[0].copy()
    scale_curr = min(1.0, max_leverage)
    ring_r = np.zeros(20, dtype=np.float64)
    ring_cnt = 0
    eq_hist = np.ones(T + 1, dtype=np.float64)
    pk_hist = np.ones(T + 1, dtype=np.float64)

    w_hist = np.zeros((T, M), dtype=np.float64)
    out_r = np.zeros(T, dtype=np.float64)
    lev_hist = np.zeros(T, dtype=np.float64)
    slip_rate = slippage_bps / 10_000.0

    for t in range(T):
        r_raw = float(np.dot(w_curr, R[t]))
        borrow_cost = max(0.0, scale_curr - 1.0) * daily_borrow
        cash_yield = max(0.0, 1.0 - scale_curr) * daily_rf
        day_r = scale_curr * r_raw - borrow_cost + cash_yield

        # Strictly causal realized drawdown observed at t - execution_lag
        obs_idx = max(0, t - execution_lag)
        obs_dd = max(0.0, 1.0 - eq_hist[obs_idx + 1] / max(1e-12, pk_hist[obs_idx + 1]))

        def _compute_scale() -> float:
            sc = max_leverage
            if port_vol_target > 0.0 and ring_cnt >= 20:
                pdv = float(np.sqrt(np.mean(np.minimum(ring_r, 0.0) ** 2) * 2.0 * TRADING_DAYS))
                if pdv > 1e-6:
                    sc = min(max_leverage, port_vol_target / pdv)
            # Optional Deep-Tail Guard: ONLY activates if drawdown exceeds `tail_dd_trigger` (e.g. -12%),
            # smoothly cutting leverage to 0.35x by -20% without EVER touching calm bull pullbacks!
            if tail_dd_trigger > 0.0 and obs_dd > tail_dd_trigger:
                frac = np.clip((0.20 - obs_dd) / max(0.02, 0.20 - tail_dd_trigger), 0.25, 1.0)
                sc = min(sc, max(0.35, frac * 1.0))
            return float(np.clip(sc, 0.20, max_leverage))

        is_reb = t > 0 and (t % rebal_days == 0)
        is_brk = brake_check_days > 0 and t > 0 and (t % brake_check_days == 0)

        if is_reb:
            new_w = target_w_all[t]
            scale_new = _compute_scale()
            l1 = float(np.abs(scale_new * new_w - scale_curr * w_curr).sum())
            if 0.5 * l1 >= deadband or abs(scale_new - scale_curr) >= 0.12:
                day_r -= l1 * slip_rate
                w_curr = new_w.copy()
                scale_curr = scale_new
        elif is_brk and ring_cnt >= 20:
            scale_cand = _compute_scale()
            # Asymmetric mid-month crash brake ONLY cuts exposure if risk spikes meaningfully!
            if scale_cand < scale_curr - 0.15:
                l1 = abs(scale_cand - scale_curr) * float(w_curr.sum())
                day_r -= l1 * slip_rate
                scale_curr = scale_cand

        ring_r[ring_cnt % 20] = r_raw
        ring_cnt += 1
        out_r[t] = day_r
        lev_hist[t] = scale_curr
        w_hist[t] = scale_curr * w_curr
        eq_hist[t + 1] = eq_hist[t] * (1.0 + day_r)
        pk_hist[t + 1] = max(pk_hist[t], eq_hist[t + 1])

    return (
        pd.Series(out_r, index=ret_df.index),
        pd.Series(lev_hist, index=ret_df.index),
        pd.DataFrame(w_hist, index=ret_df.index, columns=ret_df.columns),
    )


def main() -> None:
    t0 = time.time()
    acc = detect_accelerator()
    print("=" * 124)
    print("  v8.5 HIGH-CAGR / <= -20% DRAWDOWN FRONTIER: VOL-MANAGED DUAL-HORIZON & 9-POINT INSTITUTIONAL CRASH TORTURE")
    print(f"  [Compute] {acc.summary}")
    print("=" * 124)

    client = MassiveDataClient()
    closes, volumes, _ = client.load_market_data(refresh_api=False)
    extras = client.load_or_fetch_ohlcv_extras(closes)
    opens, vwaps = extras["opens"], extras["vwaps"]
    rets = closes.pct_change(fill_method=None)
    daily_rf = (1.0 + DEFAULT_ANNUAL_RF) ** (1.0 / TRADING_DAYS) - 1.0
    v60 = pd.DataFrame(gpu_rolling_metric(rets.values, 60, 0, 60, 0.0, "vol"), index=closes.index, columns=closes.columns)
    signals = compute_signal_library(closes, rets)
    clean_mask = build_eligibility_mask(closes, volumes, rets, exclude_etfs=False)
    bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, clean_mask, vol_60=v60)
    align_dt = closes.index[252 + 31]

    cfgs = get_six_distinct_sleeves(10_000.0, 5.0, 1, DEFAULT_ANNUAL_RF)
    s7 = run_macro_etf_trend_sleeve(closes, rets, "S7_SafeHaven_Crisis_21d", "SH", SAFE_HAVEN_ETFS, 2, 0.55, 0.80, 0.03, slippage_bps=5.0, align_start_date=align_dt)
    s8 = run_macro_etf_trend_sleeve(closes, rets, "S8_Macro_ETF_Trend_21d", "ME", MACRO_TREND_ETFS, 3, 0.45, 0.80, 0.04, slippage_bps=5.0, align_start_date=align_dt)
    cols8 = [c.name for c in cfgs] + [s7.name, s8.name]

    rm, cm = {}, {}
    for c in cfgs:
        r_c = run_bhs_strategy(closes, rets, v60, bank, lr12, lr6, clean_mask, c, align_start_date=align_dt)
        rm[c.name] = r_c.daily_returns; cm[c.name] = r_c.cash_weight
    rm[s7.name] = s7.daily_returns; rm[s8.name] = s8.daily_returns
    cm[s7.name] = s7.cash_weight; cm[s8.name] = s8.cash_weight
    rdf = pd.DataFrame(rm)[cols8].dropna()
    cdf = pd.DataFrame(cm)[cols8].reindex(rdf.index).ffill().fillna(0.0)
    spy = rets["SPY"].reindex(rdf.index).fillna(0.0)

    p7 = np.array([1, 1, 1, 1, 1, 1, 1, 0], float) / 7.0
    p_apex = np.array([0.22, 0.16, 0.16, 0.12, 0.12, 0.08, 0.07, 0.07])
    p_turbo = np.array([0.30, 0.30, 0.22, 0.05, 0.05, 0.00, 0.04, 0.04])
    p_turbo4 = np.array([0.30, 0.30, 0.25, 0.00, 0.00, 0.00, 0.15, 0.00])

    # ==========================================================================
    # PART 1: CLEAN GRID OF VOL-MANAGED DUAL-HORIZON CONFIGS (1.0x & <=2.0x REG-T!)
    # ==========================================================================
    print("\n" + "=" * 124)
    print("  PART 1: MOREIRA-MUIR VOL-MANAGED DUAL-HORIZON FRONTIER (1.00x CASH & <=2.00x REG-T NET 6.5% BORROW)")
    print("=" * 124)
    print(f"  {'Strategy Configuration':<48} | {'$10k End':>10} | {'CAGR':>7} | {'Sh':>5} | {'Sort':>5} | {'Cal':>5} | {'MDD':>6} | {'AvgL':>5} | {'IS/OOS':>11} | {'WY':>5}")
    print("  " + "-" * 124)

    grid_specs = [
        # --- 1.00x Unlevered Cash Account ---
        ("1.0x ZERO-OPT DUAL All-7 (VT15%)",             p7,       "total",    1.00, 0.15, 1.00, 0, 0.00),
        ("1.0x APEX-DUAL All-8 (VT0%)",                  p_apex,   "downside", 1.00, 0.00, 1.00, 0, 0.00),
        ("1.0x TURBO-DUAL All-8 (VT22%)",                p_turbo,  "downside", 0.75, 0.22, 1.00, 0, 0.00),
        ("1.0x TURBO-4 SHIELD S1-3+S7 (VT22%)",          p_turbo4, "downside", 0.75, 0.22, 1.00, 0, 0.00),
        ("1.0x TURBO-4 SHIELD S1-3+S7 (VT26%)",          p_turbo4, "downside", 0.75, 0.26, 1.00, 0, 0.00),
        # --- Vol-Managed Reg-T Margin (<= 2.00x, Net 6.5%/yr Borrow + Exact Slip!) ---
        ("REG-T ZERO-OPT All-7 (VT26%, <=2.0x)",         p7,       "total",    1.00, 0.26, 2.00, 0, 0.00),
        ("REG-T ZERO-OPT All-7 (VT28%, <=2.0x)",         p7,       "total",    1.00, 0.28, 2.00, 0, 0.00),
        ("REG-T ZERO-OPT All-7 (VT30%, <=2.0x, 5dBrk)",  p7,       "total",    1.00, 0.30, 2.00, 5, 0.00),
        ("REG-T ZERO-OPT All-7 (VT30%, <=2.0x, Tail12)", p7,       "total",    1.00, 0.30, 2.00, 5, 0.12),
        ("REG-T APEX-DUAL All-8 (VT24%, <=2.0x)",        p_apex,   "downside", 1.00, 0.24, 2.00, 0, 0.00),
        ("REG-T APEX-DUAL All-8 (VT26%, <=2.0x)",        p_apex,   "downside", 1.00, 0.26, 2.00, 0, 0.00),
        ("REG-T APEX-DUAL All-8 (VT28%, <=2.0x)",        p_apex,   "downside", 1.00, 0.28, 2.00, 0, 0.00),
        ("REG-T APEX-DUAL All-8 (VT28%, <=2.0x, 5dBrk)", p_apex,   "downside", 1.00, 0.28, 2.00, 5, 0.00),
        ("REG-T APEX-DUAL All-8 (VT28%, <=2.0x, Tail12)",p_apex,   "downside", 1.00, 0.28, 2.00, 5, 0.12),
        ("REG-T APEX-DUAL All-8 (VT30%, <=2.0x, Tail12)",p_apex,   "downside", 1.00, 0.30, 2.00, 5, 0.12),
        ("REG-T TURBO-DUAL All-8 (VT24%, <=1.75x)",      p_turbo,  "downside", 0.75, 0.24, 1.75, 0, 0.00),
        ("REG-T TURBO-DUAL All-8 (VT26%, <=1.75x)",      p_turbo,  "downside", 0.75, 0.26, 1.75, 0, 0.00),
        ("REG-T TURBO-DUAL All-8 (VT28%, <=2.0x, Tail12)",p_turbo, "downside", 0.75, 0.28, 2.00, 5, 0.12),
        ("REG-T TURBO-4 SHIELD (VT26%, <=1.60x)",        p_turbo4, "downside", 0.75, 0.26, 1.60, 0, 0.00),
        ("REG-T TURBO-4 SHIELD (VT28%, <=1.75x)",        p_turbo4, "downside", 0.75, 0.28, 1.75, 0, 0.00),
        ("REG-T TURBO-4 SHIELD (VT30%, <=1.75x, 5dBrk)", p_turbo4, "downside", 0.75, 0.30, 1.75, 5, 0.00),
        ("REG-T TURBO-4 SHIELD (VT30%, <=2.0x, Tail12)", p_turbo4, "downside", 0.75, 0.30, 2.00, 5, 0.12),
    ]

    all_rows = []
    for lbl, pr, rm_m, sp, vt, ml, brk, tail in grid_specs:
        sr, lv, _ = run_vol_managed_dual_allocator(
            rdf, cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 5.0, 1, DEFAULT_ANNUAL_RF,
        )
        m = compute_performance_metrics(sr, spy_returns=spy)
        wy = min(compute_performance_metrics(sr[sr.index.year == y], spy_returns=spy[spy.index.year == y])["Sharpe"] for y in sorted(sr.index.year.unique()))
        hit = " *** ~100% / <=20%!" if (m["CAGR"] >= 0.88 and m["Max_Drawdown"] >= -0.205) else (" <-- <=20% DD" if m["Max_Drawdown"] >= -0.201 else "")
        print(f"  {lbl:<48} | ${m['Final_Dollars']:>9,.0f} | {m['CAGR']:>+6.1%} | {m['Sharpe']:>5.2f} | {m['Sortino']:>5.2f} | {m['Calmar']:>5.2f} | {m['Max_Drawdown']:>5.1%} | {lv.mean():>4.2f}x | {m['IS_Sharpe']:>4.2f} / {m['OOS_Sharpe']:<4.2f} | {wy:>5.2f}{hit}")
        all_rows.append({
            "Strategy": lbl, "MaxLev": ml, "VT": vt, "Brk5d": brk, "TailDD": tail,
            "End10k": round(m["Final_Dollars"], 0), "CAGR": m["CAGR"], "Sharpe": m["Sharpe"],
            "Sortino": m["Sortino"], "Calmar": m["Calmar"], "MDD": m["Max_Drawdown"],
            "AvgLev": float(lv.mean()), "IS_Sh": m["IS_Sharpe"], "OOS_Sh": m["OOS_Sharpe"], "WorstYr": wy,
        })
    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(all_rows).to_csv("reports/high_cagr_low_dd_frontier.csv", index=False)

    # ==========================================================================
    # PART 2: BRUTAL 9-POINT INSTITUTIONAL TORTURE ON THE TOP 5 CANDIDATES!
    # ==========================================================================
    print("\n" + "=" * 124)
    print("  PART 2: BRUTAL 9-POINT EXECUTION, CAPACITY, DELETION, PLATEAU, 2022 BEAR & 20-YEAR CRASH TORTURE!")
    print("=" * 124)
    # Build realistic fill / slippage / lag / AUM=$25M sleeve matrices ONCE
    rm_open, rm_vwap, rm_25m, rm_l2, rm_30, rm_50 = {}, {}, {}, {}, {}, {}
    for cfg in cfgs:
        rm_open[cfg.name] = run_realistic_fill_sleeve(closes, rets, volumes, v60, bank, lr12, lr6, clean_mask, cfg, fill_prices=opens, base_slip_bps=5.0, align_start_date=align_dt)
        rm_vwap[cfg.name] = run_realistic_fill_sleeve(closes, rets, volumes, v60, bank, lr12, lr6, clean_mask, cfg, fill_prices=vwaps, base_slip_bps=5.0, align_start_date=align_dt)
        rm_25m[cfg.name]  = run_realistic_fill_sleeve(closes, rets, volumes, v60, bank, lr12, lr6, clean_mask, cfg, fill_prices=vwaps, aum_dollars=25_000_000.0 * 0.25, align_start_date=align_dt)
        rm_l2[cfg.name]   = run_bhs_strategy(closes, rets, v60, bank, lr12, lr6, clean_mask, BHSConfig(**{**cfg.__dict__, "execution_lag": 2, "slippage_bps": 10.0}), align_start_date=align_dt).daily_returns
        rm_30[cfg.name]   = run_bhs_strategy(closes, rets, v60, bank, lr12, lr6, clean_mask, BHSConfig(**{**cfg.__dict__, "slippage_bps": 30.0}), align_start_date=align_dt).daily_returns
        rm_50[cfg.name]   = run_bhs_strategy(closes, rets, v60, bank, lr12, lr6, clean_mask, BHSConfig(**{**cfg.__dict__, "slippage_bps": 50.0}), align_start_date=align_dt).daily_returns
    s7_30 = run_macro_etf_trend_sleeve(closes, rets, "S7", "SH", SAFE_HAVEN_ETFS, 2, 0.55, 0.80, 0.03, slippage_bps=30.0, align_start_date=align_dt).daily_returns
    s8_30 = run_macro_etf_trend_sleeve(closes, rets, "S8", "ME", MACRO_TREND_ETFS, 3, 0.45, 0.80, 0.04, slippage_bps=30.0, align_start_date=align_dt).daily_returns
    s7_50 = run_macro_etf_trend_sleeve(closes, rets, "S7", "SH", SAFE_HAVEN_ETFS, 2, 0.55, 0.80, 0.03, slippage_bps=50.0, align_start_date=align_dt).daily_returns
    s8_50 = run_macro_etf_trend_sleeve(closes, rets, "S8", "ME", MACRO_TREND_ETFS, 3, 0.45, 0.80, 0.04, slippage_bps=50.0, align_start_date=align_dt).daily_returns
    for dm, x7, x8 in [(rm_open, s7.daily_returns, s8.daily_returns), (rm_vwap, s7.daily_returns, s8.daily_returns), (rm_25m, s7.daily_returns, s8.daily_returns), (rm_l2, s7.daily_returns, s8.daily_returns), (rm_30, s7_30, s8_30), (rm_50, s7_50, s8_50)]:
        dm[s7.name] = x7; dm[s8.name] = x8
    rdf_open = pd.DataFrame(rm_open)[cols8].dropna()
    rdf_vwap = pd.DataFrame(rm_vwap)[cols8].dropna()
    rdf_25m  = pd.DataFrame(rm_25m)[cols8].dropna()
    rdf_l2   = pd.DataFrame(rm_l2)[cols8].dropna()
    rdf_30   = pd.DataFrame(rm_30)[cols8].dropna()
    rdf_50   = pd.DataFrame(rm_50)[cols8].dropna()

    # 20-Year Multi-Cycle (2007-2026) ETF Panel
    df20 = pd.read_parquet("data/macro_20y.parquet").astype("float64")
    rt20 = df20.pct_change(fill_method=None)
    rf20 = 0.025
    sl20 = [
        run_macro_etf_trend_sleeve(df20, rt20, "M1", "US Eq", ["SPY", "QQQ", "IWM"], 2, 0.55, 0.50, 0.01, slippage_bps=5.0, annual_rf=rf20, align_start_date=pd.Timestamp("2007-06-01")),
        run_macro_etf_trend_sleeve(df20, rt20, "M2", "Sec", ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB"], 2, 0.55, 0.70, 0.02, slippage_bps=5.0, annual_rf=rf20, align_start_date=pd.Timestamp("2007-06-01")),
        run_macro_etf_trend_sleeve(df20, rt20, "M3", "Def", ["XLU", "XLP", "XLV", "VNQ"], 2, 0.55, 0.50, 0.01, slippage_bps=5.0, annual_rf=rf20, align_start_date=pd.Timestamp("2007-06-01")),
        run_macro_etf_trend_sleeve(df20, rt20, "M4", "Intl", ["EFA", "EEM"], 2, 0.55, 0.50, 0.01, slippage_bps=5.0, annual_rf=rf20, align_start_date=pd.Timestamp("2007-06-01")),
        run_macro_etf_trend_sleeve(df20, rt20, "M5", "Safe", ["GLD", "SLV", "TLT", "IEF", "UUP", "DBC"], 2, 0.55, 0.60, 0.01, slippage_bps=5.0, annual_rf=rf20, align_start_date=pd.Timestamp("2007-06-01")),
        run_macro_etf_trend_sleeve(df20, rt20, "M6", "Bond", ["TLT", "IEF", "SHY", "LQD", "HYG"], 2, 0.55, 0.50, 0.005, slippage_bps=5.0, annual_rf=rf20, align_start_date=pd.Timestamp("2007-06-01")),
    ]
    rdf20 = pd.DataFrame({s.name: s.daily_returns for s in sl20}).dropna()
    cdf20 = pd.DataFrame({s.name: s.cash_weight for s in sl20}).reindex(rdf20.index).ffill().fillna(0.0)
    spy20 = rt20["SPY"].reindex(rdf20.index).fillna(0.0)

    # 5-Year (2022-2026 incl. 2022 Bear!) 5,105-stock sleeves
    sh60 = pd.DataFrame(gpu_rolling_metric(rets.values, 60, 0, 50, daily_rf, "sharpe"), index=closes.index, columns=closes.columns)
    sh126 = pd.DataFrame(gpu_rolling_metric(rets.values, 126, 10, 90, daily_rf, "sharpe"), index=closes.index, columns=closes.columns)
    so60 = pd.DataFrame(gpu_rolling_metric(rets.values, 60, 0, 50, daily_rf, "sortino"), index=closes.index, columns=closes.columns)
    lr_ad = lr12.fillna(lr6).fillna(np.log((closes / closes.shift(60)).clip(lower=0.05)))
    b5 = {}
    for k, df_k in bank.items():
        if "Sortino" in k: b5[k] = df_k.fillna(so60)
        elif "LowVol" in k: b5[k] = df_k.fillna(sh60 * (0.30 / v60.clip(0.14, 1.50)).pow(0.55))
        elif "Pullback" in k:
            r10 = closes.pct_change(10, fill_method=None).clip(-0.35, 0.50)
            b5[k] = df_k.fillna(sh126.fillna(sh60) * (1.0 - 1.5 * r10).clip(0.4, 1.8))
        else: b5[k] = df_k.fillna(sh126).fillna(sh60)
    align_5 = closes.index[65]
    rm5, cm5 = {}, {}
    for cfg in cfgs:
        r5 = run_bhs_strategy(closes, rets, v60, b5, lr_ad, lr6, clean_mask, BHSConfig(**{**cfg.__dict__, "start_idx": 62}), align_start_date=align_5)
        rm5[cfg.name] = r5.daily_returns; cm5[cfg.name] = r5.cash_weight
    # Causal 60d SafeHaven/Macro ETF for 2022
    def _etf5(tks: list[str], tn: int, mw: float) -> pd.Series:
        cc = [t for t in tks if t in closes.columns]; px = closes[cc]; rt = rets[cc].fillna(0.0)
        sh = (rt.rolling(126, min_periods=50).mean() / rt.rolling(126, min_periods=50).std(ddof=1).clip(lower=1e-4)) * np.sqrt(TRADING_DAYS)
        mm = px / px.shift(60) - 1.0; vv = rt.rolling(45, min_periods=30).std(ddof=1).clip(lower=0.05) * np.sqrt(TRADING_DAYS)
        trs = []
        for off in (0, 5, 10, 15):
            pr = np.zeros(len(closes)); w = np.zeros(len(cc)); pend = None; pd_d = -1; st = 62 + off
            for t in range(st, len(closes)):
                dr = float(np.dot(w, rt.iloc[t].values)) + max(0.0, 1.0 - float(w.sum())) * daily_rf
                if pend is not None and t == pd_d:
                    dr -= 0.5 * float(np.abs(pend - w).sum()) * (10.0 / 10_000.0); w = pend.copy(); pend = None
                if t > st: pr[t] = dr
                if (t - st) % 21 == 0 and t < len(closes) - 1:
                    sc_v = sh.iloc[t].values; mm_v = mm.iloc[t].values; v_v = vv.iloc[t].values
                    ix = np.where((~np.isnan(sc_v)) & (~np.isnan(mm_v)) & (sc_v >= 0.8) & (mm_v > 0.02))[0]
                    nw = np.zeros(len(cc))
                    if len(ix) > 0:
                        top = ix[np.argsort(sc_v[ix])[::-1][:tn]]
                        iv = (1.0 / v_v[top]) / np.sum(1.0 / v_v[top])
                        nw[top] = np.minimum(iv * min(1.0, len(top) * mw), mw)
                    pend = nw; pd_d = t + 1
            trs.append(pd.Series(pr[st + 1 :], index=closes.index[st + 1 :]))
        cr = pd.concat(trs, axis=1).dropna().mean(axis=1)
        return cr.loc[cr.index >= align_5]
    rm5[s7.name] = _etf5(SAFE_HAVEN_ETFS, 2, 0.55); rm5[s8.name] = _etf5(MACRO_TREND_ETFS, 3, 0.45)
    cm5[s7.name] = pd.Series(0.5, index=rm5[s7.name].index); cm5[s8.name] = pd.Series(0.5, index=rm5[s8.name].index)
    rdf5 = pd.DataFrame(rm5)[cols8].dropna(); cdf5 = pd.DataFrame(cm5)[cols8].reindex(rdf5.index).ffill().fillna(0.0)
    spy5 = rets["SPY"].reindex(rdf5.index).fillna(0.0)

    # 20-Trial Random 20%-Stock-Deletion Universes
    rng_d = np.random.default_rng(8500)
    eq_tk = [c for c in closes.columns if c not in SAFE_HAVEN_ETFS and c not in MACRO_TREND_ETFS and c != "SPY"]
    del_rdfs = []
    for _ in range(20):
        drop_c = rng_d.choice(eq_tk, size=int(0.20 * len(eq_tk)), replace=False)
        ms = clean_mask.copy(); ms[drop_c] = False
        r_d = {c.name: run_bhs_strategy(closes, rets, v60, bank, lr12, lr6, ms, c, align_start_date=align_dt).daily_returns for c in cfgs}
        r_d[s7.name] = s7.daily_returns; r_d[s8.name] = s8.daily_returns
        del_rdfs.append(pd.DataFrame(r_d)[cols8].dropna())

    finalists = [
        ("1.0x TURBO-4 SHIELD (S1-3+S7, VT22%)",        p_turbo4, "downside", 0.75, 0.22, 1.00, 0, 0.00),
        ("REG-T ZERO-OPT All-7 (VT28%, <=2.0x)",        p7,       "total",    1.00, 0.28, 2.00, 0, 0.00),
        ("REG-T APEX-DUAL All-8 (VT26%, <=2.0x)",       p_apex,   "downside", 1.00, 0.26, 2.00, 0, 0.00),
        ("REG-T APEX-DUAL All-8 (VT28%, <=2.0x, 5dBrk)",p_apex,   "downside", 1.00, 0.28, 2.00, 5, 0.00),
        ("REG-T TURBO-4 SHIELD (VT28%, <=1.75x)",       p_turbo4, "downside", 0.75, 0.28, 1.75, 0, 0.00),
        ("REG-T TURBO-DUAL All-8 (VT26%, <=1.75x)",     p_turbo,  "downside", 0.75, 0.26, 1.75, 0, 0.00),
    ]

    t_rows = []
    for lbl, pr, rm_m, sp, vt, ml, brk, tail in finalists:
        print(f"\n  >>> 9-POINT TORTURE: {lbl}")
        s_b, lv_b, _ = run_vol_managed_dual_allocator(rdf,      cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 5.0, 1, DEFAULT_ANNUAL_RF)
        s_o, _, _    = run_vol_managed_dual_allocator(rdf_open, cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 5.0, 1, DEFAULT_ANNUAL_RF)
        s_v, _, _    = run_vol_managed_dual_allocator(rdf_vwap, cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 5.0, 1, DEFAULT_ANNUAL_RF)
        s_25, _, _   = run_vol_managed_dual_allocator(rdf_25m,  cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 10.0, 1, DEFAULT_ANNUAL_RF)
        s_l2, _, _   = run_vol_managed_dual_allocator(rdf_l2,   cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 10.0, 2, DEFAULT_ANNUAL_RF)
        s_30, _, _   = run_vol_managed_dual_allocator(rdf_30,   cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 30.0, 1, DEFAULT_ANNUAL_RF)
        s_50, _, _   = run_vol_managed_dual_allocator(rdf_50,   cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 50.0, 1, DEFAULT_ANNUAL_RF)
        s_5y, _, _   = run_vol_managed_dual_allocator(rdf5,     cdf5, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 5.0, 1, DEFAULT_ANNUAL_RF)
        s_20, _, _   = run_vol_managed_dual_allocator(rdf20,    cdf20, np.ones(6)/6.0, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.045, 5.0, 1, rf20)

        # 20x Delete 20% US Stocks!
        d_cagr, d_mdd, d_sh = [], [], []
        for rdf_d in del_rdfs:
            sd, _, _ = run_vol_managed_dual_allocator(rdf_d, cdf, pr, 20, 1.5, 21, sp, 0.12, vt, ml, rm_m, True, brk, tail, 0.065, 5.0, 1, DEFAULT_ANNUAL_RF)
            md = compute_performance_metrics(sd, spy_returns=spy)
            d_cagr.append(md["CAGR"]); d_mdd.append(md["Max_Drawdown"]); d_sh.append(md["Sharpe"])

        # 27-Neighbor Parameter Plateau (VT x lb x deadband)!
        pl_cal, pl_cagr, pl_mdd = [], [], []
        for vt_p in (vt - 0.03, vt, vt + 0.03):
            for lb_p in (15, 20, 30):
                for db_p in (0.08, 0.12, 0.16):
                    sp_r, _, _ = run_vol_managed_dual_allocator(rdf, cdf, pr, lb_p, 1.5, 21, sp, db_p, max(0.10, vt_p), ml, rm_m, True, brk, tail, 0.065, 5.0, 1, DEFAULT_ANNUAL_RF)
                    mp = compute_performance_metrics(sp_r, spy_returns=spy)
                    pl_cal.append(mp["Calmar"]); pl_cagr.append(mp["CAGR"]); pl_mdd.append(mp["Max_Drawdown"])

        mb, mo, mv, m25, ml2, m30, m50 = [compute_performance_metrics(x, spy_returns=spy) for x in (s_b, s_o, s_v, s_25, s_l2, s_30, s_50)]
        m5y = compute_performance_metrics(s_5y, spy_returns=spy5)
        m20 = compute_performance_metrics(s_20, spy_returns=spy20, annual_rf=rf20)
        r22 = float((1.0 + s_5y[s_5y.index.year == 2022]).prod() - 1.0)
        r08 = float((1.0 + s_20.loc["2008-01-01":"2009-03-31"]).prod() - 1.0)
        rcov = float((1.0 + s_20.loc["2020-02-19":"2020-04-30"]).prod() - 1.0)
        wy = min(compute_performance_metrics(s_b[s_b.index.year == y], spy_returns=spy[spy.index.year == y])["Sharpe"] for y in sorted(s_b.index.year.unique()))

        print(f"      Base Close(t+1): ${mb['Final_Dollars']:>10,.0f} | CAGR {mb['CAGR']:>+6.1%} | Sh {mb['Sharpe']:.2f} | Sort {mb['Sortino']:.2f} | Cal {mb['Calmar']:.2f} | MDD {mb['Max_Drawdown']:>6.1%} | IS {mb['IS_Sharpe']:.2f}/OOS {mb['OOS_Sharpe']:.2f} | WY {wy:.2f} | AvgL {lv_b.mean():.2f}x")
        print(f"      REAL Open/VWAP:  Open {mo['CAGR']:>+6.1%} (Sh {mo['Sharpe']:.2f}, MDD {mo['Max_Drawdown']:.1%}) | VWAP {mv['CAGR']:>+6.1%} (Sh {mv['Sharpe']:.2f}, MDD {mv['Max_Drawdown']:.1%}) | $25M AUM {m25['CAGR']:>+6.1%} (Sh {m25['Sharpe']:.2f}, MDD {m25['Max_Drawdown']:.1%})")
        print(f"      Lag2 / 30 / 50:  Lag2 {ml2['CAGR']:>+6.1%} (Sh {ml2['Sharpe']:.2f}, MDD {ml2['Max_Drawdown']:.1%}) | 30bp {m30['CAGR']:>+6.1%} (Sh {m30['Sharpe']:.2f}, MDD {m30['Max_Drawdown']:.1%}) | 50bp {m50['CAGR']:>+6.1%} (Sh {m50['Sharpe']:.2f}, MDD {m50['Max_Drawdown']:.1%})")
        print(f"      20x Del 20% Stk: Med CAGR {np.median(d_cagr):>+6.1%} | Med Sh {np.median(d_sh):.2f} | Med MDD {np.median(d_mdd):>6.1%} | Worst-of-20 MDD {np.min(d_mdd):>6.1%}")
        print(f"      27-Nbr Plateau:  Med CAGR {np.median(pl_cagr):>+6.1%} | Med Cal {np.median(pl_cal):.2f} | Med MDD {np.median(pl_mdd):>6.1%} | Worst MDD {np.min(pl_mdd):>6.1%}")
        print(f"      5Y+2022 / 20Y:   5Y+22 Sh {m5y['Sharpe']:.2f}, 2022 {r22:>+5.1%}, 5Y MDD {m5y['Max_Drawdown']:>6.1%} | 20Y MDD {m20['Max_Drawdown']:>6.1%} (vs SPY -55.2%!), GFC {r08:>+5.1%}, COVID {rcov:>+5.1%}")

        t_rows.append({
            "Finalist": lbl, "MaxLev": ml, "AvgLev": float(lv_b.mean()), "End10k": round(mb["Final_Dollars"], 0),
            "CAGR": mb["CAGR"], "Sharpe": mb["Sharpe"], "Sortino": mb["Sortino"], "Calmar": mb["Calmar"], "MDD": mb["Max_Drawdown"],
            "IS_Sh": mb["IS_Sharpe"], "OOS_Sh": mb["OOS_Sharpe"], "WorstYr": wy,
            "Open_CAGR": mo["CAGR"], "Open_MDD": mo["Max_Drawdown"],
            "VWAP_CAGR": mv["CAGR"], "VWAP_MDD": mv["Max_Drawdown"],
            "AUM25M_CAGR": m25["CAGR"], "AUM25M_MDD": m25["Max_Drawdown"],
            "Lag2_CAGR": ml2["CAGR"], "Lag2_MDD": ml2["Max_Drawdown"],
            "Slip30_CAGR": m30["CAGR"], "Slip30_MDD": m30["Max_Drawdown"],
            "Slip50_CAGR": m50["CAGR"], "Slip50_MDD": m50["Max_Drawdown"],
            "Del20_Med_CAGR": float(np.median(d_cagr)), "Del20_Med_MDD": float(np.median(d_mdd)), "Del20_Worst_MDD": float(np.min(d_mdd)),
            "Plateau_Med_CAGR": float(np.median(pl_cagr)), "Plateau_Med_Calmar": float(np.median(pl_cal)), "Plateau_Med_MDD": float(np.median(pl_mdd)),
            "Bear2022_Ret": r22, "Bear2022_5Y_MDD": m5y["Max_Drawdown"],
            "Cycle20Y_MDD": m20["Max_Drawdown"], "GFC2008_Ret": r08, "COVID2020_Ret": rcov,
        })

    pd.DataFrame(t_rows).to_csv("reports/high_cagr_low_dd_torture.csv", index=False)
    print("\n" + "=" * 124)
    print(f"  v8.5 HIGH-CAGR / LOW-DD TORTURE COMPLETE in {time.time() - t0:.1f}s! Saved -> reports/high_cagr_low_dd_torture.csv")
    print("=" * 124)


if __name__ == "__main__":
    main()
