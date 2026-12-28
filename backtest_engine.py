"""
Institutional-Grade Vectorized Daily Mark-to-Market Sharpe Backtesting Engine.

Key fixes & upgrades over legacy main.py:
1. Daily mark-to-market compounding (true daily equity, daily drawdown, daily Sharpe/Sortino/Calmar).
2. Exact turnover-based slippage (costs charged ONLY on traded weight deltas, not on held positions).
3. Realistic execution lag support (T+0 MOC vs T+1 next-day execution to verify zero lookahead).
4. Proper delisting / missing-bar handling (liquidates to cash at last valid bar with optional
   delisting penalty instead of silently dropping losers via `.dropna()`).
5. Risk-free T-bill yield earned on uninvested cash / risk-off exposure.
6. Supports flexible signals (Raw Sharpe, Skip-Period Sharpe, Sortino, FIP-Sharpe, Idiosyncratic
   Sharpe, Multi-Horizon Blend), rank-slice selection (`rank_start:rank_end` for Held vs Not-Held
   bucket comparisons), ticker exclusion (`exclude_tickers` for Leave-One-Out counterfactuals),
   hysteresis rank buffers, inverse-vol weighting, SPY trend filter, and Barroso-Santa-Clara
   realized-volatility targeting.
7. Tracks exact daily per-stock compounded P&L attribution, holding intervals, and turnover.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_ANNUAL_RF = 0.0445


@dataclass
class BacktestConfig:
    name: str
    rebalance_days: int = 21
    top_n: int = 10
    rank_start: int = 0                 # 0-indexed slice start (0 = #1 highest score)
    rank_end: Optional[int] = None      # If set, selects ranks [rank_start, rank_end)
    select_bottom: bool = False         # If True, selects LOWEST scores (worst Sharpe)
    equal_weight_all: bool = False      # If True, holds ALL eligible stocks equally weighted
    weighting: str = "equal"            # "equal" | "inv_vol" | "score"
    slippage_bps: float = 5.0           # Per side (10 bps round-trip on 100% turnover)
    execution_lag: int = 1              # 0 = MOC same day, 1 = next trading day close
    start_idx: int = 252                # Common aligned start index across strategies
    rebalance_offset: int = 0           # Offset inside rebalance cycle (tests timing luck)
    annual_rf: float = DEFAULT_ANNUAL_RF
    min_score: Optional[float] = 0.0    # Require positive Sharpe (else sit in RF cash)
    rank_buffer: Optional[int] = None   # Hysteresis: keep held stocks if still in top `rank_buffer`
    vol_target: Optional[float] = None  # E.g. 0.20 -> scale gross exposure to target 20% ann vol
    vol_lookback: int = 20
    max_leverage: float = 1.0           # Cap at 1.0 (no margin borrowing by default)
    exclude_tickers: set[str] = field(default_factory=set)
    initial_capital: float = 10_000.0
    delisting_loss: float = 0.15        # Penalty if a held stock permanently disappears mid-hold


@dataclass
class BacktestResult:
    config: BacktestConfig
    daily_returns: pd.Series
    equity_curve: pd.Series             # Normalized to 1.0 at start
    dollar_equity: pd.Series            # Compounded dollar balance from initial_capital
    drawdown_curve: pd.Series
    cash_weight: pd.Series
    turnover_series: pd.Series
    trades_df: pd.DataFrame             # Rebalance-level log
    holding_intervals_df: pd.DataFrame  # Per-position entry/exit episodes (for held vs post-exit analysis)
    stock_pnl_df: pd.DataFrame          # Per-stock compounded P&L & holding stats
    metrics: dict[str, float]


def compute_signal_library(
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    annual_rf: float = DEFAULT_ANNUAL_RF,
) -> dict[str, pd.DataFrame]:
    """
    Precompute a rich library of Sharpe & risk-adjusted momentum signals (strictly causal).
    Automatically offloads rolling Sharpe & Sortino kernels to GPU (OpenCL) when available!
    """
    from accelerator import gpu_rolling_metric

    daily_rf = (1.0 + annual_rf) ** (1.0 / TRADING_DAYS) - 1.0
    ex = rets - daily_rf
    sqrt_td = np.sqrt(TRADING_DAYS)
    r_vals = rets.values
    idx, cols = rets.index, rets.columns

    def _roll_sig(lb: int, skip: int, mode: str) -> pd.DataFrame:
        mp = max(15, int(lb * 0.8))
        arr = gpu_rolling_metric(r_vals, lookback=lb, skip_days=skip, min_periods=mp, daily_rf=daily_rf, mode=mode)
        if arr is not None:
            return pd.DataFrame(arr, index=idx, columns=cols)
        ex_s = ex.shift(skip) if skip > 0 else ex
        if mode == "sharpe":
            mu = ex_s.rolling(lb, min_periods=mp).mean()
            sd = ex_s.rolling(lb, min_periods=mp).std(ddof=1).replace(0, np.nan)
            return sqrt_td * (mu / sd)
        down_sq = np.minimum(ex_s, 0.0) ** 2
        dd = np.sqrt(down_sq.rolling(lb, min_periods=mp).mean()).replace(0, np.nan)
        mu = ex_s.rolling(lb, min_periods=mp).mean()
        return sqrt_td * (mu / dd)

    signals: dict[str, pd.DataFrame] = {}

    # 1. Classic Trailing Sharpe across lookbacks (GPU-accelerated!)
    for lb in (20, 40, 60, 90, 126, 189, 252):
        signals[f"Sharpe_{lb}d"] = _roll_sig(lb, 0, "sharpe")

    # 2. Skip-Period Sharpe (avoids short-term reversal — classic 12-1 & 6-1, GPU-accelerated!)
    for lb, sk in ((63, 5), (126, 10), (126, 21), (189, 21), (252, 21)):
        signals[f"SkipSharpe_{lb}_{sk}"] = _roll_sig(lb - sk, sk, "sharpe")

    # 3. Sortino & Skip-Sortino (penalizes downside variance only, GPU-accelerated!)
    for lb, sk, name in (
        (60, 0, "Sortino_60d"),
        (126, 0, "Sortino_126d"),
        (252, 0, "Sortino_252d"),
        (252, 21, "SkipSortino_252_21"),
    ):
        signals[name] = _roll_sig(lb - sk, sk, "sortino")

    # 4. Frog-in-the-Pan (FIP) Smoothness-Adjusted Skip-Sharpe
    pos_frac = (rets.shift(21) > 0).rolling(231, min_periods=185).mean()
    signals["FIP_SkipSharpe_252_21"] = signals["SkipSharpe_252_21"] * pos_frac

    # 5. Idiosyncratic Sharpe (beta-neutral residual Sharpe vs SPY)
    if "SPY" in rets.columns:
        spy_s = rets["SPY"].shift(21)
        spy_var = spy_s.rolling(231, min_periods=185).var().replace(0, np.nan)
        r_s = rets.shift(21)
        cov_spy = r_s.rolling(231, min_periods=185).cov(spy_s)
        beta = cov_spy.div(spy_var, axis=0)
        resid = r_s - beta.mul(spy_s, axis=0)
        signals["IdioSharpe_252_21"] = (
            sqrt_td
            * resid.rolling(231, min_periods=185).mean()
            / resid.rolling(231, min_periods=185).std(ddof=1).replace(0, np.nan)
        )

    # 6. Multi-Horizon Rank-Blended Sharpe
    signals["Blend_Skip_Sharpe"] = (
        0.50 * signals["SkipSharpe_252_21"].rank(axis=1, pct=True)
        + 0.30 * signals["SkipSharpe_126_10"].rank(axis=1, pct=True)
        + 0.20 * signals["FIP_SkipSharpe_252_21"].rank(axis=1, pct=True)
    )

    return signals


def compute_performance_metrics(
    daily_returns: pd.Series,
    spy_returns: Optional[pd.Series] = None,
    annual_rf: float = DEFAULT_ANNUAL_RF,
    turnover_series: Optional[pd.Series] = None,
    slippage_bps: float = 5.0,
    initial_capital: float = 10_000.0,
) -> dict[str, float]:
    """Compute institutional performance & risk metrics from daily return series."""
    sr = daily_returns.dropna()
    if len(sr) < 5:
        return {}

    daily_rf = (1.0 + annual_rf) ** (1.0 / TRADING_DAYS) - 1.0
    eq = (1.0 + sr).cumprod()
    n_years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1.0 / TRADING_DAYS)

    total_ret = float(eq.iloc[-1] - 1.0)
    final_dollars = float(initial_capital * eq.iloc[-1])
    cagr = float(eq.iloc[-1] ** (1.0 / n_years) - 1.0) if eq.iloc[-1] > 0 else -1.0
    ann_vol = float(sr.std(ddof=1) * np.sqrt(TRADING_DAYS))

    ex = sr - daily_rf
    sharpe = float((ex.mean() / ex.std(ddof=1)) * np.sqrt(TRADING_DAYS)) if ex.std(ddof=1) > 0 else 0.0

    downside = np.minimum(ex, 0.0)
    down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS))
    sortino = float((ex.mean() * TRADING_DAYS) / down_dev) if down_dev > 0 else 0.0

    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    # Max drawdown duration in trading days
    is_underwater = dd < 0
    max_dd_days = 0
    cur_days = 0
    for uw in is_underwater:
        if uw:
            cur_days += 1
            if cur_days > max_dd_days:
                max_dd_days = cur_days
        else:
            cur_days = 0

    daily_win_rate = float((sr > 0).mean())
    gains = sr[sr > 0].sum()
    losses = abs(sr[sr < 0].sum())
    profit_factor = float(gains / losses) if losses > 0 else np.inf

    var_95 = float(np.percentile(sr, 5))
    cvar_95 = float(sr[sr <= var_95].mean()) if (sr <= var_95).any() else var_95

    # In-Sample (first half) vs Out-of-Sample (second half) stability
    mid = len(sr) // 2
    def _half_stats(sub: pd.Series) -> tuple[float, float]:
        sub_eq = (1.0 + sub).cumprod()
        sub_yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 0.1)
        sub_cagr = float(sub_eq.iloc[-1] ** (1.0 / sub_yrs) - 1.0) if sub_eq.iloc[-1] > 0 else -1.0
        sub_ex = sub - daily_rf
        sub_sh = float((sub_ex.mean() / sub_ex.std(ddof=1)) * np.sqrt(TRADING_DAYS)) if sub_ex.std(ddof=1) > 0 else 0.0
        return sub_cagr, sub_sh

    is_cagr, is_sharpe = _half_stats(sr.iloc[:mid])
    oos_cagr, oos_sharpe = _half_stats(sr.iloc[mid:])

    # Benchmark-relative metrics
    beta, ann_alpha, info_ratio = np.nan, np.nan, np.nan
    if spy_returns is not None:
        spy_a = spy_returns.reindex(sr.index).fillna(0.0)
        cov = np.cov(sr.values, spy_a.values)
        if cov[1, 1] > 0:
            beta = float(cov[0, 1] / cov[1, 1])
            ann_alpha = float(((sr.mean() - daily_rf) - beta * (spy_a.mean() - daily_rf)) * TRADING_DAYS)
        active = sr - spy_a
        if active.std(ddof=1) > 0:
            info_ratio = float((active.mean() / active.std(ddof=1)) * np.sqrt(TRADING_DAYS))

    avg_to = float(turnover_series.mean()) if turnover_series is not None and len(turnover_series) > 0 else 0.0
    ann_to = float(turnover_series.sum() / n_years) if turnover_series is not None and len(turnover_series) > 0 else 0.0
    est_cost_drag = ann_to * (2.0 * slippage_bps / 10_000.0)

    # Simple (non-compounded) total return vs Compounded total return
    simple_total_ret = float(sr.sum())
    compound_bonus = total_ret - simple_total_ret

    return {
        "Total_Return": total_ret,
        "Final_Dollars": final_dollars,
        "Simple_Total_Return": simple_total_ret,
        "Compound_Bonus_Return": compound_bonus,
        "CAGR": cagr,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Calmar": calmar,
        "Max_Drawdown": max_dd,
        "Max_DD_Days": float(max_dd_days),
        "Daily_Win_Rate": daily_win_rate,
        "Profit_Factor": profit_factor,
        "VaR_95": var_95,
        "CVaR_95": cvar_95,
        "IS_CAGR": is_cagr,
        "IS_Sharpe": is_sharpe,
        "OOS_CAGR": oos_cagr,
        "OOS_Sharpe": oos_sharpe,
        "Beta_SPY": beta,
        "Alpha_SPY": ann_alpha,
        "Info_Ratio_SPY": info_ratio,
        "Avg_Rebal_Turnover": avg_to,
        "Ann_Turnover": ann_to,
        "Est_Ann_Cost_Drag": est_cost_drag,
        "Years": n_years,
    }


def run_backtest(
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    score_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    config: BacktestConfig,
    vol_df: Optional[pd.DataFrame] = None,
    regime_series: Optional[pd.Series] = None,
    track_attribution: bool = True,
) -> BacktestResult:
    """
    Run a vectorized-core daily mark-to-market backtest with exact turnover slippage,
    execution lag, delisting protection, risk-free cash yield, and per-stock attribution.
    """
    dates = closes.index
    cols = closes.columns.to_numpy()
    n_days, n_cols = closes.shape
    daily_rf = (1.0 + config.annual_rf) ** (1.0 / TRADING_DAYS) - 1.0

    ret_mat = rets.values
    close_mat = closes.values
    masked_scores = score_df.where(mask_df)
    if config.exclude_tickers:
        ex_list = [t for t in config.exclude_tickers if t in masked_scores.columns]
        if ex_list:
            masked_scores = masked_scores.copy()
            masked_scores[ex_list] = np.nan

    score_mat = masked_scores.values
    mask_mat = mask_df.values.copy()
    if config.exclude_tickers:
        ex_mask = np.isin(cols, list(config.exclude_tickers))
        mask_mat[:, ex_mask] = False

    vol_mat = vol_df.values if vol_df is not None else None
    reg_arr = regime_series.reindex(dates).fillna(False).values if regime_series is not None else None

    # Precompute last valid trading day index for each ticker to detect permanent delistings
    valid_close = ~np.isnan(close_mat)
    last_valid_idx = np.where(valid_close.any(axis=0), n_days - 1 - np.argmax(valid_close[::-1], axis=0), -1)

    start = config.start_idx + config.rebalance_offset
    rebal_set = set(range(start, n_days - 1, config.rebalance_days))

    w_curr = np.zeros(n_cols, dtype=np.float64)
    pending_w: Optional[np.ndarray] = None
    pending_day = -1
    pending_meta: dict = {}

    port_rets = np.zeros(n_days, dtype=np.float64)
    cash_weights = np.ones(n_days, dtype=np.float64)
    turnover_records: dict[pd.Timestamp, float] = {}
    trade_log: list[dict] = []

    # Per-stock attribution accumulators
    stock_cum_dollar_pnl = np.zeros(n_cols, dtype=np.float64)
    stock_days_held = np.zeros(n_cols, dtype=np.int64)
    stock_entries = np.zeros(n_cols, dtype=np.int64)
    active_intervals: dict[int, dict] = {}
    completed_intervals: list[dict] = []

    held_idx_set: set[int] = set()
    equity_val = config.initial_capital

    for t in range(start, n_days):
        # 1. Mark-to-market return from t-1 close to t close
        if t > start:
            r_t = ret_mat[t]
            held_mask = w_curr > 1e-12
            if held_mask.any():
                held_indices = np.where(held_mask)[0]
                day_stock_ret = 0.0
                new_w = np.zeros(n_cols, dtype=np.float64)
                for idx_c in held_indices:
                    w_i = w_curr[idx_c]
                    ri = r_t[idx_c]
                    if np.isnan(ri):
                        # Check if permanently delisted (past last valid trading day)
                        if t > last_valid_idx[idx_c]:
                            ri_eff = -config.delisting_loss
                            day_stock_ret += w_i * ri_eff
                            if track_attribution:
                                stock_cum_dollar_pnl[idx_c] += equity_val * w_i * ri_eff
                                stock_days_held[idx_c] += 1
                                if idx_c in active_intervals:
                                    ep = active_intervals.pop(idx_c)
                                    ep["exit_idx"] = t
                                    ep["exit_date"] = dates[t]
                                    ep["exit_price"] = close_mat[last_valid_idx[idx_c], idx_c] * (1.0 - config.delisting_loss)
                                    ep["held_return"] = ep["cum_ret"] * (1.0 + ri_eff) - 1.0
                                    ep["delisted"] = True
                                    completed_intervals.append(ep)
                            # Liquidate to cash (new_w[idx_c] stays 0)
                            continue
                        else:
                            ri_eff = 0.0
                    else:
                        ri_eff = float(ri)

                    day_stock_ret += w_i * ri_eff
                    new_w[idx_c] = w_i * (1.0 + ri_eff)
                    if track_attribution:
                        stock_cum_dollar_pnl[idx_c] += equity_val * w_i * ri_eff
                        stock_days_held[idx_c] += 1
                        if idx_c in active_intervals:
                            active_intervals[idx_c]["cum_ret"] *= 1.0 + ri_eff
                            active_intervals[idx_c]["days_held"] += 1

                cash_w = max(0.0, 1.0 - float(w_curr.sum()))
                day_ret = day_stock_ret + cash_w * daily_rf
                port_rets[t] = day_ret
                cash_weights[t] = cash_w
                equity_val *= max(1e-9, 1.0 + day_ret)
                if 1.0 + day_ret > 0:
                    w_curr = new_w / (1.0 + day_ret)
                else:
                    w_curr = np.zeros(n_cols, dtype=np.float64)
            else:
                port_rets[t] = daily_rf
                cash_weights[t] = 1.0
                equity_val *= 1.0 + daily_rf

        # 2. Helper to execute a rebalance at close of day t
        def _execute_rebalance(target_w: np.ndarray, meta_info: dict) -> None:
            nonlocal w_curr, equity_val
            to = float(0.5 * np.sum(np.abs(target_w - w_curr)))
            cost = to * (2.0 * config.slippage_bps / 10_000.0)
            port_rets[t] -= cost
            equity_val *= max(1e-9, 1.0 - cost)
            turnover_records[dates[t]] = to

            if track_attribution:
                old_held = set(np.where(w_curr > 1e-9)[0].tolist())
                new_held = set(np.where(target_w > 1e-9)[0].tolist())
                # Close exited positions
                for idx_c in old_held - new_held:
                    if idx_c in active_intervals:
                        ep = active_intervals.pop(idx_c)
                        ep["exit_idx"] = t
                        ep["exit_date"] = dates[t]
                        ep["exit_price"] = float(close_mat[t, idx_c]) if not np.isnan(close_mat[t, idx_c]) else np.nan
                        ep["held_return"] = ep["cum_ret"] - 1.0
                        ep["delisted"] = False
                        completed_intervals.append(ep)
                # Open newly entered positions
                for idx_c in new_held - old_held:
                    stock_entries[idx_c] += 1
                    active_intervals[idx_c] = {
                        "ticker": str(cols[idx_c]),
                        "col_idx": idx_c,
                        "entry_idx": t,
                        "entry_date": dates[t],
                        "entry_price": float(close_mat[t, idx_c]) if not np.isnan(close_mat[t, idx_c]) else np.nan,
                        "entry_score": float(meta_info.get("scores", {}).get(idx_c, np.nan)),
                        "entry_weight": float(target_w[idx_c]),
                        "cum_ret": 1.0,
                        "days_held": 0,
                    }

            w_curr = target_w
            chosen_indices = np.where(target_w > 1e-9)[0]
            picks_str = ", ".join(str(cols[i]) for i in chosen_indices[:15])
            if len(chosen_indices) > 15:
                picks_str += f" (+{len(chosen_indices) - 15} more)"
            trade_log.append({
                "Signal_Date": meta_info["signal_date"].strftime("%Y-%m-%d"),
                "Trade_Date": dates[t].strftime("%Y-%m-%d"),
                "Num_Positions": int(len(chosen_indices)),
                "Gross_Exposure": round(float(target_w.sum()), 4),
                "Cash_Weight": round(max(0.0, 1.0 - float(target_w.sum())), 4),
                "Turnover": round(to, 4),
                "Avg_Entry_Score": round(float(meta_info.get("avg_score", np.nan)), 3)
                if not np.isnan(meta_info.get("avg_score", np.nan))
                else np.nan,
                "Equity_Dollars": round(equity_val, 2),
                "Picks": picks_str,
            })

        if t == pending_day and pending_w is not None:
            _execute_rebalance(pending_w, pending_meta)
            pending_w = None
            pending_meta = {}

        # 3. Signal evaluation on scheduled rebalance dates
        if t in rebal_set:
            if reg_arr is not None and not reg_arr[t]:
                target_w = np.zeros(n_cols, dtype=np.float64)
                held_idx_set = set()
                avg_sc = np.nan
                sc_map: dict[int, float] = {}
            elif config.equal_weight_all:
                elig = np.where(mask_mat[t] & ~np.isnan(close_mat[t]))[0]
                target_w = np.zeros(n_cols, dtype=np.float64)
                if len(elig) > 0:
                    target_w[elig] = 1.0 / len(elig)
                held_idx_set = set(elig.tolist())
                sc_vals = score_mat[t, elig]
                avg_sc = float(np.nanmean(sc_vals)) if len(elig) > 0 and not np.isnan(sc_vals).all() else np.nan
                sc_map = {}
            else:
                sc = score_mat[t]
                valid_idx = np.where(~np.isnan(sc) & ~np.isnan(close_mat[t]))[0]
                if not config.select_bottom and config.min_score is not None:
                    valid_idx = valid_idx[sc[valid_idx] >= config.min_score]

                if len(valid_idx) == 0:
                    target_w = np.zeros(n_cols, dtype=np.float64)
                    held_idx_set = set()
                    avg_sc = np.nan
                    sc_map = {}
                else:
                    if config.select_bottom:
                        order = valid_idx[np.argsort(sc[valid_idx])]
                    else:
                        order = valid_idx[np.argsort(sc[valid_idx])[::-1]]

                    r_start = config.rank_start
                    r_end = config.rank_end if config.rank_end is not None else (r_start + config.top_n)
                    n_target = max(1, r_end - r_start)

                    if config.rank_buffer is not None and held_idx_set and r_start == 0:
                        buf_set = set(order[: config.rank_buffer].tolist())
                        keep = [i for i in order if i in held_idx_set and i in buf_set][:n_target]
                        add = [i for i in order if i not in keep][: max(0, n_target - len(keep))]
                        chosen = np.array(keep + add, dtype=int)
                    else:
                        chosen = order[r_start:r_end]

                    held_idx_set = set(chosen.tolist())
                    target_w = np.zeros(n_cols, dtype=np.float64)
                    if len(chosen) > 0:
                        if config.weighting == "inv_vol" and vol_mat is not None:
                            iv = 1.0 / np.clip(np.nan_to_num(vol_mat[t, chosen], nan=0.35), 0.12, 1.5)
                            target_w[chosen] = iv / iv.sum()
                        elif config.weighting == "score":
                            pos_sc = np.clip(sc[chosen], 0.05, None)
                            target_w[chosen] = pos_sc / pos_sc.sum()
                        else:
                            target_w[chosen] = 1.0 / len(chosen)

                        # Risk-managed volatility targeting (Barroso & Santa-Clara 2015)
                        if config.vol_target is not None and t >= start + config.vol_lookback + 2:
                            realized_v = float(np.std(port_rets[t - config.vol_lookback : t], ddof=1) * np.sqrt(TRADING_DAYS))
                            if realized_v > 0:
                                scale = min(config.max_leverage, config.vol_target / realized_v)
                                target_w *= scale

                    avg_sc = float(np.mean(sc[chosen])) if len(chosen) > 0 else np.nan
                    sc_map = {int(i): float(sc[i]) for i in chosen}

            meta_info = {"signal_date": dates[t], "avg_score": avg_sc, "scores": sc_map}
            if config.execution_lag <= 0:
                _execute_rebalance(target_w, meta_info)
            else:
                pending_w = target_w
                pending_day = t + config.execution_lag
                pending_meta = meta_info

    # Close any still-open positions at final date for attribution reporting
    if track_attribution:
        for idx_c, ep in list(active_intervals.items()):
            ep["exit_idx"] = n_days - 1
            ep["exit_date"] = dates[-1]
            ep["exit_price"] = float(close_mat[-1, idx_c]) if not np.isnan(close_mat[-1, idx_c]) else np.nan
            ep["held_return"] = ep["cum_ret"] - 1.0
            ep["delisted"] = False
            ep["still_open"] = True
            completed_intervals.append(ep)

    daily_ret_series = pd.Series(port_rets[start + 1 :], index=dates[start + 1 :], name=config.name)
    if config.execution_lag <= 0 and port_rets[start] != 0.0 and len(daily_ret_series) > 0:
        # Preserve Day-0 entry transaction cost while keeping aligned [start+1:] date index
        daily_ret_series.iloc[0] = (1.0 + port_rets[start]) * (1.0 + daily_ret_series.iloc[0]) - 1.0
    equity_curve = (1.0 + daily_ret_series).cumprod()
    dollar_equity = equity_curve * config.initial_capital
    drawdown_curve = equity_curve / equity_curve.cummax() - 1.0
    cash_series = pd.Series(cash_weights[start + 1 :], index=dates[start + 1 :], name="Cash_Weight")
    turnover_series = pd.Series(turnover_records, dtype="float64").sort_index()

    spy_rets = rets["SPY"] if "SPY" in rets.columns else None
    metrics = compute_performance_metrics(
        daily_returns=daily_ret_series,
        spy_returns=spy_rets,
        annual_rf=config.annual_rf,
        turnover_series=turnover_series,
        slippage_bps=config.slippage_bps,
        initial_capital=config.initial_capital,
    )

    trades_df = pd.DataFrame(trade_log)
    intervals_df = pd.DataFrame(completed_intervals)
    if not intervals_df.empty and "still_open" not in intervals_df.columns:
        intervals_df["still_open"] = False
    elif not intervals_df.empty:
        intervals_df["still_open"] = intervals_df["still_open"].astype("boolean").fillna(False).astype(bool)

    # Build per-stock attribution summary DataFrame
    if track_attribution:
        touched = np.where((stock_days_held > 0) | (stock_entries > 0))[0]
        pnl_rows = []
        for idx_c in touched:
            sym = str(cols[idx_c])
            sub_ep = intervals_df[intervals_df["ticker"] == sym] if not intervals_df.empty else pd.DataFrame()
            avg_ep_ret = float(sub_ep["held_return"].mean()) if not sub_ep.empty else 0.0
            comp_held_ret = float((1.0 + sub_ep["held_return"]).prod() - 1.0) if not sub_ep.empty else 0.0
            win_ep = float((sub_ep["held_return"] > 0).mean()) if not sub_ep.empty else 0.0
            # Buy-and-hold return of this stock over the full backtest window (if available)
            s_prices = closes[sym].iloc[start:].dropna()
            bh_ret = float(s_prices.iloc[-1] / s_prices.iloc[0] - 1.0) if len(s_prices) >= 2 else np.nan
            pnl_rows.append({
                "Ticker": sym,
                "Compounded_Dollar_PnL": round(float(stock_cum_dollar_pnl[idx_c]), 2),
                "Pct_of_Total_Gain": np.nan,
                "Days_Held": int(stock_days_held[idx_c]),
                "Num_Holding_Episodes": int(stock_entries[idx_c]),
                "Compounded_Return_While_Held": comp_held_ret,
                "Avg_Episode_Return": avg_ep_ret,
                "Episode_Win_Rate": win_ep,
                "Full_Window_BuyHold_Return": bh_ret,
            })
        stock_pnl_df = pd.DataFrame(pnl_rows)
        if not stock_pnl_df.empty:
            total_gain_dollars = float(dollar_equity.iloc[-1] - config.initial_capital)
            if abs(total_gain_dollars) > 1e-6:
                stock_pnl_df["Pct_of_Total_Gain"] = stock_pnl_df["Compounded_Dollar_PnL"] / total_gain_dollars
            stock_pnl_df = stock_pnl_df.sort_values("Compounded_Dollar_PnL", ascending=False).reset_index(drop=True)
    else:
        stock_pnl_df = pd.DataFrame()

    return BacktestResult(
        config=config,
        daily_returns=daily_ret_series,
        equity_curve=equity_curve,
        dollar_equity=dollar_equity,
        drawdown_curve=drawdown_curve,
        cash_weight=cash_series,
        turnover_series=turnover_series,
        trades_df=trades_df,
        holding_intervals_df=intervals_df,
        stock_pnl_df=stock_pnl_df,
        metrics=metrics,
    )
