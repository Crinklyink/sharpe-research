"""
Streamlit Interactive Quant Research Studio (GPU-Accelerated on AMD RX 7900 XT / OpenCL).

Launch locally:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from accelerator import detect_accelerator, gpu_evaluate_ensembles, gpu_mega_ensemble_search
from backtest_engine import DEFAULT_ANNUAL_RF, TRADING_DAYS, compute_performance_metrics, compute_signal_library
from compound_and_timing import (
    compute_compound_breakdown,
    run_block_bootstrap_monte_carlo,
)
from data_client import MassiveDataClient, build_eligibility_mask
from ensemble_engine import (
    PRODUCTION_ENSEMBLE_SPECS,
    build_live_ensemble_order_ticket,
    get_six_distinct_sleeves,
)
from sharpe_optimizer import (
    BHSConfig,
    build_extended_signal_bank,
    generate_live_buy_hold_sell_board,
    run_bhs_strategy,
    run_sharpe_limit_suite,
)

st.set_page_config(
    page_title="Sharpe Quant Studio (GPU-Accelerated)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading Parquet market universe & computing GPU Sharpe signals...")
def load_market_bundle():
    acc = detect_accelerator()
    client = MassiveDataClient()
    closes, volumes, audit = client.load_market_data(refresh_api=False)
    rets = closes.pct_change(fill_method=None)
    vol_60 = rets.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS)
    clean_mask = build_eligibility_mask(closes, volumes, rets, exclude_etfs=False)
    pure_mask = build_eligibility_mask(closes, volumes, rets, exclude_etfs=True)
    signals = compute_signal_library(closes, rets)
    bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, clean_mask, vol_60=vol_60)
    return acc, closes, volumes, rets, vol_60, clean_mask, pure_mask, bank, lr12, lr6, audit


@st.cache_resource(show_spinner="Running 6 distinct 4-tranche GPU Super-Ensemble sleeves...")
def load_six_sleeves(_closes, _rets, _vol_60, _bank, _lr12, _lr6, _clean_mask):
    cfgs = get_six_distinct_sleeves(initial_capital=10_000.0)
    align_dt = _closes.index[252 + 31]
    s_res = {c.name: run_bhs_strategy(_closes, _rets, _vol_60, _bank, _lr12, _lr6, _clean_mask, c, align_start_date=align_dt) for c in cfgs}
    names = [c.name for c in cfgs]
    ret_df = pd.DataFrame({k: s_res[k].daily_returns for k in names}).dropna()
    cash_df = pd.DataFrame({k: s_res[k].cash_weight for k in names}).reindex(ret_df.index).ffill().fillna(0.0)
    return cfgs, s_res, ret_df, cash_df


def main() -> None:
    acc, closes, volumes, rets, vol_60, clean_mask, pure_mask, bank, lr12, lr6, audit = load_market_bundle()

    st.title("📈 Sharpe Quant Research Studio")
    st.caption(
        f"Universe: **{audit.start_date} → {audit.end_date}** ({audit.total_days:,} trading days, "
        f"{audit.active_liquid_tickers:,} liquid US equities) • **{acc.summary}**"
    )

    # --- Sidebar Interactive Controls ---
    st.sidebar.header("Strategy & Sharpe Limit Controls")
    gate_signal = st.sidebar.selectbox(
        "Gate Sharpe Signal",
        options=list(bank.keys()),
        index=0,
    )
    ranker = st.sidebar.selectbox(
        "Selection Ranker (Inside Sharpe Gate)",
        options=["Sharpe2_x_Ret12", "Sharpe_x_Ret12", "Pure_Sharpe", "Sharpe_x_Ret6", "Ret_12m1m"],
        index=0,
    )
    buy_limit = st.sidebar.slider("BUY Sharpe Limit (>=)", 0.5, 3.5, 2.0, 0.1)
    hold_limit = st.sidebar.slider("HOLD / SELL Floor (>=)", 0.0, float(buy_limit), min(1.5, float(buy_limit) * 0.75), 0.1)
    top_n = st.sidebar.slider("Portfolio Positions (Top N)", 3, 25, 5, 1)
    hold_buf = st.sidebar.slider("HOLD Rank Buffer", top_n, max(top_n + 20, 30), max(top_n + 2, int(top_n * 1.4)), 1)
    rebal_days = st.sidebar.select_slider("Rebalance Horizon (Trading Days)", options=[5, 10, 15, 21, 42, 63], value=21)
    weighting = st.sidebar.selectbox("Weighting Scheme", ["InvVol", "EW", "Sharpe2"], index=0)
    vol_mode = st.sidebar.radio("Vol Targeting Mode", ["downside", "symmetric"], index=0, horizontal=True)
    vol_target = st.sidebar.slider("Target Annual Volatility (0 = Off)", 0.0, 0.35, 0.20, 0.02)
    trail_stop = st.sidebar.slider("Daily Trailing Stop-Loss (0 = Off)", 0.0, 0.30, 0.0, 0.03)
    n_tranches = st.sidebar.radio("Staggered Tranches", [4, 1], index=0, horizontal=True)
    exclude_etfs = st.sidebar.checkbox("Pure Common Stocks Only (Exclude ETFs)", value=False)

    st.sidebar.divider()
    st.sidebar.header("Compounding & Counterfactuals")
    capital = st.sidebar.number_input("Starting Capital ($)", min_value=1_000, max_value=10_000_000, value=10_000, step=1_000)
    monthly_dca = st.sidebar.number_input("Monthly DCA ($/mo)", min_value=0, max_value=100_000, value=500, step=100)
    slippage_bps = st.sidebar.slider("Slippage (bps / side)", 0, 30, 5, 1)
    exclude_raw = st.sidebar.text_input("Exclude Tickers (comma-separated LOO)", value="")
    exclude_set = {t.strip().upper() for t in exclude_raw.split(",") if t.strip()}

    active_mask = pure_mask.copy() if exclude_etfs else clean_mask.copy()
    if exclude_set:
        cols_drop = [t for t in exclude_set if t in active_mask.columns]
        if cols_drop:
            active_mask[cols_drop] = False

    cfg = BHSConfig(
        name=f"Custom_Lim{buy_limit:.1f}",
        tier_label=f">= {buy_limit:.1f}",
        objective="Custom",
        gate_signal=gate_signal,
        ranker=ranker,
        buy_sharpe_min=buy_limit,
        hold_sharpe_min=hold_limit,
        rebalance_days=rebal_days,
        top_n=top_n,
        hold_rank_buffer=hold_buf,
        weighting=weighting,
        max_pos_weight=min(0.35, max(0.15, 1.5 / top_n)),
        vol_target=vol_target,
        vol_mode=vol_mode,
        trailing_stop=trail_stop,
        n_tranches=n_tranches,
        slippage_bps=float(slippage_bps),
        initial_capital=float(capital),
    )

    align_dt = closes.index[252 + 16]
    res = run_bhs_strategy(closes, rets, vol_60, bank, lr12, lr6, active_mask, cfg, align_start_date=align_dt)
    spy_r = rets["SPY"].reindex(res.daily_returns.index).fillna(0.0)
    spy_eq = (1.0 + spy_r).cumprod() * float(capital)
    m = res.metrics

    # --- Top KPI Row ---
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Ending Wealth", f"${m['Final_Dollars']:,.0f}", f"{m['Total_Return']:+.1%} vs SPY ${(spy_eq.iloc[-1]):,.0f}")
    c2.metric("CAGR", f"{m['CAGR']:+.1%}", f"Vol {m['Ann_Vol']:.1%}")
    c3.metric("Daily Sharpe", f"{m['Sharpe']:.2f}", f"IS {m['IS_Sharpe']:.2f} / OOS {m['OOS_Sharpe']:.2f}")
    c4.metric("Sortino / Calmar", f"{m['Sortino']:.2f}", f"Calmar {m['Calmar']:.2f}")
    c5.metric("Max Drawdown", f"{m['Max_Drawdown']:.1%}", f"Avg Cash {m['Avg_Cash_Pct']:.0%}")
    c6.metric("Daily Avg Return", f"{res.daily_returns.mean():+.3%}", f"Active Days {(res.cash_weight < 0.999).mean():.0%}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. 6-Sleeve GPU Super-Ensemble Lab",
        "2. Custom Single-Sleeve Backtest",
        "3. Single-Sleeve BUY / HOLD / SELL",
        "4. GPU 100k-Path Monte Carlo",
        "5. Verified Tiers (>=1.0 / 2.0 / 2.5 / 3.0)",
    ])

    with tab1:
        st.subheader("6-Sleeve GPU Super-Ensemble Builder & Unified Live Order Ticket (RX 7900 XT)")
        s_cfgs, s_res, s_ret_df, s_cash_df = load_six_sleeves(closes, rets, vol_60, bank, lr12, lr6, clean_mask)
        s_names = [c.name for c in s_cfgs]
        preset = st.radio(
            "Select Verified Ensemble Preset (or customize weights below):",
            options=[
                "APEX SUPER-ENSEMBLE (Balanced Max-Sharpe + Growth)",
                "TURBO MAX-RETURN ENSEMBLE (1.0x Unlevered)",
                "FORTRESS ALL-WEATHER ENSEMBLE (Low Drawdown)",
                "EQUAL-WEIGHT 6-SLEEVE ENSEMBLE (Zero Weight Opt)",
            ],
            index=0,
            horizontal=True,
        )
        default_w = PRODUCTION_ENSEMBLE_SPECS[preset][1]
        cols_w = st.columns(6)
        raw_w = []
        for idx_s, (c_col, sn, dw) in enumerate(zip(cols_w, s_names, default_w)):
            short_lbl = sn.replace("_", " ")[:18]
            raw_w.append(c_col.slider(short_lbl, 0.0, 1.0, float(dw), 0.05, key=f"ens_w_{preset}_{idx_s}"))
        w_arr = np.array(raw_w, dtype=np.float64)
        w_arr = w_arr / w_arr.sum() if w_arr.sum() > 0 else np.ones(6) / 6.0

        lev_choice = st.radio("Margin Leverage (Net of 6.5%/yr borrow cost on borrowed portion):", [1.0, 1.25, 1.50], index=0, horizontal=True)
        daily_borrow = (1.0 + 0.065) ** (1.0 / TRADING_DAYS) - 1.0
        ens_base_r = pd.Series(s_ret_df.values @ w_arr, index=s_ret_df.index)
        ens_r = lev_choice * ens_base_r - max(0.0, lev_choice - 1.0) * daily_borrow
        spy_ens_r = rets["SPY"].reindex(ens_r.index).fillna(0.0)
        em = compute_performance_metrics(ens_r, spy_returns=spy_ens_r, annual_rf=DEFAULT_ANNUAL_RF, initial_capital=float(capital))
        ecash = float((s_cash_df.values @ w_arr).mean())

        ec1, ec2, ec3, ec4, ec5, ec6 = st.columns(6)
        ec1.metric("Ensemble End Wealth", f"${em['Final_Dollars']:,.0f}", f"{em['Total_Return']:+.1%}")
        ec2.metric("Ensemble CAGR", f"{em['CAGR']:+.1%}", f"Vol {em['Ann_Vol']:.1%}")
        ec3.metric("Ensemble Sharpe", f"{em['Sharpe']:.2f}", f"IS {em['IS_Sharpe']:.2f} / OOS {em['OOS_Sharpe']:.2f}")
        ec4.metric("Sortino / Calmar", f"{em['Sortino']:.2f}", f"Calmar {em['Calmar']:.2f}")
        ec5.metric("Max Drawdown", f"{em['Max_Drawdown']:.1%}", f"Avg Cash {ecash:.0%}")
        ec6.metric("Leverage Mode", f"{lev_choice:.2f}x", "Cash Acct" if lev_choice == 1.0 else "Net 6.5% Margin")

        if st.button("🚀 Run Live 100,000,000-Portfolio GPU Ensemble Search on RX 7900 XT"):
            daily_rf_v = (1.0 + DEFAULT_ANNUAL_RF) ** (1.0 / TRADING_DAYS) - 1.0
            mega = gpu_mega_ensemble_search(s_ret_df.values, total_ensembles=100_000_000, daily_rf=daily_rf_v, max_single_w=0.45, n_cloud=2000, seed=7900)
            bw = mega["w_max_sharpe"]
            bw = bw / max(1e-9, bw.sum())
            best_sr = pd.Series(s_ret_df.values @ bw, index=s_ret_df.index)
            bm = compute_performance_metrics(best_sr, spy_returns=spy_ens_r, annual_rf=DEFAULT_ANNUAL_RF, initial_capital=float(capital))
            g_ms = mega["elapsed_ms"]
            st.success(
                f"Evaluated **{mega['n_evaluated']:,}** 6-sleeve ensembles in **{g_ms:.1f} ms** on **{mega['backend']}** "
                f"({mega['n_evaluated']/max(1e-4, g_ms/1000):,.0f} ensembles/sec)! "
                f"Best Diversified Max-Sharpe: **${bm['Final_Dollars']:,.0f}** | CAGR **{bm['CAGR']:+.1%}** | "
                f"Sharpe **{bm['Sharpe']:.2f}** (IS {bm['IS_Sharpe']:.2f} / OOS {bm['OOS_Sharpe']:.2f}) | "
                f"Weights: " + ", ".join(f"{s_names[j].split('_')[0]}:{bw[j]:.0%}" for j in range(6) if bw[j] >= 0.02)
            )

        ens_eq = (1.0 + ens_r).cumprod() * float(capital)
        ens_dd = (1.0 + ens_r).cumprod() / (1.0 + ens_r).cumprod().cummax() - 1.0
        spy_ens_eq = (1.0 + spy_ens_r).cumprod() * float(capital)

        c_left, c_right = st.columns([1.45, 1.0])
        with c_left:
            fig_e = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
            fig_e.add_trace(go.Scatter(x=ens_eq.index, y=ens_eq.values, name="6-Sleeve Ensemble", line=dict(color="#facc15", width=2.8)), row=1, col=1)
            fig_e.add_trace(go.Scatter(x=spy_ens_eq.index, y=spy_ens_eq.values, name="SPY Benchmark", line=dict(color="#94a3b8", width=1.8, dash="dot")), row=1, col=1)
            fig_e.add_trace(go.Scatter(x=ens_dd.index, y=ens_dd.values * 100, name="Drawdown %", fill="tozeroy", line=dict(color="#f43f5e", width=1.4)), row=2, col=1)
            fig_e.update_layout(height=470, template="plotly_dark", hovermode="x unified", title="6-Sleeve Super-Ensemble Compounded Wealth & Drawdown")
            fig_e.update_yaxes(tickprefix="$", row=1, col=1)
            fig_e.update_yaxes(ticksuffix="%", row=2, col=1)
            st.plotly_chart(fig_e, use_container_width=True)
        with c_right:
            corr = s_ret_df.corr()
            short_c = [n.split("_")[0] + " " + n.split("_")[1][:7] for n in corr.columns]
            fig_hm = go.Figure(data=go.Heatmap(
                z=corr.values, x=short_c, y=short_c, colorscale="RdBu_r", zmin=0.4, zmax=1.0,
                text=np.round(corr.values, 2), texttemplate="%{text:.2f}",
            ))
            fig_hm.update_layout(height=470, template="plotly_dark", title="6-Sleeve Pairwise Daily Return Correlations (0.53 Diversification!)")
            st.plotly_chart(fig_hm, use_container_width=True)

        st.subheader(f"Unified Multi-Sleeve Live Order Ticket (As of {closes.index[-1].strftime('%Y-%m-%d')} | ${float(capital)*lev_choice:,.0f} Gross)")
        w_dict_live = {s_names[j]: float(w_arr[j]) for j in range(6)}
        ens_ticket = build_live_ensemble_order_ticket(
            closes, vol_60, bank, lr12, lr6, clean_mask, s_cfgs, s_res, w_dict_live, capital=float(capital) * lev_choice
        )
        st.dataframe(ens_ticket, use_container_width=True, hide_index=True)

    with tab2:
        comp_df = compute_compound_breakdown(res.daily_returns, float(capital), float(monthly_dca))
        spy_dca = compute_compound_breakdown(spy_r, float(capital), float(monthly_dca))

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
        fig.add_trace(go.Scatter(x=comp_df.index, y=comp_df["Compounded_Balance"], name="Strategy Compounded (incl. DCA)", line=dict(color="#facc15", width=2.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=comp_df.index, y=comp_df["Simple_Balance"], name="Simple (Non-Compounded)", line=dict(color="#38bdf8", width=1.8, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=spy_dca.index, y=spy_dca["Compounded_Balance"], name="SPY Benchmark (incl. DCA)", line=dict(color="#94a3b8", width=1.8, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=res.drawdown_curve.index, y=res.drawdown_curve.values * 100, name="Drawdown %", fill="tozeroy", line=dict(color="#f43f5e", width=1.4)), row=2, col=1)
        fig.update_layout(height=580, template="plotly_dark", hovermode="x unified")
        fig.update_yaxes(title_text="Balance ($)", tickprefix="$", row=1, col=1)
        fig.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)

        st.info(
            f"**Compound Interest Breakdown**: Contributed Principal **${comp_df['Principal'].iloc[-1]:,.0f}** + "
            f"Simple Gain **${comp_df['Simple_Gain'].iloc[-1]:,.0f}** + "
            f"Pure Compound Bonus **+${comp_df['Compound_Bonus_Dollars'].iloc[-1]:,.0f}** = "
            f"**${comp_df['Compounded_Balance'].iloc[-1]:,.0f}** (vs SPY **${spy_dca['Compounded_Balance'].iloc[-1]:,.0f}**)."
        )

    with tab3:
        board = generate_live_buy_hold_sell_board(
            closes, vol_60, bank, lr12, active_mask, res,
            buy_limit=buy_limit, hold_limit=hold_limit, top_n=top_n, hold_rank_buffer=hold_buf,
        )
        st.subheader(f"Live Actionable BUY / HOLD / SELL Signal Board (As of {board['As_Of'].iloc[0]})")
        st.dataframe(board, use_container_width=True, hide_index=True)
        st.subheader("Recent Explicit BUY / HOLD / SELL Events (Tranche 0)")
        st.dataframe(res.events_df.tail(35).iloc[::-1], use_container_width=True, hide_index=True)

    with tab4:
        n_sims_mc = st.select_slider("GPU Monte Carlo Paths", options=[10_000, 50_000, 100_000, 200_000], value=200_000)
        mc_raw, mc_cons = run_block_bootstrap_monte_carlo(
            res.daily_returns, initial_capital=float(capital), monthly_contribution=float(monthly_dca),
            years=10, n_sims=n_sims_mc, haircut_annual=0.25,
        )
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Scatter(x=mc_cons["Year"], y=mc_cons["P90"], line=dict(width=0), showlegend=False))
        fig_mc.add_trace(go.Scatter(x=mc_cons["Year"], y=mc_cons["P10"], name="Conservative P10-P90", fill="tonexty", fillcolor="rgba(56,189,248,0.18)", line=dict(width=0)))
        fig_mc.add_trace(go.Scatter(x=mc_cons["Year"], y=mc_cons["P50_Median"], name="Conservative Median (25% Haircut)", line=dict(color="#38bdf8", width=2.8)))
        fig_mc.add_trace(go.Scatter(x=mc_raw["Year"], y=mc_raw["P50_Median"], name="Historical Bootstrap Median", line=dict(color="#10b981", width=2.2, dash="dash")))
        fig_mc.add_trace(go.Scatter(x=mc_cons["Year"], y=mc_cons["Principal"], name="Contributed Principal", line=dict(color="#94a3b8", dash="dot")))
        fig_mc.update_layout(height=480, template="plotly_dark", yaxis_type="log", yaxis_tickprefix="$", xaxis_title="Years", yaxis_title="Projected Wealth ($)")
        st.plotly_chart(fig_mc, use_container_width=True)
        st.dataframe(mc_cons, use_container_width=True, hide_index=True)

    with tab5:
        ens_csv = Path("reports/ensemble_champions.csv")
        if ens_csv.exists():
            st.subheader("6-Sleeve GPU Super-Ensemble Champions (500,000-Portfolio RX 7900 XT Search)")
            st.dataframe(pd.read_csv(ens_csv), use_container_width=True, hide_index=True)
        csv_p = Path("reports/sharpe_limit_tier_champions.csv")
        if csv_p.exists():
            st.subheader("Verified 4-Tranche Champions Across All Four Sharpe Limit Tiers")
            st.dataframe(pd.read_csv(csv_p), use_container_width=True, hide_index=True)
        else:
            st.warning("Run `python main.py` once to precompute the full ensemble & tier summary CSVs.")


if __name__ == "__main__":
    main()
