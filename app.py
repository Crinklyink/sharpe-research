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

from accelerator import detect_accelerator, gpu_evaluate_ensembles, gpu_mega_dynamic_allocator_search, gpu_mega_ensemble_search
from backtest_engine import DEFAULT_ANNUAL_RF, TRADING_DAYS, compute_performance_metrics, compute_signal_library
from compound_and_timing import (
    compute_compound_breakdown,
    run_block_bootstrap_monte_carlo,
)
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


@st.cache_resource(show_spinner="Running v5.0 8-Sleeve Multi-Asset Sleeves (Anti-Crowding + Crisis-Alpha ETFs)...")
def load_eight_sleeves(_closes, _rets, _vol_60, _bank, _lr12, _lr6, _clean_mask):
    cfgs = get_six_distinct_sleeves(initial_capital=10_000.0)
    align_dt = _closes.index[252 + 31]
    s_res = {c.name: run_bhs_strategy(_closes, _rets, _vol_60, _bank, _lr12, _lr6, _clean_mask, c, align_start_date=align_dt) for c in cfgs}
    s7 = run_macro_etf_trend_sleeve(_closes, _rets, "S7_SafeHaven_Crisis_21d", "0-Equity Crisis Alpha", SAFE_HAVEN_ETFS, top_n=2, max_w=0.55, min_sh=0.80, min_mom=0.03, align_start_date=align_dt)
    s8 = run_macro_etf_trend_sleeve(_closes, _rets, "S8_Macro_ETF_Trend_21d", "Multi-Asset Macro ETF Trend", MACRO_TREND_ETFS, top_n=3, max_w=0.45, min_sh=0.80, min_mom=0.04, align_start_date=align_dt)
    etf_map = {s7.name: s7, s8.name: s8}
    names = [c.name for c in cfgs] + [s7.name, s8.name]
    ret_df = pd.DataFrame({**{c.name: s_res[c.name].daily_returns for c in cfgs}, s7.name: s7.daily_returns, s8.name: s8.daily_returns})[names].dropna()
    cash_df = pd.DataFrame({**{c.name: s_res[c.name].cash_weight for c in cfgs}, s7.name: s7.cash_weight, s8.name: s8.cash_weight})[names].reindex(ret_df.index).ffill().fillna(0.0)
    return cfgs, s_res, etf_map, ret_df, cash_df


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

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "1. v8.0 Dual-Horizon Adaptive & GPU Lab",
        "2. Custom Single-Sleeve Backtest",
        "3. Single-Sleeve BUY / HOLD / SELL",
        "4. GPU 200k-Path Monte Carlo",
        "5. Verified Ensembles & Tiers",
        "6. v8.0 Institutional Torture & 20Y Proof",
    ])

    with tab1:
        st.subheader("v8.0 8-Sleeve Dual-Horizon Adaptive, Crash-Shield & 11-Kernel GPU Lab (RX 7900 XT)")
        s_cfgs, s_res, etf_map, s_ret_df, s_cash_df = load_eight_sleeves(closes, rets, vol_60, bank, lr12, lr6, clean_mask)
        s_names = list(s_ret_df.columns)
        mode_choice = st.radio(
            "Select v9.0 / v8.0 Flagship Mode:",
            options=[
                "TURBO-6 SHIELD v9.0 (S1-5+S7 VT18%, 1.98 Sh / 4.86 Cal!)",
                "TURBO-4 SHIELD v9.0 (S1-3+S7 VT20%, 1.93 Sh / 4.97 Cal!)",
                "ZERO-OPT DUAL v7.0 (7+SafeHaven 1.92 Sh!)",
                "ZERO-OPT CRASH-SHIELD v8.0 (5d Asym Brake -10.4% DD)",
                "APEX-DUAL v7.0 DYNAMIC SUPER-ENSEMBLE (Balanced)",
                "TURBO-DUAL v7.0 DYNAMIC GROWTH (High-Return)",
                "TURBO-3 EQUAL-VAR v7.0 (0-Opt Max-Return 1.0x)",
            ],
            index=0,
            horizontal=True,
        )
        lev_choice = st.radio("Margin Leverage (Net of 6.5%/yr borrow cost):", [1.0, 1.25, 1.48, 1.66, 1.75], index=0, horizontal=True)
        daily_borrow = (1.0 + 0.065) ** (1.0 / TRADING_DAYS) - 1.0

        dyn_w_df = None
        if mode_choice in DYNAMIC_ENSEMBLE_SPECS:
            desc_m, lb, pwr, reb_d, priors, s_win, s_pow, db, p_vt, r_mode, dual_s = DYNAMIC_ENSEMBLE_SPECS[mode_choice]
            p_arr = np.array(priors, dtype=np.float64); p_arr = p_arr / p_arr.sum()
            ens_base_r, ens_cw, dyn_w_df = run_dynamic_downside_risk_parity(
                s_ret_df, s_cash_df, lookback=lb, power=pwr, rebal_days=reb_d, base_priors=p_arr,
                sortino_window=s_win, sortino_power=s_pow, deadband=db, port_vol_target=p_vt,
                risk_mode=r_mode, dual_sortino=dual_s,
                brake_check_days=5 if "CRASH-SHIELD" in mode_choice else 0,
            )
            w_arr = dyn_w_df.iloc[-1].values
            ecash = float(ens_cw.mean())
            st.caption(f"**Active Engine:** {desc_m}")
        else:
            desc_m, w_list = PRODUCTION_ENSEMBLE_SPECS[mode_choice]
            w_arr = np.array(w_list, dtype=np.float64); w_arr = w_arr / w_arr.sum()
            ens_base_r = pd.Series(s_ret_df.values @ w_arr, index=s_ret_df.index)
            ecash = float((s_cash_df.values @ w_arr).mean())
            st.caption(f"**Active Engine:** {desc_m}")

        ens_r = lev_choice * ens_base_r - max(0.0, lev_choice - 1.0) * daily_borrow
        spy_ens_r = rets["SPY"].reindex(ens_r.index).fillna(0.0)
        em = compute_performance_metrics(ens_r, spy_returns=spy_ens_r, annual_rf=DEFAULT_ANNUAL_RF, initial_capital=float(capital))

        ec1, ec2, ec3, ec4, ec5, ec6 = st.columns(6)
        ec1.metric("Ensemble End Wealth", f"${em['Final_Dollars']:,.0f}", f"{em['Total_Return']:+.1%}")
        ec2.metric("Ensemble CAGR", f"{em['CAGR']:+.1%}", f"Vol {em['Ann_Vol']:.1%}")
        ec3.metric("Ensemble Sharpe", f"{em['Sharpe']:.2f}", f"IS {em['IS_Sharpe']:.2f} / OOS {em['OOS_Sharpe']:.2f}")
        ec4.metric("Sortino / Calmar", f"{em['Sortino']:.2f}", f"Calmar {em['Calmar']:.2f}")
        ec5.metric("Max Drawdown", f"{em['Max_Drawdown']:.1%}", f"Avg Cash {ecash:.0%}")
        ec6.metric("Leverage Mode", f"{lev_choice:.2f}x", "Cash Acct" if lev_choice == 1.0 else "Net 6.5% Margin")

        gb1, gb2 = st.columns(2)
        with gb1:
            if st.button("🚀 Run Kernel 7: 25M Dynamic Adaptive Policies on RX 7900 XT"):
                from gpu_megacook_discovery import build_dynamic_feature_cubes, RISK_FEATURE_NAMES, MOM_FEATURE_NAMES
                daily_rf_v = (1.0 + DEFAULT_ANNUAL_RF) ** (1.0 / TRADING_DAYS) - 1.0
                rc_d, mc_d = build_dynamic_feature_cubes(s_ret_df, execution_lag=1, annual_rf=DEFAULT_ANNUAL_RF)
                yrs_u = sorted(s_ret_df.index.year.unique())
                yr_ids = np.array([yrs_u.index(y) for y in s_ret_df.index.year], dtype=np.int32)
                dyn_res = gpu_mega_dynamic_allocator_search(s_ret_df.values, rc_d, mc_d, yr_ids, total_policies=25_000_000, daily_rf=daily_rf_v, verbose=False)
                if dyn_res is not None:
                    z0 = dyn_res["champions"]["zero_opt_max_sharpe"]
                    wf = dyn_res["champions"]["strict_blind_walk_forward"]
                    st.success(
                        f"Kernel 7 evaluated **{dyn_res['n_evaluated']:,}** DYNAMIC policies in **{dyn_res['elapsed_ms']:.0f}ms** ({dyn_res['n_evaluated']/(dyn_res['elapsed_ms']/1000)/1e6:.1f}M/sec)! "
                        f"Zero-Opt Peak: **Sh {z0['Sharpe']:.2f}** (Calmar {z0['Calmar']:.2f}, MDD {z0['Max_Drawdown']:.1%}, {RISK_FEATURE_NAMES[z0['r_id']]}^{z0['p_risk']:.2f} x {MOM_FEATURE_NAMES[z0['m_id']]}) | "
                        f"Blind WF OOS: **Sh {wf['OOS_Sharpe']:.2f}**!"
                    )
        with gb2:
            if st.button("⚡ Run Kernel 5: 100M Static GPU Frontier on RX 7900 XT"):
                daily_rf_v = (1.0 + DEFAULT_ANNUAL_RF) ** (1.0 / TRADING_DAYS) - 1.0
                mega = gpu_mega_ensemble_search(s_ret_df.values, total_ensembles=100_000_000, daily_rf=daily_rf_v, max_single_w=0.40, n_cloud=2000, seed=7900)
                bw = mega["w_max_sharpe"]
                bw = bw / max(1e-9, bw.sum())
                best_sr = pd.Series(s_ret_df.values @ bw, index=s_ret_df.index)
                bm = compute_performance_metrics(best_sr, spy_returns=spy_ens_r, annual_rf=DEFAULT_ANNUAL_RF, initial_capital=float(capital))
                g_ms = mega["elapsed_ms"]
                st.success(
                    f"Kernel 5 evaluated **{mega['n_evaluated']:,}** static ensembles in **{g_ms:.1f}ms** "
                    f"({mega['n_evaluated']/max(1e-4, g_ms/1000)/1e6:.1f}M/sec)! Static Max-Sharpe: **${bm['Final_Dollars']:,.0f}** | Sh **{bm['Sharpe']:.2f}**"
                )

        ens_eq = (1.0 + ens_r).cumprod() * float(capital)
        ens_dd = (1.0 + ens_r).cumprod() / (1.0 + ens_r).cumprod().cummax() - 1.0
        spy_ens_eq = (1.0 + spy_ens_r).cumprod() * float(capital)

        c_left, c_right = st.columns([1.45, 1.0])
        with c_left:
            fig_e = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
            fig_e.add_trace(go.Scatter(x=ens_eq.index, y=ens_eq.values, name=mode_choice.split(" (")[0], line=dict(color="#10b981", width=2.8)), row=1, col=1)
            fig_e.add_trace(go.Scatter(x=spy_ens_eq.index, y=spy_ens_eq.values, name="SPY Benchmark", line=dict(color="#94a3b8", width=1.8, dash="dot")), row=1, col=1)
            fig_e.add_trace(go.Scatter(x=ens_dd.index, y=ens_dd.values * 100, name="Drawdown %", fill="tozeroy", line=dict(color="#f43f5e", width=1.4)), row=2, col=1)
            fig_e.update_layout(height=470, template="plotly_dark", hovermode="x unified", title="v5.0 Multi-Asset Super-Ensemble Growth & Drawdown")
            fig_e.update_yaxes(tickprefix="$", row=1, col=1)
            fig_e.update_yaxes(ticksuffix="%", row=2, col=1)
            st.plotly_chart(fig_e, use_container_width=True)
        with c_right:
            if dyn_w_df is not None:
                fig_dw = go.Figure()
                for col_w in dyn_w_df.columns:
                    if dyn_w_df[col_w].max() > 0.01:
                        fig_dw.add_trace(go.Scatter(x=dyn_w_df.index, y=dyn_w_df[col_w] * 100, name=col_w.split("_")[0] + " " + col_w.split("_")[1][:7], stackgroup="one"))
                fig_dw.update_layout(height=470, template="plotly_dark", title="Dynamic 30d Downside Risk-Parity Live Sleeve Weights (%)", yaxis_ticksuffix="%")
                st.plotly_chart(fig_dw, use_container_width=True)
            else:
                corr = s_ret_df.corr()
                short_c = [n.split("_")[0] + " " + n.split("_")[1][:6] for n in corr.columns]
                fig_hm = go.Figure(data=go.Heatmap(
                    z=corr.values, x=short_c, y=short_c, colorscale="RdBu_r", zmin=0.15, zmax=1.0,
                    text=np.round(corr.values, 2), texttemplate="%{text:.2f}",
                ))
                fig_hm.update_layout(height=470, template="plotly_dark", title="8-Sleeve Multi-Asset Correlations (0.17 Min!)")
                st.plotly_chart(fig_hm, use_container_width=True)

        st.subheader(f"Unified Multi-Asset Live Order Ticket (As of {closes.index[-1].strftime('%Y-%m-%d')} | ${float(capital)*lev_choice:,.0f} Gross)")
        w_dict_live = {s_names[j]: float(w_arr[j]) for j in range(len(s_names))}
        ens_ticket = build_live_ensemble_order_ticket(
            closes, rets, vol_60, bank, lr12, lr6, clean_mask, s_cfgs, s_res, w_dict_live,
            capital=float(capital) * lev_choice, etf_sleeves=etf_map,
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

    with tab6:
        st.subheader("v8.0 10-Point Institutional Torture Audit & 20-Year Multi-Cycle Validation (2007–2026)")
        t_csv = Path("reports/institutional_torture_audit.csv")
        m20_csv = Path("reports/multi_cycle_20y_validation.csv")
        b5_csv = Path("reports/full_5y_2022_bear_validation.csv")
        if t_csv.exists():
            st.markdown("#### 10-Point Execution Reality, AUM Capacity (`$10k -> $25M`), 10× Slippage & Anti-Overfit Audit")
            st.dataframe(pd.read_csv(t_csv), use_container_width=True, hide_index=True)
        if m20_csv.exists():
            st.markdown("#### 20-Year Multi-Cycle Crash Validation (`2007–2026`: 2008 GFC, 2011 Euro, 2018 Q4, 2020 COVID, 2022 Bear)")
            st.dataframe(pd.read_csv(m20_csv), use_container_width=True, hide_index=True)
        if b5_csv.exists():
            st.markdown("#### 5-Year 5,105-Stock Universe Including 2022 Rate-Hike Bear Market")
            st.dataframe(pd.read_csv(b5_csv), use_container_width=True, hide_index=True)
        if not t_csv.exists() and not m20_csv.exists():
            st.info("Run `python institutional_torture_lab.py` and `python multi_cycle_20y_and_walkforward.py` to generate v8.0 institutional audit CSVs.")


if __name__ == "__main__":
    main()
