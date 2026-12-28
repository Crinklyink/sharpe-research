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

from accelerator import detect_accelerator
from backtest_engine import DEFAULT_ANNUAL_RF, TRADING_DAYS, compute_signal_library
from compound_and_timing import (
    compute_compound_breakdown,
    run_block_bootstrap_monte_carlo,
)
from data_client import MassiveDataClient, build_eligibility_mask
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
    bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, clean_mask)
    return acc, closes, volumes, rets, vol_60, clean_mask, pure_mask, bank, lr12, lr6, audit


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

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Live Backtest & Compounding",
        "2. Live BUY / HOLD / SELL Ticket",
        "3. GPU 100k-Path Monte Carlo",
        "4. Verified Tiers (>=1.0 / 2.0 / 2.5 / 3.0)",
    ])

    with tab1:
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

    with tab2:
        board = generate_live_buy_hold_sell_board(
            closes, vol_60, bank, lr12, active_mask, res,
            buy_limit=buy_limit, hold_limit=hold_limit, top_n=top_n, hold_rank_buffer=hold_buf,
        )
        st.subheader(f"Live Actionable BUY / HOLD / SELL Signal Board (As of {board['As_Of'].iloc[0]})")
        st.dataframe(board, use_container_width=True, hide_index=True)
        st.subheader("Recent Explicit BUY / HOLD / SELL Events (Tranche 0)")
        st.dataframe(res.events_df.tail(35).iloc[::-1], use_container_width=True, hide_index=True)

    with tab3:
        n_sims_mc = st.select_slider("GPU Monte Carlo Paths", options=[10_000, 50_000, 100_000], value=100_000)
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

    with tab4:
        csv_p = Path("reports/sharpe_limit_tier_champions.csv")
        if csv_p.exists():
            st.subheader("Verified 4-Tranche Champions Across All Four Sharpe Limit Tiers")
            st.dataframe(pd.read_csv(csv_p), use_container_width=True, hide_index=True)
        else:
            st.warning("Run `python main.py` once to precompute the full tier summary CSV.")


if __name__ == "__main__":
    main()
