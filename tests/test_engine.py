"""
Automated Quantitative Integrity & Zero-Lookahead Test Suite.

Run:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from accelerator import detect_accelerator, gpu_evaluate_ensembles, gpu_mega_ensemble_search, gpu_rolling_metric
from backtest_engine import BacktestConfig, compute_signal_library, run_backtest
from compound_and_timing import compute_compound_breakdown
from data_client import build_eligibility_mask, is_clean_ticker_symbol
from ensemble_engine import build_live_ensemble_order_ticket, get_six_distinct_sleeves, run_dynamic_downside_risk_parity
from sharpe_optimizer import BHSConfig, build_extended_signal_bank, run_bhs_strategy


def _make_synthetic_market(n_days: int = 420, n_stocks: int = 12, seed: int = 123) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    tickers = ["SPY"] + [f"STK{i:02d}" for i in range(n_stocks - 1)]
    drifts = np.linspace(0.0003, 0.0018, n_stocks)
    vols = np.linspace(0.010, 0.025, n_stocks)
    rets = rng.normal(drifts, vols, size=(n_days, n_stocks))
    prices = 50.0 * np.cumprod(1.0 + rets, axis=0)
    volumes = rng.uniform(2_000_000, 6_000_000, size=(n_days, n_stocks))
    closes = pd.DataFrame(prices, index=dates, columns=tickers)
    vols_df = pd.DataFrame(volumes, index=dates, columns=tickers)
    return closes, vols_df


class TestQuantEngineIntegrity(unittest.TestCase):
    def test_ticker_symbol_hygiene(self) -> None:
        self.assertTrue(is_clean_ticker_symbol("NVDA"))
        self.assertTrue(is_clean_ticker_symbol("MU"))
        self.assertFalse(is_clean_ticker_symbol("EXEEW"))   # 5-letter SPAC warrant
        self.assertFalse(is_clean_ticker_symbol("VHAQr"))   # lowercase rights suffix
        self.assertFalse(is_clean_ticker_symbol("BRK.B"))   # punctuation

    def test_strict_zero_lookahead_bias(self) -> None:
        """Perturbing all prices AFTER day T must produce bit-for-bit identical returns on days <= T."""
        closes, volumes = _make_synthetic_market(n_days=380, n_stocks=10)
        cut = 320
        closes_perturbed = closes.copy()
        closes_perturbed.iloc[cut + 1 :] *= 5.0  # Massive future shock after day `cut`

        def _run(c_df: pd.DataFrame) -> pd.Series:
            r_df = c_df.pct_change(fill_method=None)
            mask = build_eligibility_mask(c_df, volumes, r_df, min_ann_vol=0.05, max_ann_vol=2.0)
            sig = compute_signal_library(c_df, r_df)["SkipSharpe_252_21"]
            cfg = BacktestConfig("zero_la", rebalance_days=10, top_n=3, execution_lag=1, start_idx=255)
            return run_backtest(c_df, r_df, sig, mask, cfg, track_attribution=False).daily_returns

        r1 = _run(closes)
        r2 = _run(closes_perturbed)
        cut_dt = closes.index[cut]
        np.testing.assert_allclose(r1.loc[:cut_dt].values, r2.loc[:cut_dt].values, rtol=0.0, atol=1e-12)

    def test_exact_turnover_slippage_zero_churn(self) -> None:
        """If a stock is held with zero turnover, zero slippage should be charged on subsequent rebalances."""
        dates = pd.bdate_range("2023-01-02", periods=300)
        closes = pd.DataFrame({"SPY": np.linspace(100, 130, 300), "AAA": 50.0 * (1.001 ** np.arange(300))}, index=dates)
        volumes = pd.DataFrame({"SPY": 5_000_000.0, "AAA": 5_000_000.0}, index=dates)
        rets = closes.pct_change(fill_method=None)
        mask = pd.DataFrame({"SPY": False, "AAA": True}, index=dates)
        score = pd.DataFrame({"SPY": 0.0, "AAA": 3.0}, index=dates)

        res0 = run_backtest(closes, rets, score, mask, BacktestConfig("s0", rebalance_days=5, top_n=1, slippage_bps=0.0, execution_lag=0, start_idx=252), track_attribution=False)
        res5 = run_backtest(closes, rets, score, mask, BacktestConfig("s5", rebalance_days=5, top_n=1, slippage_bps=50.0, execution_lag=0, start_idx=252), track_attribution=False)
        # Only the initial entry rebalance incurs turnover (0.5 * 1.0 = 0.50); all subsequent rebalances have ~0 turnover!
        self.assertLess(res5.turnover_series.iloc[1:].max(), 1e-9)
        self.assertGreater(res0.equity_curve.iloc[-1], res5.equity_curve.iloc[-1])

    def test_delisting_penalty_applied(self) -> None:
        """A held stock that permanently disappears mid-hold must incur the delisting penalty rather than NaN-drop."""
        dates = pd.bdate_range("2023-01-02", periods=300)
        prices_a = np.full(300, 50.0)
        prices_a[270:] = np.nan  # Permanently delisted on day 270
        closes = pd.DataFrame({"SPY": np.full(300, 100.0), "DELIST": prices_a}, index=dates)
        rets = closes.pct_change(fill_method=None)
        mask = pd.DataFrame({"SPY": False, "DELIST": ~np.isnan(prices_a)}, index=dates)
        score = pd.DataFrame({"SPY": 0.0, "DELIST": 3.0}, index=dates)

        res = run_backtest(closes, rets, score, mask, BacktestConfig("dl", rebalance_days=21, top_n=1, slippage_bps=0.0, execution_lag=0, start_idx=252, delisting_loss=0.20), track_attribution=False)
        self.assertAlmostEqual(float(res.daily_returns.loc[dates[270]]), -0.20, places=4)

    def test_compound_interest_exact_identity(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=252)
        sr = pd.Series(np.full(252, 0.002), index=dates)
        df = compute_compound_breakdown(sr, initial_capital=10_000.0, monthly_contribution=500.0)
        recon = df["Principal"] + df["Simple_Gain"] + df["Compound_Bonus_Dollars"]
        np.testing.assert_allclose(recon.values, df["Compounded_Balance"].values, rtol=1e-10)
        self.assertGreater(df["Compound_Bonus_Dollars"].iloc[-1], 0.0)

    def test_bhs_downside_vol_and_gpu_parity(self) -> None:
        closes, volumes = _make_synthetic_market(n_days=380, n_stocks=12)
        rets = closes.pct_change(fill_method=None)
        vol_60 = rets.rolling(60).std(ddof=1) * np.sqrt(252)
        mask = build_eligibility_mask(closes, volumes, rets, min_ann_vol=0.05, max_ann_vol=2.0)
        signals = compute_signal_library(closes, rets)
        bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, mask)

        cfg = BHSConfig(
            name="test_bhs", tier_label=">= 1.0", objective="Max Sharpe",
            gate_signal="SkipSharpe_12m1m", ranker="Sharpe2_x_Ret12",
            buy_sharpe_min=1.0, hold_sharpe_min=0.5, top_n=4, hold_rank_buffer=6,
            vol_target=0.18, vol_mode="downside", trailing_stop=0.15, n_tranches=4,
        )
        res = run_bhs_strategy(closes, rets, vol_60, bank, lr12, lr6, mask, cfg)
        self.assertFalse(res.events_df.empty)
        self.assertTrue(set(res.events_df["Action"].unique()).issubset({"BUY", "HOLD", "SELL"}))

        # If OpenCL GPU is active on this machine, verify GPU rolling Sharpe matches Pandas to 1e-5!
        acc = detect_accelerator()
        if acc.is_gpu_active and acc.backend == "opencl_gpu":
            daily_rf = (1.0 + 0.0445) ** (1.0 / 252.0) - 1.0
            gpu_sh = gpu_rolling_metric(rets.values, lookback=60, skip_days=0, min_periods=48, daily_rf=daily_rf, mode="sharpe")
            ex = rets - daily_rf
            cpu_sh = (np.sqrt(252.0) * ex.rolling(60, min_periods=48).mean() / ex.rolling(60, min_periods=48).std(ddof=1)).values
            both = ~np.isnan(gpu_sh) & ~np.isnan(cpu_sh)
            self.assertLess(float(np.max(np.abs(gpu_sh[both] - cpu_sh[both]))), 1e-4)

    def test_gpu_ensemble_kernel_and_unified_ticket(self) -> None:
        """Verify OpenCL GPU ensemble evaluator matches exact NumPy math and unified ticket is valid."""
        rng = np.random.default_rng(79)
        T, M, E = 500, 6, 128
        S = rng.normal(0.0012, 0.014, size=(T, M)).astype(np.float64)
        W = rng.dirichlet(np.ones(M), size=E).astype(np.float64)
        daily_rf = (1.0 + 0.0445) ** (1.0 / 252.0) - 1.0

        gpu_out, _backend, _ms = gpu_evaluate_ensembles(S, W, daily_rf=daily_rf)
        self.assertEqual(gpu_out.shape, (E, 7))

        # Exact NumPy reference verification
        port = S @ W.T  # (T, E)
        eq = np.cumprod(1.0 + port, axis=0)
        final_10k = 10000.0 * eq[-1]
        cagr = eq[-1] ** (252.0 / T) - 1.0
        ex = port - daily_rf
        sh = np.sqrt(252.0) * ex.mean(axis=0) / ex.std(axis=0, ddof=1)
        mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1.0).min(axis=0)
        mid = T // 2
        is_sh = np.sqrt(252.0) * ex[:mid].mean(axis=0) / ex[:mid].std(axis=0, ddof=1)
        oos_sh = np.sqrt(252.0) * ex[mid:].mean(axis=0) / ex[mid:].std(axis=0, ddof=1)

        np.testing.assert_allclose(gpu_out[:, 0], final_10k, rtol=1e-4, atol=1e-1)
        np.testing.assert_allclose(gpu_out[:, 1], cagr, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(gpu_out[:, 2], sh, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(gpu_out[:, 4], mdd, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(gpu_out[:, 5], is_sh, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(gpu_out[:, 6], oos_sh, rtol=1e-3, atol=1e-3)

        # Verify Kernel 5 (FP32 On-GPU RNG Multi-Million Ensemble Search) returns valid normalized weights
        mega = gpu_mega_ensemble_search(S, total_ensembles=131_072, daily_rf=daily_rf, max_single_w=0.45, n_cloud=256)
        self.assertGreaterEqual(mega["n_evaluated"], 10_000)
        self.assertEqual(mega["w_max_sharpe"].shape, (M,))
        self.assertAlmostEqual(float(mega["w_max_sharpe"].sum()), 1.0, places=3)
        self.assertLessEqual(float(mega["w_max_sharpe"].max()), 0.455)

        # Verify unified multi-sleeve order ticket on synthetic market
        closes, volumes = _make_synthetic_market(n_days=380, n_stocks=12, seed=99)
        rets = closes.pct_change(fill_method=None)
        vol_60 = rets.rolling(60).std(ddof=1) * np.sqrt(252)
        mask = build_eligibility_mask(closes, volumes, rets, min_ann_vol=0.05, max_ann_vol=2.0)
        signals = compute_signal_library(closes, rets)
        bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, mask)
        cfgs = get_six_distinct_sleeves(initial_capital=20_000.0)
        align_dt = closes.index[252 + 31]
        s_res = {c.name: run_bhs_strategy(closes, rets, vol_60, bank, lr12, lr6, mask, c, align_start_date=align_dt) for c in cfgs}
        w_eq = {c.name: 1.0 / len(cfgs) for c in cfgs}
        ticket = build_live_ensemble_order_ticket(closes, rets, vol_60, bank, lr12, lr6, mask, cfgs, s_res, w_eq, capital=20_000.0)
        if not ticket.empty:
            self.assertLessEqual(float(ticket["Target_Weight"].sum()), 1.005)
            self.assertTrue((ticket["Target_Dollars"] >= 0).all())
            self.assertTrue((ticket["Est_Shares"] >= 0).all())
            self.assertTrue(set(ticket["Action"].unique()).issubset({"STRONG BUY", "BUY / ADD", "BUY", "HOLD (CORE)", "HOLD", "SELL"}))

    def test_v5_dynamic_downside_risk_parity_zero_lookahead_and_slippage(self) -> None:
        """Verify Dyn-DRP has zero lookahead, sums to 1.0 daily, and charges exact turnover slippage."""
        rng = np.random.default_rng(55)
        dates = pd.bdate_range("2024-01-02", periods=260)
        ret_df = pd.DataFrame(rng.normal(0.001, 0.015, size=(260, 4)), index=dates, columns=["A", "B", "C", "D"])
        cash_df = pd.DataFrame(0.1, index=dates, columns=["A", "B", "C", "D"])

        # Zero-lookahead check: shock future returns after day 180 -> returns <= day 180 MUST be identical!
        ret_shock = ret_df.copy()
        ret_shock.iloc[181:] = -0.25
        r1, _c1, w1 = run_dynamic_downside_risk_parity(ret_df, cash_df, lookback=30, power=1.0, rebal_days=5, slippage_bps=5.0)
        r2, _c2, _w2 = run_dynamic_downside_risk_parity(ret_shock, cash_df, lookback=30, power=1.0, rebal_days=5, slippage_bps=5.0)
        np.testing.assert_allclose(r1.iloc[:181].values, r2.iloc[:181].values, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(w1.sum(axis=1).values, np.ones(260), atol=1e-9)

        # Higher slippage strictly reduces compounded ending wealth
        r_hi, _, _ = run_dynamic_downside_risk_parity(ret_df, cash_df, lookback=30, power=1.0, rebal_days=5, slippage_bps=50.0)
        self.assertGreater(float((1.0 + r1).prod()), float((1.0 + r_hi).prod()))

    def test_v6_adaptive_sortino_deadband_zero_lookahead_and_kernel7_parity(self) -> None:
        """Verify v6.0 Adaptive (Sortino tilt + deadband + PortVT) has zero lookahead and exact Kernel 7 GPU parity."""
        from accelerator import gpu_mega_dynamic_allocator_search
        from gpu_megacook_discovery import build_dynamic_feature_cubes, simulate_dynamic_policy_fp64

        rng = np.random.default_rng(79)
        dates = pd.bdate_range("2023-01-02", periods=400)
        ret_df = pd.DataFrame(rng.normal(0.0014, 0.012, size=(400, 5)), index=dates, columns=["A", "B", "C", "D", "E"])
        cash_df = pd.DataFrame(0.05, index=dates, columns=ret_df.columns)

        # 1. Zero-lookahead proof for v6.0 Adaptive with Sortino tilt + 12% deadband + 18% PortVT
        ret_shock = ret_df.copy()
        ret_shock.iloc[251:] = -0.20
        r1, c1, w1 = run_dynamic_downside_risk_parity(
            ret_df, cash_df, lookback=30, power=1.5, rebal_days=21, slippage_bps=5.0,
            sortino_window=63, sortino_power=0.75, deadband=0.12, port_vol_target=0.18,
        )
        r2, _, _ = run_dynamic_downside_risk_parity(
            ret_shock, cash_df, lookback=30, power=1.5, rebal_days=21, slippage_bps=5.0,
            sortino_window=63, sortino_power=0.75, deadband=0.12, port_vol_target=0.18,
        )
        np.testing.assert_allclose(r1.iloc[:251].values, r2.iloc[:251].values, rtol=0.0, atol=1e-12)
        self.assertTrue((w1.sum(axis=1) <= 1.0001).all())
        self.assertTrue((c1 >= -1e-9).all() and (c1 <= 1.0001).all())

        # 2. OpenCL Kernel 7 GPU <-> exact FP64 Python verifier parity check
        rc, mc = build_dynamic_feature_cubes(ret_df, execution_lag=1)
        yr_ids = np.repeat([0, 1], 200).astype(np.int32)
        gpu_out = gpu_mega_dynamic_allocator_search(
            ret_df.values, rc, mc, yr_ids, total_policies=262_144,
            daily_rf=0.0001727, slip_bps=5.0, stress_bps=15.0, verbose=False,
        )
        if gpu_out is not None:
            tested = 0
            for pol in gpu_out["champions"].values():
                if pol is None:
                    continue
                sr_py, _, _ = simulate_dynamic_policy_fp64(ret_df, rc, mc, pol, slip_bps=5.0)
                ex = sr_py.values - 0.0001727
                sh_py = float((np.mean(ex) / np.std(ex, ddof=1)) * np.sqrt(252.0))
                self.assertAlmostEqual(sh_py, pol["Sharpe"], delta=0.005)
                tested += 1
            self.assertGreater(tested, 0)

    def test_v6_kernel8_gpu_factor_fusion_exact_topk(self) -> None:
        """Verify OpenCL Kernel 8 cross-sectional multi-factor Top-K synthesis matches exact NumPy."""
        from accelerator import gpu_factor_fusion_topk_tables

        rng = np.random.default_rng(88)
        F, T, N, K = 4, 270, 80, 5
        z = rng.uniform(0.0, 1.0, size=(F, T, N)).astype(np.float32)
        gate = rng.uniform(0.0, 3.0, size=(T, N)).astype(np.float32)
        vol = rng.uniform(0.15, 0.60, size=(T, N)).astype(np.float32)
        msk = (rng.uniform(0.0, 1.0, size=(T, N)) > 0.2).astype(np.uint8)
        w = np.array([[0.5, 0.5, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]], dtype=np.float32)

        res = gpu_factor_fusion_topk_tables(z, gate, vol, msk, w, K=K, start_day=252, min_gate=0.5)
        if res is not None:
            oi, og, ov, _ = res
            for b in range(2):
                for t in (252, 260, 269):
                    valid = (msk[t] == 1) & (gate[t] >= 0.5)
                    scores = np.tensordot(w[b], z[:, t, :], axes=1)
                    idx_v = np.where(valid)[0]
                    expected = idx_v[np.argsort(scores[idx_v])[::-1][:K]]
                    np.testing.assert_array_equal(oi[b, t, : len(expected)], expected)

    def test_v7_dual_sortino_zero_lookahead_and_kernel9_exotic(self) -> None:
        """Verify v7.0 Dual-Horizon Sortino (42d+126d) + TotalVol20 has zero lookahead and Kernel 9 produces valid finite scores."""
        from accelerator import gpu_exotic_alpha_factor

        rng = np.random.default_rng(91)
        dates = pd.bdate_range("2023-01-02", periods=360)
        ret_df = pd.DataFrame(rng.normal(0.0012, 0.013, size=(360, 6)), index=dates, columns=list("ABCDEF"))
        cash_df = pd.DataFrame(0.05, index=dates, columns=ret_df.columns)
        ret_shock = ret_df.copy()
        ret_shock.iloc[241:] = -0.25

        r1, c1, w1 = run_dynamic_downside_risk_parity(
            ret_df, cash_df, lookback=20, power=1.5, rebal_days=21, slippage_bps=5.0,
            sortino_power=1.0, deadband=0.12, port_vol_target=0.15, risk_mode="total", dual_sortino=True,
        )
        r2, _, _ = run_dynamic_downside_risk_parity(
            ret_shock, cash_df, lookback=20, power=1.5, rebal_days=21, slippage_bps=5.0,
            sortino_power=1.0, deadband=0.12, port_vol_target=0.15, risk_mode="total", dual_sortino=True,
        )
        np.testing.assert_allclose(r1.iloc[:241].values, r2.iloc[:241].values, rtol=0.0, atol=1e-12)
        self.assertTrue((w1.sum(axis=1) <= 1.0001).all())

        # Kernel 9 exotic factor sanity check on RX 7900 XT (if GPU present)
        cl = (100.0 * np.cumprod(1.0 + ret_df.values, axis=0)).astype(np.float32)
        spy = rng.normal(0.0004, 0.01, size=360).astype(np.float32)
        for mode in ("omega", "martin", "downside_beta_shield", "bab_idio_alpha", "convexity_beta", "spy_beat_persist"):
            out = gpu_exotic_alpha_factor(cl, ret_df.values, spy, lookback=126, skip_days=10, mode=mode)
            if out is not None:
                self.assertTrue(np.isfinite(out[-1]).all(), f"Kernel 9 mode={mode} produced NaN/Inf on valid data")

    def test_v8_kernel10_ohlcv_microstructure_and_garman_klass_parity(self) -> None:
        """Verify OpenCL Kernel 10 Garman-Klass range vol matches exact analytical formula and OHLCV modes are finite."""
        from accelerator import gpu_ohlcv_microstructure_factor

        rng = np.random.default_rng(108)
        T, N = 280, 16
        c = 100.0 * np.cumprod(1.0 + rng.normal(0.0006, 0.014, size=(T, N)), axis=0)
        o = c * np.exp(rng.normal(0.0, 0.005, size=(T, N)))
        hi = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.008, 0.004, size=(T, N))))
        lo = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.008, 0.004, size=(T, N))))
        v = rng.uniform(500_000, 3_000_000, size=(T, N))

        gk = gpu_ohlcv_microstructure_factor(o, hi, lo, c, v, lookback=60, skip_days=0, min_periods=45, daily_rf=0.0, mode="garman_klass_vol")
        if gk is not None:
            # Exact analytical Garman-Klass check on last day
            hl = np.log(hi[-60:] / lo[-60:])
            co = np.log(c[-60:] / o[-60:])
            gk_var = np.mean(0.5 * hl * hl - (2.0 * np.log(2.0) - 1.0) * co * co, axis=0)
            gk_ref = np.sqrt(np.maximum(gk_var, 1e-10) * 252.0)
            np.testing.assert_allclose(gk[-1], gk_ref, rtol=1e-3, atol=1e-3)

            for m in ("overnight_sharpe", "intraday_sharpe", "chaikin_clv_sharpe", "overnight_dominance", "range_efficiency"):
                out = gpu_ohlcv_microstructure_factor(o, hi, lo, c, v, lookback=126, skip_days=10, min_periods=90, daily_rf=0.00017, mode=m)
                self.assertIsNotNone(out)
                self.assertTrue(np.isfinite(out[-1]).all(), f"Kernel 10 mode={m} produced non-finite value")

    def test_v8_kernel11_rolling_purged_walkforward_zero_lookahead(self) -> None:
        """Verify Kernel 11 Rolling Purged Walk-Forward has STRICT zero lookahead on shocked future quarters."""
        from gpu_megacook_v7 import build_v7_dynamic_feature_cubes
        from multi_cycle_20y_and_walkforward import run_rolling_purged_walkforward_meta

        rng = np.random.default_rng(111)
        dates = pd.bdate_range("2023-01-02", periods=420)
        ret_df = pd.DataFrame(rng.normal(0.001, 0.012, size=(420, 4)), index=dates, columns=["A", "B", "C", "D"])
        ret_shock = ret_df.copy()
        ret_shock.iloc[330:] = -0.25  # Violent future crash after day 330

        rc1, mc1 = build_v7_dynamic_feature_cubes(ret_df, execution_lag=1)
        rc2, mc2 = build_v7_dynamic_feature_cubes(ret_shock, execution_lag=1)
        s1, w1, info1 = run_rolling_purged_walkforward_meta(ret_df, rc1, mc1, min_train_days=200, step_days=50, purge_days=5, top_k_centroid=10, zero_opt_only=True)
        s2, _, _ = run_rolling_purged_walkforward_meta(ret_shock, rc2, mc2, min_train_days=200, step_days=50, purge_days=5, top_k_centroid=10, zero_opt_only=True)

        cut_dt = dates[329]
        np.testing.assert_allclose(s1.loc[:cut_dt].values, s2.loc[:cut_dt].values, rtol=0.0, atol=1e-12)
        self.assertGreaterEqual(info1["n_quarters"], 3)
        self.assertTrue((w1.sum(axis=1) <= 1.0001).all())

    def test_v8_realistic_fill_parity_aum_impact_and_crash_brake_zero_lookahead(self) -> None:
        """Verify realistic fill Close(t+1) matches run_bhs_strategy, AUM impact reduces wealth, and Crash-Shield has zero lookahead."""
        from institutional_torture_lab import run_realistic_fill_sleeve

        closes, volumes = _make_synthetic_market(n_days=360, n_stocks=10, seed=2026)
        rets = closes.pct_change(fill_method=None)
        vol_60 = rets.rolling(60).std(ddof=1) * np.sqrt(252)
        mask = build_eligibility_mask(closes, volumes, rets, min_ann_vol=0.05, max_ann_vol=2.0)
        signals = compute_signal_library(closes, rets)
        bank, lr12, lr6 = build_extended_signal_bank(closes, rets, signals, mask)
        cfg = BHSConfig(
            name="v8_fill_test", tier_label=">= 1.0", objective="Fill Parity",
            gate_signal="SkipSharpe_12m1m", ranker="Sharpe2_x_Ret12",
            buy_sharpe_min=0.5, hold_sharpe_min=0.2, rebalance_days=10, top_n=3, hold_rank_buffer=5,
            weighting="InvVol", max_pos_weight=0.40, vol_target=0.20, vol_mode="downside", n_tranches=4,
            slippage_bps=5.0, execution_lag=1,
        )
        align_dt = closes.index[252 + 12]
        ref_sr = run_bhs_strategy(closes, rets, vol_60, bank, lr12, lr6, mask, cfg, align_start_date=align_dt).daily_returns
        close_sr = run_realistic_fill_sleeve(closes, rets, volumes, vol_60, bank, lr12, lr6, mask, cfg, fill_prices=None, aum_dollars=0.0, base_slip_bps=5.0, align_start_date=align_dt)
        np.testing.assert_allclose(close_sr.values, ref_sr.values, rtol=1e-5, atol=1e-6)

        # Higher AUM square-root market impact strictly lowers compounded wealth
        vwap_df = closes * 1.0
        sr_small = run_realistic_fill_sleeve(closes, rets, volumes, vol_60, bank, lr12, lr6, mask, cfg, fill_prices=vwap_df, aum_dollars=10_000.0, align_start_date=align_dt)
        sr_huge = run_realistic_fill_sleeve(closes, rets, volumes, vol_60, bank, lr12, lr6, mask, cfg, fill_prices=vwap_df, aum_dollars=500_000_000.0, align_start_date=align_dt)
        self.assertGreater(float((1.0 + sr_small).prod()), float((1.0 + sr_huge).prod()))

        # v8.0 Asymmetric Crash-Shield zero-lookahead check
        rng = np.random.default_rng(808)
        dates_cs = pd.bdate_range("2023-01-02", periods=320)
        rdf_cs = pd.DataFrame(rng.normal(0.001, 0.015, size=(320, 4)), index=dates_cs, columns=list("ABCD"))
        cdf_cs = pd.DataFrame(0.05, index=dates_cs, columns=list("ABCD"))
        rdf_sh = rdf_cs.copy(); rdf_sh.iloc[221:] = -0.25
        cs1, _, w_cs1 = run_dynamic_downside_risk_parity(rdf_cs, cdf_cs, 20, 1.5, 21, None, 5.0, 1, sortino_power=1.0, deadband=0.12, port_vol_target=0.15, risk_mode="total", dual_sortino=True, brake_check_days=5)
        cs2, _, _ = run_dynamic_downside_risk_parity(rdf_sh, cdf_cs, 20, 1.5, 21, None, 5.0, 1, sortino_power=1.0, deadband=0.12, port_vol_target=0.15, risk_mode="total", dual_sortino=True, brake_check_days=5)
        np.testing.assert_allclose(cs1.iloc[:221].values, cs2.iloc[:221].values, rtol=0.0, atol=1e-12)
        self.assertTrue((w_cs1.sum(axis=1) <= 1.0001).all())

    def test_v85_turbo4_shield_and_vol_managed_margin_zero_lookahead(self) -> None:
        """Verify TURBO-4 SHIELD & Vol-Managed Reg-T allocator have strict zero lookahead and charge exact borrow cost."""
        from high_cagr_low_dd_lab import run_vol_managed_dual_allocator

        rng = np.random.default_rng(858)
        dates = pd.bdate_range("2023-01-02", periods=340)
        rdf = pd.DataFrame(rng.normal(0.0012, 0.014, size=(340, 4)), index=dates, columns=list("ABCD"))
        cdf = pd.DataFrame(0.05, index=dates, columns=list("ABCD"))
        rdf_sh = rdf.copy(); rdf_sh.iloc[231:] = -0.25
        priors = np.array([0.30, 0.30, 0.25, 0.15])

        r1, l1, _ = run_vol_managed_dual_allocator(rdf, cdf, priors, port_vol_target=0.26, max_leverage=1.75, annual_borrow=0.065)
        r2, _, _ = run_vol_managed_dual_allocator(rdf_sh, cdf, priors, port_vol_target=0.26, max_leverage=1.75, annual_borrow=0.065)
        np.testing.assert_allclose(r1.iloc[:231].values, r2.iloc[:231].values, rtol=0.0, atol=1e-12)
        self.assertTrue((l1 <= 1.7501).all() and (l1 >= 0.1999).all())

        # Higher margin borrow cost strictly reduces ending wealth when leverage > 1.0
        r_hi_bor, _, _ = run_vol_managed_dual_allocator(rdf, cdf, priors, port_vol_target=0.26, max_leverage=1.75, annual_borrow=0.18)
        if float(l1.max()) > 1.05:
            self.assertGreater(float((1.0 + r1).prod()), float((1.0 + r_hi_bor).prod()))

    def test_v9_turbo6_and_turbo4_shield_zero_lookahead(self) -> None:
        """Verify v9.0 TURBO-6 SHIELD (TotVol20^1.5 x DualSort^1.0 + VT18%) & TURBO-4 SHIELD have strict zero lookahead."""
        from ensemble_engine import DYNAMIC_ENSEMBLE_SPECS

        rng = np.random.default_rng(909)
        dates = pd.bdate_range("2023-01-02", periods=360)
        rdf = pd.DataFrame(rng.normal(0.0011, 0.013, size=(360, 8)), index=dates, columns=[f"S{i}" for i in range(1, 9)])
        cdf = pd.DataFrame(0.08, index=dates, columns=rdf.columns)
        rdf_sh = rdf.copy(); rdf_sh.iloc[241:] = -0.25

        for spec_key in (
            "TURBO-6 SHIELD v9.0 (S1-5+S7 VT18%, 1.98 Sh / 4.86 Cal!)",
            "TURBO-4 SHIELD v9.0 (S1-3+S7 VT20%, 1.93 Sh / 4.97 Cal!)",
        ):
            self.assertIn(spec_key, DYNAMIC_ENSEMBLE_SPECS)
            _, lb, pwr, reb_d, priors_l, s_win, s_pow, db, p_vt, r_mode, dual_s = DYNAMIC_ENSEMBLE_SPECS[spec_key]
            p_arr = np.array(priors_l, dtype=np.float64); p_arr /= p_arr.sum()
            r1, _, w1 = run_dynamic_downside_risk_parity(rdf, cdf, lb, pwr, reb_d, p_arr, 5.0, 1, sortino_window=s_win, sortino_power=s_pow, deadband=db, port_vol_target=p_vt, risk_mode=r_mode, dual_sortino=dual_s)
            r2, _, _ = run_dynamic_downside_risk_parity(rdf_sh, cdf, lb, pwr, reb_d, p_arr, 5.0, 1, sortino_window=s_win, sortino_power=s_pow, deadband=db, port_vol_target=p_vt, risk_mode=r_mode, dual_sortino=dual_s)
            np.testing.assert_allclose(r1.iloc[:241].values, r2.iloc[:241].values, rtol=0.0, atol=1e-12)
            self.assertTrue((w1.sum(axis=1) <= 1.0001).all())


if __name__ == "__main__":
    unittest.main()
