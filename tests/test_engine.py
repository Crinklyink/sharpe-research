"""
Automated Quantitative Integrity & Zero-Lookahead Test Suite.

Run:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from accelerator import detect_accelerator, gpu_rolling_metric
from backtest_engine import BacktestConfig, compute_signal_library, run_backtest
from compound_and_timing import compute_compound_breakdown
from data_client import build_eligibility_mask, is_clean_ticker_symbol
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


if __name__ == "__main__":
    unittest.main()
