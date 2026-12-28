# Sharpe Research — GPU-Accelerated Buy/Hold/Sell Sharpe-Limit Optimizer, Compounding & Quant Studio

Quantitative research, GPU-accelerated backtesting, and live order-sizing suite evaluating Sharpe-ratio-driven stock selection across the survivorship-bias-free US equity universe (~19,944 raw tickers → ~5,105 active liquid tickers, 2021–2026) via the Massive API.

### Highlights (v2.0)
- **Native OpenCL GPU Acceleration (`accelerator.py`)**: Runs directly on **AMD Radeon RX 7900 XT** (and NVIDIA / Intel OpenCL GPUs) with automatic 16-core Numba CPU fallback:
  - **40,500 full 4-year daily Buy/Hold/Sell backtests in 0.09s (~470,000 backtests/sec on RX 7900 XT!)**
  - **200,000 10-year Monte Carlo compounding paths in 17.6 ms**
  - **Rolling Sharpe / Sortino / Volatility across 5,105 × 1,253 tickers 4.1× faster than Pandas** (matching to `7.4e-7`)
- **Asymmetric Downside Semi-Volatility Targeting**: De-risks into 4.45% T-bill cash *only* when downside volatility accelerates — avoiding premature trimming on big upside breakouts and boosting both In-Sample and Out-of-Sample Sharpe across every tier.
- **Explicit BUY / HOLD / SELL State Machine + Sharpe Limit Tiers (`>= 1.0`, `>= 2.0`, `>= 2.5`, `>= 3.0`)**: 4 staggered weekly tranches eliminating rebalance-day timing luck.
- **Interactive Quant Studio (`streamlit run app.py`)** + **Standalone CLI Order Ticket (`python trade_signals.py`)** with exact Inverse-Vol dollar allocations, share counts, and 15% trailing stops.
- **Verified Zero-Lookahead Unit Tests (`tests/test_engine.py`) + GitHub Actions CI**: Proves bit-for-bit zero lookahead, exact turnover slippage, delisting loss modeling, compounding identities, and GPU-vs-CPU numerical parity.

---

## Key Research Findings (Aligned Window: `2023-01-24` → `2026-12-24`)

*All backtests use daily mark-to-market equity curves, realistic 1-day execution lag (`--lag 1`), exact turnover-based slippage (`5 bps/side`), delisting protection (`-15%`), and `4.45%` risk-free T-bill yield on cash.*

### 4-Tranche Sharpe-Limit Tier Champions (`>= 1.0`, `>= 2.0`, `>= 2.5`, `>= 3.0`)

| Sharpe Limit Tier | Objective | 4-Tranche Verified Champion | $10k End | CAGR | Daily Sharpe | Sortino | Max DD | IS / OOS Sharpe | Avg Cash |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`>= 2.0` (GRAND CHAMPION)** | **Max Sharpe** | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 5, InvVol, **Downside VT 20%** (Hold `>= 1.5`) | **$57,763** | **+56.5%** | **1.34** | **2.06** | **-26.0%** | **1.31 / 1.38** | 28% |
| **`>= 2.0`** | **Max Return** | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 5, InvVol, **Downside VT 24%** | **$62,433** | **+59.6%** | **1.32** | **2.04** | -27.6% | **1.29 / 1.36** | 23% |
| `>= 1.0` | Max Sharpe | `Sharpe 252d` + `Sharpe² × log(1+Ret12)`, Top 15, Sharpe²-Wt, **Downside VT 18%** | $49,813 | +50.7% | **1.31** | 1.92 | -26.5% | 1.56 / 1.14 | 26% |
| `>= 1.0` | Max Return | `SkipSharpe 12m-1m` + `Sharpe × Ret12`, Top 5, InvVol, **Downside VT 24%** | $58,255 | +56.8% | **1.22** | 1.92 | -30.5% | 1.07 / 1.34 | 25% |
| `>= 2.5` | Max Sharpe | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 10, EW, **Downside VT 20%** | $47,045 | +48.5% | **1.29** | 1.90 | -27.0% | 1.52 / 1.16 | 30% |
| `>= 2.5` | Max Return | `FastMulti Blend` + `Sharpe × Ret6`, Top 5, 10d Rebal, InvVol | $47,766 | +49.1% | 0.80 | 1.59 | -40.6% | 0.85 / 0.87 | 3% |
| **`>= 3.0` (Cash-Shield)** | **Max Sharpe** | `FastMulti Blend` + `Sharpe × Ret12`, Top 5, InvVol, Sym VT 18% | $30,858 | +33.4% | **1.05** | 1.54 | **-19.3%** | 1.24 / 0.92 | **43%** |
| `>= 3.0` | Max Return | `SkipSortino 12m-1m` + `Sharpe × Ret12`, Top 5, 10d Rebal, 18% Trailing Stop | $43,919 | +45.9% | 0.92 | 1.43 | -53.5% | 0.91 / 0.94 | 10% |
| *Benchmark* | *Buy & Hold* | *SPY (aligned exact dates)* | *$18,477* | *+18.0%* | *0.87* | *1.22* | *-19.0%* | *1.49 / 0.43* | *0%* |

### Grand Champion Compounding Summary ($10k Start, 4 Years)
- **Principal ($10,000)** + **Simple Gain ($19,908)** + **Pure Compound Interest Bonus (+$27,855)** = **$57,763** (`5.78x` vs. SPY `$18,477`).
- Out-of-Sample Sharpe (**1.38**) beat In-Sample Sharpe (**1.31**), with **100% of trading days active** (`985/985`), averaging **72% stocks / 28% T-bill cash**.

---

## Visual Highlights

### Grand Champion (Downside Semi-Vol) vs. Core, Benchmarks & Legacy
![Strategy Comparison](reports/charts/01_strategy_comparison_compounded.png)

### Sharpe Limit Tiers (`>= 1.0`, `>= 2.0`, `>= 2.5`, `>= 3.0`)
![Sharpe Limit Tiers](reports/charts/09_sharpe_limit_tiers_max_sharpe_vs_return.png)

### 40,500-Backtest GPU Efficient Frontier & Anti-Overfitting Proof
![Efficient Frontier](reports/charts/10_massive_sweep_efficient_frontier.png)

### Buy / Hold / Sell Engine & Live Signal Board
![Buy Hold Sell Board](reports/charts/11_buy_hold_sell_signals_and_actions.png)

### Time of Return, Compound Interest & Held vs. Not-Held Variations
| Time of Return & Signal Half-Life | Compound Interest & 10Y GPU Monte Carlo |
|---|---|
| ![Time of Return](reports/charts/02_best_time_of_return_heatmaps.png) | ![Compound Interest](reports/charts/03_compound_interest_and_dca.png) |

| Held vs. Not-Held Selection Buckets | Leave-One-Out & Stock P&L Attribution |
|---|---|
| ![Held vs Not Held](reports/charts/04_held_vs_not_held_buckets.png) | ![Leave One Out](reports/charts/05_leave_one_out_and_stock_attribution.png) |

> Open [`reports/sharpe_research_dashboard.html`](reports/sharpe_research_dashboard.html) locally in any browser for the full 7-tab interactive Plotly dashboard, or launch `streamlit run app.py` for the live interactive Quant Studio.

---

## Project Structure

```text
├── main.py                     # Full CLI pipeline (GPU sweep, 11 charts, CSVs & 7-tab HTML dashboard)
├── app.py                      # Live Streamlit Interactive Quant Studio (real-time sliders + GPU Monte Carlo)
├── trade_signals.py            # Fast CLI Order Ticket & Share Sizer (exact $ weights, shares & 15% stops)
├── accelerator.py              # Native OpenCL GPU kernels (AMD RX 7900 XT / NVIDIA / Intel) + Numba fallback
├── data_client.py              # Massive API client, Parquet cache migration, holiday cache & hygiene masks
├── backtest_engine.py          # Daily mark-to-market vectorized backtester with exact turnover slippage
├── sharpe_optimizer.py         # Buy/Hold/Sell state machine, Downside Semi-Vol targeting & GPU parallel sweeper
├── compound_and_timing.py      # Compounding/DCA/200k-path GPU Monte Carlo & held-vs-not-held counterfactuals
├── visualizations.py           # 11 high-DPI static PNG charts + 7-tab interactive Plotly HTML dashboard
├── tests/test_engine.py        # Zero-lookahead, exact slippage, delisting, compounding & GPU parity tests
├── .github/workflows/ci.yml    # Automated GitHub Actions CI running test suite on every push
├── requirements.txt            # Python dependencies
├── .env.example                # Massive API key template (copy to .env)
└── reports/
    ├── sharpe_research_dashboard.html
    ├── charts/                 # 11 publication-grade PNG charts
    └── *.csv                   # Tier champions, live BHS order ticket, LOO, missed winners & 40,500-run GPU sweep
```

---

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Set your Massive API key (only needed to download/refresh market data):**
   ```bash
   cp .env.example .env
   # Edit .env and set MASSIVE_API_KEY=...
   ```
3. **Run the full GPU-accelerated research pipeline:**
   ```bash
   python main.py --refresh-api --fetch-metadata   # First run: download data & build Parquet cache
   python main.py --run-sweep                      # Runs 40,500 GPU backtests + 200k GPU Monte Carlo paths
   ```
4. **Launch the Live Interactive Streamlit Studio:**
   ```bash
   streamlit run app.py
   ```
5. **Print Today's Exact BUY / HOLD / SELL Order Ticket & Share Counts:**
   ```bash
   python trade_signals.py --capital 25000 --sharpe-limit 2.0 --hold-limit 1.5
   ```
6. **Run Zero-Lookahead & GPU Parity Unit Tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

*Disclaimer: This repository is for quantitative research and educational purposes only and is not financial advice. Historical backtest performance does not guarantee future results.*
