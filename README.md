# Sharpe Research v4.0 — GPU-Accelerated 6-Factor Orthogonal Super-Ensemble, Anti-Overfitting Lab & Quant Studio

Quantitative research, native OpenCL GPU backtesting (**AMD Radeon RX 7900 XT** / NVIDIA / Intel), anti-overfitting torture suite, and live unified order-sizing platform across the survivorship-bias-free US equity universe (~19,944 raw tickers → ~5,105 active liquid tickers, 2021–2026) via the Massive API.

### Highlights (v4.0 — MEGACOOK GPU & Anti-Overfit Certified)
- **Full-Throttle Native OpenCL GPU Engine (`accelerator.py` — 6 Custom GPU Kernels)**:
  - **933,120 full 4-year daily Buy/Hold/Sell backtests in `0.83s` (`1,118,803 backtests/sec`!)** on AMD Radeon RX 7900 XT (`gfx1100`, 21.5 GB VRAM)
  - **2,000,158,720 (2 BILLION) multi-sleeve ensemble portfolios in `13.85s` (`144–177 MILLION ensembles/sec`!)** via pure-FP32 on-GPU PCG RNG Kernel 5 (Windows WDDM TDR-safe chunking)
  - **10,000,000 10-year Monte Carlo compounding paths (`25.2 BILLION` simulated trading days) in `782 ms` (`12.8M paths/sec`)**
  - **GPU Academic Alpha Factor Kernel 6**: Computes SPY-Beta-Hedged Idiosyncratic Residual Alpha Sharpe, Clenow Exponential Regression Slope × R², and Rolling Calmar across all 5,105 tickers natively on GPU
- **6 Truly Orthogonal Academic Factor Sleeves (Pairwise Correlations Down to `0.37`)**:
  Discovered by scanning **17 distinct academic factor families** across **313,344 4-tranche GPU backtests** ranked by **anti-overfitting parameter-plateau width** (not single lucky peaks!):
  1. `S1_Pullback_Uptrend_5d` — **Mean-Reversion + Trend Hybrid (#1 Anti-Overfitting Plateau across 17 factors!)**: buys `12m-1m` Sharpe leaders on brief `-10d` dips (`+81.0%` CAGR, `1.51` Sharpe, `IS 1.54 / OOS 1.51`)
  2. `S2_Sortino12m_Rocket_5d` — **Downside-Only Sortino Momentum Rocket** (`+89.4%` CAGR, `1.22` Sharpe, `0.37` corr to `S6`)
  3. `S3_Lim20_Top3_21d_VT36` — **Monthly High-Conviction Skip-Sharpe Top-3** (`+76.1%` CAGR, `1.30` Sharpe, low churn, `IS 1.11 / OOS 1.47`)
  4. `S4_IdioAlpha_12m_21d` — **SPY-Beta-Hedged Idiosyncratic Residual Alpha (#1 Median OOS Sharpe across all 17 families!)** (`+51.7%` CAGR, `1.31` Sharpe, `-29.4%` MDD)
  5. `S5_Skip9m_Anchor_42d_VT36` — **Bi-Monthly 42-Day Low-Correlation Pure-Sharpe Anchor** (`+47.6%` CAGR, `1.30` Sharpe, `0.53` corr to `S2`)
  6. `S6_LowVol_Shield_21d` — **Low-Volatility Defensive Trend Shield** (`-12.6%` MDD — smaller than SPY's `-19.0%`! — and only `0.37` corr to `S2`)
- **Institutional Anti-Overfitting Torture Certified (`anti_overfit_gpu_lab.py`)**:
  - **Zero-Optimization `1/6` Equal-Weight (`1.49` Sharpe)** and **Zero-Optimization Inverse-Vol Risk-Parity (`1.50` Sharpe, `-21.6%` MDD!)** beat nearly every single sleeve without any weight optimization!
  - **100% Unseen Strict Rolling Walk-Forward (`2024–2026`)**: Every single unseen future year beat SPY by +30%+/yr (`+48.4%` CAGR, `1.23` Sharpe vs SPY `0.73`).
  - **Random 20%-Universe Deletion (15 trials erasing 1,000+ US stocks randomly)**: 100% of trials beat SPY (`1.15–1.49` Sharpe, median `1.28`).
  - **6× Slippage (`30 bps/side`) & 2-Day Delayed Execution (`Lag=2d`)**: Both `APEX` (`1.35–1.38` Sharpe) and `TURBO` (`1.33–1.34` Sharpe, `$81k–$83k`) crush SPY even under brutal real-world friction.
- **Unified Multi-Sleeve Live Order Ticket (`trade_signals.py --ensemble apex|turbo|fortress`)**, **Interactive Quant Studio (`streamlit run app.py`)**, **13 High-DPI Research Charts**, **8-Tab Interactive Plotly Dashboard**, and **7/7 Zero-Lookahead & GPU Parity Unit Tests**.

---

## Key Research Findings (Aligned Window: `2023-02-14` → `2026-12-24`)

*All backtests use daily mark-to-market equity curves, 4 staggered weekly tranches (zero timing luck), realistic 1-day execution lag (`--lag 1`), exact turnover slippage (`5 bps/side`), delisting protection (`-15%`), and `4.45%` T-bill yield on cash.*

### 6-Factor Orthogonal GPU Super-Ensemble Leaderboard (1.0× Unlevered Cash Account)

| Super-Ensemble (1.0× Unlevered) | $10k End | CAGR | Daily Sharpe | Sortino | Max DD | IS / OOS Sharpe | Avg Cash |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TURBO MAX-RETURN ENSEMBLE** (`35/30/25/0/10/0`) | **$103,336** | **+83.2%** | **1.46** | **2.34** | -39.4% | **1.41 / 1.52** | 8% |
| **APEX SUPER-ENSEMBLE (Balanced)** (`25/15/20/15/15/10`) | **$74,945** | **+68.6%** | **1.49** | **2.32** | -32.2% | **1.51 / 1.50** | 11% |
| **ZERO-OPT: EQUAL-WEIGHT (`1/6` Each)** | **$66,808** | **+63.6%** | **1.49** | **2.30** | -30.0% | **1.52 / 1.48** | 10% |
| **GPU MAX-SHARPE (500M RX 7900 XT Search)** | **$60,176** | **+59.2%** | **1.55** | **2.34** | -27.2% | **1.66 / 1.48** | 7% |
| **STRICT WALK-FORWARD (Picked on IS 2023–24 ONLY)** | $56,550 | +56.7% | **1.47** | 2.18 | -30.5% | 1.79 / 1.25 | 13% |
| **FORTRESS ALL-WEATHER (Low Drawdown)** (`20/5/10/20/20/25`) | **$53,207** | **+54.2%** | **1.51** | **2.27** | **-24.7%** | **1.60 / 1.45** | 10% |
| **ZERO-OPT: RISK-PARITY (Inverse-Vol)** | **$47,300** | **+49.6%** | **1.50** | **2.26** | **-21.6%** | **1.55 / 1.47** | 8% |
| *Benchmark: SPY Buy & Hold (Aligned)* | *$17,931* | *+16.3%* | *0.78* | *1.13* | *-19.0%* | *1.27 / 0.44* | *0%* |

### Margin-Cost-Adjusted Scaling (Net of 6.5%/yr Margin Borrow Cost on Borrowed Portion)

| Ensemble | 1.00× Cash Account | 1.25× (Net 6.5% Margin) | 1.50× (Net 6.5% Margin) |
|---|---:|---:|---:|
| **TURBO MAX-RETURN** | **$103,336** (+83.2% CAGR, -39.4% MDD) | **$154,427** (+103.3% CAGR, -47.8% MDD) | **$219,974** (+122.8% CAGR, -55.4% MDD) |
| **APEX SUPER-ENSEMBLE** | **$74,945** (+68.6% CAGR, -32.2% MDD) | **$107,738** (+85.2% CAGR, -39.5% MDD) | **$150,030** (+101.8% CAGR, -46.3% MDD) |
| **FORTRESS ALL-WEATHER** | **$53,207** (+54.2% CAGR, -24.7% MDD) | **$72,388** (+67.1% CAGR, -30.7% MDD) | **$96,555** (+80.0% CAGR, -36.5% MDD) |

### Single-Tier 4-Tranche Sharpe-Limit Champions (`>= 1.0`, `>= 2.0`, `>= 2.5`, `>= 3.0`)

| Sharpe Limit Tier | Objective | 4-Tranche Verified Champion | $10k End | CAGR | Daily Sharpe | Sortino | Max DD | IS / OOS | Avg Cash |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`>= 2.0` (Single-Tier Champ)** | **Max Sharpe** | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 5, InvVol, Downside VT 20% | **$57,763** | **+56.5%** | **1.34** | **2.06** | **-26.0%** | **1.31 / 1.38** | 28% |
| `>= 2.0` | Max Return | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 5, InvVol, Downside VT 24% | $62,433 | +59.6% | 1.32 | 2.04 | -27.6% | 1.29 / 1.36 | 23% |
| `>= 1.0` | Max Sharpe | `Sharpe 252d` + `Sharpe² × log(1+Ret12)`, Top 15, Sharpe²-Wt, Downside VT 18% | $49,813 | +50.7% | 1.31 | 1.92 | -26.5% | 1.56 / 1.14 | 26% |
| `>= 2.5` | Max Sharpe | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 10, EW, Downside VT 20% | $47,045 | +48.5% | 1.29 | 1.90 | -27.0% | 1.52 / 1.16 | 30% |
| `>= 3.0` (Cash-Shield) | Max Sharpe | `FastMulti Blend` + `Sharpe × Ret12`, Top 5, InvVol, Sym VT 18% | $30,858 | +33.4% | 1.05 | 1.54 | -19.3% | 1.24 / 0.92 | **43%** |

---

## Visual Highlights (13 Publication-Grade Charts)

### 6-Factor Orthogonal GPU Super-Ensembles, 500M Frontier, Correlations (0.37 Min) & Margin Scaling
![GPU Super Ensembles](reports/charts/12_gpu_super_ensemble_and_frontier.png)

### Institutional Anti-Overfitting Proof: 17-Factor Plateaus, Year-by-Year Alpha & Zero-Opt Benchmarks
![Anti-Overfitting Proof](reports/charts/13_anti_overfitting_17factor_proof.png)

### Strategy Upgrade Overview: 6-Factor Super-Ensembles vs. Single-Tier, Core & Legacy
![Strategy Comparison](reports/charts/01_strategy_comparison_compounded.png)

### Sharpe Limit Tiers & Buy / Hold / Sell Engine
| Sharpe Limit Tiers (`>= 1.0` to `>= 3.0`) | Live Buy / Hold / Sell Engine |
|---|---|
| ![Sharpe Limit Tiers](reports/charts/09_sharpe_limit_tiers_max_sharpe_vs_return.png) | ![Buy Hold Sell](reports/charts/11_buy_hold_sell_signals_and_actions.png) |

### Time of Return, Compound Interest & Held vs. Not-Held Variations
| Time of Return & Signal Half-Life | Compound Interest & 4M-Path GPU Monte Carlo |
|---|---|
| ![Time of Return](reports/charts/02_best_time_of_return_heatmaps.png) | ![Compound Interest](reports/charts/03_compound_interest_and_dca.png) |

| Held vs. Not-Held Selection Buckets | Leave-One-Out & Stock P&L Attribution |
|---|---|
| ![Held vs Not Held](reports/charts/04_held_vs_not_held_buckets.png) | ![Leave One Out](reports/charts/05_leave_one_out_and_stock_attribution.png) |

> Open [`reports/sharpe_research_dashboard.html`](reports/sharpe_research_dashboard.html) locally in any browser for the full **8-tab interactive Plotly dashboard**, or launch `streamlit run app.py` for the live interactive Quant Studio!

---

## Project Structure

```text
├── main.py                     # Full v4.0 pipeline (500M GPU ensembles, 4M MC, 13 charts & 8-tab HTML dashboard)
├── ensemble_engine.py          # 6-Factor Orthogonal GPU Super-Ensemble engine & unified live order aggregator
├── gpu_mega_lab.py             # Full-throttle MEGACOOK GPU engine (--megacook: 933k BHS + 2B ensembles + 10M MC!)
├── anti_overfit_gpu_lab.py     # 17-Factor GPU plateau scan, rolling walk-forward, DSR/PBO, 20%-deletion & lag torture
├── accelerator.py              # 6 Native OpenCL GPU kernels (AMD RX 7900 XT / NVIDIA / Intel) + Numba/NumPy fallback
├── trade_signals.py            # Fast CLI Order Ticket (--ensemble apex|turbo|fortress|equal OR --sharpe-limit)
├── app.py                      # Live Streamlit Interactive Quant Studio (6-Factor Ensemble builder + 100M GPU search)
├── data_client.py              # Massive API client, Parquet cache migration, holiday cache & hygiene masks
├── backtest_engine.py          # Daily mark-to-market vectorized backtester with exact turnover slippage
├── sharpe_optimizer.py         # Buy/Hold/Sell state machine, Downside Semi-Vol targeting & GPU parallel sweeper
├── compound_and_timing.py      # Compounding/DCA/GPU Monte Carlo & held-vs-not-held counterfactuals
├── visualizations.py           # 13 high-DPI static PNG charts + 8-tab interactive Plotly HTML dashboard
├── tests/test_engine.py        # 7 automated unit tests (zero-lookahead, slippage, delisting, GPU parity & ensemble)
├── .github/workflows/ci.yml    # Automated GitHub Actions CI running test suite on every push
├── requirements.txt            # Python dependencies
├── .env.example                # Massive API key template (copy to .env)
└── reports/
    ├── sharpe_research_dashboard.html
    ├── charts/                 # 13 publication-grade PNG charts
    └── *.csv                   # Ensembles, sleeves, anti-overfit plateaus, live tickets & sweeps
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
3. **Run the full v4.0 GPU-accelerated pipeline (500M ensembles, 13 charts, 8-tab dashboard):**
   ```bash
   python main.py --refresh-api --fetch-metadata   # First run: pull data & build Parquet cache
   python main.py                                  # Fast full rebuild from Parquet + RX 7900 XT GPU
   ```
4. **Unleash FULL MEGACOOK on your GPU (933k BHS + 2 BILLION ensembles + 10M 10Y MC paths):**
   ```bash
   python gpu_mega_lab.py --megacook
   python anti_overfit_gpu_lab.py                  # Full 17-factor anti-overfitting torture suite
   ```
5. **Print Today's Unified Multi-Sleeve Order Ticket & Exact Share Counts:**
   ```bash
   python trade_signals.py --ensemble apex --capital 25000
   python trade_signals.py --ensemble turbo --capital 25000
   python trade_signals.py --ensemble fortress --capital 25000
   ```
6. **Launch the Live Interactive Streamlit Studio:**
   ```bash
   streamlit run app.py
   ```
7. **Run Zero-Lookahead & GPU Parity Unit Tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

*Disclaimer: This repository is for quantitative research and educational purposes only and is not financial advice. Historical backtest performance does not guarantee future results.*
