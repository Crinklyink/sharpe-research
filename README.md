# Sharpe Research v5.0 — Dynamic Downside Risk-Parity, Anti-Crowding, Multi-Asset Crisis-Alpha & GPU Quant Studio

Quantitative research, native OpenCL GPU backtesting (**AMD Radeon RX 7900 XT** / NVIDIA / Intel), anti-overfitting torture suite, and live multi-asset order-sizing platform across the survivorship-bias-free US equity universe (~19,944 raw tickers → ~5,105 active liquid tickers, 2021–2026) + macro safe-haven ETFs via the Massive API.

### Highlights (v5.0 — Dynamic Risk-Parity + Anti-Crowding + Crisis-Alpha)
- **Zero-Optimization Dynamic 30-Day Downside Risk-Parity (`Dyn-DRP`)**:
  Allocates weekly across orthogonal multi-asset sleeves proportionally to `1 / Trailing_30d_Downside_SemiVol` (with strict 1-day lag and exact turnover slippage on every stock and sleeve rebalance). Upside breakouts never penalize high-return sleeves, while realized downside stress automatically rotates capital into Low-Vol & Crisis-Alpha ETFs — hitting **`1.69` Daily Sharpe (`IS 1.51 / OOS 1.84`), `2.53` Sortino, `2.99` Calmar, and only `-15.2%` Max Drawdown** (smaller than SPY's `-19.0%`!) with **zero fitted static weights**!
- **Correlation-Penalized Anti-Crowding Selection (`max_pair_corr = 0.65`)**:
  Uses point-in-time trailing 60-day return correlations to prevent any sleeve from crowding into 5 correlated stocks in the same theme (e.g., 5 biotechs), pushing **unlevered `TURBO-AC` to `$108,787` (+85.7% CAGR, `10.88x`), `1.51` Sharpe (`IS 1.52 / OOS 1.51`), `2.46` Sortino, and `-36.1%` MDD**!
- **Multi-Asset 8-Sleeve Orthogonal Architecture (Correlations Down to `0.18`!)**:
  1. `S1_Pullback_Uptrend_5d` *(Anti-Crowd)* — #1 anti-overfitting plateau out of 17 academic factor families (`Pullback-in-Uptrend`)
  2. `S2_Sortino12m_Rocket_5d` *(Anti-Crowd)* — Downside-only Sortino momentum rocket (`0.18` corr to `S7`)
  3. `S3_Lim20_Top3_21d_VT36` — Low-churn monthly Top-3 Skip-Sharpe
  4. `S4_IdioAlpha_12m_21d` — SPY-beta-hedged idiosyncratic residual alpha (#1 median OOS Sharpe across 17 families)
  5. `S5_Skip9m_Anchor_42d_VT36` — Bi-monthly 42-day low-correlation anchor
  6. `S6_LowVol_Shield_21d` — Low-Volatility defensive trend (`-12.6%` MDD!)
  7. `S7_SafeHaven_Crisis_21d` — **0-Equity Crisis-Alpha ETF Trend** (`GLD, SLV, TLT, IEF, UUP, DBMF` — `0.18–0.29` corr to equity momentum!)
  8. `S8_Macro_ETF_Trend_21d` — **Multi-Asset Macro Dual-Momentum ETF Trend** (every calendar year positive!)
- **Zero-Bubble Double-Buffered Async OpenCL GPU Engine (`accelerator.py` — 6 Custom Kernels)**:
  - **933,120 full 4-year daily Buy/Hold/Sell backtests in `0.81s` (`1,148,476 backtests/sec`!)**
  - **20,001,587,200 (20 BILLION) ensemble portfolios in `137.6s` (`145–173 MILLION ensembles/sec`!)** via pure-FP32 on-GPU PCG RNG with dual-queue ping-pong async streaming (zero driver resets, zero idle gaps!)
  - **10,000,000 10-year Monte Carlo paths (`25.2 BILLION` simulated trading days) in `724 ms`**
- **Brutal Anti-Overfitting & Friction Verified (`anti_overfit_gpu_lab.py` + `8/8` Unit Tests)**:
  - Survives **6× slippage (`30 bps/side`)** (`ZERO-OPT DYN-DRP` holds `1.47` Sharpe; `TURBO-AC` holds `1.36` Sharpe) AND **buying 2 full trading days late (`Lag = 2d`)** (`ZERO-OPT DYN-DRP` holds `1.61` Sharpe, `-14.8%` MDD!).

---

## Key Research Findings (Aligned Window: `2023-02-14` → `2026-12-24`)

*All backtests use daily mark-to-market equity curves, 4 staggered weekly tranches, realistic 1-day execution lag (`--lag 1`), exact turnover slippage (`5 bps/side`) on BOTH stock trades and dynamic sleeve weight shifts, delisting protection (`-15%`), and `4.45%` T-bill yield on cash.*

### v5.0 Multi-Asset 8-Sleeve Super-Ensemble Leaderboard (1.0× Unlevered Cash Account)

| Super-Ensemble (`1.0×` Unlevered) | Engine Type | $10k End | CAGR | Daily Sharpe | Sortino | Calmar | Max DD | IS / OOS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ZERO-OPT DYN-DRP 7+SAFEHAVEN** *(Max-Sharpe Champ)* | Dynamic DRP (`0` fitted wts) | **$42,580** | **+45.6%** | **1.69** | **2.53** | **2.99** | **-15.2%** | **1.51 / 1.84** |
| **APEX-DRP DYNAMIC BALANCED** *(SPY-DD Shield)* | Dynamic DRP (8-Sleeve) | **$53,427** | **+54.4%** | **1.64** | **2.51** | **2.82** | **-19.3%** | **1.58 / 1.70** |
| **ZERO-OPT DYN-DRP 8-SLEEVE** *(Lowest-DD Champ)* | Dynamic DRP (`0` fitted wts) | **$37,908** | **+41.3%** | **1.64** | **2.41** | **3.04** | **-13.6%** | **1.48 / 1.79** |
| **GPU MAX-SHARPE (500M RX 7900 XT Search)** | Static 8-Sleeve GPU | $57,835 | +57.6% | **1.60** | 2.45 | 2.38 | -24.2% | 1.75 / 1.51 |
| **TURBO-DRP DYNAMIC GROWTH** *(Best All-Around)* | Dynamic DRP (8-Sleeve) | **$89,855** | **+76.7%** | **1.55** | **2.50** | **2.44** | -31.4% | **1.53 / 1.59** |
| **STRICT WALK-FORWARD (IS 2023–24 Only)** | Static IS-Only | $65,127 | +62.5% | 1.55 | 2.34 | 2.02 | -30.9% | 1.86 / 1.33 |
| **FORTRESS ALL-WEATHER** | Static Multi-Asset | $49,808 | +51.6% | 1.55 | 2.33 | 2.34 | -22.0% | 1.65 / 1.49 |
| **ZERO-OPT EQUAL-WEIGHT (`1/8` Each)** | Static (`0` fitted wts) | $52,409 | +53.6% | 1.53 | 2.33 | 2.45 | -21.9% | 1.57 / 1.52 |
| **APEX-AC BALANCED (Static)** | Static Anti-Crowd | $77,062 | +69.8% | 1.53 | 2.40 | 2.31 | -30.2% | 1.60 / 1.48 |
| **TURBO-AC MAX-RETURN (`10.88×` Unlevered!)** | Static Anti-Crowd | **$108,787** | **+85.7%** | **1.51** | **2.46** | **2.37** | -36.1% | **1.52 / 1.51** |
| *Benchmark: SPY Buy & Hold (Aligned)* | *Buy & Hold* | *$17,931* | *+16.3%* | *0.78* | *1.13* | *0.86* | *-19.0%* | *1.27 / 0.44* |

### Margin-Cost-Adjusted Scaling (Net of 6.5%/yr Margin Borrow Cost on Borrowed Portion)

| Ensemble | 1.00× Cash Account | 1.25× (Net 6.5% Margin) | 1.50× (Net 6.5% Margin) | 1.75× (Net 6.5% Margin) |
|---|---:|---:|---:|---:|
| **TURBO-AC MAX-RETURN** | **$108,787** (+85.7%, -36% DD) | **$165,562** (+107%, -44% DD) | **$240,725** (+128%, -51% DD) | **$334,481** (+148%, -58% DD) |
| **TURBO-DRP DYNAMIC** | **$89,855** (+76.7%, -31% DD) | **$134,081** (+96%, -39% DD) | **$193,239** (+116%, -45% DD) | **$269,023** (+135%, -52% DD) |
| **APEX-DRP DYNAMIC** | **$53,427** (+54.4%, -19% DD) | **$73,413** (+68%, -24% DD) | **$99,254** (+81%, -29% DD) | **$132,034** (+95%, -34% DD) |
| **ZERO-OPT DYN-DRP (1.69 Sh)** | **$42,580** (+45.6%, -15% DD) | **$56,036** (+56%, -19% DD) | **$72,951** (+67%, -23% DD) | **$93,947** (+79%, -26% DD) |

---

## Visual Highlights (14 Publication-Grade Charts)

### v5.0 Engine Deep Dive: Live Dynamic Risk-Parity Adaptation, Drawdown Shield, Evolution & Friction Proof
![v5.0 Dynamic Risk Parity](reports/charts/14_v5_dynamic_risk_parity_and_regime.png)

### Dynamic Risk-Parity Transcends the 500M Static GPU Frontier + 8×8 Multi-Asset Correlations (`0.18` Min!)
![GPU Super Ensembles](reports/charts/12_gpu_super_ensemble_and_frontier.png)

### Institutional Anti-Overfitting Proof: 17-Factor Plateaus, Year-by-Year Alpha & Zero-Opt Dyn-DRP
![Anti-Overfitting Proof](reports/charts/13_anti_overfitting_17factor_proof.png)

### Strategy Upgrade Overview: v5.0 Dynamic Risk-Parity & Multi-Asset Ensembles vs. Benchmarks & Legacy
![Strategy Comparison](reports/charts/01_strategy_comparison_compounded.png)

### Sharpe Limit Tiers, Compounding & Held vs. Not-Held Variations
| Sharpe Limit Tiers (`>= 1.0` to `>= 3.0`) | Compound Interest & 4M-Path GPU Monte Carlo |
|---|---|
| ![Sharpe Limit Tiers](reports/charts/09_sharpe_limit_tiers_max_sharpe_vs_return.png) | ![Compound Interest](reports/charts/03_compound_interest_and_dca.png) |

| Time of Return & Signal Half-Life | Held vs. Not-Held Selection Buckets |
|---|---|
| ![Time of Return](reports/charts/02_best_time_of_return_heatmaps.png) | ![Held vs Not Held](reports/charts/04_held_vs_not_held_buckets.png) |

> Open [`reports/sharpe_research_dashboard.html`](reports/sharpe_research_dashboard.html) locally in any browser for the full **8-tab interactive Plotly dashboard** (including live dynamic sleeve weight area chart and multi-asset order tickets), or launch `streamlit run app.py`!

---

## Project Structure

```text
├── main.py                     # Full v5.0 pipeline (Dyn-DRP, 500M GPU ensembles, 4M MC, 14 charts & 8-tab dashboard)
├── ensemble_engine.py          # v5.0 8-Sleeve Multi-Asset Dynamic Downside Risk-Parity & unified live order aggregator
├── gpu_mega_lab.py             # Full-throttle MEGACOOK GPU engine (--megacook: 933k BHS + 2B–20B ensembles + 10M MC!)
├── anti_overfit_gpu_lab.py     # 17-Factor GPU plateau scan, rolling walk-forward, DSR/PBO, 20%-deletion & lag torture
├── accelerator.py              # 6 Native OpenCL GPU kernels (Zero-Bubble Dual-Queue Async RX 7900 XT + Numba fallback)
├── trade_signals.py            # Fast CLI Multi-Asset Order Ticket (--ensemble drp|apex-drp|turbo-drp|turbo|apex)
├── app.py                      # Live Streamlit Interactive Quant Studio (v5.0 Dyn-DRP + 100M GPU search)
├── data_client.py              # Massive API client, Parquet cache migration, holiday cache & hygiene masks
├── backtest_engine.py          # Daily mark-to-market vectorized backtester with exact turnover slippage
├── sharpe_optimizer.py         # Buy/Hold/Sell state machine, Anti-Crowding corr cap, Downside VT & GPU sweeper
├── compound_and_timing.py      # Compounding/DCA/GPU Monte Carlo & held-vs-not-held counterfactuals
├── visualizations.py           # 14 high-DPI static PNG charts + 8-tab interactive Plotly HTML dashboard
├── tests/test_engine.py        # 8 automated unit tests (zero-lookahead, slippage, delisting, GPU parity & Dyn-DRP)
├── .github/workflows/ci.yml    # Automated GitHub Actions CI running test suite on every push
├── requirements.txt            # Python dependencies
├── .env.example                # Massive API key template (copy to .env)
└── reports/
    ├── sharpe_research_dashboard.html
    ├── charts/                 # 14 publication-grade PNG charts
    └── *.csv                   # Ensembles, sleeves, Dyn-DRP weights, plateaus, live tickets & sweeps
```

---

## Quick Start

1. **Install dependencies & configure `.env` (`MASSIVE_API_KEY`):**
   ```bash
   pip install -r requirements.txt
   cp .env.example .env
   ```
2. **Run the full v5.0 GPU-accelerated pipeline (Dyn-DRP, 500M ensembles, 14 charts, 8-tab dashboard):**
   ```bash
   python main.py --refresh-api --fetch-metadata   # First run: download data & build Parquet cache
   python main.py                                  # Fast full v5.0 rebuild from Parquet + RX 7900 XT GPU
   ```
3. **Print Today's Live Unified Multi-Asset Order Ticket (Equities + Crisis-Alpha ETFs):**
   ```bash
   python trade_signals.py --ensemble drp --capital 25000        # ZERO-OPT DYN-DRP (1.69 Sharpe, -15.2% MDD!)
   python trade_signals.py --ensemble apex-drp --capital 25000   # APEX-DRP Dynamic Balanced (1.64 Sharpe, -19.3% MDD)
   python trade_signals.py --ensemble turbo-drp --capital 25000  # TURBO-DRP Dynamic Growth (+76.7% CAGR, 1.55 Sharpe)
   python trade_signals.py --ensemble turbo --capital 25000      # TURBO-AC Max-Return (+85.7% CAGR, $108.8k Unlevered!)
   ```
4. **Unleash Zero-Bubble Max GPU Load (up to 20 BILLION Ensembles @ 160M/sec on RX 7900 XT):**
   ```bash
   python gpu_mega_lab.py --megacook --ensembles 20000000000 --mc-paths 10000000
   python anti_overfit_gpu_lab.py
   ```
5. **Launch the Interactive Quant Studio & Run Unit Tests:**
   ```bash
   streamlit run app.py
   python -m unittest discover -s tests -v
   ```

---

*Disclaimer: This repository is for quantitative research and educational purposes only and is not financial advice. Historical backtest performance does not guarantee future results.*
