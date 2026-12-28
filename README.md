# Sharpe Research v7.0 — Dual-Horizon Adaptive Risk-Parity, 9-Kernel RX 7900 XT Discovery & Multi-Asset Quant Studio

Quantitative research, native **9-Kernel OpenCL GPU discovery** (**AMD Radeon RX 7900 XT** / NVIDIA / Intel), anti-overfitting torture suite, and live multi-asset order-sizing platform across the survivorship-bias-free US equity universe (~19,944 raw tickers → ~5,105 active liquid tickers, 2021–2026) + macro safe-haven ETFs via the Massive API.

> **New conversation or contributor?** Read [`PLAN.md`](PLAN.md) first for the full version history (`Legacy -> v7.0`), rejected dead-ends, 9-kernel RX 7900 XT GPU architecture, and prioritized future roadmap (`v8.0 -> v11.0`).

### Highlights (v7.0 — 175-Second 100% RX 7900 XT MEGACOOK Breakthroughs)
- **9-Kernel Zero-Bubble OpenCL GPU Engine (`accelerator.py`)**:
  - **Kernel 7 (`mega_dynamic_allocator_search_gpu`)**: Evaluates **`1.51 BILLION` complete 4-year dynamic multi-asset policies** at **`16.3 MILLION` dyn-pol/sec** (`0.0000` FP64 parity error!) with inside-GPU 4-year worst-year Sharpe, `3×` slippage stress, and Strict Blind Walk-Forward!
  - **Kernel 9 (`rolling_exotic_alpha_factors_gpu`)**: Computes 6 exotic non-momentum / asymmetric-beta / low-beta / Martin / Omega / SPY-persistence factors across `5,105 × 1,253` stocks in `3.18s`.
  - **Kernel 8 (`gpu_factor_fusion_topk`) + Kernel 3 (`bhs_grid_sweep`)**: `180` cross-sectional Top-24 tables in `97.7 ms` + **`1.08M–1.15M` full 4-year stock backtests/sec**.
  - **Kernel 5 (`mega_ensemble_search_gpu`)**: **`5–20 BILLION` static ensembles** at `134M–173M` ensembles/sec + **Kernel 2**: `10M` 10-year Monte Carlo paths (`25.2B` simulated days) in `610 ms`!
- **Verified Zero-Cherry-Picking v7.0 Structural Upgrades (All 6 GPU Champions Converged Independently!)**:
  1. **Dual-Horizon Sortino Confirmation Tilt (`50% 42d Fast + 50% 126d Slow Sortino`, Lag=1d)**: Requires both tactical 2-month and intermediate 6-month risk-adjusted trend confirmation — jumping **Worst-Year Sharpe by `+71%`** on Zero-Opt (`0.58 -> 0.99`) and **`+45%`** on APEX (`0.88 -> 1.28`)!
  2. **Fast `20d` Realized Risk Adaptation (`p = 1.5`) + Monthly `21d` Rebalance + `12%` L1 Turnover Deadband**: Reacts `50%` faster in selloffs while keeping annual sleeve turnover near `~2.3×/yr`, holding **`1.85` Sharpe at `6×` (`30 bps`) slippage** and **`1.89` Sharpe even when trading 1 full day late (`Lag=2d`)**!
  3. **15% Portfolio Downside Semi-Vol Brake (Zero-Opt Shield)**: Pushes **Zero-Opt All-7 to `1.92` Daily Sharpe & `3.06` Sortino** (with **`0` fitted weights**) and cuts **Zero-Opt All-8 MDD to `-10.1%`** (nearly half of SPY's `-19.0%`!).
- **11/11 Automated Integrity & GPU Parity Unit Tests (`tests/test_engine.py`)**: Strict zero-lookahead future-shock proof, delisting penalty, exact turnover slippage, symbol hygiene, and bit-accurate OpenCL Kernels 3, 4, 5, 7, 8 & 9 verification.

---

## Key Research Findings (Aligned Window: `2023-02-14` → `2026-12-24`)

*All backtests use daily mark-to-market equity curves, 4 staggered weekly tranches, realistic 1-day execution lag (`--lag 1`), exact one-sided turnover slippage (`5 bps/side`) on BOTH stock trades and dynamic sleeve rotations, delisting protection (`-15%`), and `4.45%` T-bill yield on cash.*

### v7.0 Multi-Asset 8-Sleeve Super-Ensemble Leaderboard (`1.0×` Unlevered Cash Account)

| Super-Ensemble (`1.0×` Unlevered) | Engine Type | $10k End | CAGR | Daily Sharpe | Sortino | Calmar | Max DD | IS / OOS | `30bp` / `Lag2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ZERO-OPT DUAL v7.0 (All-7 Shield)** *(Max-Sharpe Champ)* | v7.0 Dual-Adapt (`0` fitted wts) | **$39,773** | **+43.0%** | **1.92** | **3.06** | **3.88** | **-11.1%** | **1.71 / 2.12** | **1.85 / 1.89** |
| **APEX-DUAL v7.0 BALANCED** *(100% Invested `VT=0%`)* | v7.0 Dual-Adapt (8-Sleeve) | **$60,216** | **+59.3%** | **1.86** | **2.98** | **3.62** | **-16.4%** | **1.68 / 2.03** | **1.79 / 1.85** |
| *v6.0 ZERO-OPT ADAPTIVE (Baseline)* | *v6.0 Baseline (`0` fitted wts)* | *$38,934* | *+42.2%* | *1.85* | *2.85* | *4.15* | *-10.2%* | *1.49 / 2.19* | *1.78 / 1.81* |
| **GPU BLIND WALK-FORWARD DYNAMIC** *(IS 2023–24 ONLY!)* | Kernel 7 Blind WF (`50M`) | **$65,628** | **+62.9%** | **1.82** | **2.83** | **3.39** | **-18.5%** | **2.01 / 1.63** | **1.78 / 1.76** |
| **ZERO-OPT DUAL v7.0 (All-8 Shield)** *(Lowest-DD Champ)* | v7.0 Dual-Adapt (`0` fitted wts) | **$35,280** | **+38.7%** | **1.80** | **2.80** | **3.81** | **-10.1%** | **1.61 / 1.99** | **1.73 / 1.80** |
| **TURBO-DUAL v7.0 GROWTH** *(Best High-Return Balance)* | v7.0 Dual-Adapt (8-Sleeve) | **$90,653** | **+77.1%** | **1.70** | **2.80** | **3.16** | **-24.4%** | **1.59 / 1.81** | **1.66 / 1.73** |
| *v5.0 ZERO-OPT DYN-DRP (Baseline)* | *v5.0 Baseline (`0` fitted wts)* | *$42,580* | *+45.6%* | *1.69* | *2.53* | *2.99* | *-15.2%* | *1.51 / 1.84* | *1.64 / 1.69* |
| **GPU MAX-SHARPE (500M–5B RX 7900 XT Static)** | Kernel 5 Static GPU | $57,835 | +57.6% | 1.60 | 2.45 | 2.38 | -24.2% | 1.75 / 1.51 | — |
| **TURBO-3 EQUAL-VAR v7.0 (`12.8×` Unlevered!)** | Zero-Opt Equal `1/3` (`S1–S3`) | **$128,038** | **+93.7%** | **1.57** | **2.58** | **2.62** | -35.8% | **1.59 / 1.56** | **1.56 / 1.60** |
| *Benchmark: SPY Buy & Hold (Aligned)* | *Buy & Hold* | *$17,931* | *+16.3%* | *0.78* | *1.13* | *0.86* | *-19.0%* | *1.27 / 0.44* | — |

---

## Visual Highlights (14 Publication-Grade Charts)

### v7.0 Engine Deep Dive: Dual-Horizon Sortino (`42+126d`), `-10.1%` Drawdown Shield, Legacy → v7.0 Evolution & 6× Friction Proof
![v7.0 Dual-Horizon Adaptive Risk Parity](reports/charts/14_v5_dynamic_risk_parity_and_regime.png)

### Kernel 7 Dynamic Cloud Shatters the 500M Static GPU Frontier + 8×8 Multi-Asset Correlations (`0.18` Min!)
![GPU Super Ensembles](reports/charts/12_gpu_super_ensemble_and_frontier.png)

### Institutional Anti-Overfitting Proof: 17-Factor Plateaus, Year-by-Year Alpha & Blind Walk-Forward (`1.63` OOS!)
![Anti-Overfitting Proof](reports/charts/13_anti_overfitting_17factor_proof.png)

### Strategy Upgrade Overview: v7.0 Dual-Horizon Super-Ensembles vs. Benchmarks & Legacy
![Strategy Comparison](reports/charts/01_strategy_comparison_compounded.png)

> Open [`reports/sharpe_research_dashboard.html`](reports/sharpe_research_dashboard.html) locally in any browser for the full **8-tab interactive Plotly dashboard**, or launch `streamlit run app.py`!

---

## Project Structure

```text
├── PLAN.md                     # Master Plan, Past History (Legacy -> v7.0), Rejected Ideas & Future Roadmap (v8-v11)
├── main.py                     # Full v7.0 pipeline (Dual-Horizon Adaptive, 500M Static + 50M Dynamic GPU, 14 charts & dashboard)
├── ensemble_engine.py          # v7.0 8-Sleeve Dual-Horizon Adaptive Risk-Parity Engine & unified live multi-asset order aggregator
├── gpu_megacook_v7.py          # Full-throttle 175s 100% RX 7900 XT MEGACOOK (Kernel 9 exotic + 1.51B Dynamic + 5B Static + 10M MC!)
├── gpu_megacook_discovery.py   # Fast RX 7900 XT Discovery Engine (Kernel 8 fusion + Kernel 3 BHS + Kernel 7 100M+ dynamic policies)
├── gpu_mega_lab.py             # Multi-billion static frontier benchmark (--megacook: 933k BHS + 2B–20B ensembles + 10M MC!)
├── anti_overfit_gpu_lab.py     # 17-Factor GPU plateau scan, rolling walk-forward, DSR/PBO, 20%-deletion & lag torture
├── accelerator.py              # 9 Native OpenCL GPU kernels (Zero-Bubble Dual-Queue Async RX 7900 XT + Numba fallback)
├── trade_signals.py            # Fast CLI Multi-Asset Order Ticket (--ensemble drp|apex-drp|turbo-drp|turbo3|v6-drp|v5-drp)
├── app.py                      # Live Streamlit Interactive Quant Studio (v7.0 Dual-Horizon + live Kernel 7 & Kernel 5 GPU!)
├── data_client.py              # Massive API client, Parquet cache migration, holiday cache & hygiene masks
├── backtest_engine.py          # Daily mark-to-market vectorized backtester with exact turnover slippage
├── sharpe_optimizer.py         # Buy/Hold/Sell state machine, Anti-Crowding corr cap, Downside VT & GPU sweeper
├── compound_and_timing.py      # Compounding/DCA/GPU Monte Carlo & held-vs-not-held counterfactuals
├── visualizations.py           # 14 high-DPI static PNG charts + 8-tab interactive Plotly HTML dashboard
├── tests/test_engine.py        # 11 automated unit tests (zero-lookahead, slippage, delisting, GPU Kernels 3/4/5/7/8/9 parity)
└── reports/
    ├── sharpe_research_dashboard.html
    ├── charts/                 # 14 publication-grade PNG charts
    └── *.csv                   # Ensembles, sleeves, adaptive weights, GPU discovery audits, live tickets & sweeps
```

---

## Quick Start

1. **Install dependencies & configure `.env` (`MASSIVE_API_KEY`):**
   ```bash
   pip install -r requirements.txt
   cp .env.example .env
   ```
2. **Run the full v7.0 GPU-accelerated pipeline (500M static + 50M dynamic GPU, 14 charts, 8-tab dashboard):**
   ```bash
   python main.py --refresh-api --fetch-metadata   # First run: download data & build Parquet cache
   python main.py                                  # Fast full v7.0 rebuild from Parquet + RX 7900 XT GPU (~56s)
   ```
3. **Print Today's Live Unified Multi-Asset Order Ticket (Equities + Crisis-Alpha ETFs + T-Bill Vol-Brake):**
   ```bash
   python trade_signals.py --ensemble drp --capital 25000        # ZERO-OPT DUAL v7.0 (1.92 Sh, 3.06 Sort, -11.1% MDD!)
   python trade_signals.py --ensemble apex-drp --capital 25000   # APEX-DUAL v7.0 Balanced (1.86 Sh, +59.3% CAGR, WorstYr 1.28!)
   python trade_signals.py --ensemble turbo-drp --capital 25000  # TURBO-DUAL v7.0 Growth (1.70 Sh, +77.1% CAGR, 3.16 Calmar!)
   python trade_signals.py --ensemble turbo3 --capital 25000     # TURBO-3 EQUAL-VAR v7.0 (0-Opt +93.7% CAGR, $128k Unlevered!)
   ```
4. **Unleash Full 100% RX 7900 XT GPU MEGACOOK Discovery (1.5B Dynamic + 5B Static + 921k Exotic BHS):**
   ```bash
   python gpu_megacook_v7.py                                          # Full 175s 100% RX 7900 XT MEGACOOK!
   python gpu_mega_lab.py --megacook --ensembles 20000000000          # 20 BILLION Static Ensembles @ 163M/sec!
   python anti_overfit_gpu_lab.py                                     # 17-Factor Anti-Overfitting Torture Battery
   ```
5. **Launch the Interactive Quant Studio & Run All 11 Unit Tests:**
   ```bash
   streamlit run app.py
   python -m unittest discover -s tests -v
   ```

---

*Disclaimer: This repository is for quantitative research and educational purposes only and is not financial advice. Historical backtest performance does not guarantee future results.*
