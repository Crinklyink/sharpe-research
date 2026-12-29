# Sharpe Research v9.0 — 1.98 Sharpe / 5.05+ Calmar Dual-Horizon Adaptive, 10-Point Institutional Torture & 11-Kernel RX 7900 XT Studio

Quantitative research, native **11-Kernel OpenCL GPU discovery** (**AMD Radeon RX 7900 XT** / NVIDIA / Intel), **10-Point Institutional Execution & Anti-Overfitting Torture Suite**, **20-Year Multi-Cycle Crash Validation (`2007–2026`)**, and live multi-asset order-sizing platform across the survivorship-bias-free US equity universe (~19,944 raw tickers → ~5,105 active liquid tickers with full `Open/High/Low/Close/Volume/VWAP`) + macro safe-haven ETFs via the Massive API.

> **New conversation or contributor?** Read [`PLAN.md`](PLAN.md) first for the full version history (`Legacy -> v8.0`), rejected dead-ends, 11-kernel RX 7900 XT GPU architecture, and prioritized future roadmap (`v9.0 -> v11.0`).

### Highlights (v8.0 — Institutional Reality, Execution Microstructure & 20-Year Crash Proof)
- **11-Kernel Zero-Bubble OpenCL GPU Engine (`accelerator.py`)**:
  - **Kernel 11 (`eval_dyn_window_gpu`) [NEW]**: Runs **100% Blind Rolling Quarterly Purged Walk-Forward** (`16,384` dynamic policies/quarter, `5d` purge gap, Top-25 plateau centroid) in **`4 ms/quarter`** (`51 ms` across 12 stock quarters; `354 ms` across 75 quarters over 20 years!) — delivering **`+45.4%` CAGR / `1.66` Sharpe (`2.63×` SPY!)** with ZERO full-sample knowledge!
  - **Kernel 10 (`rolling_ohlcv_microstructure_gpu`) [NEW]**: Computes 7 OHLCV microstructure signals (`Overnight Sharpe`, `Intraday Sharpe`, `Garman-Klass Range Vol`, `Chaikin CLV`, `Overnight Dominance`, `Range Efficiency`) across `5,105 × 1,253` stocks in `16.1s`, plus `245,760` OHLCV stock backtests in `0.21s` (`1.18M/sec` — honestly rejecting every OHLCV factor that diluted the clean 8-sleeve bank!).
  - **Kernel 7 (`mega_dynamic_allocator_search_gpu`)**: **`1.51 BILLION`** complete 4-year dynamic policies at **`16.3M` dyn-pol/sec** (`0.0000` FP64 parity error!) + **Kernel 5**: **`5–20 BILLION`** static ensembles at `161M–173M/sec` + **Kernel 2**: `4M` 10-year Monte Carlo paths in `250 ms`!
- **10-Point Institutional Torture Battery (`institutional_torture_lab.py`) — ALL PASSED**:
  - **REAL Next-Day Execution Fills**: `Close(t+1)` **`1.92` Sh** → **REAL `VWAP(t+1)` `1.91` Sh** (`$39,306`) → **REAL `Open(t+1)` `1.88` Sh** (`$38,351`) → **`Lag=2d` `1.87` Sh** → **`Lag=3d` `1.84` Sh**!
  - **Volume-Aware AUM Capacity (`VWAP + Almgren-Chriss Sqrt Impact`)**: Scales cleanly from **`$10k` (`1.92` Sh)** → **`$1M` (`1.91` Sh)** → **`$5M` (`1.89` Sh)** → **`$25,000,000` AUM (`1.86` Sh, `+41.5%` CAGR)**!
  - **10× End-to-End Slippage (`50 bps/side = 1% Round-Trip` on EVERY Stock & Sleeve Trade)**: ZERO-OPT holds **`1.48` Sh (`+32.6%`)**, APEX holds **`1.42` Sh (`+43.7%`)**, TURBO holds **`1.37` Sh (`+58.2%`)** (~`2×` SPY!).
  - **30-Trial Random 20%-Universe Stock-Deletion (`1,021` Random US Stocks Erased 30×)**: ZERO-OPT **Median `1.70` Sh** (`P10 = 1.56`, Min `1.49`) — zero lucky-stock lottery dependence!
  - **243-Neighbor Hypercube Plateau (`3^5` Configs) & 12-Block CSCV (`924` Splits)**: **`97.1%`** of 243 neighbors `>= 1.70` Sh (Median `1.82`, Med OOS `2.04`) and **`PBO = 17.3%`** (`<20%` institutional pass)!
  - **20-Year Multi-Cycle Crash Survival (`2007–2026`, ZERO Fitting to `2007–2022`)**: Frozen `v7/v8` Dual-Sort stayed **POSITIVE in the 2008 GFC (`+1.6%` vs SPY `-43.9%`)** and **POSITIVE in the 2022 Bear (`+3.4%` vs SPY `-18.2%`)** with only **`-11.9%` 20-year Max DD** (vs SPY `-55.2%` & 60/40 `-31.4%`)!
  - **New Optional `v8.0 CRASH-SHIELD` (`--ensemble crash-shield`)**: Adds a weekly `5d` asymmetric de-risk-only vol-brake (cutting 4Y MDD `-11.1% → -10.4%` and improving 2022 stock-bear resilience and 20Y Calmar!).
- **14/14 Automated Integrity & GPU Parity Unit Tests (`tests/test_engine.py`)**: Strict zero-lookahead future-shock proofs across `Backtest`, `Dyn-DRP`, `Dual-Sort`, `Crash-Shield`, `Kernel 11 Rolling Purged WF`, realistic `Open/VWAP` fill parity, AUM impact monotonicity, and OpenCL Kernels 3–11 verification.

---

## Key Research Findings (Aligned Window: `2023-02-14` → `2026-12-24`)

*All backtests use daily mark-to-market equity curves, 4 staggered weekly tranches, realistic 1-day execution lag (`--lag 1`), exact one-sided turnover slippage (`5 bps/side`) on BOTH stock trades and dynamic sleeve rotations, delisting protection (`-15%`), and `4.45%` T-bill yield on cash.*

### v8.0 Multi-Asset 8-Sleeve Super-Ensemble Leaderboard (`1.0×` Unlevered Cash Account)

| Super-Ensemble (`1.0×` Unlevered) | Engine Type | $10k End | CAGR | Daily Sharpe | Sortino | Calmar | Max DD | IS / OOS | REAL `VWAP` / `$25M` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TURBO-6 SHIELD v9.0 (`1.0×` Cash — 1.98 Sh All-Time High!)** | `S1–S5 + S7` (`VT18%`) | **$56,957** | **+57.0%** | **1.98** | **3.32** | **4.86** | **-11.7%** | **1.70 / 2.23** | **1.92 / 1.91** *(1.66×)* |
| **TURBO-6 SHIELD v9.0 (`1.66×` Net `6.5%` — ~100% / -19.3%!)** | `S1–S5 + S7` (`1.66×` Reg-T) | **$138,498** | **+97.6%** | **1.94** | **3.26** | **5.05** | **-19.3%** | **1.67 / 2.20** | **+95.8% / +95.1%** |
| **TURBO-4 SHIELD v9.0 (`1.0×` Cash — 4.97 Calmar!)** | `S1–S3 + S7` (`VT20%`) | **$69,565** | **+65.3%** | **1.93** | **3.39** | **4.97** | **-13.2%** | **1.46 / 2.37** | **1.89 / 1.88** *(1.48×)* |
| **TURBO-4 SHIELD v9.0 (`1.48×` Net `6.5%` — +99.7% / -19.7%!)** | `S1–S3 + S7` (`1.48×` Reg-T) | **$144,125** | **+99.7%** | **1.91** | **3.34** | **5.06** | **-19.7%** | **1.44 / 2.35** | **+97.8% / +97.2%** |
| **ZERO-OPT DUAL v7/v8 (All-7 Shield)** *(0 Fitted Weights)* | Dual-Adapt (`0` fitted wts) | **$39,773** | **+43.0%** | **1.92** | **3.06** | **3.88** | **-11.1%** | **1.71 / 2.12** | **1.91 / 1.86** |
| **APEX-DUAL v7/v8 BALANCED** *(100% Invested `VT=0%`)* | Dual-Adapt (8-Sleeve) | **$60,216** | **+59.3%** | **1.86** | **2.98** | **3.62** | **-16.4%** | **1.68 / 2.03** | **1.84 / 1.80** |
| **ZERO-OPT CRASH-SHIELD v8.0** *(5d Asym Brake, NEW)* | v8.0 Crash-Shield (`0` wts) | **$36,486** | **+39.9%** | **1.85** | **2.95** | **3.85** | **-10.4%** | **1.60 / 2.10** | — |
| **GPU BLIND WALK-FORWARD DYNAMIC** *(IS 2023–24 ONLY!)* | Kernel 7 Blind WF (`50M`) | **$65,628** | **+62.9%** | **1.82** | **2.83** | **3.39** | **-18.5%** | **2.01 / 1.63** | — |
| **ZERO-OPT DUAL v7/v8 (All-8 Shield)** *(Lowest-DD Champ)* | Dual-Adapt (`0` fitted wts) | **$35,280** | **+38.7%** | **1.80** | **2.80** | **3.81** | **-10.1%** | **1.61 / 1.99** | — |
| **TURBO-DUAL v7/v8 GROWTH** *(Best High-Return Balance)* | Dual-Adapt (8-Sleeve) | **$90,653** | **+77.1%** | **1.70** | **2.80** | **3.16** | **-24.4%** | **1.59 / 1.81** | **1.69 / 1.66** |
| **GPU KERNEL 11 ROLLING PURGED WF** *(12 Blind Qs, 2024–26!)* | v8.0 Kernel 11 Blind Q-WF | **$28,901** | **+45.4%** | **1.66** | **2.41** | **2.32** | -19.6% | **1.41 / 1.97** | *(2.63× SPY!)* |
| **TURBO-3 EQUAL-VAR (`12.8×` Unlevered!)** | Zero-Opt Equal `1/3` (`S1–S3`) | **$128,038** | **+93.7%** | **1.57** | **2.58** | **2.62** | -35.8% | **1.59 / 1.56** | — |
| *Benchmark: SPY Buy & Hold (Aligned 4Y)* | *Buy & Hold* | *$17,931* | *+16.3%* | *0.78* | *1.13* | *0.86* | *-19.0%* | *1.27 / 0.44* | — |

---

## Visual Highlights (16 Publication-Grade Charts)

### NEW (v9.0) `5.0+` Calmar Frontier: `1.98` Sharpe Cash (`-11.7%` DD) & `+97.6%–99.7%` CAGR at `-19.3% to -19.7%` MDD!
![v9.0 High-Calmar Frontier](reports/charts/16_high_cagr_low_dd_frontier.png)

### NEW (v8.0) Institutional Reality Proof: 20-Year Crashes (`2007–2026`), REAL Open/VWAP Fills, `$25M` Capacity, 10× Slippage & Tax Drag
![v8.0 Institutional Reality Proof](reports/charts/15_v8_institutional_torture_and_20y_cycles.png)

### Dual-Horizon Adaptive Engine Deep Dive: Auto-Rotation, `-10.1%` Drawdown Shield & Legacy → v7/v8 Evolution
![v7/v8 Dual-Horizon Adaptive Risk Parity](reports/charts/14_v5_dynamic_risk_parity_and_regime.png)

### Kernel 7 Dynamic Cloud Shatters the 500M Static GPU Frontier + 8×8 Multi-Asset Correlations (`0.18` Min!)
![GPU Super Ensembles](reports/charts/12_gpu_super_ensemble_and_frontier.png)

### Institutional Anti-Overfitting Proof: 17-Factor Plateaus, Year-by-Year Alpha & Blind Walk-Forward
![Anti-Overfitting Proof](reports/charts/13_anti_overfitting_17factor_proof.png)

> Open [`reports/sharpe_research_dashboard.html`](reports/sharpe_research_dashboard.html) locally in any browser for the full **9-tab interactive Plotly dashboard** (including Tab 2: **v8.0 Institutional Torture & 20Y Cycles**), or launch `streamlit run app.py`!

---

## Project Structure

```text
├── PLAN.md                              # Master Plan, Past History (Legacy -> v8.0), Rejected Ideas & Roadmap (v9-v11)
├── main.py                              # Full v8.0 pipeline (500M Static + 50M Dynamic + Kernel 11 Q-WF, 15 charts & 9-tab dashboard)
├── ensemble_engine.py                   # v8.0 8-Sleeve Dual-Horizon Adaptive, Crash-Shield, Kernel 11 Q-WF & live order aggregator
├── institutional_torture_lab.py         # NEW (v8.0): 10-Point Reality Audit (Open/VWAP/$25M/10x/30x Del/243-Cube/Tax/CSCV)
├── multi_cycle_20y_and_walkforward.py   # NEW (v8.0): 20-Year Multi-Cycle (2007-2026), 2022 Bear & Kernel 11 Rolling Purged WF
├── gpu_megacook_v8_ohlcv.py             # NEW (v8.0): Kernel 10 OHLCV Microstructure & Garman-Klass Discovery (245k BHS in 0.21s!)
├── gpu_megacook_v7.py                   # Full-throttle 175s 100% RX 7900 XT MEGACOOK (1.51B Dynamic + 5B Static + 921k Exotic BHS)
├── gpu_megacook_discovery.py            # Fast RX 7900 XT Discovery Engine (Kernel 8 fusion + Kernel 3 BHS + Kernel 7 100M+ policies)
├── gpu_mega_lab.py                      # Multi-billion static frontier benchmark (--megacook: 933k BHS + 2B-20B ensembles + 10M MC!)
├── anti_overfit_gpu_lab.py              # 17-Factor GPU plateau scan, DSR/PBO, 20%-deletion & lag torture
├── accelerator.py                       # 11 Native OpenCL GPU kernels (Zero-Bubble Dual-Queue Async RX 7900 XT + Numba fallback)
├── trade_signals.py                     # Fast CLI Multi-Asset Order Ticket (--ensemble drp|crash-shield|apex-drp|turbo-drp|turbo3)
├── app.py                               # Live 6-Tab Streamlit Quant Studio (v8.0 Dual-Horizon + Crash-Shield + Torture Audit!)
├── data_client.py                       # Massive API 8-worker OHLCV/VWAP downloader, Parquet cache & hygiene masks
├── backtest_engine.py                   # Daily mark-to-market vectorized backtester with exact turnover slippage
├── sharpe_optimizer.py                  # Buy/Hold/Sell state machine, Anti-Crowding corr cap, Downside VT & GPU sweeper
├── compound_and_timing.py               # Compounding/DCA/GPU Monte Carlo & held-vs-not-held counterfactuals
├── visualizations.py                    # 15 high-DPI static PNG charts + 9-tab interactive Plotly HTML dashboard
├── tests/test_engine.py                 # 14 automated unit tests (zero-lookahead, realistic fills, Crash-Shield & Kernels 3-11!)
└── reports/
    ├── sharpe_research_dashboard.html   # 9-Tab Interactive Plotly Dashboard
    ├── charts/                          # 15 publication-grade PNG charts
    └── *.csv                            # Institutional torture, 20Y cycles, 2022 bear, ensembles, sleeves & live tickets
```

---

## Quick Start

1. **Install dependencies & configure `.env` (`MASSIVE_API_KEY`):**
   ```bash
   pip install -r requirements.txt
   cp .env.example .env
   ```
2. **Run the full v8.0 GPU-accelerated pipeline (500M static + 50M dynamic + Kernel 11 Q-WF, 15 charts, 9-tab dashboard):**
   ```bash
   python main.py --refresh-api --fetch-metadata   # First run: download data & build Parquet cache
   python main.py                                  # Fast full v8.0 rebuild from Parquet + RX 7900 XT GPU (~65s)
   ```
3. **Print Today's Live Unified Multi-Asset Order Ticket (Equities + Crisis-Alpha ETFs + T-Bill Vol-Brake):**
   ```bash
   python trade_signals.py --ensemble turbo6-shield --capital 25000                  # v9.0 Cash: 1.98 Sh, +57.0% CAGR, -11.7% DD!
   python trade_signals.py --ensemble turbo6-shield --capital 25000 --leverage 1.66  # v9.0 Margin: +97.6% CAGR, 1.94 Sh, 5.05 Cal, -19.3% DD!
   python trade_signals.py --ensemble turbo4-shield --capital 25000                  # v9.0 Cash: +65.3% CAGR, 1.93 Sh, 4.97 Cal, -13.2% DD!
   python trade_signals.py --ensemble turbo4-shield --capital 25000 --leverage 1.48  # v9.0 Margin: +99.7% CAGR, 1.91 Sh, 5.06 Cal, -19.7% DD!
   python trade_signals.py --ensemble drp --capital 25000                            # ZERO-OPT DUAL (0 fitted wts, 1.92 Sh, -11.1% MDD!)
   ```
4. **Run the v8.0 Institutional Torture & 20-Year Multi-Cycle Audits + RX 7900 XT MEGACOOK:**
   ```bash
   python institutional_torture_lab.py                             # 10-Point Reality Audit (Open/VWAP/$25M/10x/30x Del/243-Cube/CSCV)
   python multi_cycle_20y_and_walkforward.py                       # 20-Year Multi-Cycle (2007-2026) + 2022 Bear + Kernel 11 Q-WF
   python gpu_megacook_v8_ohlcv.py                                 # Kernel 10 OHLCV Microstructure Discovery (245k backtests in 0.21s!)
   python gpu_megacook_v7.py                                       # Full 175s 100% RX 7900 XT MEGACOOK (1.51B Dyn + 5B Static!)
   ```
5. **Launch the Interactive Quant Studio & Run All 14 Unit Tests:**
   ```bash
   streamlit run app.py
   python -m unittest discover -s tests -v
   ```

---

*Disclaimer: This repository is for quantitative research and educational purposes only and is not financial advice. Historical backtest performance does not guarantee future results.*
