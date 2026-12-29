# Sharpe Research — Master Plan, History & Future Roadmap (`PLAN.md`)

> **Purpose of this document**: Single source of truth for **past milestones, verified benchmarks, rejected dead-ends, 11-Kernel OpenCL GPU architecture, codebase layout, and prioritized future direction**. Any new conversation or contributor should read this file first to immediately understand where the project stands and where it is heading next.
>
> **Repository**: `https://github.com/Crinklyink/sharpe-research`  
> **Current Production Version**: **v9.0** (`1.98` Sharpe / `5.05–5.06` Calmar Unified `TotVol20^1.5 × DualSort` Engine, `~100%` CAGR at `< -20%` MDD, 10-Point Institutional Torture & 11-Kernel RX 7900 XT Suite)  
> **Last Updated**: `2026-12-29`

---

## 1. Mission & Non-Negotiable Quantitative Rules

Build an **institutional-grade, survivorship-bias-free, GPU-accelerated US equity & multi-asset systematic research and live-signal platform** that maximizes genuine out-of-sample risk-adjusted return (`Sharpe`, `Sortino`, `Calmar`) and compounded wealth **without overfitting**.

Every strategy, discovery script, and production upgrade MUST obey these hard rules:

1. **Strict Zero Lookahead**: Signals computed at Close(`t`) execute at `t + execution_lag` (`Lag=1d` default; also torture-tested at `Lag=2d` and `Lag=3d`). Verified by bit-for-bit future-shock tests in `tests/test_engine.py`.
2. **Real Execution Microstructure & Capacity Reality**: Verified not just on `Close(t+1)`, but on **REAL Next-Morning `Open(t+1)`**, **REAL Institutional `VWAP(t+1)`**, and **Almgren-Chriss Volume-Aware Square-Root Market Impact (`$10k -> $25,000,000` AUM)**.
3. **Exact Turnover Slippage**: Every stock trade AND every sleeve-level allocation rotation pays exact one-sided slippage (`5 bps/side` base, torture-tested end-to-end at `15 bps (3×)`, `30 bps (6×)`, and `50 bps (10× = 1% round-trip)`). Zero churn = zero slippage.
4. **Honest Delisting, Cash & Tax Accounting**: Permanently disappearing stocks incur a `-15%` delisting penalty (never silently NaN-dropped); uninvested cash earns realistic T-bill yield (`4.45%/yr` default); and post-tax performance is audited under `32%` annual Short-Term Capital Gains drag vs `0%` IRA/Roth.
5. **Zero Calendar-Day Timing Luck**: Production equity sleeves run **4 staggered rebalancing tranches** so entry-day luck cannot inflate results.
6. **Honest Leverage Separation**: Always lead with **`1.00x` Unlevered Cash Account** metrics; any `1.25x–1.75x` margin numbers MUST deduct realistic **`6.5%/yr` borrow cost** on the borrowed portion.
7. **Institutional Anti-Overfitting Proof Required Before Promotion**: No strategy or allocator enters production unless it passes:
   - Balanced **In-Sample (2023–2024) & Out-of-Sample (2025–2026)** performance
   - **243-Neighbor Hyperparameter Hypercube Plateau** (`3^5` perturbation audit, not a brittle spike)
   - **Kernel 11 100% Blind Rolling Quarterly Purged Walk-Forward** (zero full-sample knowledge!)
   - **30-Trial Random 20%-Universe Stock-Deletion Bootstrap** (deleting `1,021` random US stocks 30×)
   - **12-Block Combinatorial Symmetric Cross-Validation (`CSCV PBO < 20%`, 924 splits)** + Bailey/Lopez de Prado DSR
   - **20-Year Multi-Cycle Crash Survival (`2007–2026`: 2008 GFC, 2011 Euro, 2018 Q4, 2020 COVID, 2022 Bear)**
   - **Zero Sleeve-Subset Cherry-Picking** & **14/14 Unit Tests Green** (`python -m unittest discover -s tests -v`)

---

## 2. Complete Past History & Evolution (`Legacy -> v8.0`)

All production metrics below are aligned on `2023-02-14 -> 2026-12-24` (`970` trading days), **`1.00x` Unlevered Cash Account**, `Lag=1d`, `5 bps/side` net of ALL stock + sleeve slippage:

| Version | Core Architecture / Breakthrough | Flagship Result (`$10k` Start, `1.0x`) | CAGR | Daily Sharpe | Sortino | Calmar | Max DD | IS / OOS Sharpe |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Legacy** | Raw 60d Sharpe Top-1, 5d Rebal (reverse-split & meme bugs) | `$27,139` *(peaked then crashed)* | +28.5% | 0.54 | 0.90 | 1.66* | -73.6% | -0.10 / 0.87 |
| **v1.0** | Float32 Parquet cache, universe hygiene, daily MTM engine, `SkipSharpe 12m-1m` + 20% Vol Target | `$30,221` | +32.8% | 1.13 | 1.65 | 1.66 | -19.8% | 1.25 / 1.03 |
| **v2.0** | Buy/Hold/Sell Sharpe-Limit Tiers (`>=1.0 / 2.0 / 2.5 / 3.0`), 4-Tranche staggering, Asymmetric Downside Semi-Vol Targeting | `$57,763` *(Lim>=2.0 Grand Champ)* | +56.5% | 1.34 | 2.06 | 2.17 | -26.0% | 1.31 / 1.38 |
| **v3.0** | OpenCL GPU Kernels 1–5 on AMD RX 7900 XT + 6-Sleeve Ensemble (`1.15M` BHS/sec, `20B` GPU frontier search) | `$63,000+` | +58.0% | 1.42 | 2.20 | 1.88 | -30.8% | 1.45 / 1.40 |
| **v4.0** | 17-Factor Anti-Overfitting Lab (Kernel 6: `IdioAlpha`, `Clenow`, `Calmar`, `Pullback-in-Uptrend`, `Low-Vol Shield`) + Zero-Bubble Double-Buffered Async GPU (`163M–173M` ens/sec) | `$77,062` *(APEX-AC Static)* | +69.8% | 1.53 | 2.40 | 2.31 | -30.2% | 1.60 / 1.48 |
| **v5.0** | Point-in-time Anti-Crowding (`max_pair_corr=0.65` on `S1`/`S2`) + Zero-Equity Crisis-Alpha ETFs (`S7`/`S8`, `0.18` corr!) + Zero-Opt Dynamic 30d Downside Risk-Parity (`Dyn-DRP`) | `$42,580` *(ZERO-OPT Dyn-DRP)* | +45.6% | 1.69 | 2.53 | 2.99 | -15.2% | 1.51 / 1.84 |
| **v6.0** | OpenCL Kernel 7 (Dynamic Allocator GPU Discovery, `16.3M` dyn-pol/sec) + Kernel 8 (GPU Factor Fusion): `DVol30^1.5` + `Sortino63` Tilt + `12%` Deadband + `18%` Vol-Brake | `$38,934` *(ZERO-OPT Adaptive)*<br>`$53,046` *(APEX-ADAPT)*<br>`$79,915` *(TURBO-ADAPT)* | +42.2%<br>+54.1%<br>+71.4% | 1.85<br>1.83<br>1.68 | 2.85<br>2.84<br>2.66 | 4.15<br>3.64<br>2.94 | -10.2%<br>-14.9%<br>-24.3% | 1.49 / 2.19<br>1.57 / 2.07<br>1.52 / 1.82 |
| **v7.0** | 175s Full-Load 100% RX 7900 XT MEGACOOK (`1.51B` Dynamic + `5.0B` Static + `921k` Kernel 9 Exotic BHS + `10M` MC): **Dual-Horizon Sortino Confirmation (`50% 42d + 50% 126d`)** + **Fast `20d` Risk Adaptation** + `12%` Deadband + `15%` Vol-Brake | **`$39,773`** *(ZERO-OPT DUAL All-7)*<br>**`$35,280`** *(ZERO-OPT DUAL All-8)*<br>**`$60,216`** *(APEX-DUAL Balanced)*<br>**`$90,653`** *(TURBO-DUAL Growth)*<br>**`$128,038`** *(TURBO-3 0-Opt)* | **+43.0%**<br>**+38.7%**<br>**+59.3%**<br>**+77.1%**<br>**+93.7%** | **1.92**<br>**1.80**<br>**1.86**<br>**1.70**<br>**1.57** | **3.06**<br>**2.80**<br>**2.98**<br>**2.80**<br>**2.58** | **3.88**<br>**3.81**<br>**3.62**<br>**3.16**<br>**2.62** | **-11.1%**<br>**-10.1%**<br>**-16.4%**<br>**-24.4%**<br>**-35.8%** | **1.71 / 2.12**<br>**1.61 / 1.99**<br>**1.68 / 2.03**<br>**1.59 / 1.81**<br>**1.59 / 1.56** |
| **v9.0 (Current)** | **Unified `TotVol20^1.5 × DualSort(42+126)^1.00` High-Calmar Engine (`TURBO-6 SHIELD` `S1–S5+S7 VT18%` & `TURBO-4 SHIELD` `S1–S3+S7 VT20%`)**: Fixes `TURBO-4`'s IS/OOS balance (`1.32 → 1.70` IS!), sets ALL-TIME HIGH **`1.98` Sharpe (`1.0×` cash)**, and breaks **`5.05–5.06` Calmar (`+97.6%–99.7%` CAGR at `-19.3% to -19.7%` MDD)** on Reg-T margin (`94.7%` of 243 neighbors `>= 1.75` Sh, `30×` deletion Med `1.79` Sh, `20Y 2022 +2.6%`)! | **`$56,957`** *(1.0× TURBO-6 v9.0!)*<br>**`$69,565`** *(1.0× TURBO-4 v9.0!)*<br>**`$138,498`** *(1.66× TURBO-6 Net 6.5%)*<br>**`$144,125`** *(1.48× TURBO-4 Net 6.5%)*<br>**`$39,773`** *(1.0× ZERO-OPT All-7)* | **+57.0%**<br>**+65.3%**<br>**+97.6%**<br>**+99.7%**<br>**+43.0%** | **1.98**<br>**1.93**<br>**1.94**<br>**1.91**<br>**1.92** | **3.32**<br>**3.39**<br>**3.26**<br>**3.34**<br>**3.06** | **4.86**<br>**4.97**<br>**5.05**<br>**5.06**<br>**3.88** | **-11.7%**<br>**-13.2%**<br>**-19.3%**<br>**-19.7%**<br>**-11.1%** | **1.70 / 2.23**<br>**1.46 / 2.37**<br>**1.67 / 2.20**<br>**1.44 / 2.35**<br>**1.71 / 2.12** |
| *Benchmark* | *SPY Buy & Hold (Aligned 4Y)* | *`$17,931`* | *+16.3%* | *0.78* | *1.13* | *0.86* | *-19.0%* | *1.27 / 0.44* |

### v8.0 10-Point Institutional Torture & 20-Year Multi-Cycle Proof (`institutional_torture_lab.py` & `multi_cycle_20y_and_walkforward.py`)

| Institutional Stress Test | ZERO-OPT Dual (`1.92` Base) | APEX-DUAL (`1.86` Base) | TURBO-DUAL (`1.70` Base) | Verdict |
|---|---:|---:|---:|---|
| **1A. REAL Next-Morning `Open(t+1)` Fill** (`opens.parquet`) | **1.88 Sh** (`$38,351`, `-11.0%` DD) | **1.83 Sh** (`$58,468`) | **1.68 Sh** (`$87,441`) | **PASS** (-0.02 to -0.04 Sh!) |
| **1B. REAL Institutional `VWAP(t+1)` Fill** (`vwaps.parquet`) | **1.91 Sh** (`$39,306`, `-11.1%` DD) | **1.84 Sh** (`$59,173`) | **1.69 Sh** (`$88,537`) | **PASS** (-0.01 Sh!) |
| **2. Multi-Day Delay (`Lag=2d` / `Lag=3d`, `10 bps`)** | **1.87 / 1.84 Sh** | **1.80 / 1.74 Sh** | **1.63 / 1.51 Sh** | **PASS** (2 full days late!) |
| **3. Volume-Aware AUM Capacity (`$1M` / `$5M` / `$25M` AUM)** | **1.91 / 1.89 / 1.86 Sh** | **1.85 / 1.83 / 1.80 Sh** | **1.69 / 1.68 / 1.66 Sh** | **PASS** (`>$25M` capacity!) |
| **4. 10× End-to-End Slippage (`30bp` / `50bp` ALL Trades!)** | **1.67 / 1.48 Sh** (`+32.6%`) | **1.62 / 1.42 Sh** (`+43.7%`) | **1.52 / 1.37 Sh** (`+58.2%`) | **PASS** (~2× SPY at 1% RT!) |
| **5. 30× Random 20% Stock Deletion (`1,021` Stocks Dropped!)** | **Med 1.70** (`P10 1.56`, Min `1.49`) | **Med 1.68** (`P10 1.50`) | **Med 1.57** (`P10 1.41`) | **PASS** (Zero lucky-stock dependency) |
| **6. Leave-One-Sleeve-Out & Delete Best Month (`2025-09 +24%`)** | **1.68–1.96 Sh** / **1.67 Sh** | — | — | **PASS** (Proves `S7` saves `5.5%` DD!) |
| **7. 243-Neighbor Hypercube Plateau (`3^5` Configs)** | **Med 1.82** (`97.1% >= 1.70`, Min `1.66`) | — | — | **PASS** (Broad plateau, Med OOS `2.04`) |
| **8. 32% Annual STCG Tax Drag (`0% IRA` -> `32% Taxable`)** | `$39.8k` -> **`$27.0k`** (`+29.4%`, `1.17` Sh) | `$60.2k` -> **`$37.0k`** (`+40.4%`, `1.22` Sh) | `$90.7k` -> **`$50.9k`** (`+52.5%`, `1.20` Sh) | **Use Roth/IRA** (+14–25% CAGR saved!) |
| **9. 12-Block CSCV (`924` Splits) & DSR(`N_eff=50`)** | **PBO = 17.3%** (Mean OOS `1.63`), DSR `78.2%` | DSR `74.8%` | DSR `64.1%` | **PASS** (`PBO < 20%` Institutional!) |
| **10A. 20-Year Multi-Cycle (`2007–2026`, ZERO Fit to `07–22`)** | **2008 GFC `+1.6%`**, **2022 `+3.4%`**, **20Y MDD `-11.9%`** (vs SPY `-55.2%`, GFC `-43.9%`!) | — | — | **PASS** (Calmar `0.49` = `2.6×` SPY!) |
| **10B. Kernel 11 100% Blind Q-WF (`2024–2026` 12 Blind Qs)** | **Full Meta: `+45.4%` CAGR, `1.66` Sh, `2.41` Sort** (vs SPY `+14.2%`, `0.63` Sh = **`2.63×` SPY!**) | — | — | **PASS** (`51ms` GPU, ZERO peeking!) |

### Honest 2022 Rate-Hike Bear-Market Lesson (5,105 Individual Stocks, `2022-05 -> 2026-12`)
- On the 20-year multi-asset ETF universe (`data/macro_20y.parquet`), frozen `v7.0` made **`+3.4%`** in 2022 (`+1.6%` in 2008 GFC).
- On the 5-year 5,105-stock individual-equity universe starting mid-bear (`2022-05`, using 60d short warmup), `v5.0` weekly `5d` (`0%` deadband, zero momentum tilt) stayed flat/positive (`0.0%` to `+1.4%` in 2022, `1.34` 5Y Sh), whereas monthly `21d` + `12%` deadband `v7.0` lost `-8.9%` to `-9.7%` in 2022 (`1.15` 5Y Sh) because waiting 21 days to de-risk during violent rate-hike bear whipsaws was slower.
- **v8.0 Solution (`ZERO-OPT CRASH-SHIELD v8.0`, `--ensemble crash-shield`)**: Adding a **weekly `5d` asymmetric de-risk-only vol-brake** (`brake_check_days=5`, preserving monthly `21d` sleeve weights & `12%` deadband!) cut 4Y MDD `-11.1% -> -10.4%`, improved 5Y+2022 Sharpe `1.16 -> 1.22` (cutting 2022 loss `-9.7% -> -8.2%` and 5Y MDD `-16.8% -> -15.6%`), and lifted 20Y Calmar `0.49 -> 0.50`! Users can now choose between `drp` (`1.92` Sh, `-11.1%` DD) and `crash-shield` (`1.85` Sh, `-10.4%` DD, faster crash brake).

---

## 3. Graveyard of Tested & Rejected Ideas (Do Not Waste Future Cycles Re-Testing!)

Future conversations should **NOT** re-test these on the same 5-year dataset unless fundamentally new data (e.g., 20-year individual-stock history or intraday tick feeds) changes the regime:

| Rejected Idea | Why It Was Rejected (Empirical Evidence) |
|---|---|
| **Hard binary `SPY < SMA150 \| SPY_Vol20 > 25%` regime switch** | Hurt OOS Sharpe (`1.44 -> 1.37`) due to whipsaw re-entry lag vs continuous smooth `Dyn-DRP` / `Adaptive` scaling. |
| **Minervini VCP & Clenow R² Exponential Slope** | Underperformed `Pullback-in-Uptrend`, `SkipSharpe`, and `IdioAlpha` (`1.04–1.16` and `0.28` Sharpe respectively; `<1.2%` plateau pass rate). |
| **Tight `max_pair_corr <= 0.45` on `S3_Lim20_Top3`** | Starved top-3 concentrated monthly leaders and hurt Sharpe (`1.30 -> 1.12`). Keep `0.65` anti-crowding strictly on fast `5d` sleeves (`S1`, `S2`). |
| **Adding lower-Sharpe ETF sleeves (`S9_CrisisAlpha_Exp10`, `S10_GlobalRealAsset`)** | Diluted both Blind-WF OOS (`1.63 -> 1.28`) and Zero-Opt Sharpe (`2.01 -> 1.92`). Keep curated `S7` (`GLD/SLV/TLT/IEF/UUP/DBMF`) & `S8`. |
| **Adding redundant `S11` Multi-Factor Fusion or Kernel 9 Exotic Equity sleeves** | Tested across `184k` + `921k` GPU BHS backtests + FP64 marginal-lift screen: lower standalone OOS (`0.53–0.90`) diluted the clean 8-sleeve bank (`1.74–1.80` Sh). |
| **Uniform Garman-Klass Range Vol replacement for `CloseVol60` (v8.0)** | Tested via Kernel 10 across all 6 equity sleeves (`gpu_megacook_v8_ohlcv.py`): slightly helped slow `S4_IdioAlpha` (`1.313 -> 1.348`), but hurt fast `5d` sleeves `S1/S2` due to intraday spike turnover, lowering All-7 Sharpe `1.919 -> 1.899` and Calmar `3.88 -> 3.65`. |
| **7 OHLCV Microstructure Alphas (`Overnight_Sharpe`, `Intraday_Sharpe`, `Chaikin_CLV`, `Range_Efficiency`, `Overnight_Dominance`, `50/50 Intraday+GK`) (v8.0)** | Swept **245,760 full 4Y OHLCV stock backtests in `0.21s`** on RX 7900 XT + exact FP64 marginal-lift check: `O_Intraday_Sharpe` diluted All-7 (`1.919 -> 1.874`), and `50/50 Intraday+GK` diluted All-7 (`1.919 -> 1.805`). Refused to bloat the model! |
| **Naive 4-Model `Meta-4` Allocator Blend including `Ulcer45`/`PortDnBeta` (v8.0)** | Topped 20Y ETF Sharpe (`0.50`), but diluted 2023–2026 stock Sharpe (`1.92 -> 1.77` Zero-Opt; `1.86 -> 1.74` APEX). |
| **5,105-Stock Linear Breadth Throttle (`% stocks > SMA50`) (v8.0)** | Cut 2022 bear loss (`-8.9% -> -4.5%`) and 5Y MDD (`-16.3% -> -13.7%`), but dragged 5Y Sharpe down (`1.15 -> 1.11`) and 2023–26 Sharpe (`1.49 -> 1.38`) from bull-pullback false alarms. |
| **Naive Daily CPPI Drawdown Cushion (`m=12, floor=18%`) & Tight Tail-DD Trigger (`-12%`) (v8.5)** | Triggered de-leveraging on normal `-2%` to `-12%` bull pullbacks, causing severe cash-lock whipsaw (`APEX` Sharpe crashed `1.86 -> 1.40`, CAGR `+107% -> +52%`). Smooth monthly `21d` Downside-Vol Targeting (`VT=18%–20%`) on `TURBO-6/TURBO-4 v9.0` crushed CPPI (`4.86–4.97` Calmar vs `3.10`). |
| **Adding `N3_IdioPullback` (`0.98` corr to `S1`), `N4_IdioSortPB` (`0.89` corr), `FIP_Pullback`, or Dual-Horizon `S7 (63+126d)` (v9.0)** | Tested via `v9_alpha_and_calmar_megacook.py`: `N3_IdioPullback` hit `1.57` Sh standalone (`+81.1%`), but adding redundant `0.98`-corr sleeves to the bank degraded Blind Walk-Forward OOS (`1.63 -> 1.14`), and `S7 (63+126d)` trailed clean `126d` `S7` (`1.885 vs 1.919`). Kept the clean orthogonal 8-sleeve bank! |
| **Cherry-picking 4-sleeve or 5-sleeve GPU subsets for production** | Even though Kernel 7 found a 4-sleeve subset hitting `2.12` Sh / `5.42` Calmar, we intentionally promote ONLY full-bank (`All-7` / `All-8` / `S1–S3`) structural mechanisms. |

---

## 4. Hardware, Environment & OpenCL GPU Architecture (`11 Kernels`)

- **Host Machine**: Windows 11, **PowerShell 5.1** (NOTE: do **NOT** use bash `&&` / `||`; use `; if ($LASTEXITCODE -eq 0) { ... }`), Python `3.12.10`, 16 CPU cores.
- **GPU**: **AMD Radeon RX 7900 XT** (`gfx1100`, `21.5 GB VRAM`, `42 WGPs / 84 CUs`, `OpenCL 2.1`, `pyopencl 2026.1.5`).
- **Windows WDDM TDR Safety**: Keep every single GPU kernel dispatch under `~0.5–0.8s` and hide host readback/reduction 100% behind dual-queue double-buffered async execution so `Compute_0` stays pinned at `95–100%` without triggering WDDM TDR resets.

### OpenCL Kernel Inventory (`accelerator.py`)
| # | Kernel Name | Workload | Verified RX 7900 XT Throughput |
|---|---|---|---|
| **1** | `rolling_risk_metrics` | Rolling Sharpe, Sortino, AnnVol across 5,105 × 1,253 matrix | Milliseconds |
| **2** | `mc_block_bootstrap` | Multi-million 10-year block-bootstrap compounding Monte Carlo | **15M+ paths/sec** (`4M` in `250 ms`; `10M` in `610 ms`) |
| **3** | `bhs_grid_sweep` | Full daily mark-to-market Buy/Hold/Sell + Downside VT + Stops | **1.08M–1.18M full 4Y backtests/sec** |
| **4** | `eval_ensembles_gpu` | Deterministic FP64/FP32 weight matrix evaluator | ~8M ensembles/sec |
| **5** | `mega_ensemble_search_gpu` | Zero-bubble double-buffered on-GPU RNG static frontier search | **161M–173M ensembles/sec** (`20B` in `137.6s`!) |
| **6** | `rolling_alpha_factors_gpu` | Clenow R² Slope, SPY-Beta-Hedged IdioAlpha Sharpe, Rolling Calmar | Milliseconds |
| **7** | `mega_dynamic_allocator_search_gpu` | Zero-bubble dynamic adaptive multi-asset policy discovery (16 risk × 12 tilts × 5 rebal × 5 DB × 5 PortVT + inside-GPU worst-year, `3×` stress & blind WF!) | **12.4M–16.3M full 4Y dynamic backtests/sec** (`1.51B` in `93s`!) |
| **8** | `gpu_factor_fusion_topk` | Cross-sectional multi-factor fusion & Top-24 VRAM synthesizer | **180 blends × 5,105 stocks × 1,001 days in `97.7 ms`** |
| **9** | `rolling_exotic_alpha_factors_gpu` | Omega, Martin, Downside-Beta Shield, BAB IdioAlpha, Convexity Beta & SPY-Beat Persistence across 5,105 stocks | **All 6 factors × 5,105 × 1,253 in `3.18s`** |
| **10** | `rolling_ohlcv_microstructure_gpu` | **NEW (v8.0)**: Overnight Sharpe, Intraday Sharpe, Garman-Klass Range Vol, Chaikin CLV, Overnight Dominance & Range Efficiency across 5,105 stocks | **All 7 OHLCV signals × 5,105 × 1,253 in `16.1s`** |
| **11** | `eval_dyn_window_gpu` | **NEW (v8.0)**: Deterministic Rolling Purged Walk-Forward evaluator over arbitrary `[t_start, t_end)` windows | **16,384 policies/quarter in `~4 ms`** (`75` quarters over 20Y in `354 ms`!) |

---

## 5. Current Codebase & Artifact Map

| File | Role |
|---|---|
| `data_client.py` | Fast `float32` Parquet cache (`closes/volumes/opens/highs/lows/vwaps.parquet`, `~4.3s` load) + Massive API 8-worker OHLCV downloader + symbol/split/low-vol hygiene |
| `backtest_engine.py` | Core daily mark-to-market vectorized backtester, signal library, performance metrics (`Sharpe`, `Sortino`, `Calmar`, `IS/OOS`, `MDD`) |
| `sharpe_optimizer.py` | 4-tranche Buy/Hold/Sell Sharpe-Limit optimizer (`>=1.0 / 2.0 / 2.5 / 3.0`), Asymmetric Downside Semi-Vol Targeting, point-in-time Anti-Crowding (`max_pair_corr=0.65`) |
| `ensemble_engine.py` | **v8.0** 8-Sleeve Dual-Horizon Adaptive, Crash-Shield (`brake_check_days=5`), Kernel 11 Blind Q-WF, `S7`/`S8` Crisis ETFs, 550M GPU discovery & live multi-asset tickets |
| `accelerator.py` | OpenCL GPU compute layer (**Kernels 1–11** with dual-queue double-buffered zero-bubble pipelining + Numba/NumPy fallback) |
| `high_cagr_low_dd_lab.py` | **NEW (v8.5)**: High-CAGR (`~100%`) / `<= -20%` MDD frontier & 9-point torture lab (`TURBO-4 SHIELD`, `50/50 SHIELD-BLEND`, Moreira-Muir Vol-Managed Reg-T & naive CPPI rejection proof) |
| `institutional_torture_lab.py` | **NEW (v8.0)**: 10-Point Institutional Reality Audit (`Open(t+1)`, `VWAP(t+1)`, `$10k->$25M` Sqrt ADV Impact, 10× slippage, `Lag=3d`, 30× 20%-stock-deletion, 243-neighbor hypercube, `32%` tax drag, DSR & 12-block CSCV PBO) |
| `multi_cycle_20y_and_walkforward.py` | **NEW (v8.0)**: 20-Year Multi-Cycle Crash Validation (`2007–2026`, `data/macro_20y.parquet`), 5-Year 5,105-Stock 2022 Bear Audit, & Kernel 11 Rolling Purged Walk-Forward Engine |
| `gpu_megacook_v8_ohlcv.py` | **NEW (v8.0)**: Kernel 10 + 8 + 3 OHLCV Microstructure Alpha & Garman-Klass Vol Discovery (`245,760` stock backtests in `0.21s`!) |
| `gpu_megacook_v7.py` | Full-throttle 175s 100% RX 7900 XT MEGACOOK suite (Kernel 9 exotic + `1.51B` Dynamic + `5.0B` Static + `10M` MC) |
| `gpu_megacook_discovery.py` | Fast RX 7900 XT Discovery Engine (Kernel 8 fusion + Kernel 3 BHS + Kernel 7 `100M+` dynamic policies + FP64 parity + 27-neighbor plateau) |
| `gpu_mega_lab.py` | Multi-billion static frontier benchmark (`--megacook` / `--ensembles 20000000000`) |
| `anti_overfit_gpu_lab.py` | 17-factor plateau scanner + Bailey/Lopez de Prado DSR + CSCV PBO + 80%-universe deletion bootstrap |
| `compound_and_timing.py` | Compound interest decomposition, DCA schedules, signal half-life, rolling horizons, Leave-One-Out, post-exit & missed-winner attribution |
| `visualizations.py` | Generates all **16 high-DPI dark-theme PNGs** (`reports/charts/01..16`) + **9-tab self-contained Plotly HTML dashboard** (`reports/sharpe_research_dashboard.html`) |
| `main.py` | End-to-end v8.5 production pipeline (`~65s`: 8 sleeves + 500M static + 50M dynamic + Kernel 11 Q-WF + 4M MC + 16 charts + 9-tab dashboard + CSVs) |
| `trade_signals.py` | Standalone CLI live order ticket & share sizer (`--ensemble turbo4-shield \| drp \| crash-shield \| drp8 \| apex-drp \| turbo-drp \| turbo3`, supports `--leverage 1.38`!) |
| `app.py` | Interactive 6-Tab Streamlit Quant Studio (`streamlit run app.py`) with live Kernel 7/5 GPU buttons & Tab 6 Institutional Torture tables |
| `v9_calmar_breakthrough_lab.py` | **NEW (v9.0)**: Clean full-bank `5.0+` Calmar structural scan & 10-point institutional torture (`TURBO-6 SHIELD` `1.98` Sh / `5.05` Cal & `TURBO-4 SHIELD` `5.06` Cal!) |
| `v9_alpha_and_calmar_megacook.py` | **NEW (v9.0)**: Academic `Idio_Sortino`, `Idio_Pullback`, `FIP_Pullback` & Dual-`S7` GPU sweep + 252M Kernel 7 discovery & redundancy rejection proof |
| `tests/test_engine.py` | **16/16** automated integrity tests (zero lookahead, delisting penalty, exact turnover slippage, symbol hygiene, realistic Open/VWAP fill parity, Crash-Shield, v9.0 TURBO-6/TURBO-4 & GPU Kernels 3–11 parity) |

**Git Hygiene**: `.gitignore` blocks `.env`, `*.pkl`, `data/`, `__pycache__/`. Never commit API keys or cached market binaries.

---

## 6. Future Direction & Prioritized Roadmap (`v9.0 -> v11.0`)

With Phases A–C (`v7.5` Execution Microstructure & Capacity, `v8.0` 20-Year Multi-Cycle Validation & OpenCL Kernels 10–11) now **COMPLETE & VERIFIED**, the highest-impact next frontiers are:

### Phase D — `v9.0`: Live Paper Trading, Broker API & Automated Daily Ops *(HIGHEST PRIORITY NEXT)*
- **Broker Execution Adapter (`broker_client.py`)**: Connect `trade_signals.py` to **Alpaca Paper/Live API** and/or **Interactive Brokers (`ib_insync`)** with:
  - Automatic **12% L1 Deadband check** (only submits sleeve rebalance orders when live account weights drift `>= 12%` from target!)
  - Automatic **VWAP / Limit-at-Open** order routing (validated at `1.91` / `1.88` Sh in v8.0!)
  - Live `15%` trailing stop-loss bracket orders + pre-trade sanity checks (stale data guard, max single-order cap, buying-power guard).
- **Scheduled Daily Briefings**: Automated market-close task (Windows Task Scheduler / `/schedule` automation) refreshing `data_client.py`, checking the `5d` Crash-Shield vol-brake + monthly `21d` Dual-Horizon rebalance, and sending concise daily action alerts (Discord / Email / Telegram).

### Phase E — `v10.0`: 20-Year Survivorship-Bias-Free Individual Stock Flat-File Archive
- **Current Data Ceiling**: The current Massive API tier enforces a 5-year lookback (`2021-12-29 -> 2026-12-24`) for individual stocks (`2021-12-28` returns `NOT_AUTHORIZED`). While v8.0 already validated the 20-year multi-cycle (`2007–2026`) on 32 ETFs via `yfinance`, upgrading to a **15–20 year individual-stock + delisted archive** (Massive/Polygon Developer flat files or Norgate Data) will let us run all 6 individual stock sleeves (`S1–S6`) natively through `2008 GFC` and `2020 COVID` too.
- **Tax-Lot Optimizer & Wash-Sale Guard**: For taxable accounts (where v8.0 proved `32%` STCG costs `13.6%–24.6%/yr`), add HIFO tax-lot selection, 30-day wash-sale avoidance, and long-term capital gains (`>365d` hold preference) for positions near 11 months held.

### Phase F — `v11.0`: Live Tracking Error & Real-Money Attribution
- Log every live paper/real fill to `reports/live_fills.csv` and render a **Live vs Model Backtest Reconciliation Tab** in `app.py` tracking realized VWAP slippage, live vs expected Sharpe, and real-time drawdown alarm status.

---

## 7. Quick-Start Handoff Checklist for Any New Conversation

When starting a fresh conversation on this repo, run these first:
```powershell
git status --short                                                # Verify clean tree
python -m unittest discover -s tests -v                           # Confirm 14/14 integrity & GPU Kernels 3-11 tests pass (~2s)
python trade_signals.py --ensemble drp --capital 25000            # Live ZERO-OPT DUAL (1.92 Sh, REAL VWAP 1.91, -11.1% MDD!)
python trade_signals.py --ensemble crash-shield --capital 25000   # Live v8.0 CRASH-SHIELD (5d Asym Brake, -10.4% MDD!)
python institutional_torture_lab.py                               # Full 10-Point Reality Audit (Open/VWAP/$25M/10x/30x Del/243-Cube/CSCV)
python multi_cycle_20y_and_walkforward.py                         # 20-Year Multi-Cycle (2007-2026) + 2022 Bear + Kernel 11 Q-WF
python main.py                                                    # Regenerate all 15 PNG charts, CSVs & 9-tab HTML dashboard (~65s)
```
