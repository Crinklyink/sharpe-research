# Sharpe Research — Master Plan, History & Future Roadmap (`PLAN.md`)

> **Purpose of this document**: Single source of truth for **past milestones, verified benchmarks, rejected dead-ends, OpenCL GPU architecture, codebase layout, and prioritized future direction**. Any new conversation or contributor should read this file first to immediately understand where the project stands and where it is heading next.
>
> **Repository**: `https://github.com/Crinklyink/sharpe-research`  
> **Current Production Version**: **v7.0** (Dual-Horizon Adaptive Risk-Parity + 9-Kernel RX 7900 XT Full-Load Discovery Engine)  
> **Last Updated**: `2026-12-28`

---

## 1. Mission & Non-Negotiable Quantitative Rules

Build an **institutional-grade, survivorship-bias-free, GPU-accelerated US equity & multi-asset systematic research and live-signal platform** that maximizes genuine out-of-sample risk-adjusted return (`Sharpe`, `Sortino`, `Calmar`) and compounded wealth **without overfitting**.

Every strategy, discovery script, and production upgrade MUST obey these hard rules:

1. **Strict Zero Lookahead**: Signals computed at Close(`t`) execute at `t + execution_lag` (`Lag=1d` default; also torture-tested at `Lag=2d`). Verified by bit-for-bit future-shock tests in `tests/test_engine.py`.
2. **Exact Turnover Slippage**: Every stock trade AND every sleeve-level allocation rotation pays exact one-sided slippage (`5 bps/side` base, torture-tested at `15 bps (3x)` and `30 bps (6x)`). Zero churn = zero slippage.
3. **Honest Delisting & Cash Accounting**: Permanently disappearing stocks incur a `-15%` delisting penalty (never silently NaN-dropped); uninvested cash earns realistic T-bill yield (`4.45%/yr` default).
4. **Zero Calendar-Day Timing Luck**: Production equity sleeves run **4 staggered rebalancing tranches** so entry-day luck cannot inflate results.
5. **Honest Leverage Separation**: Always lead with **`1.00x` Unlevered Cash Account** metrics; any `1.25x–1.75x` margin numbers MUST deduct realistic **`6.5%/yr` borrow cost** on the borrowed portion.
6. **Anti-Overfitting Proof Required Before Promotion**: No strategy or allocator enters production unless it passes:
   - Balanced **In-Sample (2023–2024) & Out-of-Sample (2025–2026)** performance
   - **Broad Parameter Plateau** (27-neighbor perturbation check, not a brittle spike)
   - **Strict Blind Walk-Forward** check (picked on 2023–2024 ONLY, evaluated on unseen 2025–2026)
   - **Zero Sleeve-Subset Cherry-Picking** (clean, interpretable rules applied to full sleeve banks)
   - **6x Friction & Lag=2d Torture Test** (`30 bps` + 1-day-late execution)
   - **11/11 Unit Tests Green** (`python -m unittest discover -s tests -v`)

---

## 2. Complete Past History & Evolution (`Legacy -> v7.0`)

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
| **v7.0 (Current)** | **175s Full-Load 100% RX 7900 XT MEGACOOK (`1.51B` Dynamic + `5.0B` Static + `921k` Kernel 9 Exotic BHS + `10M` MC)**: **Dual-Horizon Sortino Confirmation (`50% 42d + 50% 126d`)** + **Fast `20d` Risk Adaptation** + `12%` Deadband + `15%` Vol-Brake! | **`$39,773`** *(ZERO-OPT DUAL All-7)*<br>**`$35,280`** *(ZERO-OPT DUAL All-8)*<br>**`$60,216`** *(APEX-DUAL Balanced)*<br>**`$90,653`** *(TURBO-DUAL Growth)*<br>**`$128,038`** *(TURBO-3 0-Opt)* | **+43.0%**<br>**+38.7%**<br>**+59.3%**<br>**+77.1%**<br>**+93.7%** | **1.92**<br>**1.80**<br>**1.86**<br>**1.70**<br>**1.57** | **3.06**<br>**2.80**<br>**2.98**<br>**2.80**<br>**2.58** | **3.88**<br>**3.81**<br>**3.62**<br>**3.16**<br>**2.62** | **-11.1%**<br>**-10.1%**<br>**-16.4%**<br>**-24.4%**<br>**-35.8%** | **1.71 / 2.12**<br>**1.61 / 1.99**<br>**1.68 / 2.03**<br>**1.59 / 1.81**<br>**1.59 / 1.56** |
| *Benchmark* | *SPY Buy & Hold (Aligned)* | *`$17,931`* | *+16.3%* | *0.78* | *1.13* | *0.86* | *-19.0%* | *1.27 / 0.44* |

### Why v7.0 Was a Genuine Breakthrough Over v6.0 (1.51 BILLION Dynamic Policy MEGACOOK Proof)
Running **1,513,881,600 dynamic policies** (16 risk features × 12 trend tilts) + **5,000,396,800 static portfolios** + **921,600 Kernel 9 exotic stock backtests** across `174.9s` of wall-to-wall 100% RX 7900 XT compute proved that **ALL 6 GPU champions** converged on **Dual-Horizon Sortino (`50% 42d + 50% 126d`) + Fast `20d` Risk Adaptation**:
- **ZERO-OPT ALL-7 (0 fitted weights)**: Sharpe jumped `1.85 -> 1.92`, Sortino jumped `2.85 -> 3.06` (first full-bank Zero-Opt > 3.00!), In-Sample Sharpe jumped `1.49 -> 1.71`, **Worst-Year Sharpe jumped `+71%` (`0.58 -> 0.99`)**, `30 bps (6x)` jumped `1.78 -> 1.85`, and `Lag=2d` jumped `1.81 -> 1.89`!
- **APEX-DUAL Balanced (100% Invested `VT=0%`)**: Wealth jumped `$53,046 -> $60,216` (+59.3% CAGR), Sharpe `1.83 -> 1.86`, Sortino `2.84 -> 2.98`, **Worst-Year Sharpe jumped `0.88 -> 1.28`**, 27-neighbor Plateau Median jumped `1.77 -> 1.82`!
- **TURBO-DUAL Growth**: Wealth jumped `$79,915 -> $90,653` (+77.1% CAGR), Sharpe `1.68 -> 1.70`, Calmar `2.94 -> 3.16`, **Worst-Year Sharpe `1.25 -> 1.34`**, `Lag=2d` jumped `1.63 -> 1.73`, 27-neighbor Plateau Median jumped `1.63 -> 1.70`!

---

## 3. Graveyard of Tested & Rejected Ideas (Do Not Waste Future Cycles Re-Testing!)

Future conversations should **NOT** re-test these on the same 5-year dataset unless fundamentally new data (e.g., 20-year history or intraday feeds) changes the regime:

| Rejected Idea | Why It Was Rejected (Empirical Evidence) |
|---|---|
| **Hard binary `SPY < SMA150 \| SPY_Vol20 > 25%` regime switch** | Hurt OOS Sharpe (`1.44 -> 1.37`) due to whipsaw re-entry lag vs continuous smooth `Dyn-DRP` / `Adaptive` scaling. |
| **Minervini VCP & Clenow R² Exponential Slope** | Underperformed `Pullback-in-Uptrend`, `SkipSharpe`, and `IdioAlpha` (`1.04–1.16` and `0.28` Sharpe respectively; `<1.2%` plateau pass rate). |
| **Tight `max_pair_corr <= 0.45` on `S3_Lim20_Top3`** | Starved top-3 concentrated monthly leaders and hurt Sharpe (`1.30 -> 1.12`). Keep `0.65` anti-crowding strictly on fast `5d` sleeves (`S1`, `S2`). |
| **Adding lower-Sharpe ETF sleeves (`S9_CrisisAlpha_Exp10`, `S10_GlobalRealAsset`) to the 8-sleeve bank** | `S9` (`0.55` Sh, IS `-0.17`) and `S10` (`0.42` Sh, IS `-0.08`) diluted both Blind-WF OOS (`1.63 -> 1.28`) and Zero-Opt Sharpe (`2.01 -> 1.92`). Keep curated `S7` (`GLD/SLV/TLT/IEF/UUP/DBMF`) & `S8`. |
| **Adding redundant `S11` Multi-Factor Fusion equity sleeve (`0.72` corr to `S2`)** | Kernel 8 + Kernel 3 synthesized `160` blends across `184k` backtests (`50/50 Pullback+SkipSortino` hit `1.29` Sh, `IS 1.27/OOS 1.32`), confirming our existing `S1` (`1.56` Sh) + `S2` (`1.29` Sh) already capture this signal without adding redundancy. |
| **Adding Kernel 9 Exotic Equity Sleeves (`BAB_IdioAlpha`, `Omega`, `ConvexityBeta`) or `CTA/BTAL` / `XLU/XLP/XLV` ETFs to the 8-sleeve bank** | Tested across `921,600` GPU BHS backtests + exact FP64 marginal-lift screen (`gpu_megacook_v7.py`): `E_PureCrisis_CTABTAL` cut MDD `-10.2% -> -8.9%` (`4.18` Calmar) but trimmed Sharpe `1.845 -> 1.809`; exotic equity sleeves had lower standalone OOS Sharpe (`0.53–0.90`) and diluted the clean 8-sleeve bank (`1.74–1.80` Sh). |
| **Cherry-picking 4-sleeve or 5-sleeve GPU subsets for production** | Even though Kernel 7 found a 4-sleeve equal-weight subset (`S1/S3/S4/S7`) hitting **`2.12` Sharpe / `5.42` Calmar / `-7.8%` MDD** (`100%` plateau!), we intentionally DO NOT hardcode cherry-picked subsets into production — we promote only full-bank (`All-7` / `All-8` / `S1–S3`) structural mechanisms. |
| **Synchronous single-queue OpenCL chunking** | Caused Windows GPU `Compute_0` utilization to bounce `99% -> 0.1%` between chunks. Permanently solved by Dual-Queue Double-Buffered Async Ping-Pong (`_OPENCL_QUEUE` + `_OPENCL_XFER_QUEUE`). |

---

## 4. Hardware, Environment & OpenCL GPU Architecture (`9 Kernels`)

- **Host Machine**: Windows 11, **PowerShell 5.1** (NOTE: do **NOT** use bash `&&` / `||`; use `; if ($LASTEXITCODE -eq 0) { ... }`), Python `3.12.10`, 16 CPU cores.
- **GPU**: **AMD Radeon RX 7900 XT** (`gfx1100`, `21.5 GB VRAM`, `42 WGPs / 84 CUs`, `OpenCL 2.1`, `pyopencl 2026.1.5`).
- **Windows WDDM TDR Safety**: Keep every single GPU kernel dispatch under `~0.5–0.8s` (`100M` static ensembles or `10M` dynamic policies per chunk, `131,072` work-items = `512 × 256`) and hide host readback/reduction 100% behind dual-queue double-buffered async execution so `Compute_0` stays pinned at `95–100%` without triggering WDDM TDR resets.

### OpenCL Kernel Inventory (`accelerator.py`)
| # | Kernel Name | Workload | Verified RX 7900 XT Throughput |
|---|---|---|---|
| **1** | `rolling_risk_metrics` | Rolling Sharpe, Sortino, AnnVol across 5,105 × 1,253 matrix | Milliseconds |
| **2** | `mc_block_bootstrap` | Multi-million 10-year block-bootstrap compounding Monte Carlo | **15M+ paths/sec** (`4M` in `266 ms`; `10M` in `724 ms`) |
| **3** | `bhs_grid_sweep` | Full daily mark-to-market Buy/Hold/Sell + Downside VT + Stops | **0.88M–1.15M full 4Y backtests/sec** |
| **4** | `eval_ensembles_gpu` | Deterministic FP64/FP32 weight matrix evaluator | ~8M ensembles/sec |
| **5** | `mega_ensemble_search_gpu` | Zero-bubble double-buffered on-GPU RNG static frontier search | **161M–173M ensembles/sec** (`20B` in `137.6s`!) |
| **6** | `rolling_alpha_factors_gpu` | Clenow R² Slope, SPY-Beta-Hedged IdioAlpha Sharpe, Rolling Calmar | Milliseconds |
| **7** | `mega_dynamic_allocator_search_gpu` | **NEW (v6.0)**: Zero-bubble dynamic adaptive multi-asset policy discovery (10 risk metrics × 8 powers × 8 tilts × 5 rebal × 5 deadbands × 5 PortVT + inside-GPU 4-year worst-year, `3x` slippage stress & blind walk-forward!) | **12.4M–16.3M full 4Y dynamic backtests/sec** (`100.9M` in `6.18s`!) |
| **8** | `gpu_factor_fusion_topk` | Cross-sectional multi-factor fusion & Top-24 VRAM synthesizer | **180 blends × 5,105 stocks × 1,001 days in `97.7 ms`** |
| **9** | `rolling_exotic_alpha_factors_gpu` | **NEW (v7.0)**: Omega, Martin, Downside-Beta Shield, BAB IdioAlpha, Convexity Beta & SPY-Beat Persistence across 5,105 stocks | **All 6 factors × 5,105 × 1,253 in `3.18s`** |

---

## 5. Current Codebase & Artifact Map

| File | Role |
|---|---|
| `data_client.py` | Fast `float32` Parquet cache (`data/closes.parquet`, `data/volumes.parquet`, `~4.9s` load) + Massive/Polygon API refresh + symbol/split/low-vol hygiene |
| `backtest_engine.py` | Core daily mark-to-market vectorized backtester, signal library, performance metrics (`Sharpe`, `Sortino`, `Calmar`, `IS/OOS`, `MDD`) |
| `sharpe_optimizer.py` | 4-tranche Buy/Hold/Sell Sharpe-Limit optimizer (`>=1.0 / 2.0 / 2.5 / 3.0`), Asymmetric Downside Semi-Vol Targeting, point-in-time Anti-Crowding (`max_pair_corr=0.65`) |
| `ensemble_engine.py` | **v6.0** 8-Sleeve Multi-Asset Adaptive Risk-Parity Engine (`run_dynamic_downside_risk_parity` with Sortino tilt + deadband + PortVT, `S7`/`S8` ETF sleeves, dual Kernel 5 + Kernel 7 GPU suite, live multi-asset order tickets) |
| `accelerator.py` | OpenCL GPU compute layer (**Kernels 1–8** with dual-queue double-buffered zero-bubble pipelining + Numba/NumPy fallback) |
| `compound_and_timing.py` | Compound interest decomposition, DCA schedules, signal half-life, rolling horizons, Leave-One-Out, post-exit & missed-winner attribution |
| `visualizations.py` | Generates all **14 high-DPI dark-theme PNGs** (`reports/charts/01..14`) + **8-tab self-contained Plotly HTML dashboard** (`reports/sharpe_research_dashboard.html`) |
| `main.py` | End-to-end production research pipeline (`~60s` full run: 8 sleeves + 500M static GPU + 50M dynamic GPU + 4M MC + 14 charts + HTML dashboard + CSVs) |
| `trade_signals.py` | Standalone CLI live order ticket & share sizer (`--ensemble drp \| drp8 \| apex-drp \| turbo-drp \| turbo3 \| v5-drp \| apex \| turbo \| fortress \| equal`) |
| `app.py` | Interactive Streamlit Quant Research Studio (`streamlit run app.py`) with live Kernel 7 (25M) & Kernel 5 (100M) RX 7900 XT buttons |
| `gpu_megacook_v7.py` | **NEW (v7.0)** Full-throttle 175s 100% RX 7900 XT MEGACOOK suite (Kernel 9 exotic factory + 921k BHS + **1.51B Dynamic Policies** + **5.0B Static Ensembles** + **10M MC**) |
| `gpu_megacook_discovery.py` | Fast RX 7900 XT Discovery Engine (Kernel 8 fusion + Kernel 3 BHS + Kernel 7 100M+ dynamic policies + FP64 parity + 27-neighbor plateau) |
| `gpu_mega_lab.py` | Multi-billion static frontier benchmark (`--megacook` / `--ensembles 20000000000`) |
| `anti_overfit_gpu_lab.py` | 17-factor plateau scanner + Bailey/Lopez de Prado Deflated Sharpe Ratio (DSR) + CSCV PBO + 80%-universe deletion bootstrap |
| `tests/test_engine.py` | **11/11** automated integrity tests (zero lookahead, delisting penalty, exact turnover slippage, symbol hygiene, compounding identity, GPU Kernels 3/4/5/7/8/9 parity) |

**Git Hygiene**: `.gitignore` blocks `.env`, `*.pkl`, `data/`, `__pycache__/`. Never commit API keys or cached market binaries.

---

## 6. Future Direction & Prioritized Roadmap (`v8.0 -> v11.0`)

This is the recommended direction for upcoming conversations, ordered by **highest real-world impact on live Sharpe & capital safety**:

### Phase A — `v8.0`: 15–20 Year Multi-Cycle History & True Bear-Market Validation *(HIGHEST PRIORITY)*
- **Current Gap**: The cached dataset spans `2021-12-29 -> 2026-12-24` (after 252d warmup, evaluation is `2023–2026`: 4 strong/mixed years without a full 2008 GFC or 2022 rate-hike bear inside the eval window!).
- **Goal**: Expand `data_client.py` to pull **15–20 years (`2007–2026`)** of survivorship-bias-free daily US equities + delisted stocks + multi-asset ETFs (via Massive/Polygon Starter/Developer historical flat files, Norgate Data, or Tiingo + delisted archive).
- **Validation**: Re-run `gpu_megacook_discovery.py` and `main.py` across **2008 GFC, 2011 Euro Crisis, 2015–16 Chop, 2018 Q4, 2020 COVID Crash, and 2022 Bear Market** to prove v6.0 Adaptive Risk-Parity + Safe-Haven rotation + 18% Vol-Brake survives every secular crash!

### Phase B — `v7.5`: Institutional Execution Microstructure & Tax-Aware Rebalancing
- **Next-Open / VWAP Fill Simulator**: Add `Open` & `VWAP` Parquet matrices to test `Close(t) -> Open(t+1)` gap slippage vs `Close(t+1)` fills.
- **Volume-Aware Market Impact**: Upgrade flat `5 bps` to square-root impact `slip = base_bps + k * sqrt(OrderDollars / ADV_20d)` so capacity scaling from `$10k -> $1M -> $10M` is accurately modeled.
- **Earnings-Gap Filter & Tax Drag Module**: Test skipping entries within 3 days of earnings, plus simulate short-term vs long-term capital gains tax drag & wash-sale avoidance for taxable accounts (vs IRA/tax-advantaged accounts).

### Phase C — `v8.0`: Next-Gen GPU Discovery (`OpenCL Kernels 9 & 10`)
- **Kernel 9 (`gpu_rolling_purged_walkforward`)**: Run **rolling 24-month expanding/sliding purged walk-forward dynamic allocation** directly inside OpenCL across 15–20 years of history so the GPU validates out-of-sample meta-policies across 10+ consecutive unseen years in seconds!
- **Kernel 10 (`gpu_macro_overnight_alpha`)**: Add non-price-momentum orthogonal alpha factors:
  - Overnight vs Intraday momentum decomposition (*Lou, Polk & Skouras 2019*)
  - Volatility term-structure / VIX-VIX3M & Credit-Spread (`HYG/IEF`) continuous crisis indicators
  - Cross-sectional short-term dispersion & liquidity-adjusted quality factors
- **Continuous Bayesian / Evolutionary GPU Search**: Upgrade Kernel 7's pure Monte Carlo sampler to a **2-stage Coarse-to-Fine Adaptive GPU Search** (Stage 1 global exploration -> Stage 2 local plateau-centered evolutionary refinement that maximizes *median neighborhood Sharpe* directly on GPU!).

### Phase D — `v9.0`: Live Paper Trading, Broker API & Automated Daily Ops
- **Broker Execution Adapter (`broker_client.py`)**: Connect `trade_signals.py` to **Alpaca Paper/Live API** and/or **Interactive Brokers (`ib_insync`)** with:
  - Automatic **12% L1 Deadband check** (only submits sleeve rebalance orders when live account weights drift `>= 12%` from target!)
  - Live `15%` trailing stop-loss bracket orders + pre-trade sanity checks (stale data guard, max single-order cap, buying-power guard).
- **Scheduled Daily Briefings**: Automated market-close task (Windows Task Scheduler / `/schedule` automation) refreshing `data_client.py`, computing `ZERO-OPT ADAPTIVE v6.0` & `APEX-ADAPT v6.0` tickets, and sending a concise daily action alert (Discord / Email / Telegram).

### Phase E — `v10.0`: Live Tracking Error & Real-Money Attribution
- Log every live paper/real fill to `reports/live_fills.csv` and render a **Live vs Model Backtest Reconciliation Tab** in `app.py` tracking realized slippage, realized vs expected Sharpe, and live drawdown alarm status.

---

## 7. Quick-Start Handoff Checklist for Any New Conversation

When starting a fresh conversation on this repo, run these first:
```powershell
git status --short                                           # Verify clean tree
python -m unittest discover -s tests -v                      # Confirm 11/11 integrity & GPU parity tests pass (~1.5s)
python trade_signals.py --ensemble drp --capital 10000       # Live ZERO-OPT DUAL v7.0 multi-asset order ticket (1.92 Sh!)
python gpu_megacook_v7.py                                    # Full 100% RX 7900 XT MEGACOOK (1.5B Dyn + 5B Static + 921k Exotic BHS, ~175s)
python main.py                                               # Regenerate all 14 PNG charts, CSVs & 8-tab HTML dashboard (~60s)
```
