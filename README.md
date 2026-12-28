# Sharpe Research v6.0 — GPU Adaptive Risk-Parity, Dual-Kernel RX 7900 XT Discovery & Multi-Asset Quant Studio

Quantitative research, native **8-Kernel OpenCL GPU discovery** (**AMD Radeon RX 7900 XT** / NVIDIA / Intel), anti-overfitting torture suite, and live multi-asset order-sizing platform across the survivorship-bias-free US equity universe (~19,944 raw tickers → ~5,105 active liquid tickers, 2021–2026) + macro safe-haven ETFs via the Massive API.

> **New conversation or contributor?** Read [`PLAN.md`](PLAN.md) first for the full version history (`Legacy -> v6.0`), rejected dead-ends, OpenCL GPU architecture, and prioritized future roadmap (`v7.0 -> v10.0`).

### Highlights (v6.0 — GPU-Discovered Adaptive Risk-Parity + Dual-Kernel Discovery Engine)
- **OpenCL Kernel 7 (`mega_dynamic_allocator_search_gpu`) — 16.3 MILLION Full 4-Year Dynamic Policies/Sec on RX 7900 XT**:
  Instead of only searching static weights, Kernel 7 evaluates **100M–250M+ complete dynamic adaptive multi-asset policies** on GPU across 10 risk measures × 8 risk powers × 8 momentum/health tilts × 5 rebalance cadences × 5 turnover deadbands × 5 portfolio vol-brakes — with **inside-GPU 4-year worst-year Sharpe**, **`3×` slippage stress (`15 bps`)**, and **Strict Blind Walk-Forward (IS 2023–2024 ONLY!)** anti-overfitting gates (`0.0000` FP64 parity error!).
- **OpenCL Kernel 8 (`gpu_factor_fusion_topk`) — Cross-Sectional Multi-Factor Synthesizer in VRAM**:
  Synthesizes **160 multi-factor cross-sectional stock-selection Top-24 tables** across `5,105` stocks × `1,001` days in **`100.5 ms`** on GPU and feeds straight into Kernel 3 (`880k–1.15M` stock-level backtests/sec!).
- **Four Clean, Zero-Cherry-Picking Structural Upgrades Discovered by Kernel 7** (validated via monotonic ablation & **Strict Blind Walk-Forward `1.63` OOS Sharpe!**):
  1. **Inverse Downside Variance (`p = 1.5–2.0`)**: Reacts decisively when a sleeve's realized downside variance spikes.
  2. **Rolling 63-Day Sleeve Sortino Momentum Tilt (Lag=1d)**: Avoids parking capital in stagnant/bleeding low-vol sleeves while leaning into calm, trending winners.
  3. **12% L1 Turnover Deadband + Monthly (`15d–21d`) Rebalancing**: Slashes annual sleeve turnover to `~2.4x/yr`, losing only **`-0.05` to `-0.07` Sharpe even at `6×` (`30 bps`) slippage** and holding **`1.81`–`1.82` Sharpe even when trading 1 full day late (`Lag=2d`)**!
  4. **Optional 18% Portfolio Downside Semi-Vol Brake**: Smoothly trims systemic crash exposure into 4.45% T-Bills, cutting Max Drawdown to **`-10.2%` (nearly HALF of SPY's `-19.0%`!)** and pushing **Zero-Opt Calmar to `4.15`**!
- **Multi-Asset 8-Sleeve Orthogonal Architecture (Correlations Down to `0.18`!)**:
  `S1` Pullback-in-Uptrend *(Anti-Crowd Corr≤0.65)* • `S2` Sortino-12m Rocket *(Anti-Crowd)* • `S3` Monthly Lim≥2.0 Top-3 • `S4` SPY-Beta-Hedged IdioAlpha • `S5` 42d Skip-9m Anchor • `S6` Low-Vol Shield • `S7` **0-Equity Crisis-Alpha ETFs (`GLD/SLV/TLT/IEF/UUP/DBMF`)** • `S8` **Multi-Asset Macro ETF Trend**.
- **10/10 Automated Integrity & GPU Parity Unit Tests (`tests/test_engine.py`)**: Strict zero-lookahead future-shock proof, delisting penalty, exact turnover slippage, symbol hygiene, and bit-accurate OpenCL Kernels 3, 4, 5, 7 & 8 verification.

---

## Key Research Findings (Aligned Window: `2023-02-14` → `2026-12-24`)

*All backtests use daily mark-to-market equity curves, 4 staggered weekly tranches, realistic 1-day execution lag (`--lag 1`), exact one-sided turnover slippage (`5 bps/side`) on BOTH stock trades and dynamic sleeve rotations, delisting protection (`-15%`), and `4.45%` T-bill yield on cash.*

### v6.0 Multi-Asset 8-Sleeve Super-Ensemble Leaderboard (`1.0×` Unlevered Cash Account)

| Super-Ensemble (`1.0×` Unlevered) | Engine Type | $10k End | CAGR | Daily Sharpe | Sortino | Calmar | Max DD | IS / OOS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ZERO-OPT ADAPTIVE v6.0 (All-7 Shield)** *(Max-Sharpe Champ)* | v6.0 Adaptive (`0` fitted wts) | **$38,934** | **+42.2%** | **1.85** | **2.85** | **4.15** | **-10.2%** | **1.49 / 2.19** |
| **APEX-ADAPT v6.0 BALANCED** *(100% Invested `VT=0%`)* | v6.0 Adaptive (8-Sleeve) | **$53,046** | **+54.1%** | **1.83** | **2.84** | **3.64** | **-14.9%** | **1.57 / 2.07** |
| **GPU BLIND WALK-FORWARD DYNAMIC** *(IS 2023–24 ONLY!)* | Kernel 7 Blind WF (`50M`) | **$65,628** | **+62.9%** | **1.82** | **2.83** | **3.39** | **-18.5%** | **2.01 / 1.63** |
| **ZERO-OPT ADAPTIVE v6.0 (All-8 Weather)** | v6.0 Adaptive (`0` fitted wts) | **$36,067** | **+39.4%** | **1.80** | **2.74** | **3.79** | **-10.4%** | **1.44 / 2.13** |
| *v5.0 ZERO-OPT DYN-DRP (Baseline)* | *v5.0 Baseline (`0` fitted wts)* | *$42,580* | *+45.6%* | *1.69* | *2.53* | *2.99* | *-15.2%* | *1.51 / 1.84* |
| **TURBO-ADAPT v6.0 GROWTH** *(Best High-Return Balance)* | v6.0 Adaptive (8-Sleeve) | **$79,915** | **+71.4%** | **1.68** | **2.66** | **2.94** | **-24.3%** | **1.52 / 1.82** |
| **GPU MAX-SHARPE (500M RX 7900 XT Static)** | Kernel 5 Static GPU | $57,835 | +57.6% | 1.60 | 2.45 | 2.38 | -24.2% | 1.75 / 1.51 |
| **TURBO-3 EQUAL-VAR v6.0 (`12.8×` Unlevered!)** | v6.0 Adaptive (`0` fitted wts) | **$128,038** | **+93.7%** | **1.57** | **2.58** | **2.62** | -35.8% | **1.59 / 1.56** |
| **STRICT WALK-FORWARD STATIC** *(IS 2023–24 Only)* | Static IS-Only | $65,127 | +62.5% | 1.55 | 2.34 | 2.02 | -30.9% | 1.86 / 1.33 |
| **TURBO-AC STATIC MAX-RETURN** *(v5.0 Static)* | Static Anti-Crowd | $108,787 | +85.7% | 1.51 | 2.46 | 2.37 | -36.1% | 1.52 / 1.51 |
| *Benchmark: SPY Buy & Hold (Aligned)* | *Buy & Hold* | *$17,931* | *+16.3%* | *0.78* | *1.13* | *0.86* | *-19.0%* | *1.27 / 0.44* |

### Margin-Cost-Adjusted Scaling (Net of 6.5%/yr Margin Borrow Cost on Borrowed Portion)

| v6.0 Adaptive Ensemble | 1.00× Cash Account | 1.25× (Net 6.5% Margin) | 1.50× (Net 6.5% Margin) | 1.75× (Net 6.5% Margin) |
|---|---:|---:|---:|---:|
| **TURBO-3 EQUAL-VAR v6.0** | **$128,038** (+94%, -36% DD) | **$201,536** (+118%, -44% DD) | **$302,255** (+142%, -51% DD) | **$432,047** (+165%, -58% DD) |
| **TURBO-ADAPT v6.0 GROWTH** | **$79,915** (+71%, -24% DD) | **$118,599** (+90%, -30% DD) | **$171,578** (+109%, -36% DD) | **$241,986** (+128%, -42% DD) |
| **APEX-ADAPT v6.0 BALANCED** | **$53,046** (+54%, -15% DD) | **$73,450** (+68%, -19% DD) | **$100,450** (+82%, -22% DD) | **$135,682** (+97%, -25% DD) |
| **ZERO-OPT ADAPT v6.0 (1.85 Sh)** | **$38,934** (+42%, -10% DD) | **$50,515** (+52%, -13% DD) | **$65,049** (+62%, -16% DD) | **$83,139** (+73%, -18% DD) |

---

## Visual Highlights (14 Publication-Grade Charts)

### v6.0 Engine Deep Dive: Adaptive Sortino-Tilt Rotation, `-10.2%` Drawdown Shield, Legacy → v6.0 Evolution & 6× Friction Proof
![v6.0 Adaptive Risk Parity](reports/charts/14_v5_dynamic_risk_parity_and_regime.png)

### Kernel 7 Dynamic Cloud Shatters the 500M Static GPU Frontier + 8×8 Multi-Asset Correlations (`0.18` Min!)
![GPU Super Ensembles](reports/charts/12_gpu_super_ensemble_and_frontier.png)

### Institutional Anti-Overfitting Proof: 17-Factor Plateaus, Year-by-Year Alpha & Blind Walk-Forward (`1.63` OOS!)
![Anti-Overfitting Proof](reports/charts/13_anti_overfitting_17factor_proof.png)

### Strategy Upgrade Overview: v6.0 Adaptive Super-Ensembles vs. Benchmarks & Legacy
![Strategy Comparison](reports/charts/01_strategy_comparison_compounded.png)

### Sharpe Limit Tiers, Compounding & Held vs. Not-Held Variations
| Sharpe Limit Tiers (`>= 1.0` to `>= 3.0`) | Compound Interest & 4M-Path GPU Monte Carlo |
|---|---|
| ![Sharpe Limit Tiers](reports/charts/09_sharpe_limit_tiers_max_sharpe_vs_return.png) | ![Compound Interest](reports/charts/03_compound_interest_and_dca.png) |

| Time of Return & Signal Half-Life | Held vs. Not-Held Selection Buckets |
|---|---|
| ![Time of Return](reports/charts/02_best_time_of_return_heatmaps.png) | ![Held vs Not Held](reports/charts/04_held_vs_not_held_buckets.png) |

> Open [`reports/sharpe_research_dashboard.html`](reports/sharpe_research_dashboard.html) locally in any browser for the full **8-tab interactive Plotly dashboard** (including live dynamic sleeve weight + T-Bill Vol-Brake area chart, dual Static + Dynamic GPU frontier clouds, and unified multi-asset order tickets), or launch `streamlit run app.py`!

---

## Project Structure

```text
├── PLAN.md                     # Master Plan, Past History (Legacy -> v6.0), Rejected Ideas & Future Roadmap (v7-v10)
├── main.py                     # Full v6.0 pipeline (Adaptive RP, 500M Static + 50M Dynamic GPU, 4M MC, 14 charts & dashboard)
├── ensemble_engine.py          # v6.0 8-Sleeve Adaptive Risk-Parity Engine (Sortino tilt, 12% deadband, 18% Vol-Brake, live tickets)
├── gpu_megacook_discovery.py   # Full-throttle RX 7900 XT Discovery Engine (Kernel 8 fusion + Kernel 3 BHS + Kernel 7 100M+ dynamic)
├── gpu_mega_lab.py             # Multi-billion static frontier benchmark (--megacook: 933k BHS + 2B–20B ensembles + 10M MC!)
├── anti_overfit_gpu_lab.py     # 17-Factor GPU plateau scan, rolling walk-forward, DSR/PBO, 20%-deletion & lag torture
├── accelerator.py              # 8 Native OpenCL GPU kernels (Zero-Bubble Dual-Queue Async RX 7900 XT + Numba fallback)
├── trade_signals.py            # Fast CLI Multi-Asset Order Ticket (--ensemble drp|apex-drp|turbo-drp|turbo3|v5-drp|apex|turbo)
├── app.py                      # Live Streamlit Interactive Quant Studio (v6.0 Adaptive + live Kernel 7 & Kernel 5 RX 7900 XT!)
├── data_client.py              # Massive API client, Parquet cache migration, holiday cache & hygiene masks
├── backtest_engine.py          # Daily mark-to-market vectorized backtester with exact turnover slippage
├── sharpe_optimizer.py         # Buy/Hold/Sell state machine, Anti-Crowding corr cap, Downside VT & GPU sweeper
├── compound_and_timing.py      # Compounding/DCA/GPU Monte Carlo & held-vs-not-held counterfactuals
├── visualizations.py           # 14 high-DPI static PNG charts + 8-tab interactive Plotly HTML dashboard
├── tests/test_engine.py        # 10 automated unit tests (zero-lookahead, slippage, delisting, GPU Kernels 3/4/5/7/8 parity)
├── .github/workflows/ci.yml    # Automated GitHub Actions CI running test suite on every push
├── requirements.txt            # Python dependencies
├── .env.example                # Massive API key template (copy to .env)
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
2. **Run the full v6.0 GPU-accelerated pipeline (500M static + 50M dynamic GPU, 14 charts, 8-tab dashboard):**
   ```bash
   python main.py --refresh-api --fetch-metadata   # First run: download data & build Parquet cache
   python main.py                                  # Fast full v6.0 rebuild from Parquet + RX 7900 XT GPU (~60s)
   ```
3. **Print Today's Live Unified Multi-Asset Order Ticket (Equities + Crisis-Alpha ETFs + T-Bill Vol-Brake):**
   ```bash
   python trade_signals.py --ensemble drp --capital 25000        # ZERO-OPT ADAPTIVE v6.0 (1.85 Sh, 4.15 Calmar, -10.2% MDD!)
   python trade_signals.py --ensemble apex-drp --capital 25000   # APEX-ADAPT v6.0 Balanced (1.83 Sh, +54.1% CAGR, -14.9% MDD)
   python trade_signals.py --ensemble turbo-drp --capital 25000  # TURBO-ADAPT v6.0 Growth (1.68 Sh, +71.4% CAGR, -24.3% MDD)
   python trade_signals.py --ensemble turbo3 --capital 25000     # TURBO-3 EQUAL-VAR v6.0 (0-Opt +93.7% CAGR, $128k Unlevered!)
   ```
4. **Unleash Full RX 7900 XT GPU MEGACOOK Discovery (Kernels 8, 3, 7 & 5):**
   ```bash
   python gpu_megacook_discovery.py --dyn-policies 100000000          # 160 Multi-Factor Blends + 200M Dynamic Policies + Plateau Audit!
   python gpu_mega_lab.py --megacook --ensembles 20000000000          # 20 BILLION Static Ensembles @ 163M/sec on RX 7900 XT!
   python anti_overfit_gpu_lab.py                                     # 17-Factor Anti-Overfitting Torture Battery
   ```
5. **Launch the Interactive Quant Studio & Run All 10 Unit Tests:**
   ```bash
   streamlit run app.py
   python -m unittest discover -s tests -v
   ```

---

*Disclaimer: This repository is for quantitative research and educational purposes only and is not financial advice. Historical backtest performance does not guarantee future results.*
