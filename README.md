# Sharpe Research — Buy/Hold/Sell Sharpe-Limit Optimizer, Compounding & Held-vs-Not-Held Suite

Quantitative research and daily mark-to-market backtesting framework evaluating Sharpe-ratio-driven stock selection across the full survivorship-bias-free US equity universe (~19,944 raw tickers → ~5,105 active liquid tickers, 2021–2026) via the Massive API.

Includes a **16-core Numba JIT parallel research sweeper** (**24,750 full 4-year daily backtests in ~34s**), explicit **BUY / HOLD / SELL** rules across four Sharpe limit tiers (`>= 1.0`, `>= 2.0`, `>= 2.5`, `>= 3.0`), **4-tranche staggered execution** (eliminating calendar timing luck), **compound interest / DCA / 10-year Monte Carlo projections**, **held vs. not-held counterfactuals**, **11 high-DPI research charts**, and a **7-tab interactive Plotly HTML dashboard**.

---

## Key Research Findings (Aligned Window: `2023-01-24` → `2026-12-24`)

*All backtests use daily mark-to-market equity curves, realistic 1-day execution lag (`--lag 1`), exact turnover-based slippage (`5 bps/side`), delisting protection (`-15%`), and `4.45%` risk-free T-bill yield on cash.*

### 1. Best Strategy & 4-Tranche Sharpe-Limit Tier Champions (`>= 1.0`, `>= 2.0`, `>= 2.5`, `>= 3.0`)

| Sharpe Limit Tier | Objective | 4-Tranche Verified Champion | $10k End | CAGR | Daily Sharpe | Sortino | Max DD | IS / OOS Sharpe | Avg Cash |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`>= 2.0` (GRAND CHAMPION)** | **Max Sharpe** | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 5, InvVol, 24% VolTgt (Hold `>= 1.5`) | **$56,765** | **+55.8%** | **1.29** | **2.00** | **-26.3%** | **1.28 / 1.32** | 27% |
| `>= 2.0` | Max Return | `SkipSharpe 3m-1w` + `Sharpe × Ret6`, Top 5, InvVol | $65,129 | +61.4% | 0.65 | 2.48 | -44.3% | 0.73 / 0.78 | 1% |
| `>= 1.0` | Max Sharpe | `Sharpe 252d` + `Sharpe² × log(1+Ret12)`, Top 15, Sharpe²-Wt, 18% VolTgt | $43,985 | +46.0% | 1.28 | 1.86 | -26.4% | 1.57 / 1.08 | 29% |
| `>= 1.0` | Max Return | `SkipSharpe 12m-1m` + `Sharpe × Ret12`, Top 5, InvVol, 24% VolTgt | $52,168 | +52.5% | 1.17 | 1.85 | -29.1% | 0.95 / 1.36 | 28% |
| `>= 2.5` | Max Sharpe | `SkipSharpe 12m-1m` + `Sharpe² × log(1+Ret12)`, Top 10, EW, 20% VolTgt | $43,699 | +45.7% | 1.25 | 1.83 | -25.7% | 1.46 / 1.13 | 33% |
| `>= 2.5` | Max Return | `FastMulti Blend` + `Sharpe × Ret6`, Top 5, 10d Rebal, InvVol | $47,766 | +49.1% | 0.80 | 1.59 | -40.6% | 0.85 / 0.87 | 3% |
| **`>= 3.0` (Cash-Shield)** | **Max Sharpe** | `FastMulti Blend` + `Sharpe × Ret12`, Top 5, InvVol, 18% VolTgt | $30,858 | +33.4% | 1.05 | 1.54 | **-19.3%** | 1.24 / 0.92 | **43%** |
| `>= 3.0` | Max Return | `SkipSortino 12m-1m` + `Sharpe × Ret12`, Top 5, 10d Rebal, 18% Trailing Stop | $43,919 | +45.9% | 0.92 | 1.43 | -53.5% | 0.91 / 0.94 | 10% |
| *Benchmark* | *Buy & Hold* | *SPY (aligned exact dates)* | *$18,477* | *+18.0%* | *0.87* | *1.22* | *-19.0%* | *1.49 / 0.43* | *0%* |

### 2. Why `Sharpe >= 2.0` (4-Tranche) Is the Best Overall
- Held at least 1 stock on **985 / 985 trading days (100%)** while averaging **73.2% stocks / 26.8% T-bill cash**.
- Averaged **`+0.2020%/day`** overall (**`+0.2418%/day`** per invested stock dollar) vs. SPY's **`+0.0671%/day`**, with every full calendar year strongly positive (`+24.2%`, `+63.0%`, `+70.1%`, `+64.9%`).
- Out-of-Sample Sharpe (`1.32`) beat In-Sample Sharpe (`1.28`), and out of 24,750 backtests evaluated, 2,147 strategies achieved both IS and OOS Sharpe `>= 0.85`.
- Compounding alone added **+$26,869** above simple (non-compounded) gain on a $10,000 start (**+$47,297** compound bonus with +$500/mo DCA → **$125,485** vs. SPY's $49,736).

---

## Visual Highlights

### Grand Champion vs. Core, Benchmarks & Legacy Baseline
![Strategy Comparison](reports/charts/01_strategy_comparison_compounded.png)

### Sharpe Limit Tiers (`>= 1.0`, `>= 2.0`, `>= 2.5`, `>= 3.0`)
![Sharpe Limit Tiers](reports/charts/09_sharpe_limit_tiers_max_sharpe_vs_return.png)

### 24,750-Backtest Efficient Frontier & Anti-Overfitting Proof
![Efficient Frontier](reports/charts/10_massive_sweep_efficient_frontier.png)

### Buy / Hold / Sell Engine & Live Signal Board
![Buy Hold Sell Board](reports/charts/11_buy_hold_sell_signals_and_actions.png)

### Best Time of Return, Compound Interest & Held vs. Not-Held Variations
| Time of Return & Signal Half-Life | Compound Interest & 10Y Monte Carlo |
|---|---|
| ![Time of Return](reports/charts/02_best_time_of_return_heatmaps.png) | ![Compound Interest](reports/charts/03_compound_interest_and_dca.png) |

| Held vs. Not-Held Selection Buckets | Leave-One-Out & Stock P&L Attribution |
|---|---|
| ![Held vs Not Held](reports/charts/04_held_vs_not_held_buckets.png) | ![Leave One Out](reports/charts/05_leave_one_out_and_stock_attribution.png) |

> Open [`reports/sharpe_research_dashboard.html`](reports/sharpe_research_dashboard.html) locally in any browser for the full 7-tab interactive Plotly dashboard.

---

## Project Structure

```text
├── main.py                     # CLI entry point tying together data, backtesting, optimization & charts
├── data_client.py              # Massive API client, Parquet cache migration, holiday cache & hygiene masks
├── backtest_engine.py          # Daily mark-to-market vectorized backtester with exact turnover slippage
├── sharpe_optimizer.py         # Buy/Hold/Sell state machine, 4-tranche Sharpe-limit suite & 16-core Numba sweeper
├── compound_and_timing.py      # Compounding/DCA/Monte Carlo, signal half-life & held-vs-not-held counterfactuals
├── visualizations.py           # 11 high-DPI static PNG charts + 7-tab interactive Plotly HTML dashboard
├── requirements.txt            # Python dependencies
├── .env.example                # API key template (copy to .env)
└── reports/
    ├── sharpe_research_dashboard.html
    ├── charts/                 # 11 publication-grade PNG charts
    └── *.csv                   # Tier champions, live BHS board, trade logs, LOO, missed winners & 24,750-run sweep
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
3. **Download market data & run the full research suite:**
   ```bash
   python main.py --refresh-api --fetch-metadata
   ```
4. **Fast subsequent runs (from local Parquet cache in `data/`):**
   ```bash
   python main.py                                           # Default Grand Champion & full suite
   python main.py --sharpe-limit 2.5 --hold-limit 1.9       # Customize live BUY / HOLD Sharpe limits
   python main.py --capital 25000 --monthly-dca 1000        # Custom compounding & DCA simulation
   python main.py --run-sweep                               # Re-run multi-core Numba parallel grid live
   ```

---

*Disclaimer: This repository is for quantitative research and educational purposes only and is not financial advice. Historical backtest performance does not guarantee future results.*
