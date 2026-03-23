# End-to-End Transformer-MVO Pipeline
### Companion code for "From Hype to Reality: Building a Hybrid Transformer-MVO Pipeline"

---

## Repository Structure

```
.
├── README.md                   # This file
│
├── pipeline_v3.py              # MAIN: Full walk-forward backtest pipeline
│                               #   - 25-asset universe, 2015–2026
│                               #   - Transformer alpha model (PyTorch)
│                               #   - scipy SLSQP mean-variance optimiser
│                               #   - Five-way strategy comparison
│                               #   - Outputs: equity_curve.png, drawdown_chart.png,
│                               #              bar_chart_final.png, results4.json
│
├── verify_and_charts.py        # Extended analytics and chart generation
│                               #   - Sub-period regime breakdown
│                               #   - Spread calibration time-series
│                               #   - Weights by asset class
│                               #   - Outputs: subperiod_chart_final.png,
│                               #              spread_timeseries.png, weights_by_class.png
│
├── analytics2.py               # Statistical tests
│                               #   - Memmel (2003) corrected Jobson-Korkie test
│                               #   - Bootstrap confidence intervals (5,000 resamples)
│                               #   - Risk-free rate fetch (^IRX)
│
├── check_universe.py           # Universe data availability check
│                               #   - Verifies all 25 tickers have data from 2015
│
├── architecture.mmd            # Mermaid source for the pipeline architecture diagram
│
└── charts/                     # All output charts (PNG)
    ├── architecture.png
    ├── equity_curve.png
    ├── drawdown_chart.png
    ├── bar_chart_final.png
    ├── subperiod_chart_final.png
    ├── spread_timeseries.png
    └── weights_by_class.png
```

---

## Quickstart

### Requirements

```bash
pip install yfinance torch scipy numpy pandas matplotlib seaborn
```

### Run the full backtest

```bash
python pipeline_v3.py
```

This will:
1. Download 25-asset price data from yfinance (2015–2026)
2. Train the Transformer on 2015–2019 data
3. Run a walk-forward backtest from January 2020 with monthly rebalancing
4. Retrain the model semi-annually during the OOS period
5. Output all charts and a `results4.json` file with full results

### Generate extended analytics and charts

```bash
python verify_and_charts.py
```

This reads `results4.json` and produces the sub-period, spread calibration, and weights charts.

---

## Universe (25 Assets)

| Asset Class | Tickers |
| :--- | :--- |
| US Equity | SPY, QQQ, IWM, IWD |
| International Equity | EFA, EEM, EWJ, EWZ |
| US Sectors | XLK, XLF, XLE, XLV, XLI, XLU |
| Fixed Income | TLT, IEF, HYG, LQD, TIP |
| Real Assets / Commodities | GLD, SLV, USO, DBA |
| REITs | VNQ |
| Crypto | BTC-USD |

---

## Key Results (OOS: Jan 2020 – Feb 2026)

| Strategy | CAGR | Sharpe (rf=2.75%) | Max Drawdown |
| :--- | :---: | :---: | :---: |
| MVO — Momentum | 16.81% | 0.95 | -29.27% |
| MVO — Transformer | 16.34% | 0.83 | -32.66% |
| SPY Buy-and-Hold | 14.69% | 0.70 | -33.72% |
| Equal-Weight | 12.76% | **1.04** | -16.46% |
| MVO — Flat | 2.30% | -0.09 | -16.35% |

---

## Notes

- All data is fetched via `yfinance`. No paid API keys are required.
- The Transformer is a 2-layer, 64-dimensional encoder trained with MSE loss. A ranking loss would likely improve calibration.
- The SLSQP solver recorded 0 failures across all 95 monthly rebalances.
- No figures were fabricated or manually adjusted. All results are direct outputs of the backtest engine.

---

## Citation

If you use this code, please cite the accompanying blog post:

> "From Hype to Reality: Building a Hybrid Transformer-MVO Pipeline"  
> Jonathan Kinlay, jonathankinlay.com, 2026
