# Algorithmic Trading and Market Stress in Indian Equity Markets

**Tanishq Budholia — NMIMS University Mumbai**

An empirical study examining how algorithmic trading amplifies (or dampens) market stress during crisis events in Indian equity markets. Uses a **Difference-in-Differences (DiD)** framework with two-way fixed effects across eight major market events (2016–2024).

---

## Research Overview

This project investigates whether high-frequency/algorithmic trading activity exacerbates market instability during stress periods. The analysis covers **~75 NSE-listed stocks** across **8 crisis events**:

| Event | Date | Category |
|-------|------|----------|
| Demonetization | Nov 2016 | Domestic Policy |
| IL&FS Crisis | Sep 2018 | Systemic Liquidity |
| Balakot Airstrikes | Feb 2019 | Geopolitical |
| COVID-19 Crash | Mar 2020 | Systemic Liquidity |
| Yes Bank Collapse | Mar 2020 | Systemic Liquidity |
| Russia-Ukraine Invasion | Feb 2022 | Geopolitical |
| Israel-Hamas Escalation | Oct 2023 | Geopolitical |
| Election Results Crash | Jun 2024 | Domestic Policy |

## Hypotheses Tested

| # | Hypothesis | Outcome Variable | Method |
|---|-----------|-----------------|--------|
| H1 | Algos amplify intraday volatility | Parkinson (1980) estimator | DiD |
| H2 | Market-makers withdraw during stress | Corwin & Schultz (2012) spread | DiD |
| H3 | Algos withdraw order book liquidity | Volume-based OTR proxy | DiD |
| H4 | Momentum cascades from trend-following | Rolling return autocorrelation | DiD |
| H5 | Algos deepen tail risk | Rolling VaR (95%) | DiD |

## Project Structure

```
alg/
├── Module 1/                    # Data Collection
│   ├── Module1data.py           # Downloads OHLCV from yfinance for 75 NSE stocks
│   ├── Module1syn.py            # Synthetic data generator (for testing)
│   └── data/                    # Raw event-window panels (parquet)
│
├── Module 2/                    # Feature Engineering
│   ├── module2_features.py      # Computes all diagnostic variables
│   └── data/                    # Enriched panels with features
│
├── Module 3/                    # Regression Analysis
│   ├── module3_regression.py    # DiD panel regressions (PanelOLS)
│   └── results/                 # Regression outputs, CSV tables
│
├── Module 4/                    # Visualization
│   ├── module4_visualization.py # Publication-quality figures
│   └── figures/                 # PNG + PDF outputs
│
├── .gitignore
└── README.md
```

## Methodology

### Empirical Strategy

$$Y_{it} = \alpha_i + \gamma_t + \beta_1(\text{Post}_t \times \text{AlgoIntensity}_i) + \varepsilon_{it}$$

- **α_i**: Stock fixed effects (absorbs firm-level heterogeneity)
- **γ_t**: Time fixed effects (absorbs common macro shocks)
- **β_1**: The DiD estimator — the causal effect of interest
- Standard errors clustered at the stock level

### Key Features Engineered

- **Parkinson Volatility**: Intraday range-based estimator (high-low)
- **Corwin-Schultz Spread**: Bid-ask spread from two-day high-low ranges
- **OTR Proxy**: Relative volume as algorithmic activity proxy
- **Return Autocorrelation**: Rolling AR(1) for momentum detection
- **VaR/CVaR**: Rolling tail-risk measures (95th percentile)

### Treatment Assignment

Stocks classified as high/low algorithmic intensity using **pre-event** median split of average trading volume (avoids endogeneity from using post-event data).

## How to Run

### Prerequisites

```bash
pip install yfinance pandas numpy statsmodels linearmodels scipy matplotlib seaborn pyarrow
```

### Pipeline Execution

Run modules in order:

```bash
# Step 1: Download market data (requires internet)
python "Module 1/Module1data.py"

# Step 2: Engineer features
python "Module 2/module2_features.py"

# Step 3: Run DiD regressions
python "Module 3/module3_regression.py"

# Step 4: Generate figures
python "Module 4/module4_visualization.py"
```

> **Note**: Module 1 uses `yfinance` for data and requires internet access. The synthetic data generator (`Module1syn.py`) can be used for testing without network access.

## Dependencies

- Python 3.8+
- `yfinance` — market data
- `pandas`, `numpy` — data manipulation
- `statsmodels` — statistical models
- `linearmodels` — panel data estimation (PanelOLS with FE)
- `scipy` — statistical tests
- `matplotlib`, `seaborn` — visualization
- `pyarrow` — parquet I/O

## License

This project is part of academic research at NMIMS University Mumbai.

## Author

**Tanishq Budholia**
NMIMS University, Mumbai
