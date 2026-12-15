# Multi-Period Portfolio Optimization via Spatio-Temporal Graph Attention Networks for Tactical Wealth Accumulation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Data Lakehouse: Parquet](https://img.shields.io/badge/Lakehouse-Medallion%20Apache%20Parquet-0b7285.svg)](https://parquet.apache.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.19974-b31b1b.svg)](https://arxiv.org/abs/2612.19974)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2612.19974-blue.svg)](https://doi.org/10.48550/arXiv.2612.19974)

> **Foundational Research Project Manifesto**  
> *"Intersecting computer science with complex economic ecosystems. Our work applies quantitative finance and data-driven modeling across traditional banking, capital markets, and decentralized cryptocurrency networks."*

**Author:** Supriadi (`supriadi@coconut.or.id`)  
**Acknowledgements:** The author thanks members of the COCONUT Computer Club for valuable feedback and computational support.

---

## Project Overview & Three-Ecosystem Scope

This repository serves as the **foundational architectural baseline** for an ongoing research initiative bridging **computer science** and **quantitative finance** across three interconnected economic domains:

1. **Traditional Banking, Sovereign Liquidity & Credit Channels:** Short-duration Treasury cash floors (`SHV`), US Dollar funding proxies (`UUP`), sovereign/corporate fixed income (`IEF`, `TLT`, `LQD`, `HYG`), and causal 13-week T-Bill risk-free rates (`^IRX`).
2. **Global Capital Markets:** Developed and emerging equity indices (`SPY`, `QQQ`, `EEM`) paired with real-asset inflation hedges (`GLD`, `DBC`, `VNQ`) and macroeconomic volatility signals (`^VIX`).
3. **Decentralized Cryptocurrency Networks:** Spot digital asset integration (`BTC-USD`) constrained under explicit institutional tail-risk caps (`w_BTC <= 10%`).

Building upon single-period graph allocation ([Myopic ST-GAT-NCO, arXiv:2611.19903](https://arxiv.org/abs/2611.19903)), **Multi-Period ST-GAT-NCO** extends graph neural portfolio construction from myopic, self-financing settings to **non-self-financing wealth accumulation trajectories** governed by periodic cash inflows ($C_t$), remaining horizon fraction ($\tau_t$), wealth funding ratio ($\rho_t$), macroeconomic stress gates, asymmetric shortfall penalties, and inflow-aware rebalancing anchors.

---

## Medallion Financial Data Lakehouse (`data_lake/`)

To eliminate inadvertent lookahead contamination across heterogeneous daily prices and monthly asset/macro series (`2018-01-01` to `2025-12-31`, 96 months), the pipeline persists all features in a local **Medallion Apache Parquet Lakehouse** (`76` Snappy Parquet files, `1,695.16 KB`, `0` missing values, `0` duplicate keys):

- **`_catalog/`**: Static 13-asset + 2-macro taxonomy (`asset_metadata.parquet`), `catalog_manifest.json`, and automated integrity check (`lakehouse_audit.json`).
- **`bronze/`**: Immutable raw daily prices (`43,830` rows), raw monthly asset returns (`1,248` rows), and macro monthly levels (`96` rows), Hive-partitioned by `year=YYYY`.
- **`silver/`**: Calendar-aligned daily panel (`37,986` rows, partitioned by `asset_class/year`), wide (`96 x 13`) monthly return matrix, and causal 12-month VIX regime labels (`54` Normal, `23` Low-Vol, `19` Stress).
- **`gold/`**: Multi-frequency feature store (`stgat_node_features`, `1,248` rows) and strictly causal 24-month rolling correlation graph edges (`rolling_graph_edges`, `12,168` rows) queried via `LakehouseReader` (`date < decision_date`).

---

## Audited Empirical Results (2020–2025 Out-of-Sample, 72 Months)

Evaluated strictly non-anticipatively with `$10,000` initial capital, `$500/month` contributions (`$46,000` total contributed), and `10 bps` linear transaction costs against an `8.0% p.a.` target (`$61,769.23`):

| Strategy | Term. Wealth ($) | Multiple | IRR (% p.a.) | TWR CAGR (%) | Sharpe | Max DD (%) | Turnover (%/mo) | Total Fees ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Equal-Weight (1/N) | 68,999.17 | 1.500x | 11.01 | 11.14 | 0.77 | -19.48 | 1.11 | 101.36 |
| 60/40 Balanced (SPY/IEF) | 65,737.81 | 1.429x | 9.69 | 9.09 | 0.58 | -20.52 | 0.22 | 56.33 |
| MVO Min-Variance | 53,577.10 | 1.165x | 4.14 | 3.46 | 0.30 | -3.26 | 2.42 | 151.25 |
| HRP | 52,000.27 | 1.130x | 3.33 | 2.62 | -0.09 | -0.57 | 0.72 | 70.93 |
| Myopic ST-GAT-NCO | 65,974.35 | 1.434x | 9.79 | 10.89 | 0.69 | -22.40 | 12.62 | 694.00 |
| **Multi-Period ST-GAT-NCO (Proposed)** | **73,001.68** | **1.587x** | **12.55** | **12.06** | **0.83** | **-18.70** | **15.74** | **803.23** |

- **5-Seed Robustness (`42, 101, 202, 303, 404`):** `$73,509.25 ± $1,161.27` terminal wealth, `12.74% ± 0.43%` IRR, `0.87 ± 0.05` Sharpe.
- **37 Overlapping 36-Month Rolling Horizons:** `43.2% (16/37)` goal attainment vs. `18.9% (7/37)` for Myopic ST-GAT-NCO, with `62.4%` lower unconditional expected shortfall (`2.98%` vs. `7.92%`).

---

## Quickstart & Reproduction

```bash
# 0. Clone the repository & install dependencies
git clone https://github.com/obo-cloud/multi-period-stgat-nco.git
cd multi-period-stgat-nco
pip install -r requirements.txt

# 1. Build 2018-2025 Medallion Parquet Data Lakehouse
python src/build_data_lake.py

# 2. Run 72-month walk-forward backtest, cash-flow sensitivity, rolling & regime suites
python src/run_multi_period_backtest.py

# 3. Run 5-seed robustness, component ablation, and moving-block bootstrap tests
python src/run_statistical_ablation.py

# 4. Generate all 17 standalone 300 DPI figures
python src/plot_multi_period_figures.py
```

---

## Repository Structure

```text
multi-period-stgat-nco/
├── data/                                    # Curated multi-asset & macro CSV snapshots (2018–2025)
│   ├── data_dictionary.md                   # Ticker taxonomy, proxy definitions & Lakehouse schema
│   ├── multiasset_daily_prices.csv          # Daily adjusted close prices (2018–2025)
│   ├── multiasset_daily_returns.csv         # Daily return series
│   ├── multiasset_monthly_returns.csv       # Curated monthly return matrix (96 x 13)
│   ├── multiasset_summary_statistics.csv    # Summary risk-return statistics
│   ├── macro_monthly_levels.csv             # ^VIX and ^IRX macro levels
│   └── macro_monthly_returns.csv            # Macro return/yield transformations
├── data_lake/                               # Medallion Apache Parquet Lakehouse (76 files, 1.66 MB)
│   ├── _catalog/                            # Taxonomy, catalog_manifest.json & lakehouse_audit.json
│   ├── bronze/                              # Immutable raw Parquet layers (year=2018..2025)
│   ├── silver/                              # Calendar-aligned panels & causal VIX regimes
│   └── gold/                                # ST-GAT node features & 12,168 causal graph edges
├── figures/                                 # Standalone 300 DPI research plots (fig1–fig17)
├── results/                                 # Audited empirical CSV ledgers (Tables I–XII)
├── src/                                     # Core Python codebase
│   ├── download_data.py                     # Raw Yahoo Finance market data ingestion
│   ├── build_data_lake.py                   # Medallion Parquet Lakehouse ETL & integrity audit
│   ├── lakehouse_reader.py                  # Strictly point-in-time reader (date < decision_date)
│   ├── stgat_model.py                       # Causal 1D-Conv + Multi-Head GAT neural architecture
│   ├── gnn_nco_allocator.py                 # Two-stage Downside Nested Clustered Optimization solver
│   ├── goal_environment.py                  # Non-self-financing wealth dynamics & friction engine
│   ├── multi_period_optimizer.py            # State-dependent Bellman surrogate & inflow anchor
│   ├── run_multi_period_backtest.py         # 72M OOS backtest, cash-flow scenarios, rolling & regimes
│   ├── run_statistical_ablation.py          # 5-seed robustness, ablation & moving-block bootstrap
│   └── plot_multi_period_figures.py         # Standalone 300 DPI publication figure suite
├── .gitignore
├── LICENSE                                  # MIT License
├── README.md
└── requirements.txt                         # Python package dependencies
```

---

## Citation

If you find this code, dataset, or research useful in your work, please cite:

```bibtex
@article{supriadi2026mpstgat,
  author  = {Supriadi},
  title   = {Multi-Period Portfolio Optimization via Spatio-Temporal Graph Attention Networks for Tactical Wealth Accumulation},
  journal = {arXiv preprint arXiv:2612.19974 [q-fin.PM]},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.19974},
  doi     = {10.48550/arXiv.2612.19974}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
