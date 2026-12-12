# Data Dictionary: Multi-Period ST-GAT-NCO Global Multi-Asset Universe

This dataset provides curated historical daily adjusted close prices, daily returns, and monthly simple returns across **13 liquid global instruments** plus **2 macroeconomic regime benchmarks** strictly scoped from **January 2018 through December 2025 (96 calendar months)**, alongside a reproducible Bronze–Silver–Gold **Medallion Apache Parquet Data Lakehouse** (`../data_lake/`).

## Temporal Coverage
- **Total Sample:** January 2018 – December 2025 (`96` months; `2018-01-01` to `2025-12-31`)
- **Warm-Up Window (No Out-of-Sample Decisions):** January 2018 – December 2019 (`24` months)
- **Walk-Forward Out-of-Sample Horizon:** January 2020 – December 2025 (`72` months)

## Asset Taxonomy & Institutional Weight Bounds

| Ticker | Asset Class | Instrument / Proxy | Exposure Cap | Role in Portfolio |
| :--- | :--- | :--- | :---: | :--- |
| **SPY** | Equities | SPDR S&P 500 ETF Trust | 25% | Core US large-cap growth engine |
| **QQQ** | Equities | Invesco QQQ Trust (Nasdaq-100) | 25% | Secular technology growth factor |
| **EEM** | Equities | iShares MSCI Emerging Markets ETF | 25% | Emerging markets equity diversifier |
| **IEF** | Fixed Income | iShares 7–10 Year Treasury Bond ETF | 25% | Intermediate sovereign duration hedge |
| **TLT** | Fixed Income | iShares 20+ Year Treasury Bond ETF | 25% | Long-duration sovereign hedge |
| **HYG** | Fixed Income | iShares iBoxx High Yield Corporate Bond ETF | 25% | Credit carry & cyclical spread exposure |
| **LQD** | Fixed Income | iShares iBoxx Investment Grade Corporate Bond ETF | 25% | Investment-grade credit buffer |
| **GLD** | Real Assets | SPDR Gold Shares ETF | 25% | Inflation & geopolitical crisis hedge |
| **DBC** | Real Assets | Invesco DB Commodity Index Tracking Fund | 25% | Broad commodity inflation buffer |
| **VNQ** | Real Assets | Vanguard Real Estate ETF (US REITs) | 25% | Listed real estate yield & inflation hedge |
| **UUP** | Currency & Cash | Invesco DB US Dollar Index Bullish Fund | 25% | US dollar liquidity squeeze hedge |
| **SHV** | Currency & Cash | iShares Short Treasury Bond ETF | 25% | Risk-free cash proxy & terminal/crisis floor |
| **BTC-USD** | Alternative (Crypto) | Bitcoin Spot Price (USD) | 10% | Capped decentralized convex diversifier |

## Macroeconomic Benchmarks
- **`^VIX`**: CBOE Volatility Index used to compute strictly causal rolling 12-month VIX $z$-scores (`54` Normal, `23` Low-Vol, `19` Stress months).
- **`^IRX`**: 13-Week US Treasury Bill annualized yield converted to monthly decimal risk-free rates ($r_{f,t}$, sample mean `2.5018% p.a.`).

## Accounting & Point-in-Time Conventions
1. **Non-Self-Financing Wealth Dynamics:** Pre-rebalance capital equals $W_t^{\mathrm{pre}} = W_t + C_t$, taxed by linear institutional friction $\mathrm{Fee}_t = \kappa \sum_i |W_t^{\mathrm{pre}} w_{t,i} - W_t w_{t,i}^{\mathrm{drifted}}|$ with $\kappa = 10~\text{bps}$.
2. **Strictly Non-Anticipative Queries:** Every training snapshot and 24-month rolling downside correlation graph in `data_lake/gold/` enforces `date < decision_date` via `LakehouseReader`.
