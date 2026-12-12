"""
Local Financial Data Lakehouse Builder (Medallion Architecture)
=============================================================
Transforms raw multi-asset & macroeconomic market CSVs into a partitioned
Apache Parquet Data Lake strictly scoped to 2018-01-01 through 2025-12-31.

Layers:
  - _catalog/ : Asset taxonomy, table manifest, and automated quality/causality audit
  - bronze/   : Immutable raw ingestion (Hive-partitioned by year=YYYY)
  - silver/   : Cleaned, calendar-aligned, zero-NaN panels (partitioned by asset_class/year)
  - gold/     : Causal ML-ready feature store (multi-frequency ST-GAT features + rolling graphs)
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
RAW_DATA_DIR = BASE_DIR / "data"
LAKE_DIR = BASE_DIR / "data_lake"

START_DATE = "2018-01-01"
END_DATE = "2025-12-31"
LOOKBACK_MONTHS = 24

ASSET_CATALOG = [
    {"ticker": "SPY", "name": "S&P 500 US Large Cap", "asset_class": "Equities", "role": "Core Growth", "risk_tier": "High", "max_weight": 0.25},
    {"ticker": "QQQ", "name": "Nasdaq 100 Tech", "asset_class": "Equities", "role": "Secular Growth", "risk_tier": "High", "max_weight": 0.25},
    {"ticker": "EEM", "name": "MSCI Emerging Markets", "asset_class": "Equities", "role": "Global Growth", "risk_tier": "High", "max_weight": 0.25},
    {"ticker": "IEF", "name": "7-10 Year US Treasury", "asset_class": "Fixed_Income", "role": "Duration Hedge", "risk_tier": "Low", "max_weight": 0.25},
    {"ticker": "TLT", "name": "20+ Year US Treasury", "asset_class": "Fixed_Income", "role": "Long Duration Hedge", "risk_tier": "Moderate", "max_weight": 0.25},
    {"ticker": "HYG", "name": "High Yield Corporate Bond", "asset_class": "Fixed_Income", "role": "Credit Carry", "risk_tier": "Moderate", "max_weight": 0.25},
    {"ticker": "LQD", "name": "Investment Grade Corporate Bond", "asset_class": "Fixed_Income", "role": "Core Credit", "risk_tier": "Low", "max_weight": 0.25},
    {"ticker": "GLD", "name": "SPDR Gold Shares", "asset_class": "Real_Assets", "role": "Inflation & Crisis Hedge", "risk_tier": "Moderate", "max_weight": 0.25},
    {"ticker": "DBC", "name": "Invesco DB Commodity Index", "asset_class": "Real_Assets", "role": "Inflation Hedge", "risk_tier": "Moderate", "max_weight": 0.25},
    {"ticker": "VNQ", "name": "Vanguard Real Estate (REITs)", "asset_class": "Real_Assets", "role": "Real Yield", "risk_tier": "High", "max_weight": 0.25},
    {"ticker": "UUP", "name": "Invesco DB US Dollar Bullish", "asset_class": "Currency_Cash", "role": "USD Flight-to-Safety", "risk_tier": "Low", "max_weight": 0.25},
    {"ticker": "SHV", "name": "iShares Short Treasury (Cash Proxy)", "asset_class": "Currency_Cash", "role": "Capital Preservation", "risk_tier": "Ultra_Low", "max_weight": 0.25},
    {"ticker": "BTC-USD", "name": "Bitcoin (Crypto Asset)", "asset_class": "Alternative_Crypto", "role": "Convex Alpha", "risk_tier": "Extreme", "max_weight": 0.10},
]

MACRO_CATALOG = [
    {"ticker": "^VIX", "name": "CBOE Volatility Index", "asset_class": "Macro_Indicator", "role": "Implied Volatility Regime", "risk_tier": "Benchmark", "max_weight": 0.0},
    {"ticker": "^IRX", "name": "13-Week US Treasury Bill Yield", "asset_class": "Macro_Indicator", "role": "Risk-Free Rate Proxy", "risk_tier": "Benchmark", "max_weight": 0.0},
]


def write_parquet_single(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="snappy")


def write_parquet_partitioned(df: pd.DataFrame, root_dir: Path, partition_cols: list[str]) -> None:
    if root_dir.exists():
        for p in sorted(root_dir.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
    root_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_to_dataset(
        table,
        root_path=str(root_dir),
        partition_cols=partition_cols,
        compression="snappy",
    )


def load_raw_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily_prices = pd.read_csv(RAW_DATA_DIR / "multiasset_daily_prices.csv", index_col=0, parse_dates=True)
    daily_returns = pd.read_csv(RAW_DATA_DIR / "multiasset_daily_returns.csv", index_col=0, parse_dates=True)
    monthly_returns = pd.read_csv(RAW_DATA_DIR / "multiasset_monthly_returns.csv", index_col=0, parse_dates=True)
    macro_levels = pd.read_csv(RAW_DATA_DIR / "macro_monthly_levels.csv", index_col=0, parse_dates=True)
    macro_returns = pd.read_csv(RAW_DATA_DIR / "macro_monthly_returns.csv", index_col=0, parse_dates=True)

    # Strictly scope to 2018-01-01 .. 2025-12-31
    daily_prices = daily_prices.loc[START_DATE:END_DATE].copy()
    daily_returns = daily_returns.loc[START_DATE:END_DATE].copy()
    monthly_returns = monthly_returns.loc[START_DATE:END_DATE].copy()
    macro_levels = macro_levels.loc[START_DATE:END_DATE].copy()
    macro_returns = macro_returns.loc[START_DATE:END_DATE].copy()

    return daily_prices, daily_returns, monthly_returns, macro_levels, macro_returns


def build_catalog(lake_dir: Path) -> pd.DataFrame:
    meta_df = pd.DataFrame(ASSET_CATALOG + MACRO_CATALOG)
    write_parquet_single(meta_df, lake_dir / "_catalog" / "asset_metadata.parquet")
    return meta_df


def build_bronze(
    lake_dir: Path,
    daily_prices: pd.DataFrame,
    daily_returns: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    macro_levels: pd.DataFrame,
    macro_returns: pd.DataFrame,
) -> dict:
    # 1. Daily market raw (long format, partitioned by year)
    dp_long = (
        daily_prices.reset_index()
        .rename(columns={"index": "date"})
        .melt(id_vars=["date"], var_name="ticker", value_name="adj_close")
    )
    dr_long = (
        daily_returns.reset_index()
        .rename(columns={"index": "date"})
        .melt(id_vars=["date"], var_name="ticker", value_name="daily_return")
    )
    bronze_daily = dp_long.merge(dr_long, on=["date", "ticker"], how="inner")
    bronze_daily["date"] = pd.to_datetime(bronze_daily["date"]).dt.strftime("%Y-%m-%d")
    bronze_daily["year"] = bronze_daily["date"].str.slice(0, 4).astype(int)
    bronze_daily = bronze_daily.sort_values(["date", "ticker"]).reset_index(drop=True)
    write_parquet_partitioned(bronze_daily, lake_dir / "bronze" / "market_daily_raw", ["year"])

    # 2. Monthly asset returns raw (long format, partitioned by year)
    mr_long = (
        monthly_returns.reset_index()
        .rename(columns={"index": "date"})
        .melt(id_vars=["date"], var_name="ticker", value_name="monthly_return")
    )
    mr_long["date"] = pd.to_datetime(mr_long["date"]).dt.strftime("%Y-%m-%d")
    mr_long["year"] = mr_long["date"].str.slice(0, 4).astype(int)
    mr_long = mr_long.sort_values(["date", "ticker"]).reset_index(drop=True)
    write_parquet_partitioned(mr_long, lake_dir / "bronze" / "market_monthly_raw", ["year"])

    # 3. Macro monthly raw
    bronze_macro = pd.DataFrame({
        "date": macro_levels.index.strftime("%Y-%m-%d"),
        "vix_level": macro_levels["^VIX"].values,
        "irx_yield_pct": macro_levels["^IRX"].values,
        "vix_pct_change": macro_returns["^VIX"].values,
        "irx_pct_change": macro_returns["^IRX"].values,
    })
    write_parquet_single(bronze_macro, lake_dir / "bronze" / "macro_monthly_raw" / "macro_monthly_raw.parquet")

    return {
        "bronze_market_daily_rows": int(len(bronze_daily)),
        "bronze_market_monthly_rows": int(len(mr_long)),
        "bronze_macro_monthly_rows": int(len(bronze_macro)),
    }


def build_silver(
    lake_dir: Path,
    meta_df: pd.DataFrame,
    daily_prices: pd.DataFrame,
    daily_returns: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    macro_levels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    asset_tickers = [a["ticker"] for a in ASSET_CATALOG]
    meta_map = meta_df.set_index("ticker").to_dict(orient="index")

    # 1. Silver Asset Daily Panel (only 13 investable assets, partitioned by asset_class and year)
    dp_assets = daily_prices[asset_tickers].copy()
    dr_assets = daily_returns[asset_tickers].copy()

    dp_long = (
        dp_assets.reset_index()
        .rename(columns={"index": "date"})
        .melt(id_vars=["date"], var_name="ticker", value_name="adj_close")
    )
    dr_long = (
        dr_assets.reset_index()
        .rename(columns={"index": "date"})
        .melt(id_vars=["date"], var_name="ticker", value_name="daily_return")
    )
    silver_daily = dp_long.merge(dr_long, on=["date", "ticker"], how="inner")
    silver_daily["date"] = pd.to_datetime(silver_daily["date"]).dt.strftime("%Y-%m-%d")
    silver_daily["year"] = silver_daily["date"].str.slice(0, 4).astype(int)
    silver_daily["month"] = silver_daily["date"].str.slice(0, 7)
    silver_daily["asset_class"] = silver_daily["ticker"].map(lambda t: meta_map[t]["asset_class"])
    silver_daily["risk_tier"] = silver_daily["ticker"].map(lambda t: meta_map[t]["risk_tier"])
    silver_daily = silver_daily.sort_values(["date", "ticker"]).reset_index(drop=True)
    write_parquet_partitioned(
        silver_daily,
        lake_dir / "silver" / "asset_daily_panel",
        ["asset_class", "year"],
    )

    # 2. Silver Asset Monthly Panel (wide curated + long partitioned)
    silver_monthly_wide = monthly_returns[asset_tickers].copy()
    silver_monthly_wide_out = silver_monthly_wide.reset_index().rename(columns={"index": "date"})
    silver_monthly_wide_out["date"] = pd.to_datetime(silver_monthly_wide_out["date"]).dt.strftime("%Y-%m-%d")
    write_parquet_single(
        silver_monthly_wide_out,
        lake_dir / "silver" / "asset_monthly_panel" / "asset_monthly_returns_wide.parquet",
    )

    silver_monthly_long = (
        silver_monthly_wide_out.melt(id_vars=["date"], var_name="ticker", value_name="monthly_return")
    )
    silver_monthly_long["year"] = silver_monthly_long["date"].str.slice(0, 4).astype(int)
    silver_monthly_long["asset_class"] = silver_monthly_long["ticker"].map(lambda t: meta_map[t]["asset_class"])
    silver_monthly_long = silver_monthly_long.sort_values(["date", "ticker"]).reset_index(drop=True)
    write_parquet_single(
        silver_monthly_long,
        lake_dir / "silver" / "asset_monthly_panel" / "asset_monthly_returns_long.parquet",
    )

    # 3. Silver Macro Monthly Regime (causal VIX z-score & monthly RF decimal)
    vix = macro_levels["^VIX"].copy()
    irx = macro_levels["^IRX"].copy()  # annualized % yield
    rf_monthly = (1.0 + (irx / 100.0)) ** (1.0 / 12.0) - 1.0

    # Causal rolling 12m VIX z-score (expanding min_periods=3 early on)
    vix_mean = vix.rolling(window=12, min_periods=3).mean()
    vix_std = vix.rolling(window=12, min_periods=3).std().replace(0.0, np.nan).fillna(1.0)
    vix_z = ((vix - vix_mean) / vix_std).fillna(0.0)

    regime_label = np.where(vix >= 25.0, "Stress", np.where(vix <= 15.0, "Low_Vol", "Normal"))

    silver_macro = pd.DataFrame({
        "date": macro_levels.index.strftime("%Y-%m-%d"),
        "year": macro_levels.index.year,
        "vix_level": vix.values,
        "vix_causal_zscore": vix_z.values,
        "irx_annual_pct": irx.values,
        "rf_monthly_decimal": rf_monthly.values,
        "macro_regime": regime_label,
    })
    write_parquet_single(
        silver_macro,
        lake_dir / "silver" / "macro_monthly_regime" / "macro_monthly_regime.parquet",
    )

    stats = {
        "silver_asset_daily_rows": int(len(silver_daily)),
        "silver_asset_monthly_wide_shape": [int(silver_monthly_wide.shape[0]), int(silver_monthly_wide.shape[1])],
        "silver_macro_monthly_rows": int(len(silver_macro)),
    }
    return silver_daily, silver_monthly_wide, silver_macro, stats


def safe_correlation_matrix(arr: np.ndarray) -> np.ndarray:
    """Compute correlation matrix safely when a column has zero variance (e.g., all-zero downside)."""
    stds = np.std(arr, axis=0, ddof=1)
    n = arr.shape[1]
    corr = np.eye(n, dtype=np.float64)
    valid = stds > 1e-12
    if np.sum(valid) >= 2:
        sub_corr = np.corrcoef(arr[:, valid], rowvar=False)
        sub_corr = np.nan_to_num(sub_corr, nan=0.0)
        idx = np.where(valid)[0]
        for a_i, gi in enumerate(idx):
            for a_j, gj in enumerate(idx):
                corr[gi, gj] = sub_corr[a_i, a_j]
    np.fill_diagonal(corr, 1.0)
    return corr


def build_gold(
    lake_dir: Path,
    silver_daily: pd.DataFrame,
    silver_monthly_wide: pd.DataFrame,
    silver_macro: pd.DataFrame,
) -> dict:
    asset_tickers = list(silver_monthly_wide.columns)
    monthly_dates = silver_monthly_wide.index

    # 1. Intra-month realized metrics derived from Silver Daily Panel (multi-frequency integration)
    daily_agg = (
        silver_daily.groupby(["month", "ticker"])["daily_return"]
        .agg(
            daily_realized_vol_ann=lambda s: float(np.std(s, ddof=0) * np.sqrt(252)),
            daily_downside_vol_ann=lambda s: float(np.std(np.minimum(s, 0.0), ddof=0) * np.sqrt(252)),
            intra_month_max_dd=lambda s: float(
                ((1.0 + s).cumprod() / (1.0 + s).cumprod().cummax() - 1.0).min()
            ),
        )
        .reset_index()
    )

    # 2. Gold ST-GAT Node Features (per month t across all 96 months 2018-01 .. 2025-12)
    # Note: Features at row `date = t` summarize market state observed AT the close of month t.
    # For non-anticipative rebalance entering month k, the model only queries dates <= k-1.
    rets = silver_monthly_wide.values  # (96, 13)
    T, N = rets.shape
    market_mean = rets.mean(axis=1, keepdims=True)

    feature_rows = []
    macro_map = silver_macro.set_index("date").to_dict(orient="index")

    for t in range(T):
        dt_str = monthly_dates[t].strftime("%Y-%m-%d")
        month_key = dt_str[:7]
        w_start = max(0, t - 2)
        w3 = rets[w_start : t + 1, :]
        w6_start = max(0, t - 5)
        w6 = rets[w6_start : t + 1, :]

        vol_3m = np.std(w3, axis=0) if w3.shape[0] > 1 else np.full(N, 0.01)
        down_3m = np.std(np.minimum(w3, 0.0), axis=0) if w3.shape[0] > 1 else np.full(N, 0.01)
        mom_3m = np.prod(1.0 + w3, axis=0) - 1.0
        mom_6m = np.prod(1.0 + w6, axis=0) - 1.0
        rel_strength = rets[t, :] - market_mean[t, 0]
        vix_z = float(macro_map[dt_str]["vix_causal_zscore"])
        rf_m = float(macro_map[dt_str]["rf_monthly_decimal"])

        for idx, ticker in enumerate(asset_tickers):
            feature_rows.append({
                "date": dt_str,
                "month": month_key,
                "year": int(dt_str[:4]),
                "ticker": ticker,
                "ret_1m": float(rets[t, idx]),
                "vol_3m": float(vol_3m[idx]),
                "downside_vol_3m": float(down_3m[idx]),
                "mom_3m": float(mom_3m[idx]),
                "mom_6m": float(mom_6m[idx]),
                "rel_strength_1m": float(rel_strength[idx]),
                "vix_causal_zscore": vix_z,
                "rf_monthly": rf_m,
            })

    gold_features = pd.DataFrame(feature_rows)
    gold_features = gold_features.merge(daily_agg, on=["month", "ticker"], how="left")
    gold_features = gold_features.drop(columns=["month"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    write_parquet_partitioned(
        gold_features,
        lake_dir / "gold" / "stgat_node_features",
        ["year"],
    )

    # 3. Gold Causal Rolling Graph Edges (72 walk-forward decision points: 2020-01 .. 2025-12)
    # At decision month `decision_date = t` (for investing during month t),
    # correlations and downside co-movements use strictly [t - LOOKBACK_MONTHS, t - 1].
    edge_rows = []
    for t in range(LOOKBACK_MONTHS, T):
        decision_dt = monthly_dates[t].strftime("%Y-%m-%d")
        decision_yr = int(decision_dt[:4])
        hist_window = rets[t - LOOKBACK_MONTHS : t, :]  # (24, 13) strictly causal (< t)
        corr_mat = safe_correlation_matrix(hist_window)
        down_hist = np.minimum(hist_window, 0.0)
        down_corr = safe_correlation_matrix(down_hist)

        for i in range(N):
            for j in range(N):
                edge_rows.append({
                    "decision_date": decision_dt,
                    "year": decision_yr,
                    "src_ticker": asset_tickers[i],
                    "dst_ticker": asset_tickers[j],
                    "pearson_corr_24m": float(corr_mat[i, j]),
                    "downside_corr_24m": float(down_corr[i, j]),
                    "is_connected_030": bool(abs(corr_mat[i, j]) >= 0.30 or i == j),
                })

    gold_edges = pd.DataFrame(edge_rows)
    write_parquet_partitioned(
        gold_edges,
        lake_dir / "gold" / "rolling_graph_edges",
        ["year"],
    )

    # 4. Gold 2018-2025 Asset Summary Table
    rf_avg_ann = float(silver_macro["rf_monthly_decimal"].mean() * 12)
    rf_avg_m = float(silver_macro["rf_monthly_decimal"].mean())
    summary_rows = []
    for ticker in asset_tickers:
        s = silver_monthly_wide[ticker]
        cum_ret = float((1.0 + s).prod() - 1.0)
        cagr = float(((1.0 + s).prod() ** (1.0 / (len(s) / 12.0)) - 1.0) * 100.0)
        ann_mean = float(s.mean() * 12.0 * 100.0)
        ann_vol = float(s.std() * np.sqrt(12.0) * 100.0)
        down_vol = float(np.sqrt(12.0) * np.std(np.minimum(s - rf_avg_m, 0.0)) * 100.0)
        sharpe = float(((s.mean() - rf_avg_m) * 12.0 * 100.0) / ann_vol) if ann_vol > 0 else 0.0
        summary_rows.append({
            "ticker": ticker,
            "months": int(len(s)),
            "cagr_pct": cagr,
            "ann_mean_return_pct": ann_mean,
            "ann_vol_pct": ann_vol,
            "downside_vol_pct": down_vol,
            "excess_sharpe": sharpe,
            "total_return_pct": cum_ret * 100.0,
            "min_month_pct": float(s.min() * 100.0),
            "max_month_pct": float(s.max() * 100.0),
        })

    gold_summary = pd.DataFrame(summary_rows)
    write_parquet_single(gold_summary, lake_dir / "gold" / "asset_summary_2018_2025.parquet")

    return {
        "gold_node_features_rows": int(len(gold_features)),
        "gold_rolling_graph_edges_rows": int(len(gold_edges)),
        "walk_forward_decision_months": int(T - LOOKBACK_MONTHS),
        "gold_summary_assets": int(len(gold_summary)),
        "avg_annualized_rf_pct": round(rf_avg_ann * 100.0, 4),
    }


def write_catalog_and_audit(
    lake_dir: Path,
    bronze_stats: dict,
    silver_stats: dict,
    gold_stats: dict,
    silver_daily: pd.DataFrame,
    silver_monthly_wide: pd.DataFrame,
) -> dict:
    # Quality & Temporal Integrity Checks
    daily_min = silver_daily["date"].min()
    daily_max = silver_daily["date"].max()
    monthly_min = silver_monthly_wide.index.min().strftime("%Y-%m-%d")
    monthly_max = silver_monthly_wide.index.max().strftime("%Y-%m-%d")

    parquet_files = list(lake_dir.rglob("*.parquet"))
    total_bytes = sum(f.stat().st_size for f in parquet_files)

    audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {"start_date": START_DATE, "end_date": END_DATE, "years": list(range(2018, 2026))},
        "quality_checks": {
            "daily_date_bounds": [daily_min, daily_max],
            "monthly_date_bounds": [monthly_min, monthly_max],
            "daily_null_count": int(silver_daily.isna().sum().sum()),
            "monthly_null_count": int(silver_monthly_wide.isna().sum().sum()),
            "daily_duplicate_keys": int(silver_daily.duplicated(subset=["date", "ticker"]).sum()),
            "monthly_rows_exact_96": bool(len(silver_monthly_wide) == 96),
            "within_2018_2025_only": bool(daily_min >= START_DATE and daily_max <= END_DATE and monthly_max <= END_DATE),
            "walk_forward_oos_months": int(gold_stats["walk_forward_decision_months"]),
        },
        "storage_footprint": {
            "parquet_file_count": len(parquet_files),
            "total_size_kb": round(total_bytes / 1024.0, 2),
            "compression": "snappy",
        },
    }

    manifest = {
        "lakehouse_name": "paper4_multiasset_lakehouse",
        "architecture": "Medallion (Bronze -> Silver -> Gold)",
        "engine": f"Apache Parquet (pyarrow {pa.__version__})",
        "date_scope": "2018-01-01 to 2025-12-31 (96 months)",
        "layers": {
            "bronze": bronze_stats,
            "silver": silver_stats,
            "gold": gold_stats,
        },
    }

    catalog_dir = lake_dir / "_catalog"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    with open(catalog_dir / "catalog_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(catalog_dir / "lakehouse_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    return {"manifest": manifest, "audit": audit_report}


def main():
    print("[INFO] Building Paper 4 Local Financial Data Lakehouse (2018-2025)...")
    LAKE_DIR.mkdir(parents=True, exist_ok=True)

    daily_prices, daily_returns, monthly_returns, macro_levels, macro_returns = load_raw_sources()
    meta_df = build_catalog(LAKE_DIR)
    bronze_stats = build_bronze(LAKE_DIR, daily_prices, daily_returns, monthly_returns, macro_levels, macro_returns)
    silver_daily, silver_monthly_wide, silver_macro, silver_stats = build_silver(
        LAKE_DIR, meta_df, daily_prices, daily_returns, monthly_returns, macro_levels
    )
    gold_stats = build_gold(LAKE_DIR, silver_daily, silver_monthly_wide, silver_macro)
    report = write_catalog_and_audit(
        LAKE_DIR, bronze_stats, silver_stats, gold_stats, silver_daily, silver_monthly_wide
    )

    print("[SUCCESS] Medallion Data Lakehouse built at:", LAKE_DIR)
    print(json.dumps(report["audit"]["quality_checks"], indent=2))
    print(json.dumps(report["audit"]["storage_footprint"], indent=2))


if __name__ == "__main__":
    main()
