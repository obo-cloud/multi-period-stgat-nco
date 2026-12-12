"""
Data Lakehouse Query & Point-in-Time Reader
===========================================
Provides a fast, zero-lookahead query interface over the Apache Parquet
Medallion Data Lake (2018-2025) using PyArrow Dataset pushdown filters.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
DEFAULT_LAKE_DIR = BASE_DIR / "data_lake"


class LakehouseReader:
    """Query interface for Bronze/Silver/Gold Parquet tables."""

    def __init__(self, lake_dir: Optional[Path] = None):
        self.lake_dir = Path(lake_dir) if lake_dir is not None else DEFAULT_LAKE_DIR
        if not self.lake_dir.exists():
            raise FileNotFoundError(
                f"Data Lake directory not found at {self.lake_dir}. Run build_data_lake.py first."
            )

    def get_asset_catalog(self, investable_only: bool = True) -> pd.DataFrame:
        df = pd.read_parquet(self.lake_dir / "_catalog" / "asset_metadata.parquet")
        if investable_only:
            df = df[df["asset_class"] != "Macro_Indicator"].reset_index(drop=True)
        return df

    def query_daily_prices(
        self,
        start_date: str = "2018-01-01",
        end_date: str = "2025-12-31",
        asset_class: Optional[str] = None,
        tickers: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        dataset = ds.dataset(self.lake_dir / "silver" / "asset_daily_panel", format="parquet", partitioning="hive")
        filt = (ds.field("date") >= start_date) & (ds.field("date") <= end_date)
        if asset_class is not None:
            filt = filt & (ds.field("asset_class") == asset_class)
        if tickers is not None:
            filt = filt & ds.field("ticker").isin(tickers)
        return dataset.to_table(filter=filt).to_pandas().sort_values(["date", "ticker"]).reset_index(drop=True)

    def load_monthly_returns_matrix(self) -> pd.DataFrame:
        df = pd.read_parquet(self.lake_dir / "silver" / "asset_monthly_panel" / "asset_monthly_returns_wide.parquet")
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index()

    def load_macro_regime(self) -> pd.DataFrame:
        df = pd.read_parquet(self.lake_dir / "silver" / "macro_monthly_regime" / "macro_monthly_regime.parquet")
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index()

    def query_stgat_features_as_of(
        self,
        decision_date: str,
        seq_len: int = 12,
        tickers: Optional[list[str]] = None,
        feature_cols: Optional[list[str]] = None,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Point-in-time feature fetch: strictly reads observations with date < decision_date.
        Returns ndarray of shape (N, F, seq_len) aligned to `tickers`.
        """
        if feature_cols is None:
            feature_cols = [
                "ret_1m",
                "vol_3m",
                "downside_vol_3m",
                "mom_3m",
                "rel_strength_1m",
                "daily_realized_vol_ann",
                "vix_causal_zscore",
            ]
        if tickers is None:
            tickers = self.get_asset_catalog(investable_only=True)["ticker"].tolist()

        dataset = ds.dataset(self.lake_dir / "gold" / "stgat_node_features", format="parquet", partitioning="hive")
        filt = ds.field("date") < decision_date
        df = dataset.to_table(filter=filt).to_pandas()
        unique_dates = sorted(df["date"].unique())[-seq_len:]
        if len(unique_dates) < seq_len:
            raise ValueError(f"Insufficient history before {decision_date}: got {len(unique_dates)} < {seq_len}")

        sub = df[df["date"].isin(unique_dates)].copy()
        N, F, L = len(tickers), len(feature_cols), len(unique_dates)
        tensor = np.zeros((N, F, L), dtype=np.float32)

        ticker_to_idx = {t: i for i, t in enumerate(tickers)}
        date_to_idx = {d: j for j, d in enumerate(unique_dates)}

        for _, row in sub.iterrows():
            ti = ticker_to_idx.get(row["ticker"])
            dj = date_to_idx.get(row["date"])
            if ti is not None and dj is not None:
                for fi, col in enumerate(feature_cols):
                    tensor[ti, fi, dj] = float(row[col])

        return tensor, unique_dates

    def query_graph_adjacency(
        self,
        decision_date: str,
        tickers: Optional[list[str]] = None,
        use_downside: bool = False,
    ) -> np.ndarray:
        """Fetch pre-computed causal 24m correlation matrix for `decision_date`."""
        if tickers is None:
            tickers = self.get_asset_catalog(investable_only=True)["ticker"].tolist()
        year_val = int(decision_date[:4])
        dataset = ds.dataset(self.lake_dir / "gold" / "rolling_graph_edges", format="parquet", partitioning="hive")
        filt = (ds.field("year") == year_val) & (ds.field("decision_date") == decision_date)
        df = dataset.to_table(filter=filt).to_pandas()
        val_col = "downside_corr_24m" if use_downside else "pearson_corr_24m"
        mat = df.pivot(index="src_ticker", columns="dst_ticker", values=val_col)
        mat = mat.reindex(index=tickers, columns=tickers).values
        return mat

    def load_asset_summary(self) -> pd.DataFrame:
        return pd.read_parquet(self.lake_dir / "gold" / "asset_summary_2018_2025.parquet")


def main():
    reader = LakehouseReader()
    catalog = reader.get_asset_catalog(investable_only=True)
    monthly = reader.load_monthly_returns_matrix()
    macro = reader.load_macro_regime()
    summary = reader.load_asset_summary()

    print("=== Lakehouse Sanity Check (2018-2025) ===")
    print(f"Investable assets : {len(catalog)} -> {catalog['ticker'].tolist()}")
    print(f"Monthly matrix    : {monthly.shape} ({monthly.index.min().date()} .. {monthly.index.max().date()})")
    print(f"Macro regime rows : {macro.shape} | Regimes: {macro['macro_regime'].value_counts().to_dict()}")

    # Test point-in-time query for first OOS decision month (2020-01-31)
    feat_tensor, hist_dates = reader.query_stgat_features_as_of("2020-01-31", seq_len=12)
    corr_mat = reader.query_graph_adjacency("2020-01-31")
    print(f"Gold ST-GAT tensor (as-of < 2020-01-31): shape={feat_tensor.shape}, last_hist_date={hist_dates[-1]}")
    print(f"Gold Causal Corr Matrix (2020-01-31)   : shape={corr_mat.shape}, diag_mean={np.diag(corr_mat).mean():.2f}")

    # Test pushdown daily query
    eq_2022 = reader.query_daily_prices("2022-01-01", "2022-12-31", asset_class="Equities")
    print(f"Silver Daily Pushdown (Equities 2022)  : {len(eq_2022)} rows")
    print("\n--- Gold 2018-2025 Summary ---")
    print(summary[["ticker", "months", "cagr_pct", "ann_vol_pct", "excess_sharpe", "total_return_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
