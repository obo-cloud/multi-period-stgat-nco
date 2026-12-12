"""
Publication-Grade Standalone Visualization Suite for Paper 4
============================================================
Generates standalone, single-panel high-resolution figures (300 DPI)
WITHOUT top titles (captions are placed directly in the LaTeX manuscript):
  1.  fig1_asset_universe_risk_return.png      : 13-Asset Universe Risk-Return (2018-2025)
  2.  fig2_wealth_trajectories_72m.png         : Multi-Period Wealth Trajectories (2020-2025)
  3.  fig3_underwater_drawdowns_72m.png        : Time-Weighted Underwater Drawdowns (2020-2025)
  4.  fig4_funding_ratio_72m.png               : Dynamic Wealth Funding Ratio W_t / W_t*
  5.  fig5_asset_class_allocation_72m.png      : Dynamic Asset-Class Allocation Stacked Area
  6.  fig6_state_controls_72m.png              : Multi-Period State Controls (gamma_t, floor, VIX z)
  7.  fig7_rolling_36m_attainment.png          : 36-Month Rolling Goal Attainment Rate
  8.  fig8_rolling_36m_median_wealth.png       : Median 36-Month Terminal Wealth
  9.  fig9_causal_downside_corr_matrix.png     : Gold Causal 24M Downside Correlation Matrix
  10. fig10_cashflow_scenario_comparison.png   : Cash-Flow Schedule Sensitivity (3 Scenarios)
  11. fig11_regime_subperiod_returns.png       : Macroeconomic Regime Sub-Period Returns
  12. fig12_asset_weights_heatmap_72m.png      : 13-Asset Monthly Portfolio Allocation Heatmap
  13. fig13_terminal_rebalance_snapshot.png    : Terminal Decision Rebalance Weights (2025-12-31)
  14. fig14_component_ablation_wealth.png      : Modular Component Ablation Terminal Wealth
  15. fig15_multiseed_robustness_wealth.png    : Five-Seed Neural Initialization Robustness
  16. fig16_bootstrap_return_spread.png        : Moving-Block Bootstrap Ann. Return Spread
  17. fig17_bootstrap_sharpe_spread.png        : Moving-Block Bootstrap Sharpe Ratio Spread
"""

import re
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
LAKE_DIR = BASE_DIR / "data_lake"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

STRATEGY_COLORS = {
    "Multi-Period ST-GAT-NCO (Proposed)": "#0B4F6C",
    "Myopic ST-GAT-NCO": "#20A39E",
    "60/40 Balanced (SPY/IEF)": "#D95F02",
    "HRP": "#7570B3",
    "MVO Min-Variance": "#E7298A",
    "Equal-Weight (1/N)": "#666666",
}

ASSET_CLASS_COLORS = {
    "Equities": "#1F78B4",
    "Fixed_Income": "#33A02C",
    "Real_Assets": "#FF7F00",
    "Currency_Cash": "#008080",
    "Alternative_Crypto": "#6A3D9A",
}

ASSET_CLASS_LABELS = {
    "Equities": "Equities",
    "Fixed_Income": "Fixed Income",
    "Real_Assets": "Real Assets & Commodities",
    "Currency_Cash": "Currency & Cash Proxy",
    "Alternative_Crypto": "Alternative (Crypto)",
}

TICKER_ORDER = [
    "SPY", "QQQ", "EEM", "IEF", "TLT", "HYG", "LQD",
    "GLD", "DBC", "VNQ", "UUP", "SHV", "BTC-USD",
]


def clean_old_figures():
    for f in FIGURES_DIR.glob("*.png"):
        f.unlink()


def plot_asset_universe():
    summary = pd.read_parquet(LAKE_DIR / "gold" / "asset_summary_2018_2025.parquet")
    meta = pd.read_parquet(LAKE_DIR / "_catalog" / "asset_metadata.parquet")
    df = summary.merge(meta[["ticker", "asset_class"]], on="ticker", how="left")

    fig, ax = plt.subplots(figsize=(8.8, 4.8))

    for ac, group in df.groupby("asset_class"):
        ax.scatter(
            group["ann_vol_pct"],
            group["cagr_pct"],
            s=95,
            color=ASSET_CLASS_COLORS.get(ac, "#333333"),
            label=ASSET_CLASS_LABELS.get(ac, ac),
            edgecolors="white",
            linewidth=0.9,
            zorder=4,
        )

    offsets = {
        "SHV": (8, 3),
        "UUP": (-34, 3),
        "IEF": (8, -5),
        "HYG": (6, 7),
        "LQD": (8, -4),
        "GLD": (-32, 6),
        "TLT": (8, -4),
        "SPY": (8, -4),
        "DBC": (-32, 6),
        "EEM": (-32, -9),
        "VNQ": (8, 3),
        "QQQ": (8, 4),
        "BTC-USD": (-52, -9),
    }

    for _, row in df.iterrows():
        tk = row["ticker"]
        dx, dy = offsets.get(tk, (6, 4))
        ax.annotate(
            tk,
            (row["ann_vol_pct"], row["cagr_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="normal",
            color="#222222",
            zorder=5,
        )

    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle=":")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 15, 20, 40, 70])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlim(0.45, 90)
    ax.set_ylim(-5.0, 29.0)
    ax.set_xlabel("Annualized Volatility (%, Log Scale)")
    ax.set_ylabel("Compound Annual Growth Rate / CAGR (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_asset_universe_risk_return.png", dpi=300)
    plt.close(fig)


def plot_wealth_trajectories():
    df = pd.read_csv(RESULTS_DIR / "wealth_trajectories_72m.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))

    for strat, color in STRATEGY_COLORS.items():
        if strat in df.columns:
            lw = 2.4 if "Proposed" in strat else (1.7 if "Myopic ST-GAT-NCO" in strat else 1.3)
            ls = "-" if ("Proposed" in strat or "Myopic ST-GAT-NCO" in strat or "60/40" in strat) else "-."
            ax.plot(df.index, df[strat] / 1000.0, label=strat, color=color, linewidth=lw, linestyle=ls)

    if "Target Path (8% p.a.)" in df.columns:
        ax.plot(df.index, df["Target Path (8% p.a.)"] / 1000.0, label="Target Path (8% p.a.)", color="#1B9E77", linewidth=1.6, linestyle=":")
    if "Contributed Capital" in df.columns:
        ax.fill_between(df.index, 0, df["Contributed Capital"] / 1000.0, color="#CCCCCC", alpha=0.35, label="Cumulative Contributed Capital")

    ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-05-01"), color="#FDE0DD", alpha=0.45)
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), color="#FEE8C8", alpha=0.40)

    ax.set_ylabel("Portfolio Wealth ($ Thousands)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_wealth_trajectories_72m.png", dpi=300)
    plt.close(fig)


def plot_underwater_drawdowns():
    ret_df = pd.read_csv(RESULTS_DIR / "strategy_net_returns_72m.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.2))

    for strat, color in STRATEGY_COLORS.items():
        if strat in ret_df.columns:
            cum = (1.0 + ret_df[strat]).cumprod()
            dd = (cum / cum.cummax() - 1.0) * 100.0
            lw = 2.2 if "Proposed" in strat else 1.3
            ax.plot(ret_df.index, dd, label=strat, color=color, linewidth=lw)

    ax.set_ylabel("Underwater Drawdown (%)")
    ax.set_xlabel("Date")
    ax.set_ylim(-24.5, 1.5)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_underwater_drawdowns_72m.png", dpi=300)
    plt.close(fig)


def plot_funding_ratio():
    wealth_df = pd.read_csv(RESULTS_DIR / "wealth_trajectories_72m.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.2))

    for strat, color in STRATEGY_COLORS.items():
        if strat in wealth_df.columns and "Target Path (8% p.a.)" in wealth_df.columns:
            fr = wealth_df[strat] / wealth_df["Target Path (8% p.a.)"]
            lw = 2.2 if "Proposed" in strat else 1.3
            ax.plot(wealth_df.index, fr, label=strat, color=color, linewidth=lw)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Target Threshold (1.0x)")
    ax.set_ylabel("Wealth Funding Ratio ($W_t / W_t^*$)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_funding_ratio_72m.png", dpi=300)
    plt.close(fig)


def plot_asset_class_allocation():
    w_df = pd.read_csv(RESULTS_DIR / "weights_mp_stgat_72m.csv", parse_dates=["date"]).set_index("date")
    groups = pd.DataFrame({
        "Equities (SPY, QQQ, EEM)": w_df[["SPY", "QQQ", "EEM"]].sum(axis=1) * 100.0,
        "Fixed Income (IEF, TLT, HYG, LQD)": w_df[["IEF", "TLT", "HYG", "LQD"]].sum(axis=1) * 100.0,
        "Real Assets (GLD, DBC, VNQ)": w_df[["GLD", "DBC", "VNQ"]].sum(axis=1) * 100.0,
        "Cash & USD (UUP, SHV)": w_df[["UUP", "SHV"]].sum(axis=1) * 100.0,
        "Crypto (BTC-USD)": w_df["BTC-USD"] * 100.0,
    }, index=w_df.index)

    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    colors = ["#1F78B4", "#33A02C", "#FF7F00", "#A6CEE3", "#6A3D9A"]
    ax.stackplot(groups.index, groups.T.values, labels=groups.columns, colors=colors, alpha=0.90)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Portfolio Allocation (%)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_asset_class_allocation_72m.png", dpi=300)
    plt.close(fig)


def plot_state_controls():
    diag_df = pd.read_csv(RESULTS_DIR / "diagnostics_mp_stgat_72m.csv", parse_dates=["date"]).set_index("date")
    fig, ax = plt.subplots(figsize=(9.2, 4.0))

    l1, = ax.plot(diag_df.index, diag_df["gamma_t"], color="#0B4F6C", linewidth=2.0, label=r"Growth Tilt $\gamma_t$")
    l2, = ax.plot(diag_df.index, diag_df["cash_floor"], color="#D95F02", linewidth=1.7, linestyle="--", label=r"Terminal/Crisis Cash Floor $w_{\min,\mathrm{SHV}}(t)$")
    ax.set_ylabel("Control Parameter Value [0, 1]")
    ax.set_xlabel("Date")
    ax.set_ylim(-0.04, 0.96)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax2 = ax.twinx()
    l3, = ax2.plot(diag_df.index, diag_df["vix_z"], color="#C0392B", linewidth=1.1, linestyle=":", alpha=0.85, label=r"Causal VIX $z$-Score (Right)")
    ax2.axhline(1.5, color="#C0392B", linewidth=0.7, linestyle="-.", alpha=0.45)
    ax2.set_ylabel(r"Causal VIX $z$-Score")
    ax2.set_ylim(-2.2, 3.6)
    ax2.grid(False)

    lines = [l1, l2, l3]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_state_controls_72m.png", dpi=300)
    plt.close(fig)


def plot_rolling_attainment():
    df = pd.read_csv(RESULTS_DIR / "rolling_36m_attainment_summary.csv")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))

    colors = [STRATEGY_COLORS.get(s, "#555555") for s in df["Strategy"]]
    bars = ax.barh(df["Strategy"], df["Goal Attainment Prob (%)"], color=colors, alpha=0.92)
    ax.set_xlabel("Goal Attainment Probability (%)")
    ax.set_xlim(0, 62)
    for i, b in enumerate(bars):
        w = b.get_width()
        n_win = int(df["Windows"].iloc[i])
        count = int(round(w / 100.0 * n_win))
        ax.text(
            w + 0.9,
            b.get_y() + b.get_height() / 2.0,
            f"{w:.1f}% ({count}/{n_win})",
            va="center",
            fontsize=9,
            fontweight="normal",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig7_rolling_36m_attainment.png", dpi=300)
    plt.close(fig)


def plot_rolling_median_wealth():
    df = pd.read_csv(RESULTS_DIR / "rolling_36m_attainment_summary.csv")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))

    colors = [STRATEGY_COLORS.get(s, "#555555") for s in df["Strategy"]]
    bars = ax.barh(df["Strategy"], df["Median Terminal Wealth ($)"] / 1000.0, color=colors, alpha=0.92)
    ax.set_xlabel("Median 36-Month Terminal Wealth ($ Thousands)")
    ax.set_xlim(0, 42.0)
    for i, b in enumerate(bars):
        w = b.get_width()
        val = float(df["Median Terminal Wealth ($)"].iloc[i])
        ax.text(
            w + 0.45,
            b.get_y() + b.get_height() / 2.0,
            f"${val:,.0f}",
            va="center",
            fontsize=9,
            fontweight="normal",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig8_rolling_36m_median_wealth.png", dpi=300)
    plt.close(fig)


def plot_causal_downside_corr_matrix():
    edges = pd.read_parquet(LAKE_DIR / "gold" / "rolling_graph_edges")
    edges["date_str"] = pd.to_datetime(edges["decision_date"]).dt.strftime("%Y-%m-%d")
    sub = edges[edges["date_str"] == "2025-12-31"]
    idx_map = {tk: i for i, tk in enumerate(TICKER_ORDER)}
    mat = np.eye(len(TICKER_ORDER), dtype=float)
    for r in sub.itertuples(index=False):
        i, j = idx_map.get(r.src_ticker), idx_map.get(r.dst_ticker)
        if i is not None and j is not None:
            mat[i, j] = float(r.downside_corr_24m)

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(mat, cmap="RdBu", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(TICKER_ORDER)))
    ax.set_yticks(range(len(TICKER_ORDER)))
    ax.set_xticklabels(TICKER_ORDER, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(TICKER_ORDER, fontsize=8.5)
    ax.grid(False)

    for i in range(len(TICKER_ORDER)):
        for j in range(len(TICKER_ORDER)):
            val = mat[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.6, color=txt_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("24-Month Downside Correlation", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig9_causal_downside_corr_matrix.png", dpi=300)
    plt.close(fig)


def plot_cashflow_scenario_comparison():
    perf_df = pd.read_csv(RESULTS_DIR / "performance_summary_72m.csv").copy()
    perf_df["Scenario"] = "Moderate_DCA_72M"
    sens_df = pd.read_csv(RESULTS_DIR / "scenario_sensitivity_summary.csv").copy()
    all_df = pd.concat([perf_df, sens_df], ignore_index=True)

    scen_order = [
        ("Moderate_DCA_72M", "Moderate DCA\n($10k + $500/mo)"),
        ("Lump_Sum_50k_72M", "Lump-Sum\n($50k, $0/mo)"),
        ("StepUp_5pct_DCA_72M", "Step-Up 5% DCA\n($5k + $500/mo↑)"),
    ]
    strats = [
        "Equal-Weight (1/N)",
        "60/40 Balanced (SPY/IEF)",
        "MVO Min-Variance",
        "HRP",
        "Myopic ST-GAT-NCO",
        "Multi-Period ST-GAT-NCO (Proposed)",
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(scen_order))
    width = 0.13

    for idx, strat in enumerate(strats):
        vals = []
        for skey, _ in scen_order:
            match = all_df[(all_df["Scenario"] == skey) & (all_df["Strategy"] == strat)]
            vals.append(float(match["Terminal Wealth ($)"].iloc[0]) / 1000.0)
        offset = (idx - (len(strats) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=strat, color=STRATEGY_COLORS[strat], alpha=0.92)
        if "Proposed" in strat:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"${v:.1f}k", ha="center", va="bottom", fontsize=7.8, color="#0B4F6C")

    ax.set_xticks(x)
    lbls = ax.set_xticklabels([lbl for _, lbl in scen_order], fontsize=9.2)
    for lbl in lbls:
        lbl.set_parse_math(False)
    ax.set_ylabel("Terminal Portfolio Wealth ($ Thousands)")
    ax.set_ylim(0, 112)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig10_cashflow_scenario_comparison.png", dpi=300)
    plt.close(fig)


def plot_regime_subperiod_returns():
    df = pd.read_csv(RESULTS_DIR / "regime_subperiod_performance.csv")
    regimes = [
        ("2020 COVID-19 Crash & Recovery", "2020 COVID-19\nShock & Recovery (12M)"),
        ("2022 Monetary Tightening", "2022 Monetary\nTightening (12M)"),
        ("2023-2025 Disinflation & Rally", "2023-2025 Disinflation\n& Rally (36M)"),
    ]
    strats = [
        "Equal-Weight (1/N)",
        "60/40 Balanced (SPY/IEF)",
        "MVO Min-Variance",
        "HRP",
        "Myopic ST-GAT-NCO",
        "Multi-Period ST-GAT-NCO (Proposed)",
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(regimes))
    width = 0.13

    for idx, strat in enumerate(strats):
        vals = []
        for rkey, _ in regimes:
            match = df[(df["Regime"] == rkey) & (df["Strategy"] == strat)]
            vals.append(float(match["Cumulative Return (%)"].iloc[0]))
        offset = (idx - (len(strats) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=strat, color=STRATEGY_COLORS[strat], alpha=0.92)
        if "Proposed" in strat:
            for b, v in zip(bars, vals):
                va = "bottom" if v >= 0 else "top"
                dy = 2.0 if v >= 0 else -2.2
                ax.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=7.6, color="#0B4F6C")

    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=9.2)
    ax.set_ylabel("Sub-Period Cumulative Net Return (%)")
    ax.set_ylim(-27, 78)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig11_regime_subperiod_returns.png", dpi=300)
    plt.close(fig)


def plot_asset_weights_heatmap():
    w_df = pd.read_csv(RESULTS_DIR / "weights_mp_stgat_72m.csv")
    z = w_df[TICKER_ORDER].values.T * 100.0
    dates = pd.to_datetime(w_df["date"])

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    im = ax.imshow(z, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=25.0, interpolation="nearest")
    ax.set_yticks(range(len(TICKER_ORDER)))
    ax.set_yticklabels(TICKER_ORDER, fontsize=8.8)

    year_starts = [0, 12, 24, 36, 48, 60]
    year_labels = [str(dates.iloc[i].year) for i in year_starts]
    ax.set_xticks(year_starts)
    ax.set_xticklabels(year_labels, fontsize=9.5)
    ax.set_xlabel("Decision Date (Monthly Rebalance Epochs, 2020-2025)")
    ax.set_ylabel("Investable Asset")
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.set_label("Portfolio Weight (%)", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig12_asset_weights_heatmap_72m.png", dpi=300)
    plt.close(fig)


def plot_terminal_rebalance_snapshot():
    w_df = pd.read_csv(RESULTS_DIR / "weights_mp_stgat_72m.csv")
    meta = pd.read_parquet(LAKE_DIR / "_catalog" / "asset_metadata.parquet").set_index("ticker")
    row = w_df[w_df["date"] == "2025-12-31"].iloc[0]

    vals = [float(row[tk]) * 100.0 for tk in TICKER_ORDER]
    colors = [ASSET_CLASS_COLORS.get(meta.loc[tk, "asset_class"], "#333333") for tk in TICKER_ORDER]

    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    bars = ax.bar(TICKER_ORDER, vals, color=colors, alpha=0.92, edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.55, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2)

    handles = [plt.Rectangle((0, 0), 1, 1, color=ASSET_CLASS_COLORS[k], alpha=0.92) for k in ASSET_CLASS_LABELS]
    ax.legend(handles, list(ASSET_CLASS_LABELS.values()), loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)
    ax.set_ylabel("Target Weight (%)")
    ax.set_xlabel("Investable Asset (Terminal Rebalance: 2025-12-31)")
    ax.set_ylim(0, 29.5)
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig13_terminal_rebalance_snapshot.png", dpi=300)
    plt.close(fig)


def plot_component_ablation():
    df = pd.read_csv(RESULTS_DIR / "component_ablation_72m.csv").iloc[::-1]
    colors = []
    for var in df["Variant"]:
        if var.startswith("Full"):
            colors.append("#0B4F6C")
        elif "ST-GAT" in var:
            colors.append("#E7298A")
        else:
            colors.append("#20A39E")

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    bars = ax.barh(df["Variant"], df["Terminal Wealth ($)"] / 1000.0, color=colors, alpha=0.92)
    ax.set_xlim(64.0, 77.5)
    ax.set_xlabel("Terminal Portfolio Wealth ($ Thousands)")
    for b, (_, row) in zip(bars, df.iterrows()):
        w = b.get_width()
        ax.text(
            w - 0.35,
            b.get_y() + b.get_height() / 2.0,
            f"${row['Terminal Wealth ($)']:,.0f} ({row['IRR (% p.a.)']:.2f}% IRR)",
            va="center",
            ha="right",
            fontsize=8.3,
            color="white",
        )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig14_component_ablation_wealth.png", dpi=300)
    plt.close(fig)


def plot_multiseed_robustness():
    df = pd.read_csv(RESULTS_DIR / "multi_seed_robustness_72m.csv")
    seeds = df[~df["Seed"].isin(["Mean", "Std"])].copy()
    mean_val = float(df[df["Seed"] == "Mean"]["Terminal Wealth ($)"].iloc[0]) / 1000.0

    perf_df = pd.read_csv(RESULTS_DIR / "performance_summary_72m.csv")
    myopic_val = float(perf_df[perf_df["Strategy"] == "Myopic ST-GAT-NCO"]["Terminal Wealth ($)"].iloc[0]) / 1000.0

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    labels = [f"Seed {s}" for s in seeds["Seed"]]
    vals = seeds["Terminal Wealth ($)"].values / 1000.0
    bars = ax.bar(labels, vals, color="#0B4F6C", alpha=0.90, width=0.52, label="Seed Terminal Wealth ($k)")
    ax.axhline(mean_val, color="#1B9E77", linestyle="--", linewidth=1.8, label=f"5-Seed Mean (${mean_val*1000:,.2f})")
    ax.axhline(myopic_val, color="#D95F02", linestyle=":", linewidth=1.8, label=f"Myopic ST-GAT-NCO (${myopic_val*1000:,.2f})")

    for b, (_, row) in zip(bars, seeds.iterrows()):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h + 0.55,
            f"${row['Terminal Wealth ($)']:,.0f}\nSharpe {row['Sharpe Ratio']:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2),
            zorder=6,
        )

    ax.set_ylim(62.0, 81.5)
    ax.set_ylabel("Terminal Portfolio Wealth ($ Thousands)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig15_multiseed_robustness_wealth.png", dpi=300)
    plt.close(fig)


def _parse_ci(ci_str: str) -> tuple[float, float]:
    m = re.search(r"\[([-\d.]+),\s*([-\d.]+)\]", str(ci_str))
    if not m:
        return 0.0, 0.0
    return float(m.group(1)), float(m.group(2))


def plot_bootstrap_forest_panels():
    df = pd.read_csv(RESULTS_DIR / "statistical_significance_tests.csv").iloc[::-1].reset_index(drop=True)

    # 16: Annualized Return Spread
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    y = np.arange(len(df))
    pts = df["Ann Ret Diff (% p.a.)"].values
    los, his = zip(*[_parse_ci(s) for s in df["Ret Diff 95% CI"]])
    xerr = np.array([pts - np.array(los), np.array(his) - pts])
    colors = ["#1B9E77" if p <= 0.05 else "#0B4F6C" for p in df["p-val (Ret > 0)"]]

    for i in range(len(df)):
        ax.errorbar(
            pts[i], y[i], xerr=[[xerr[0, i]], [xerr[1, i]]],
            fmt="o", color=colors[i], ecolor="#444444", elinewidth=1.6, capsize=4, markersize=7,
        )
        ax.text(
            pts[i], y[i] + 0.19, f"p = {df['p-val (Ret > 0)'].iloc[i]:.3f}",
            ha="center", va="bottom", fontsize=8.3, color=colors[i],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0),
        )

    ax.axvline(0.0, color="#C0392B", linestyle="--", linewidth=1.3)
    ax.set_yticks(y)
    ax.set_yticklabels(df["Benchmark"], fontsize=9.0)
    ax.set_ylim(-0.6, len(df) - 0.35)
    ax.set_xlabel("Annualized Return Spread vs. Benchmark (% p.a., 95% CI)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig16_bootstrap_return_spread.png", dpi=300)
    plt.close(fig)

    # 17: Sharpe Ratio Spread
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    pts_s = df["Sharpe Diff"].values
    los_s, his_s = zip(*[_parse_ci(s) for s in df["Sharpe Diff 95% CI"]])
    xerr_s = np.array([pts_s - np.array(los_s), np.array(his_s) - pts_s])
    colors_s = ["#1B9E77" if p <= 0.05 else "#0B4F6C" for p in df["p-val (Sharpe > 0)"]]

    for i in range(len(df)):
        ax.errorbar(
            pts_s[i], y[i], xerr=[[xerr_s[0, i]], [xerr_s[1, i]]],
            fmt="o", color=colors_s[i], ecolor="#444444", elinewidth=1.6, capsize=4, markersize=7,
        )
        ax.text(
            pts_s[i], y[i] + 0.19, f"p = {df['p-val (Sharpe > 0)'].iloc[i]:.3f}",
            ha="center", va="bottom", fontsize=8.3, color=colors_s[i],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0),
        )

    ax.axvline(0.0, color="#C0392B", linestyle="--", linewidth=1.3)
    ax.set_yticks(y)
    ax.set_yticklabels(df["Benchmark"], fontsize=9.0)
    ax.set_ylim(-0.6, len(df) - 0.35)
    ax.set_xlabel("Sharpe Ratio Spread vs. Benchmark (95% CI)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig17_bootstrap_sharpe_spread.png", dpi=300)
    plt.close(fig)


def main():
    clean_old_figures()
    plot_asset_universe()
    plot_wealth_trajectories()
    plot_underwater_drawdowns()
    plot_funding_ratio()
    plot_asset_class_allocation()
    plot_state_controls()
    plot_rolling_attainment()
    plot_rolling_median_wealth()
    plot_causal_downside_corr_matrix()
    plot_cashflow_scenario_comparison()
    plot_regime_subperiod_returns()
    plot_asset_weights_heatmap()
    plot_terminal_rebalance_snapshot()
    plot_component_ablation()
    plot_multiseed_robustness()
    plot_bootstrap_forest_panels()
    print(f"[SUCCESS] All 17 standalone untitled figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
