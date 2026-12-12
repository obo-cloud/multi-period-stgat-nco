"""
Multi-Seed Robustness, Modular Ablation, and Bootstrap Statistical Audit
========================================================================
Provides formal quantitative rigor per academic-research-journal evaluation:
  1. Multi-seed neural initialization robustness (5 seeds: 42, 101, 202, 303, 404)
  2. Component-level ablation isolating Inflow Anchor, Shortfall Control, Glidepath,
     and ST-GAT spatio-temporal signals (plus Myopic ST-GAT-NCO baseline)
  3. Stationary moving block bootstrap (B=1000, block=6 months) for excess return &
     Sharpe ratio differences with 95% confidence intervals and p-values, plus exact
     counts paired with percentages.
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize")

from goal_environment import AccumulationConfig, MultiPeriodWealthEnvironment, compute_accumulation_metrics
from lakehouse_reader import LakehouseReader
from multi_period_optimizer import (
    allocate_multi_period_stgat,
    compute_angular_distance,
    train_and_infer_stgat,
)
from stgat_model import STGATModel


CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
LOOKBACK_MONTHS = 24
SEQ_LEN = 12


def run_signals_for_seed(seed: int, reader: LakehouseReader, monthly_df: pd.DataFrame, macro_df: pd.DataFrame, tickers: list[str]) -> list[dict]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    dates = monthly_df.index
    rets_all = monthly_df.values
    model = STGATModel(in_features=7, temporal_dim=32, spatial_dim=32, embedding_dim=16, num_heads=4)

    signals = []
    for t in range(LOOKBACK_MONTHS, len(dates)):
        dt_str = dates[t].strftime("%Y-%m-%d")
        hist_window = rets_all[t - LOOKBACK_MONTHS : t, :]
        feat_tensor, _ = reader.query_stgat_features_as_of(dt_str, seq_len=SEQ_LEN, tickers=tickers)
        corr_mat = reader.query_graph_adjacency(dt_str, tickers=tickers, use_downside=False)

        feat_norm = feat_tensor.copy()
        for f_idx in range(feat_norm.shape[1]):
            ch = feat_norm[:, f_idx, :]
            mu_c = float(np.mean(ch))
            sd_c = max(float(np.std(ch)), 1e-5)
            feat_norm[:, f_idx, :] = np.clip((ch - mu_c) / sd_c, -4.0, 4.0)

        emb, pred_ret, pred_down, attn = train_and_infer_stgat(
            model, feat_norm, corr_mat, hist_window, epochs=20, lr=0.008
        )
        dist_mat = compute_angular_distance(emb)
        prev_dt = dates[t - 1]
        signals.append({
            "date": dates[t],
            "date_str": dt_str,
            "hist_window": hist_window,
            "dist_mat": dist_mat,
            "pred_ret": pred_ret,
            "pred_down": pred_down,
            "rf_monthly": float(macro_df.loc[prev_dt, "rf_monthly_decimal"]),
            "vix_z": float(macro_df.loc[prev_dt, "vix_causal_zscore"]),
            "vix_level": float(macro_df.loc[prev_dt, "vix_level"]),
            "realized_returns": rets_all[t, :],
        })
    return signals


def simulate_variant(
    signals: list[dict],
    tickers: list[str],
    cfg: AccumulationConfig,
    use_glidepath: bool = True,
    use_shortfall: bool = True,
    use_inflow_anchor: bool = True,
    use_gat_signals: bool = True,
) -> tuple[dict, pd.Series, int]:
    env = MultiPeriodWealthEnvironment(cfg)
    T_sim = len(signals)
    N = len(tickers)
    btc_idx = tickers.index("BTC-USD")
    shv_idx = tickers.index("SHV")

    targets = env.build_target_trajectory(T_sim)
    contribs = env.build_contributed_capital_path(T_sim)

    wealth_path = np.zeros(T_sim + 1, dtype=np.float64)
    wealth_path[0] = cfg.initial_wealth
    net_rets = np.zeros(T_sim, dtype=np.float64)
    turnovers = np.zeros(T_sim, dtype=np.float64)
    fees = np.zeros(T_sim, dtype=np.float64)
    inflows = np.zeros(T_sim, dtype=np.float64)
    rf_list = np.zeros(T_sim, dtype=np.float64)

    w_drifted = np.ones(N, dtype=np.float64) / N
    has_started = False

    for s_idx, sig in enumerate(signals):
        c_t = env.get_inflow(s_idx)
        inflows[s_idx] = c_t
        rf_list[s_idx] = sig["rf_monthly"]
        wealth_pre = wealth_path[s_idx] + c_t
        w_post_inflow = w_drifted * (wealth_path[s_idx] / max(wealth_pre, 1e-9)) if has_started else None
        tau_rem = float(T_sim - s_idx) / float(T_sim)
        funding_ratio = float(wealth_pre / max(targets[s_idx] + c_t, 1e-9))

        w_target, _ = allocate_multi_period_stgat(
            hist_returns=sig["hist_window"],
            dist_matrix=sig["dist_mat"],
            pred_ret_gat=sig["pred_ret"],
            pred_down_gat=sig["pred_down"],
            rf_monthly=sig["rf_monthly"],
            vix_z=sig["vix_z"],
            vix_level=sig["vix_level"],
            tau_rem=tau_rem,
            funding_ratio=funding_ratio,
            w_post_inflow=w_post_inflow,
            target_annual_return=cfg.target_annual_return,
            btc_idx=btc_idx,
            shv_idx=shv_idx,
            use_glidepath=use_glidepath,
            use_shortfall=use_shortfall,
            use_inflow_anchor=use_inflow_anchor,
            use_gat_signals=use_gat_signals,
        )

        if not has_started:
            first_fee = env.tc_rate * wealth_pre
            invested_cap = wealth_pre - first_fee
            gross_r = float(np.dot(w_target, sig["realized_returns"]))
            wealth_path[s_idx + 1] = invested_cap * (1.0 + gross_r)
            net_rets[s_idx] = wealth_path[s_idx + 1] / wealth_pre - 1.0
            fees[s_idx] = first_fee
            turnovers[s_idx] = 0.0
            asset_g = w_target * (1.0 + sig["realized_returns"])
            w_drifted = asset_g / np.sum(asset_g)
            has_started = True
        else:
            step_res = env.step(wealth_path[s_idx], w_drifted, w_target, sig["realized_returns"], s_idx)
            wealth_path[s_idx + 1] = step_res["wealth_next"]
            net_rets[s_idx] = step_res["net_return"]
            fees[s_idx] = step_res["fee_dollars"]
            turnovers[s_idx] = step_res["one_way_turnover"]
            w_drifted = step_res["w_next_drifted"]

    dates_idx = pd.DatetimeIndex([s["date"] for s in signals])
    ret_series = pd.Series(net_rets, index=dates_idx)
    rf_series = pd.Series(rf_list, index=dates_idx)
    metrics = compute_accumulation_metrics(
        ret_series, wealth_path, targets, contribs, inflows, turnovers, fees, rf_series
    )
    months_above = int(np.sum(wealth_path[1:] >= targets[1:]))
    return metrics, ret_series, months_above


def moving_block_bootstrap(r_prop: np.ndarray, r_bench: np.ndarray, rf: np.ndarray, block_len: int = 6, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    T = len(r_prop)
    diff_m = r_prop - r_bench
    obs_ann_diff = float(np.mean(diff_m) * 12.0 * 100.0)

    def sr(r):
        ex = r - rf
        s = np.std(ex, ddof=1)
        return float(np.mean(ex) / s * np.sqrt(12.0)) if s > 1e-12 else 0.0

    obs_sr_diff = sr(r_prop) - sr(r_bench)

    # Moving block bootstrap indices
    n_blocks = int(np.ceil(T / block_len))
    max_start = T - block_len
    boot_ann_diffs = np.zeros(n_boot)
    boot_sr_diffs = np.zeros(n_boot)

    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + block_len) for st in starts])[:T]
        rp_b = r_prop[idx]
        rb_b = r_bench[idx]
        rf_b = rf[idx]
        boot_ann_diffs[b] = float(np.mean(rp_b - rb_b) * 12.0 * 100.0)
        ex_p = rp_b - rf_b
        ex_b = rb_b - rf_b
        sr_p = float(np.mean(ex_p) / max(np.std(ex_p, ddof=1), 1e-12) * np.sqrt(12.0))
        sr_b = float(np.mean(ex_b) / max(np.std(ex_b, ddof=1), 1e-12) * np.sqrt(12.0))
        boot_sr_diffs[b] = sr_p - sr_b

    # Paired bootstrap confidence intervals and one-sided p-value P(diff <= 0)
    ci_ret_lo, ci_ret_hi = np.percentile(boot_ann_diffs, [2.5, 97.5])
    ci_sr_lo, ci_sr_hi = np.percentile(boot_sr_diffs, [2.5, 97.5])
    p_ret = float(np.mean(boot_ann_diffs <= 0.0))
    p_sr = float(np.mean(boot_sr_diffs <= 0.0))

    return {
        "Ann Ret Diff (% p.a.)": round(obs_ann_diff, 2),
        "Ret Diff 95% CI": f"[{ci_ret_lo:.2f}, {ci_ret_hi:.2f}]",
        "p-val (Ret > 0)": round(p_ret, 3),
        "Sharpe Diff": round(obs_sr_diff, 3),
        "Sharpe Diff 95% CI": f"[{ci_sr_lo:.3f}, {ci_sr_hi:.3f}]",
        "p-val (Sharpe > 0)": round(p_sr, 3),
    }


def main():
    t0 = time.time()
    reader = LakehouseReader()
    tickers = reader.get_asset_catalog(investable_only=True)["ticker"].tolist()
    monthly_df = reader.load_monthly_returns_matrix()[tickers]
    macro_df = reader.load_macro_regime()
    cfg = AccumulationConfig(name="Moderate_DCA_72M", initial_wealth=10_000.0, monthly_inflow=500.0, target_annual_return=0.08, tc_bps=10.0)

    # 1. Multi-Seed Robustness Check
    print("=== [Audit 1] 5-Seed Robustness Check (72 Months, 2020-2025) ===")
    seeds = [42, 101, 202, 303, 404]
    seed_rows = []
    signals_seed42 = None
    for s in seeds:
        sigs = run_signals_for_seed(s, reader, monthly_df, macro_df, tickers)
        if s == 42:
            signals_seed42 = sigs
        m, _, months_above = simulate_variant(sigs, tickers, cfg)
        seed_rows.append({"Seed": str(s), "Months Above Target": f"{months_above}/72", **m})

    seed_df = pd.DataFrame(seed_rows)
    num_cols = ["Terminal Wealth ($)", "IRR (% p.a.)", "TWR CAGR (%)", "Ann. Vol (%)", "Sharpe Ratio", "Sortino Ratio", "Max DD (%)", "Ulcer Index (%)", "Path Attainment (%)", "Avg Turnover (%/mo)", "Total Fees ($)"]
    mean_row = {"Seed": "Mean", "Months Above Target": "-"}
    std_row = {"Seed": "Std", "Months Above Target": "-"}
    for c in num_cols:
        mean_row[c] = round(float(seed_df[c].mean()), 2)
        std_row[c] = round(float(seed_df[c].std(ddof=1)), 2)
    seed_out = pd.concat([seed_df[["Seed", "Months Above Target"] + num_cols], pd.DataFrame([mean_row, std_row])], ignore_index=True)
    seed_out.to_csv(RESULTS_DIR / "multi_seed_robustness_72m.csv", index=False)
    print(seed_out[["Seed", "Terminal Wealth ($)", "IRR (% p.a.)", "TWR CAGR (%)", "Sharpe Ratio", "Max DD (%)", "Path Attainment (%)", "Avg Turnover (%/mo)"]].to_string(index=False))

    # 2. Component Ablation Analysis (Seed 42)
    print("\n=== [Audit 2] Modular Component Ablation (72M Track) ===")
    ablation_specs = [
        ("Full Multi-Period ST-GAT-NCO", dict(use_glidepath=True, use_shortfall=True, use_inflow_anchor=True, use_gat_signals=True)),
        ("w/o Inflow-Aware Anchor", dict(use_glidepath=True, use_shortfall=True, use_inflow_anchor=False, use_gat_signals=True)),
        ("w/o Shortfall & Funding Control", dict(use_glidepath=True, use_shortfall=False, use_inflow_anchor=True, use_gat_signals=True)),
        ("w/o Horizon Glidepath & Cash Floor", dict(use_glidepath=False, use_shortfall=True, use_inflow_anchor=True, use_gat_signals=True)),
        ("w/o ST-GAT Neural Signal (Hist Tree)", dict(use_glidepath=True, use_shortfall=True, use_inflow_anchor=True, use_gat_signals=False)),
    ]
    abl_rows = []
    for label, kwargs in ablation_specs:
        m, _, months_above = simulate_variant(signals_seed42, tickers, cfg, **kwargs)
        abl_rows.append({"Variant": label, "Months >= Target": f"{months_above}/72", **m})
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(RESULTS_DIR / "component_ablation_72m.csv", index=False)
    print(abl_df[["Variant", "Terminal Wealth ($)", "IRR (% p.a.)", "Sharpe Ratio", "Max DD (%)", "Months >= Target", "Avg Turnover (%/mo)", "Total Fees ($)"]].to_string(index=False))

    # 3. Block-Bootstrap Statistical Significance & Exact Rolling Counts
    print("\n=== [Audit 3] Moving Block Bootstrap Significance (B=1000, Block=6m) ===")
    ret_df = pd.read_csv(RESULTS_DIR / "strategy_net_returns_72m.csv", index_col=0, parse_dates=True)
    wealth_df = pd.read_csv(RESULTS_DIR / "wealth_trajectories_72m.csv", index_col=0, parse_dates=True)
    rf_arr = np.array([s["rf_monthly"] for s in signals_seed42])
    r_prop = ret_df["Multi-Period ST-GAT-NCO (Proposed)"].values

    boot_rows = []
    for bench in ["Myopic ST-GAT-NCO", "60/40 Balanced (SPY/IEF)", "Equal-Weight (1/N)", "MVO Min-Variance", "HRP"]:
        res_b = moving_block_bootstrap(r_prop, ret_df[bench].values, rf_arr, block_len=6, n_boot=1000, seed=42)
        m_above = int(np.sum(wealth_df[bench].values >= wealth_df["Target Path (8% p.a.)"].values))
        boot_rows.append({"Benchmark": bench, "Bench Months >= Target": f"{m_above}/72", **res_b})
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(RESULTS_DIR / "statistical_significance_tests.csv", index=False)
    print(boot_df.to_string(index=False))

    # Print exact counts for Paper 4 vs all strategies
    prop_above = int(np.sum(wealth_df["Multi-Period ST-GAT-NCO (Proposed)"].values >= wealth_df["Target Path (8% p.a.)"].values))
    print(f"\nProposed months >= target: {prop_above}/72 ({prop_above/72*100:.1f}%)")
    print(f"Completed statistical & ablation audit in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
