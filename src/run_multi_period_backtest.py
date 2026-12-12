"""
Walk-Forward Multi-Period Portfolio Experiment Runner (2020-2025, 72 Months)
============================================================================
Reads strictly causal features and graph edges from the 2018-2025 Parquet
Data Lakehouse, trains ST-GAT in a non-anticipative walk-forward loop, and
evaluates Multi-Period ST-GAT-NCO against 5 benchmarks across:
  1. Main 72-month Tactical Wealth Accumulation (W0=$10k, C_t=$500/mo, 10 bps tc)
  2. Cash-Flow Sensitivity Scenarios (Lump-Sum & Step-Up DCA)
  3. 37 Overlapping 36-month Rolling Horizons (Empirical Attainment & Shortfall)
  4. Macroeconomic Regime Sub-Period Breakdown (2020 COVID, 2022 Rate Hike, 2023-25)
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize")

from goal_environment import (
    AccumulationConfig,
    MultiPeriodWealthEnvironment,
    compute_accumulation_metrics,
)
from lakehouse_reader import LakehouseReader
from multi_period_optimizer import (
    allocate_equal_weight,
    allocate_hrp,
    allocate_min_variance,
    allocate_multi_period_stgat,
    allocate_myopic_stgat_nco,
    allocate_sixty_forty,
    compute_angular_distance,
    train_and_infer_stgat,
)
from stgat_model import STGATModel


CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK_MONTHS = 24
SEQ_LEN = 12
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def precompute_causal_stgat_signals(
    reader: LakehouseReader,
    monthly_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    tickers: list[str],
) -> list[dict]:
    """
    Runs non-anticipative walk-forward ST-GAT inference across all 72 OOS months (2020-01..2025-12).
    Caches causal embeddings, distance matrices, predicted returns, predicted downside risk,
    and causal historical windows so multi-scenario evaluations run fast and deterministically.
    """
    set_seed(SEED)
    dates = monthly_df.index
    rets_all = monthly_df.values
    T_total = len(dates)

    # Persistent ST-GAT encoder updated incrementally each month (warm-started causally)
    model = STGATModel(in_features=7, temporal_dim=32, spatial_dim=32, embedding_dim=16, num_heads=4)

    signals = []
    for t in range(LOOKBACK_MONTHS, T_total):
        dt_str = dates[t].strftime("%Y-%m-%d")
        hist_window = rets_all[t - LOOKBACK_MONTHS : t, :]  # strictly < t (24 months)

        # Query Gold Data Lakehouse strictly before decision_date
        feat_tensor, _ = reader.query_stgat_features_as_of(dt_str, seq_len=SEQ_LEN, tickers=tickers)
        corr_mat = reader.query_graph_adjacency(dt_str, tickers=tickers, use_downside=False)

        # Standardize feature channels per snapshot (cross-sectional + temporal) safely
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

        # Macro state observed at end of t-1 (strictly causal)
        prev_dt = dates[t - 1]
        rf_m = float(macro_df.loc[prev_dt, "rf_monthly_decimal"])
        vix_z = float(macro_df.loc[prev_dt, "vix_causal_zscore"])
        vix_lvl = float(macro_df.loc[prev_dt, "vix_level"])

        btc_idx = tickers.index("BTC-USD")
        w_mvo = allocate_min_variance(hist_window, btc_idx=btc_idx)
        w_hrp = allocate_hrp(hist_window, btc_idx=btc_idx)
        w_myopic_raw = allocate_myopic_stgat_nco(
            hist_window, dist_mat, None, rf_m, vix_z, btc_idx=btc_idx
        )

        signals.append({
            "t_idx": t,
            "date": dates[t],
            "date_str": dt_str,
            "hist_window": hist_window,
            "dist_mat": dist_mat,
            "pred_ret": pred_ret,
            "pred_down": pred_down,
            "attn_map": attn,
            "rf_monthly": rf_m,
            "vix_z": vix_z,
            "vix_level": vix_lvl,
            "realized_returns": rets_all[t, :],
            "w_mvo": w_mvo,
            "w_hrp": w_hrp,
            "w_myopic_raw": w_myopic_raw,
        })

    return signals


def simulate_strategy(
    strategy_name: str,
    signals: list[dict],
    tickers: list[str],
    cfg: AccumulationConfig,
    save_weights: bool = False,
) -> dict:
    """Simulates a strategy across a list of causal monthly signal snapshots."""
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
    weight_records = []
    diag_records = []

    for s_idx, sig in enumerate(signals):
        c_t = env.get_inflow(s_idx)
        inflows[s_idx] = c_t
        rf_list[s_idx] = sig["rf_monthly"]

        wealth_pre = wealth_path[s_idx] + c_t
        if has_started:
            w_post_inflow = w_drifted * (wealth_path[s_idx] / max(wealth_pre, 1e-9))
        else:
            w_post_inflow = None

        tau_rem = float(T_sim - s_idx) / float(T_sim)
        funding_ratio = float(wealth_pre / max(targets[s_idx] + c_t, 1e-9))

        diag = {}
        if strategy_name == "Equal-Weight (1/N)":
            w_target = allocate_equal_weight(N)
        elif strategy_name == "60/40 Balanced (SPY/IEF)":
            w_target = allocate_sixty_forty(tickers)
        elif strategy_name == "MVO Min-Variance":
            w_target = sig["w_mvo"]
        elif strategy_name == "HRP":
            w_target = sig["w_hrp"]
        elif strategy_name == "Myopic ST-GAT-NCO":
            w_raw = sig["w_myopic_raw"]
            if has_started:
                w_target = 0.65 * w_raw + 0.35 * w_drifted
                w_target = np.maximum(w_target, 0.0)
                w_target /= np.sum(w_target)
            else:
                w_target = w_raw
        elif strategy_name == "Multi-Period ST-GAT-NCO (Proposed)":
            w_target, diag = allocate_multi_period_stgat(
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
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy_name}")

        step_res = env.step(
            wealth_prev=wealth_path[s_idx],
            w_drifted=w_drifted if has_started else w_target,
            w_target=w_target,
            asset_returns_next=sig["realized_returns"],
            step_idx=s_idx,
        )
        # First month deploys initial capital W0+C0 at 10 bps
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
            wealth_path[s_idx + 1] = step_res["wealth_next"]
            net_rets[s_idx] = step_res["net_return"]
            fees[s_idx] = step_res["fee_dollars"]
            turnovers[s_idx] = step_res["one_way_turnover"]
            w_drifted = step_res["w_next_drifted"]

        if save_weights:
            row_w = {"date": sig["date_str"]}
            for i, tk in enumerate(tickers):
                row_w[tk] = round(float(w_target[i]), 6)
            weight_records.append(row_w)
            if diag:
                diag_records.append({"date": sig["date_str"], "tau_rem": round(tau_rem, 4), "vix_z": round(sig["vix_z"], 3), **diag})

    dates_idx = pd.DatetimeIndex([s["date"] for s in signals])
    ret_series = pd.Series(net_rets, index=dates_idx, name=strategy_name)
    rf_series = pd.Series(rf_list, index=dates_idx)

    metrics = compute_accumulation_metrics(
        net_returns=ret_series,
        wealth_path=wealth_path,
        target_path=targets,
        contrib_path=contribs,
        inflows=inflows,
        turnovers=turnovers,
        fees=fees,
        rf_monthly_series=rf_series,
    )

    return {
        "metrics": metrics,
        "ret_series": ret_series,
        "wealth_path": wealth_path,
        "target_path": targets,
        "contrib_path": contribs,
        "dates": dates_idx,
        "weights_df": pd.DataFrame(weight_records) if save_weights else None,
        "diag_df": pd.DataFrame(diag_records) if diag_records else None,
    }


def evaluate_regime_subperiods(ret_df: pd.DataFrame, rf_series: pd.Series) -> pd.DataFrame:
    regimes = [
        ("2020 COVID-19 Crash & Recovery", "2020-01-01", "2020-12-31"),
        ("2022 Monetary Tightening", "2022-01-01", "2022-12-31"),
        ("2023-2025 Disinflation & Rally", "2023-01-01", "2025-12-31"),
    ]
    rows = []
    for reg_name, start_dt, end_dt in regimes:
        sub = ret_df.loc[start_dt:end_dt]
        sub_rf = rf_series.loc[start_dt:end_dt]
        n_m = len(sub)
        years = n_m / 12.0
        for col in sub.columns:
            r = sub[col]
            cum_r = float((1.0 + r).prod() - 1.0)
            cagr = float(((1.0 + r).prod() ** (1.0 / years) - 1.0) * 100.0)
            vol = float(r.std(ddof=1) * np.sqrt(12.0) * 100.0)
            wealth_c = (1.0 + r).cumprod()
            mdd = float(((wealth_c / wealth_c.cummax()) - 1.0).min() * 100.0)
            excess_ann = float((r - sub_rf).mean() * 12.0 * 100.0)
            sharpe = excess_ann / vol if vol > 1e-9 else 0.0
            rows.append({
                "Regime": reg_name,
                "Strategy": col,
                "Months": n_m,
                "Cumulative Return (%)": round(cum_r * 100.0, 2),
                "CAGR (%)": round(cagr, 2),
                "Ann. Vol (%)": round(vol, 2),
                "Sharpe Ratio": round(sharpe, 2),
                "Max DD (%)": round(mdd, 2),
            })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    print("[INFO] Loading Data Lakehouse (2018-2025)...")
    reader = LakehouseReader()
    catalog = reader.get_asset_catalog(investable_only=True)
    tickers = catalog["ticker"].tolist()
    monthly_df = reader.load_monthly_returns_matrix()[tickers]
    macro_df = reader.load_macro_regime()

    print(f"[INFO] Computing causal walk-forward ST-GAT representations across {len(monthly_df) - LOOKBACK_MONTHS} OOS months...")
    signals = precompute_causal_stgat_signals(reader, monthly_df, macro_df, tickers)
    print(f"[INFO] Cached {len(signals)} causal decision snapshots ({signals[0]['date_str']} .. {signals[-1]['date_str']}).")

    strategies = [
        "Equal-Weight (1/N)",
        "60/40 Balanced (SPY/IEF)",
        "MVO Min-Variance",
        "HRP",
        "Myopic ST-GAT-NCO",
        "Multi-Period ST-GAT-NCO (Proposed)",
    ]

    # 1. Main Experiment: 72-Month Moderate Tactical Wealth Accumulation
    main_cfg = AccumulationConfig(
        name="Moderate_DCA_72M",
        initial_wealth=10_000.0,
        monthly_inflow=500.0,
        target_annual_return=0.08,
        tc_bps=10.0,
    )
    print("\n=== [Experiment 1] Main 72-Month Tactical Wealth Accumulation (2020-2025) ===")
    summary_rows = []
    wealth_dict = {}
    ret_dict = {}
    proposed_weights_df = None
    proposed_diag_df = None

    for strat in strategies:
        save_w = strat == "Multi-Period ST-GAT-NCO (Proposed)"
        res = simulate_strategy(strat, signals, tickers, main_cfg, save_weights=save_w)
        summary_rows.append({"Strategy": strat, **res["metrics"]})
        wealth_dict[strat] = res["wealth_path"][1:]  # end-of-month wealth for 72 months
        ret_dict[strat] = res["ret_series"]
        if save_w:
            proposed_weights_df = res["weights_df"]
            proposed_diag_df = res["diag_df"]
            wealth_dict["Target Path (8% p.a.)"] = res["target_path"][1:]
            wealth_dict["Contributed Capital"] = res["contrib_path"][1:]

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "performance_summary_72m.csv", index=False)

    dates_idx = pd.DatetimeIndex([s["date"] for s in signals])
    wealth_df = pd.DataFrame(wealth_dict, index=dates_idx)
    wealth_df.index.name = "date"
    wealth_df.to_csv(RESULTS_DIR / "wealth_trajectories_72m.csv", float_format="%.2f")

    ret_df = pd.DataFrame(ret_dict)
    ret_df.index.name = "date"
    ret_df.to_csv(RESULTS_DIR / "strategy_net_returns_72m.csv", float_format="%.6f")

    if proposed_weights_df is not None:
        proposed_weights_df.to_csv(RESULTS_DIR / "weights_mp_stgat_72m.csv", index=False)
    if proposed_diag_df is not None:
        proposed_diag_df.to_csv(RESULTS_DIR / "diagnostics_mp_stgat_72m.csv", index=False)

    print(summary_df[[
        "Strategy", "Terminal Wealth ($)", "IRR (% p.a.)", "TWR CAGR (%)",
        "Sharpe Ratio", "Sortino Ratio", "Max DD (%)", "Path Attainment (%)", "Avg Turnover (%/mo)"
    ]].to_string(index=False))

    # 2. Regime Sub-Period Analysis
    rf_series = pd.Series([s["rf_monthly"] for s in signals], index=dates_idx)
    regime_df = evaluate_regime_subperiods(ret_df, rf_series)
    regime_df.to_csv(RESULTS_DIR / "regime_subperiod_performance.csv", index=False)

    # 3. Cash-Flow Sensitivity Scenarios (Lump-Sum & Step-Up DCA)
    print("\n=== [Experiment 2] Cash-Flow Sensitivity (Lump-Sum vs Step-Up DCA) ===")
    alt_configs = [
        AccumulationConfig(name="Lump_Sum_50k_72M", initial_wealth=50_000.0, monthly_inflow=0.0, target_annual_return=0.08, tc_bps=10.0),
        AccumulationConfig(name="StepUp_5pct_DCA_72M", initial_wealth=5_000.0, monthly_inflow=500.0, target_annual_return=0.09, tc_bps=10.0, inflow_growth_annual=0.05),
    ]
    sens_rows = []
    for cfg in alt_configs:
        for strat in strategies:
            res = simulate_strategy(strat, signals, tickers, cfg, save_weights=False)
            sens_rows.append({"Scenario": cfg.name, "Strategy": strat, **res["metrics"]})
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RESULTS_DIR / "scenario_sensitivity_summary.csv", index=False)
    print(sens_df[["Scenario", "Strategy", "Terminal Wealth ($)", "IRR (% p.a.)", "Sharpe Ratio", "Max DD (%)", "Path Attainment (%)"]].to_string(index=False))

    # 4. Rolling 36-Month Multi-Period Horizon Robustness (37 overlapping 3-year paths)
    print("\n=== [Experiment 3] 37 Overlapping 36-Month Horizons (Empirical Attainment & Shortfall) ===")
    rolling_cfg = AccumulationConfig(name="Rolling_36M", initial_wealth=10_000.0, monthly_inflow=500.0, target_annual_return=0.08, tc_bps=10.0)
    horizon_len = 36
    rolling_rows = []
    for strat in strategies:
        term_wealths = []
        funding_ratios = []
        shortfalls = []
        max_dds = []
        for start_i in range(0, len(signals) - horizon_len + 1):
            sub_sigs = signals[start_i : start_i + horizon_len]
            res = simulate_strategy(strat, sub_sigs, tickers, rolling_cfg, save_weights=False)
            m = res["metrics"]
            term_wealths.append(m["Terminal Wealth ($)"])
            funding_ratios.append(m["Terminal Funding Ratio"])
            shortfalls.append(max(0.0, 1.0 - m["Terminal Funding Ratio"]) * 100.0)
            max_dds.append(m["Max DD (%)"])

        tw_arr = np.array(term_wealths)
        fr_arr = np.array(funding_ratios)
        sf_arr = np.array(shortfalls)
        dd_arr = np.array(max_dds)
        att_prob = float(np.mean(fr_arr >= 1.0) * 100.0)
        cond_sf = float(np.mean(sf_arr[sf_arr > 0])) if np.any(sf_arr > 0) else 0.0
        rolling_rows.append({
            "Strategy": strat,
            "Windows": len(tw_arr),
            "Goal Attainment Prob (%)": round(att_prob, 1),
            "Median Terminal Wealth ($)": round(float(np.median(tw_arr)), 2),
            "Mean Terminal Wealth ($)": round(float(np.mean(tw_arr)), 2),
            "Expected Shortfall (% Uncond.)": round(float(np.mean(sf_arr)), 2),
            "Cond. Shortfall if Missed (%)": round(cond_sf, 2),
            "Worst 36M Max DD (%)": round(float(np.min(dd_arr)), 2),
        })

    rolling_df = pd.DataFrame(rolling_rows)
    rolling_df.to_csv(RESULTS_DIR / "rolling_36m_attainment_summary.csv", index=False)
    print(rolling_df.to_string(index=False))

    print(f"\n[DONE] All experiments completed in {time.time() - t0:.2f}s. Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
