"""
ST-GAT Multi-Period Wealth Accumulation Optimizer & Benchmarks
==============================================================
Implements:
  1. Causal ST-GAT representation training & forward prediction using Gold Lakehouse tensors.
  2. Proposed Multi-Period ST-GAT-NCO allocator with:
     - Angular embedding distance Ward clustering (NCO structural diversification)
     - Forward ST-GAT downside risk modulation + blended expected return
     - Horizon-dependent terminal glidepath & funding-ratio state adaptation
     - Asymmetric shortfall penalty relative to required accumulation return
     - Inflow-aware reinvestment routing (asymmetric sell penalty vs post-inflow anchor)
  3. Classical & myopic ablation benchmarks (EW, 60/40, MVO MinVar, HRP, Myopic ST-GAT-NCO).
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from scipy.optimize import minimize

from gnn_nco_allocator import (
    allocate_hrp_constrained,
    allocate_nco_constrained,
    cluster_from_distance_matrix,
    compute_downside_semicovariance,
    solve_constrained_min_variance,
)
from stgat_model import STGATModel, build_dynamic_graph


def train_and_infer_stgat(
    model: STGATModel,
    feature_tensor_np: np.ndarray,
    corr_matrix: np.ndarray,
    hist_returns_window: np.ndarray,
    epochs: int = 25,
    lr: float = 0.008,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Trains ST-GAT causally on historical return/downside targets strictly < decision_date,
    then infers latent unit-sphere embeddings Z_t, predicted returns, predicted downside vol,
    and mean multi-head attention map.
    """
    x_t = torch.tensor(feature_tensor_np, dtype=torch.float32)  # (N, F, seq_len)
    adj = build_dynamic_graph(corr_matrix, threshold=0.30)

    # Strictly causal supervision targets from the historical window (< t)
    target_mean_ret = hist_returns_window.mean(axis=0)  # (N,)
    target_down_vol = np.std(np.minimum(hist_returns_window, 0.0), axis=0)  # (N,)

    # Standardize target returns lightly for stable gradient flow, preserve scale via mapping back
    ret_std = max(float(np.std(target_mean_ret)), 1e-4)
    target_ret_t = torch.tensor(target_mean_ret / ret_std, dtype=torch.float32)
    target_down_t = torch.tensor(target_down_vol * 10.0, dtype=torch.float32)

    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(epochs):
        optimizer.zero_grad()
        embeddings, pred_ret, pred_down, _ = model(x_t, adj)
        loss_ret = F.mse_loss(pred_ret, target_ret_t)
        loss_down = F.mse_loss(pred_down, target_down_t)

        # Graph smoothness regularization on correlated asset neighbors
        diff = embeddings.unsqueeze(1) - embeddings.unsqueeze(0)
        dist_sq = torch.sum(diff ** 2, dim=-1)
        loss_graph = torch.mean(adj * dist_sq)

        loss = loss_ret + 0.5 * loss_down + 0.1 * loss_graph
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        emb, pred_ret_z, pred_down_scaled, attn = model(x_t, adj)

    emb_np = emb.cpu().numpy()
    # Map standardized return score back to realistic monthly expected return range
    pred_ret_np = np.clip(pred_ret_z.cpu().numpy() * ret_std + np.mean(target_mean_ret), -0.04, 0.04)
    pred_down_np = np.clip(pred_down_scaled.cpu().numpy() / 10.0, 0.002, 0.25)
    attn_np = attn.cpu().numpy()
    return emb_np, pred_ret_np, pred_down_np, attn_np


def compute_angular_distance(embeddings: np.ndarray) -> np.ndarray:
    """Computes Euclidean distance on normalized unit-sphere GNN embeddings."""
    sim = np.clip(np.dot(embeddings, embeddings.T), -1.0, 1.0)
    dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - sim)))
    np.fill_diagonal(dist, 0.0)
    return 0.5 * (dist + dist.T)


def _asset_bounds(n_assets: int, max_weight: float = 0.25, btc_idx: int = 12, max_btc: float = 0.10):
    return [(0.0, max_btc if i == btc_idx else max_weight) for i in range(n_assets)]


def allocate_equal_weight(n_assets: int = 13) -> np.ndarray:
    return np.ones(n_assets, dtype=np.float64) / float(n_assets)


def allocate_sixty_forty(tickers: list[str]) -> np.ndarray:
    """Classic 60% SPY / 40% IEF benchmark."""
    w = np.zeros(len(tickers), dtype=np.float64)
    if "SPY" in tickers and "IEF" in tickers:
        w[tickers.index("SPY")] = 0.60
        w[tickers.index("IEF")] = 0.40
    else:
        w[:] = 1.0 / len(tickers)
    return w


def allocate_min_variance(hist_returns: np.ndarray, btc_idx: int = 12) -> np.ndarray:
    cov = np.cov(hist_returns, rowvar=False)
    cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(cov.shape[0])
    return solve_constrained_min_variance(cov, max_weight=0.25, btc_idx=btc_idx, max_btc=0.10)


def allocate_hrp(hist_returns: np.ndarray, btc_idx: int = 12) -> np.ndarray:
    cov = np.cov(hist_returns, rowvar=False)
    cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(cov.shape[0])
    return allocate_hrp_constrained(cov, max_weight=0.25, btc_idx=btc_idx, max_btc=0.10)


def allocate_myopic_stgat_nco(
    hist_returns: np.ndarray,
    dist_matrix: np.ndarray,
    w_prev: Optional[np.ndarray],
    rf_monthly: float,
    vix_z: float,
    btc_idx: int = 12,
) -> np.ndarray:
    """
    Myopic Ablation Baseline (Single-Period ST-GAT-NCO):
    Uses ST-GAT angular distance clustering + downside NCO, WITHOUT multi-period wealth state,
    terminal glidepath, shortfall penalty, or inflow-aware turnover routing.
    """
    down_cov = compute_downside_semicovariance(hist_returns, target_return=rf_monthly)
    mean_ret = hist_returns.mean(axis=0)
    # Standard single-period myopic regime tilt (no wealth/horizon state)
    gamma = 0.20 if vix_z > 1.2 else 0.45
    w_target = allocate_nco_constrained(
        down_cov, mean_ret, dist_matrix, gamma=gamma, max_weight=0.25, btc_idx=btc_idx, max_btc=0.10
    )
    if w_prev is not None:
        # Smooth toward previous drifted weights (standard 65% blend / convex turnover damping)
        w_target = 0.65 * w_target + 0.35 * w_prev
        w_target = np.maximum(w_target, 0.0)
        w_target /= np.sum(w_target)
    return w_target


def allocate_multi_period_stgat(
    hist_returns: np.ndarray,
    dist_matrix: np.ndarray,
    pred_ret_gat: np.ndarray,
    pred_down_gat: np.ndarray,
    rf_monthly: float,
    vix_z: float,
    vix_level: float,
    tau_rem: float,
    funding_ratio: float,
    w_post_inflow: Optional[np.ndarray],
    target_annual_return: float = 0.08,
    btc_idx: int = 12,
    shv_idx: int = 11,
    use_glidepath: bool = True,
    use_shortfall: bool = True,
    use_inflow_anchor: bool = True,
    use_gat_signals: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Proposed Paper 4 Optimizer: Multi-Period State-Dependent ST-GAT-NCO.

    State variables:
      - tau_rem       : fraction of horizon remaining in (0, 1]
      - funding_ratio : W_pre(t) / W*(t)
      - vix_z / vix   : causal VIX z-score & absolute regime level
      - w_post_inflow : drifted holdings diluted by fresh inflow C_t (zero-sell anchor)
    """
    N = hist_returns.shape[1]
    # Dual-horizon causal expected return (blends 24m structural mean with recent 12m regime shift)
    hist_mean_24 = hist_returns.mean(axis=0)
    hist_mean_12 = hist_returns[-12:, :].mean(axis=0) if hist_returns.shape[0] >= 12 else hist_mean_24
    hist_mean = 0.50 * hist_mean_24 + 0.50 * hist_mean_12
    down_cov = compute_downside_semicovariance(hist_returns, target_return=rf_monthly)

    # 1. Forward ST-GAT downside risk modulation (blend historical semi-cov with ST-GAT vol tilt)
    if use_gat_signals:
        hist_down_std = np.maximum(np.sqrt(np.diag(down_cov)), 1e-4)
        vol_ratio = np.clip(pred_down_gat / hist_down_std, 0.75, 1.35)
        scale_diag = np.sqrt(0.70 + 0.30 * vol_ratio)
        modulated_down_cov = down_cov * np.outer(scale_diag, scale_diag)
        modulated_down_cov = 0.5 * (modulated_down_cov + modulated_down_cov.T) + 1e-6 * np.eye(N)
        blended_mu = 0.65 * hist_mean + 0.35 * pred_ret_gat
        cluster_dist = dist_matrix
    else:
        modulated_down_cov = down_cov + 1e-6 * np.eye(N)
        blended_mu = hist_mean
        corr_hist = np.corrcoef(hist_returns, rowvar=False)
        corr_hist = np.nan_to_num(corr_hist, nan=0.0)
        np.fill_diagonal(corr_hist, 1.0)
        cluster_dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - np.clip(corr_hist, -1.0, 1.0))))
        np.fill_diagonal(cluster_dist, 0.0)

    # 2. Multi-period state-dependent risk budget & glidepath
    # Horizon glidepath: smooth de-risking in the final 30% of horizon
    if use_glidepath:
        glide_factor = float(np.clip(0.55 + 0.45 * min(1.0, tau_rem / 0.30), 0.55, 1.0))
    else:
        glide_factor = 1.0

    # Macro stress gate (vix_z spike or severe VIX panic >= 28.0)
    is_crisis = (vix_z >= 1.5) or (vix_level >= 28.0)
    is_caution = (vix_z >= 0.75)
    if is_crisis:
        stress_factor = 0.25
    elif is_caution:
        stress_factor = 0.65
    else:
        stress_factor = 1.0

    # Wealth funding-ratio adaptation (protect surplus when ahead; gentle catch-up ONLY when calm)
    if use_shortfall:
        if funding_ratio >= 1.08:
            funding_factor = 0.80  # Lock in accumulated surplus
        elif funding_ratio < 0.96 and not is_caution:
            funding_factor = 1.15  # Tactical catch-up within downside constraints
        else:
            funding_factor = 1.0
    else:
        funding_factor = 1.0

    gamma_t = 0.75 * glide_factor * stress_factor * funding_factor
    risk_aversion_t = 1.0 + 0.75 * (1.0 - glide_factor) + (0.85 if is_crisis else (0.35 if is_caution else 0.0))

    # Required monthly return to track accumulation target trajectory
    r_target_m = (1.0 + target_annual_return) ** (1.0 / 12.0) - 1.0
    gap = max(0.0, 1.0 - funding_ratio)
    r_req_t = r_target_m + 0.25 * gap / max(tau_rem * 12.0, 3.0)

    # 3. Stage 1: Angular Clustering & Intra-Cluster Downside Risk-Adjusted NCO (Stage 1)
    clusters, num_clusters = cluster_from_distance_matrix(cluster_dist, min_clusters=2, max_clusters=4)
    unique_clusters = np.unique(clusters)
    w_intra = np.zeros((N, len(unique_clusters)), dtype=np.float64)

    for idx, c_id in enumerate(unique_clusters):
        c_mask = clusters == c_id
        sub_cov = modulated_down_cov[np.ix_(c_mask, c_mask)]
        sub_mu = blended_mu[c_mask]
        sub_n = int(np.sum(c_mask))
        w0_sub = np.ones(sub_n) / sub_n
        cons_sub = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bnds_sub = [(0.0, 1.0) for _ in range(sub_n)]
        res_sub = minimize(
            lambda w, sc=sub_cov, sm=sub_mu: float(
                0.5 * risk_aversion_t * np.dot(w.T, np.dot(sc, w)) - 0.55 * gamma_t * np.dot(w, sm)
            ),
            w0_sub,
            method="SLSQP",
            bounds=bnds_sub,
            constraints=cons_sub,
        )
        w_intra[c_mask, idx] = np.maximum(res_sub.x, 0.0) if res_sub.success else w0_sub
        col_sum = np.sum(w_intra[c_mask, idx])
        if col_sum > 1e-12:
            w_intra[c_mask, idx] /= col_sum

    # 4. Stage 2: Inter-Cluster Multi-Period Wealth Accumulation Optimization
    inter_cov = np.dot(w_intra.T, np.dot(modulated_down_cov, w_intra))
    inter_mu = np.dot(w_intra.T, blended_mu)
    k_clusters = len(unique_clusters)
    w_inter_0 = np.ones(k_clusters) / k_clusters

    lambda_shortfall = (10.0 * glide_factor * stress_factor) if use_shortfall else 0.0
    lambda_turn = 0.005 if use_inflow_anchor else 0.0
    lambda_sell = 0.012 if use_inflow_anchor else 0.0  # Scaled to return-risk magnitude (1e-3); routes inflows C_t cleanly

    def inter_obj(w_inter: np.ndarray) -> float:
        w_full = np.dot(w_intra, w_inter)
        down_var = float(np.dot(w_inter.T, np.dot(inter_cov, w_inter)))
        exp_ret = float(np.dot(w_inter, inter_mu))
        shortfall = max(0.0, r_req_t - exp_ret)

        val = 0.5 * risk_aversion_t * down_var - gamma_t * exp_ret + lambda_shortfall * (shortfall ** 2)

        if use_inflow_anchor and w_post_inflow is not None:
            diff = w_full - w_post_inflow
            sells = np.maximum(0.0, w_post_inflow - w_full)
            val += lambda_turn * float(np.sum(diff ** 2)) + lambda_sell * float(np.sum(sells ** 2))

        return val

    cons_inter = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    # Ensure structural multi-cluster diversification (min 5% per active cluster, max 70%)
    min_cl = min(0.05, 0.5 / k_clusters)
    bnds_inter = [(min_cl, 0.70) for _ in range(k_clusters)]
    res_inter = minimize(
        inter_obj,
        w_inter_0,
        method="SLSQP",
        bounds=bnds_inter,
        constraints=cons_inter,
        options={"ftol": 1e-9, "maxiter": 300},
    )
    w_inter_opt = np.maximum(res_inter.x, 0.0) if res_inter.success else w_inter_0
    if np.sum(w_inter_opt) > 1e-12:
        w_inter_opt /= np.sum(w_inter_opt)

    w_nco = np.dot(w_intra, w_inter_opt)

    # 5. Direct Institutional Constraint Projection + Glidepath Cash Floor
    if use_glidepath:
        cash_floor = float(np.clip(0.10 * max(0.0, 1.0 - tau_rem / 0.25), 0.0, 0.10))
    else:
        cash_floor = 0.0
    if is_crisis:
        cash_floor = max(cash_floor, 0.15)
    elif use_glidepath and use_shortfall and funding_ratio >= 1.12 and tau_rem <= 0.30:
        cash_floor = max(cash_floor, 0.10)

    bounds = _asset_bounds(N, max_weight=0.25, btc_idx=btc_idx, max_btc=0.10)
    bounds[shv_idx] = (cash_floor, 0.25)

    def proj_obj(w: np.ndarray) -> float:
        base = float(np.sum((w - w_nco) ** 2))
        if use_inflow_anchor and w_post_inflow is not None:
            sells = np.maximum(0.0, w_post_inflow - w)
            base += 0.08 * float(np.sum(sells ** 2))
        return base

    res_proj = minimize(
        proj_obj,
        np.clip(w_nco, 0.0, 0.25),
        method="SLSQP",
        bounds=bounds,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-9, "maxiter": 300},
    )
    w_final = np.maximum(res_proj.x, 0.0) if res_proj.success else w_nco
    w_final /= np.sum(w_final)

    diag = {
        "gamma_t": round(gamma_t, 4),
        "risk_aversion_t": round(risk_aversion_t, 4),
        "glide_factor": round(glide_factor, 4),
        "cash_floor": round(cash_floor, 4),
        "num_clusters": int(num_clusters),
        "funding_ratio": round(funding_ratio, 4),
    }
    return w_final, diag
