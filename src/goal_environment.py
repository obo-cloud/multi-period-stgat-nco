"""
Multi-Period Wealth Accumulation Environment & Evaluation Suite
===============================================================
Models discrete-time non-self-financing wealth dynamics with periodic cash
inflows C_t, inflow-aware transaction fees, target wealth trajectories W_t*,
and institutional accumulation metrics (IRR, Ulcer Index, Attainment, Shortfall).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class AccumulationConfig:
    """Configuration for a multi-period tactical wealth accumulation scenario."""
    name: str = "Moderate_DCA_72M"
    initial_wealth: float = 10_000.0
    monthly_inflow: float = 500.0
    target_annual_return: float = 0.08
    tc_bps: float = 10.0  # One-way transaction fee in basis points
    inflow_growth_annual: float = 0.0  # Optional annual step-up in contributions


class MultiPeriodWealthEnvironment:
    """
    Simulates multi-period portfolio evolution:
      W_pre(t) = W(t) + C(t)
      Trades(t) = sum_i |W_pre(t)*w_target(i) - W(t)*w_drifted(i)|
      Fee(t) = tc_rate * 0.5 * (Trades(t) + C(t))  [charges one-way tc on every dollar bought or sold]
      W(t+1) = (W_pre(t) - Fee(t)) * (1 + dot(w_target, r(t+1)))
    """

    def __init__(self, config: AccumulationConfig):
        self.cfg = config
        self.tc_rate = config.tc_bps / 10_000.0

    def get_inflow(self, step_idx: int) -> float:
        if self.cfg.monthly_inflow <= 0.0:
            return 0.0
        if self.cfg.inflow_growth_annual == 0.0:
            return float(self.cfg.monthly_inflow)
        years_elapsed = step_idx // 12
        return float(self.cfg.monthly_inflow * ((1.0 + self.cfg.inflow_growth_annual) ** years_elapsed))

    def build_target_trajectory(self, num_months: int) -> np.ndarray:
        """
        Builds reference target wealth path W_t^* compounding at target_annual_return
        under the exact same cash inflow schedule and zero friction.
        """
        r_target_m = (1.0 + self.cfg.target_annual_return) ** (1.0 / 12.0) - 1.0
        targets = np.zeros(num_months + 1, dtype=np.float64)
        targets[0] = self.cfg.initial_wealth
        for t in range(num_months):
            c_t = self.get_inflow(t)
            targets[t + 1] = (targets[t] + c_t) * (1.0 + r_target_m)
        return targets

    def build_contributed_capital_path(self, num_months: int) -> np.ndarray:
        contrib = np.zeros(num_months + 1, dtype=np.float64)
        contrib[0] = self.cfg.initial_wealth
        for t in range(num_months):
            contrib[t + 1] = contrib[t] + self.get_inflow(t)
        return contrib

    def step(
        self,
        wealth_prev: float,
        w_drifted: np.ndarray,
        w_target: np.ndarray,
        asset_returns_next: np.ndarray,
        step_idx: int,
    ) -> Dict[str, object]:
        """Executes one monthly rebalance + market realization step."""
        c_t = self.get_inflow(step_idx)
        wealth_pre = wealth_prev + c_t

        old_dollars = wealth_prev * w_drifted
        new_dollars = wealth_pre * w_target
        dollar_diff = np.abs(new_dollars - old_dollars)

        # Every dollar bought or sold pays one-way fee; sum(|new-old|) = buys + sells,
        # so exact one-way dollar volume traded is 0.5 * (sum(|new - old|) + c_t) if all inflow is buys,
        # wait: sum(buys) - sum(sells) = c_t and sum(buys) + sum(sells) = sum(|new - old|).
        # Hence total dollar volume (buys + sells) = sum(|new - old|), and fee = tc_rate * sum(|new - old|)
        # equals 10 bps per dollar bought and 10 bps per dollar sold!
        # For comparability with classic one-way turnover metrics, define:
        # active_rebalance_turnover = (sum(|new - old|) - c_t) / (2 * wealth_pre)
        gross_traded_dollars = float(np.sum(dollar_diff))
        fee_dollars = self.tc_rate * gross_traded_dollars
        # Excess churn beyond pure inflow deployment:
        excess_churn_dollars = max(0.0, gross_traded_dollars - c_t)
        one_way_rebal_turnover = 0.5 * excess_churn_dollars / max(wealth_pre, 1e-9)

        invested_capital = max(0.0, wealth_pre - fee_dollars)
        gross_port_ret = float(np.dot(w_target, asset_returns_next))
        net_port_ret = (invested_capital * (1.0 + gross_port_ret)) / max(wealth_pre, 1e-9) - 1.0
        wealth_next = invested_capital * (1.0 + gross_port_ret)

        # Compute post-return drifted weights entering month t+1
        asset_growth = w_target * (1.0 + asset_returns_next)
        total_growth = float(np.sum(asset_growth))
        if total_growth > 1e-12:
            w_next_drifted = asset_growth / total_growth
        else:
            w_next_drifted = np.ones_like(w_target) / len(w_target)

        return {
            "inflow": c_t,
            "wealth_pre": wealth_pre,
            "fee_dollars": fee_dollars,
            "one_way_turnover": one_way_rebal_turnover,
            "gross_return": gross_port_ret,
            "net_return": net_port_ret,
            "wealth_next": wealth_next,
            "w_next_drifted": w_next_drifted,
        }


def compute_irr_annual(initial_wealth: float, inflows: np.ndarray, terminal_wealth: float) -> float:
    """Computes annualized money-weighted internal rate of return (IRR) via bisection."""
    # Cash flows: t=0 invests -(W0 + C0), t=1..T-1 invests -Ct, t=T receives +WT
    T = len(inflows)
    cfs = np.zeros(T + 1, dtype=np.float64)
    cfs[0] = -(initial_wealth + inflows[0])
    for t in range(1, T):
        cfs[t] = -inflows[t]
    cfs[T] = terminal_wealth

    def npv(r_m: float) -> float:
        discounts = (1.0 + r_m) ** (-np.arange(T + 1, dtype=np.float64))
        return float(np.sum(cfs * discounts))

    lo, hi = -0.50, 0.50
    if npv(lo) * npv(hi) > 0:
        return 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    r_m_star = 0.5 * (lo + hi)
    return float(((1.0 + r_m_star) ** 12.0 - 1.0) * 100.0)


def compute_accumulation_metrics(
    net_returns: pd.Series,
    wealth_path: np.ndarray,
    target_path: np.ndarray,
    contrib_path: np.ndarray,
    inflows: np.ndarray,
    turnovers: np.ndarray,
    fees: np.ndarray,
    rf_monthly_series: pd.Series,
) -> Dict[str, float]:
    """Computes both time-weighted risk metrics and multi-period wealth accumulation metrics."""
    T = len(net_returns)
    years = T / 12.0
    rets = net_returns.values.astype(np.float64)
    rf = rf_monthly_series.values.astype(np.float64)

    # 1. Time-weighted return & risk metrics
    twr_cum = np.cumprod(1.0 + rets)
    cagr = ((twr_cum[-1]) ** (1.0 / years) - 1.0) * 100.0
    ann_vol = np.std(rets, ddof=1) * np.sqrt(12.0) * 100.0

    excess = rets - rf
    downside_diff = np.minimum(excess, 0.0)
    downside_vol = np.sqrt(12.0) * np.std(downside_diff, ddof=0) * 100.0
    mean_excess_ann = np.mean(excess) * 12.0 * 100.0
    sharpe = mean_excess_ann / ann_vol if ann_vol > 1e-9 else 0.0
    sortino = mean_excess_ann / downside_vol if downside_vol > 1e-9 else 0.0

    # Time-weighted drawdown & Ulcer Index
    running_max = np.maximum.accumulate(np.insert(twr_cum, 0, 1.0))[1:]
    dd_pct = (twr_cum - running_max) / running_max * 100.0
    max_dd = float(np.min(dd_pct))
    ulcer_index = float(np.sqrt(np.mean(dd_pct ** 2)))
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    # 2. Multi-period wealth accumulation metrics
    w0 = float(wealth_path[0])
    w_T = float(wealth_path[-1])
    k_T = float(contrib_path[-1])
    w_T_star = float(target_path[-1])
    net_gain = w_T - k_T
    accum_multiple = w_T / k_T if k_T > 0 else 0.0
    irr_ann = compute_irr_annual(w0, inflows, w_T)

    # Funding ratio trajectory (t = 1..T)
    funding_ratios = wealth_path[1:] / np.maximum(target_path[1:], 1e-9)
    path_attainment_pct = float(np.mean(funding_ratios >= 1.0) * 100.0)
    shortfall_pct = np.maximum(0.0, 1.0 - funding_ratios) * 100.0
    mean_shortfall_pct = float(np.mean(shortfall_pct))
    max_shortfall_pct = float(np.max(shortfall_pct))
    terminal_funding_ratio = float(w_T / w_T_star) if w_T_star > 0 else 0.0

    return {
        "Terminal Wealth ($)": round(w_T, 2),
        "Total Gain ($)": round(net_gain, 2),
        "Accum. Multiple (x)": round(accum_multiple, 3),
        "IRR (% p.a.)": round(irr_ann, 2),
        "TWR CAGR (%)": round(cagr, 2),
        "Ann. Vol (%)": round(ann_vol, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Sortino Ratio": round(sortino, 2),
        "Max DD (%)": round(max_dd, 2),
        "Ulcer Index (%)": round(ulcer_index, 2),
        "Calmar Ratio": round(calmar, 2),
        "Terminal Funding Ratio": round(terminal_funding_ratio, 3),
        "Path Attainment (%)": round(path_attainment_pct, 1),
        "Mean Shortfall (%)": round(mean_shortfall_pct, 2),
        "Max Shortfall (%)": round(max_shortfall_pct, 2),
        "Avg Turnover (%/mo)": round(float(np.mean(turnovers)) * 100.0, 2),
        "Total Fees ($)": round(float(np.sum(fees)), 2),
    }
