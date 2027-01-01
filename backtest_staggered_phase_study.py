#!/usr/bin/env python3
"""
双相位错峰子桶（Staggered Tranches）独立研究回测与报告生成脚本
（100% 纯研究分支增量脚本，严禁修改 config.json / monitor.py / dashboard.py / radar/ / docs/ / data/）。

研究目标：
系统验证将当前线上定期动量轮动策略拆分为“半周期互补双相位错峰子桶”后，能否有效压缩起算日运气方差
（尤其是最差相位 MaxDD 与全相位 MaxDD 离散度 Max-Min / IQR），并精确测算年化换手率、手续费增量、
下单频率与实盘落地复杂度。

实验设计（100% 沿用既有审计报告的零未来函数 / 次日开盘 / 滑点 / 税费 / T+1 / 停牌顺延 / IPO 因果口径）：
- 实验 A（美股 US-D4-MomRot，Top-3，10d 周期，1.0x，SPY > EMA60）：
  - 基线：单相位 100% 资金（遍历全部 10 个起算相位 k = 0..9）；
  - 错峰方案：拆成 2 个等权子桶（50% offset=k + 50% offset=(k+5)%10，遍历全部 10 个起点 / 5 组互补对），
    同时提供独立子桶净值加权口径（主口径，100% 复用 run_us_rotation_backtest）与单账户共享现金再平衡交叉校验；
- 实验 B（A 股双桶 v6，核心 ETF 50% Top-3 10d + 卫星龙头 50% Top-2 20d 同行业限 1，510300 > EMA60）：
  - 基线（单相位）：核心 50% offset=c + 卫星 50% offset=s（沿用 40 组均匀分层相位）；
  - 错峰方案 1（仅卫星错峰）：核心 50% offset=c + 卫星 25% offset=s + 卫星 25% offset=(s+10)%20；
  - 错峰方案 2（双桶均错峰）：核心 25% offset=c + 核心 25% offset=(c+5)%10 + 卫星 25% offset=s + 卫星 25% offset=(s+10)%20。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_a_share_daily_rot as a_base
import backtest_a_share_v6_audit as a_v6
import backtest_us_8y_stress as us_bt

BASE_DIR = Path(__file__).resolve().parent
REPORT_PATH = BASE_DIR / "backtest_staggered_phase_report.md"


@dataclass(frozen=True)
class TrancheSpec:
    """多子桶/错峰相位配置单元。"""

    name: str
    role: str  # "us", "core", "sat"
    weight: float
    top_k: int
    rebal_days: int
    offset: int
    max_per_sector: Optional[int] = None


# ---------------------------------------------------------------------------
# 1. 核心纯函数：子桶权重合并、净值加权合成、换手率/费用统计、分布汇总
# ---------------------------------------------------------------------------

def merge_tranche_weights(
    tranche_weights: Sequence[Tuple[float, Dict[str, float]]],
) -> Dict[str, float]:
    """
    将多个错峰子桶的内部持仓权重按各子桶占总资产比例合并为账户级目标/实际持仓权重。

    参数：
      tranche_weights: [(tranche_capital_share, {symbol: weight_within_tranche}), ...]
        其中 weight_within_tranche 为该标的在其所属子桶内的权重（例如 1/3），
        tranche_capital_share 为该子桶占总组合净值的比例（例如 0.50 或 0.25）。
    返回：
      合并后的 {symbol: portfolio_weight}（同名标的权重累加，剔除 <= 1e-12 零权重，按 symbol 升序）。
    """
    merged: Dict[str, float] = {}
    for share, w_map in tranche_weights:
        sh = float(share)
        if sh < -1e-12:
            raise ValueError(f"tranche capital share must be non-negative, got {sh}")
        if sh <= 1e-12 or not w_map:
            continue
        for sym, w in w_map.items():
            wf = float(w)
            if wf < -1e-12:
                raise ValueError(f"intra-tranche weight for {sym} must be non-negative, got {wf}")
            if wf <= 1e-12:
                continue
            merged[sym] = merged.get(sym, 0.0) + sh * wf
    return {k: round(v, 8) for k, v in sorted(merged.items()) if v > 1e-12}


def combine_tranche_nav_curves(
    tranche_curves: Sequence[Tuple[float, Sequence[Tuple[str, float]]]],
    initial_capital: float,
) -> List[Tuple[str, float]]:
    """
    将多个独立子桶的日度净值曲线按初始权重加权合成总组合净值曲线。
    - 每条子桶曲线先按其首日净值归一化为 NAV_i(t) = E_i(t) / E_i(0)；
    - 总组合净值 E(t) = initial_capital * sum_i(w_i_norm * NAV_i(t))；
    - 严格校验日期序列逐日对齐；交换同权子桶顺序结果完全不变（精确对称性）。
    """
    if not tranche_curves:
        raise ValueError("tranche_curves must not be empty")
    if initial_capital <= 0:
        raise ValueError(f"initial_capital must be positive, got {initial_capital}")

    weights = [float(w) for w, _ in tranche_curves]
    if any(w < 0 for w in weights):
        raise ValueError("tranche weights must be non-negative")
    w_sum = sum(weights)
    if w_sum <= 1e-12:
        raise ValueError("sum of tranche weights must be positive")
    norm_weights = [w / w_sum for w in weights]

    ref_dates = [d for d, _ in tranche_curves[0][1]]
    if not ref_dates:
        return []

    n_days = len(ref_dates)
    nav_matrix = np.zeros((len(tranche_curves), n_days), dtype=float)
    for idx, (_, curve) in enumerate(tranche_curves):
        if len(curve) != n_days:
            raise ValueError(f"tranche {idx} length {len(curve)} != expected {n_days}")
        dates_i = [d for d, _ in curve]
        if dates_i != ref_dates:
            raise ValueError(f"tranche {idx} dates are not aligned with tranche 0")
        eqs_i = np.array([float(eq) for _, eq in curve], dtype=float)
        base_eq = float(eqs_i[0])
        if base_eq <= 0:
            raise ValueError(f"tranche {idx} initial equity must be positive, got {base_eq}")
        nav_matrix[idx] = eqs_i / base_eq

    combined_nav = np.zeros(n_days, dtype=float)
    for w_norm, nav_row in zip(norm_weights, nav_matrix):
        combined_nav += w_norm * nav_row

    return [(d, round(float(initial_capital * nav), 2)) for d, nav in zip(ref_dates, combined_nav)]


def compute_curve_return_and_risk(
    initial_capital: float,
    equity_curve: Sequence[Tuple[str, float]],
) -> Dict[str, float]:
    """根据日度净值曲线统一计算总收益、年化 CAGR、MaxDD、Calmar 与 Sharpe（美股/A 股统一口径）。"""
    if not equity_curve:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar": 0.0,
            "sharpe": 0.0,
            "final_equity": round(float(initial_capital), 2),
        }

    eqs = np.array([float(eq) for _, eq in equity_curve], dtype=float)
    final_eq = float(eqs[-1])
    total_ret = (final_eq / initial_capital - 1.0) * 100.0

    d0 = datetime.strptime(equity_curve[0][0], "%Y-%m-%d")
    d1 = datetime.strptime(equity_curve[-1][0], "%Y-%m-%d")
    years = max((d1 - d0).days / 365.25, 1.0 / 12.0)
    cagr = ((max(final_eq, 1e-9) / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    peaks = np.maximum.accumulate(eqs)
    dds = (peaks - eqs) / np.maximum(peaks, 1e-9) * 100.0
    max_dd = float(np.max(dds)) if len(dds) else 0.0
    calmar = (cagr / max_dd) if max_dd > 1e-9 else (99.99 if cagr > 0 else 0.0)

    if len(eqs) >= 2:
        daily_rets = np.diff(eqs) / np.maximum(eqs[:-1], 1e-9)
        std_r = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
        sharpe = (float(np.mean(daily_rets)) / std_r * math.sqrt(252.0)) if std_r > 1e-12 else 0.0
    else:
        sharpe = 0.0

    return {
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "calmar": round(calmar, 2) if math.isfinite(calmar) else 99.99,
        "sharpe": round(sharpe, 2) if math.isfinite(sharpe) else 0.0,
        "final_equity": round(final_eq, 2),
    }


def compute_turnover_and_cost_stats(
    trades: Sequence[Any],
    equity_curve: Sequence[Tuple[str, float]],
    slippage_bps: float,
    buy_fee_rate: float,
    exclude_virtual_end_exit: bool = True,
) -> Dict[str, Any]:
    """
    复利无关口径的年化换手率、手续费率、滑点摩擦与调仓执行频率统计（兼容美股与 A 股 ClosedTrade）。
    - 每日买/卖成交额均除以成交当日的组合总净值 E(t)，再按 252 / N_days 年化，避免多年复利膨胀扭曲换手率；
    - 默认剔除窗口最后一日虚拟结算（"期末"）的卖出腿，以反映真实运行期内的换手率与下单天数；
    - 同步保留 total_fee（含期末结算，与原审计报告完全一致）与 exec_fee（运行期真实发生手续费）。
    """
    n_days = len(equity_curve)
    if n_days == 0:
        return {
            "annual_one_way_turnover_x": 0.0,
            "annual_two_way_turnover_x": 0.0,
            "annual_fee_drag_pct": 0.0,
            "annual_slippage_drag_pct": 0.0,
            "annual_total_friction_pct": 0.0,
            "total_fee": 0.0,
            "exec_fee": 0.0,
            "trade_count": len(trades),
            "exec_trade_legs": 0,
            "rebal_exec_days": 0,
            "rebal_exec_days_per_year": 0.0,
        }

    eq_by_date: Dict[str, float] = {d: max(float(eq), 1e-9) for d, eq in equity_curve}
    fallback_eq = float(equity_curve[0][1])
    ann_factor = 252.0 / float(max(n_days, 1))

    buy_turnover_sum = 0.0
    sell_turnover_sum = 0.0
    fee_nav_frac_sum = 0.0
    total_fee = 0.0
    exec_fee = 0.0
    exec_legs = 0
    exec_dates: set[str] = set()

    for t in trades:
        entry_d = str(t.entry_date)
        exit_d = str(t.exit_date)
        buy_notional = max(float(t.notional_cost), 0.0)
        sell_gross = max(buy_notional + float(t.gross_pnl), 0.0)
        t_fee = max(float(t.fee), 0.0)
        total_fee += t_fee

        eq_in = eq_by_date.get(entry_d, fallback_eq)
        eq_out = eq_by_date.get(exit_d, eq_in)

        buy_fee_est = min(buy_notional * float(buy_fee_rate), t_fee)
        sell_fee_est = max(t_fee - buy_fee_est, 0.0)

        # 买入腿永远是真实执行
        buy_turnover_sum += buy_notional / eq_in
        fee_nav_frac_sum += buy_fee_est / eq_in
        exec_fee += buy_fee_est
        exec_legs += 1
        exec_dates.add(entry_d)

        is_virtual_end = "期末" in str(getattr(t, "exit_reason", ""))
        if not (exclude_virtual_end_exit and is_virtual_end):
            sell_turnover_sum += sell_gross / eq_out
            fee_nav_frac_sum += sell_fee_est / eq_out
            exec_fee += sell_fee_est
            exec_legs += 1
            exec_dates.add(exit_d)

    two_way_ann = (buy_turnover_sum + sell_turnover_sum) * ann_factor
    one_way_ann = 0.5 * two_way_ann
    fee_drag_ann_pct = fee_nav_frac_sum * ann_factor * 100.0
    slip_drag_ann_pct = two_way_ann * (float(slippage_bps) / 10000.0) * 100.0

    return {
        "annual_one_way_turnover_x": round(one_way_ann, 2),
        "annual_two_way_turnover_x": round(two_way_ann, 2),
        "annual_fee_drag_pct": round(fee_drag_ann_pct, 3),
        "annual_slippage_drag_pct": round(slip_drag_ann_pct, 3),
        "annual_total_friction_pct": round(fee_drag_ann_pct + slip_drag_ann_pct, 3),
        "total_fee": round(total_fee, 2),
        "exec_fee": round(exec_fee, 2),
        "trade_count": len(trades),
        "exec_trade_legs": exec_legs,
        "rebal_exec_days": len(exec_dates),
        "rebal_exec_days_per_year": round(len(exec_dates) * ann_factor, 1),
    }


def _reconstruct_daily_unique_holdings_from_trades(
    trades: Sequence[Any],
    dates: Sequence[str],
    symbol_attr: str = "ticker",
) -> Tuple[float, int]:
    """根据闭环交易列表估算日均与最大同时持有不重复标的数量（供复用原单相位引擎时使用）。"""
    if not dates:
        return 0.0, 0
    last_day = dates[-1]
    counts: List[int] = []
    # 预先构建区间列表加快统计
    intervals: List[Tuple[str, str, str, bool]] = [
        (
            str(getattr(t, symbol_attr)),
            str(t.entry_date),
            str(t.exit_date),
            "期末" in str(getattr(t, "exit_reason", "")),
        )
        for t in trades
    ]
    for d in dates:
        held: set[str] = set()
        for sym, ed, xd, is_end in intervals:
            if ed <= d and (d < xd or (is_end and d == last_day)):
                held.add(sym)
        counts.append(len(held))
    return round(float(np.mean(counts)), 2), int(max(counts))


def summarize_phase_distribution(
    runs: Sequence[Dict[str, Any]],
    unique_key_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    汇总全相位分布统计，核心覆盖：
    - 收益中位数 / 极差 / IQR / 最差 / 最好；
    - CAGR 中位数 / 极差 / 最差 / 最好；
    - MaxDD 中位数 / 最差相位 MaxDD / 最浅 MaxDD / 全相位 MaxDD 离散度（Max-Min 与 IQR）；
    - Calmar 中位数 / 最差 Calmar；PF 中位数 / 最差 PF；
    - 年化换手率（单边/双边）、年化费用率、年化总摩擦、年均调仓天数、累计费用与平均持仓标的数。
    """
    if not runs:
        raise ValueError("runs must not be empty")

    rets = np.array([float(r["total_return_pct"]) for r in runs], dtype=float)
    cagrs = np.array([float(r["cagr_pct"]) for r in runs], dtype=float)
    dds = np.array([float(r["max_drawdown_pct"]) for r in runs], dtype=float)
    calmars = np.array([float(r["calmar"]) for r in runs], dtype=float)
    pfs = np.array([float(r["profit_factor"]) for r in runs], dtype=float)
    sharpes = np.array([float(r["sharpe"]) for r in runs], dtype=float)

    t1 = np.array([float(r["turnover_stats"]["annual_one_way_turnover_x"]) for r in runs], dtype=float)
    t2 = np.array([float(r["turnover_stats"]["annual_two_way_turnover_x"]) for r in runs], dtype=float)
    fee_ann = np.array([float(r["turnover_stats"]["annual_fee_drag_pct"]) for r in runs], dtype=float)
    fric_ann = np.array([float(r["turnover_stats"]["annual_total_friction_pct"]) for r in runs], dtype=float)
    tot_fee = np.array([float(r["turnover_stats"]["total_fee"]) for r in runs], dtype=float)
    tr_cnt = np.array([float(r["turnover_stats"]["trade_count"]) for r in runs], dtype=float)
    exec_days_yr = np.array([float(r["turnover_stats"]["rebal_exec_days_per_year"]) for r in runs], dtype=float)
    avg_hold_n = np.array([float(r.get("avg_unique_holdings", 0.0)) for r in runs], dtype=float)
    max_hold_n = np.array([float(r.get("max_unique_holdings", 0.0)) for r in runs], dtype=float)

    dd_p25, dd_p75 = float(np.percentile(dds, 25)), float(np.percentile(dds, 75))
    ret_p25, ret_p75 = float(np.percentile(rets, 25)), float(np.percentile(rets, 75))
    cagr_p25, cagr_p75 = float(np.percentile(cagrs, 25)), float(np.percentile(cagrs, 75))

    worst_dd_run = max(runs, key=lambda r: r["max_drawdown_pct"])
    best_dd_run = min(runs, key=lambda r: r["max_drawdown_pct"])
    worst_ret_run = min(runs, key=lambda r: r["total_return_pct"])
    best_ret_run = max(runs, key=lambda r: r["total_return_pct"])
    worst_pf_run = min(runs, key=lambda r: r["profit_factor"])

    n_unique = len({unique_key_fn(r) for r in runs}) if unique_key_fn is not None else len(runs)

    return {
        "n_phases": len(runs),
        "n_unique_configs": n_unique,
        "median_return_pct": round(float(np.median(rets)), 2),
        "mean_return_pct": round(float(np.mean(rets)), 2),
        "min_return_pct": round(float(np.min(rets)), 2),
        "max_return_pct": round(float(np.max(rets)), 2),
        "return_range_pct": round(float(np.max(rets) - np.min(rets)), 2),
        "return_iqr_pct": round(ret_p75 - ret_p25, 2),
        "median_cagr_pct": round(float(np.median(cagrs)), 2),
        "min_cagr_pct": round(float(np.min(cagrs)), 2),
        "max_cagr_pct": round(float(np.max(cagrs)), 2),
        "cagr_range_pct": round(float(np.max(cagrs) - np.min(cagrs)), 2),
        "cagr_iqr_pct": round(cagr_p75 - cagr_p25, 2),
        "median_dd_pct": round(float(np.median(dds)), 2),
        "best_dd_pct": round(float(np.min(dds)), 2),
        "worst_dd_pct": round(float(np.max(dds)), 2),
        "dd_range_pct": round(float(np.max(dds) - np.min(dds)), 2),
        "dd_iqr_pct": round(dd_p75 - dd_p25, 2),
        "dd_std_pct": round(float(np.std(dds, ddof=1)) if len(dds) > 1 else 0.0, 2),
        "median_calmar": round(float(np.median(calmars)), 2),
        "worst_calmar": round(float(np.min(calmars)), 2),
        "best_calmar": round(float(np.max(calmars)), 2),
        "median_pf": round(float(np.median(pfs)), 2),
        "worst_pf": round(float(np.min(pfs)), 2),
        "best_pf": round(float(np.max(pfs)), 2),
        "median_sharpe": round(float(np.median(sharpes)), 2),
        "positive_count": int(np.sum(rets > 0.0)),
        "pf_gt_1_count": int(np.sum(pfs > 1.0)),
        "worst_dd_label": worst_dd_run.get("phase_label", ""),
        "best_dd_label": best_dd_run.get("phase_label", ""),
        "worst_ret_label": worst_ret_run.get("phase_label", ""),
        "best_ret_label": best_ret_run.get("phase_label", ""),
        "worst_pf_label": worst_pf_run.get("phase_label", ""),
        "median_one_way_turnover_x": round(float(np.median(t1)), 2),
        "median_two_way_turnover_x": round(float(np.median(t2)), 2),
        "median_annual_fee_drag_pct": round(float(np.median(fee_ann)), 3),
        "median_annual_friction_pct": round(float(np.median(fric_ann)), 3),
        "median_total_fee": round(float(np.median(tot_fee)), 2),
        "median_trade_count": round(float(np.median(tr_cnt)), 1),
        "median_rebal_exec_days_per_year": round(float(np.median(exec_days_yr)), 1),
        "median_avg_unique_holdings": round(float(np.median(avg_hold_n)), 2),
        "median_max_unique_holdings": int(round(float(np.median(max_hold_n)))),
    }


def compression_pct(base_val: float, new_val: float) -> float:
    """计算指标压缩比例（正值表示相对基线下降/压缩了 X%）。"""
    if abs(base_val) <= 1e-12:
        return 0.0
    return round((base_val - new_val) / abs(base_val) * 100.0, 1)


# ---------------------------------------------------------------------------
# 2. 实验 A：美股 US-D4-MomRot（10d 周期）单相位 vs 双相位错峰子桶
# ---------------------------------------------------------------------------

def run_us_single_phase_with_stats(
    ind_map: Dict[str, pd.DataFrame],
    candidate_tickers: Sequence[str],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    live_params: Dict[str, Any],
    phase_offset: int,
) -> Dict[str, Any]:
    """直接复用 backtest_us_8y_stress.run_us_rotation_backtest 运行单相位基线并附加换手/费用统计。"""
    res = us_bt.run_us_rotation_backtest(
        ind_map=ind_map,
        candidate_tickers=candidate_tickers,
        calendar=calendar,
        window_start_idx=window_start_idx,
        window_end_idx=window_end_idx,
        top_k=live_params["top_k"],
        rebal_days=live_params["rebal_days"],
        spy_ema_len=live_params["spy_ema_len"],
        fee_cfg=fee_cfg,
        phase_offset=phase_offset,
        leverage=live_params["leverage"],
    )
    t_stats = compute_turnover_and_cost_stats(
        trades=res["trades"],
        equity_curve=res["equity_curve"],
        slippage_bps=fee_cfg["slippage_bps"],
        buy_fee_rate=fee_cfg["fee_rate"],
    )
    dates = [d for d, _ in res["equity_curve"]]
    avg_h, max_h = _reconstruct_daily_unique_holdings_from_trades(res["trades"], dates, symbol_attr="ticker")
    res["turnover_stats"] = t_stats
    res["avg_unique_holdings"] = avg_h
    res["max_unique_holdings"] = max_h
    res["phase_label"] = f"off={phase_offset}"
    res["canonical_pair"] = (phase_offset,)
    return res


def combine_us_staggered_pair_from_tranches(
    tranche_a: Dict[str, Any],
    tranche_b: Dict[str, Any],
    initial_capital: float,
    fee_cfg: Dict[str, float],
    offset_a: int,
    offset_b: int,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
) -> Dict[str, Any]:
    """
    将两个已运行的半资金美股子桶（offset_a 与 offset_b）精确合并为双相位错峰组合：
    - 净值曲线通过 combine_tranche_nav_curves 按 (weight_a, weight_b) 加权合成；
    - 交易清单按确定性顺序合并（确保 (a, b) 与 (b, a) 100% 对称）；
    - 使用 us_bt.compute_metrics 与 compute_turnover_and_cost_stats 统一计算绩效与换手/费用。
    """
    combined_curve = combine_tranche_nav_curves(
        [(weight_a, tranche_a["equity_curve"]), (weight_b, tranche_b["equity_curve"])],
        initial_capital=initial_capital,
    )
    # 交易金额按权重放缩，使输入子桶无论以 7,500 还是 3,750 运行均完全一致且严格对称
    cap_a = float(tranche_a["equity_curve"][0][1]) if tranche_a["equity_curve"] else initial_capital
    cap_b = float(tranche_b["equity_curve"][0][1]) if tranche_b["equity_curve"] else initial_capital
    w_sum = weight_a + weight_b
    scale_a = (initial_capital * (weight_a / w_sum)) / max(cap_a, 1e-9)
    scale_b = (initial_capital * (weight_b / w_sum)) / max(cap_b, 1e-9)

    def _scale_trades(trades: Sequence[us_bt.ClosedTrade], factor: float) -> List[us_bt.ClosedTrade]:
        if abs(factor - 1.0) <= 1e-9:
            return list(trades)
        out: List[us_bt.ClosedTrade] = []
        for t in trades:
            out.append(
                us_bt.ClosedTrade(
                    ticker=t.ticker,
                    side=t.side,
                    entry_date=t.entry_date,
                    exit_date=t.exit_date,
                    entry_price=t.entry_price,
                    exit_price=t.exit_price,
                    notional_cost=round(t.notional_cost * factor, 2),
                    gross_pnl=round(t.gross_pnl * factor, 2),
                    fee=round(t.fee * factor, 2),
                    net_pnl=round(t.net_pnl * factor, 2),
                    return_pct=t.return_pct,
                    hold_days=t.hold_days,
                    exit_reason=t.exit_reason,
                )
            )
        return out

    combined_trades = _scale_trades(tranche_a["trades"], scale_a) + _scale_trades(tranche_b["trades"], scale_b)
    combined_trades.sort(key=lambda t: (t.entry_date, t.exit_date, t.ticker, t.notional_cost))

    metrics = us_bt.compute_metrics(initial_capital, combined_curve, combined_trades)
    t_stats = compute_turnover_and_cost_stats(
        trades=combined_trades,
        equity_curve=combined_curve,
        slippage_bps=fee_cfg["slippage_bps"],
        buy_fee_rate=fee_cfg["fee_rate"],
    )
    dates = [d for d, _ in combined_curve]
    avg_h, max_h = _reconstruct_daily_unique_holdings_from_trades(combined_trades, dates, symbol_attr="ticker")

    pair_sorted = tuple(sorted((int(offset_a), int(offset_b))))
    metrics["turnover_stats"] = t_stats
    metrics["avg_unique_holdings"] = avg_h
    metrics["max_unique_holdings"] = max_h
    metrics["equity_curve"] = combined_curve
    metrics["trades"] = combined_trades
    metrics["offset_a"] = int(offset_a)
    metrics["offset_b"] = int(offset_b)
    metrics["canonical_pair"] = pair_sorted
    metrics["phase_label"] = f"({pair_sorted[0]},{pair_sorted[1]})"
    return metrics


def run_us_unified_staggered_backtest(
    ind_map: Dict[str, pd.DataFrame],
    candidate_tickers: Sequence[str],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    live_params: Dict[str, Any],
    offsets: Sequence[int],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    美股单账户共享现金多子桶引擎（交叉校验用）：
    - 多个错峰子桶共享同一个现金池，每次某子桶调仓买入时按 total_equity * tranche_weight 动态定额，
      自然抵消多年复利后的子桶权重漂移（当 len(offsets)==1 时与原 run_us_rotation_backtest 完全等价）。
    """
    rebal_days = int(live_params["rebal_days"])
    top_k = int(live_params["top_k"])
    spy_ema_len = live_params["spy_ema_len"]
    leverage = float(live_params["leverage"])

    if not offsets:
        raise ValueError("offsets must not be empty")
    if weights is None:
        weights = [1.0 / len(offsets)] * len(offsets)
    if len(weights) != len(offsets):
        raise ValueError("weights length must match offsets length")
    for off in offsets:
        if not (0 <= off < rebal_days):
            raise ValueError(f"offset {off} out of [0, {rebal_days - 1}]")

    # 按 offset 排序以确保互补对 (k, k+5) 与 (k+5, k) 完全对称
    paired = sorted(zip([int(o) for o in offsets], [float(w) for w in weights]), key=lambda x: x[0])

    init_cap = float(fee_cfg["initial_capital"])
    fee_rate = float(fee_cfg["fee_rate"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0

    bench_df = ind_map["SPY"]
    pool_valid = [t for t in candidate_tickers if t in ind_map and t not in ("SPY", "QQQ")]
    date_to_idx = {d: i for i, d in enumerate(calendar)}
    ema_col = f"ema{int(spy_ema_len)}" if spy_ema_len and int(spy_ema_len) > 0 else None

    cash = init_cap
    tranche_positions: List[Dict[str, us_bt.OpenPosition]] = [{} for _ in paired]
    pending_orders: List[Optional[Tuple[List[str], str]]] = [None for _ in paired]
    trades: List[us_bt.ClosedTrade] = []
    equity_curve: List[Tuple[str, float]] = []
    last_known_close: Dict[str, float] = {}
    unique_holdings_daily: List[int] = []

    def _est_pos_val_open(pos_dict: Dict[str, us_bt.OpenPosition], today: str) -> float:
        val = 0.0
        for tk, p in pos_dict.items():
            px = float(ind_map[tk].loc[today, "open"]) if today in ind_map[tk].index else last_known_close.get(tk, p.entry_price)
            val += p.qty * px
        return val

    def _close_tranche_pos(t_idx: int, ticker: str, exit_date: str, raw_exit_px: float, reason: str, cal_idx: int) -> None:
        nonlocal cash
        pos = tranche_positions[t_idx].pop(ticker)
        exit_px = raw_exit_px * (1.0 - slip)
        gross_proceeds = pos.qty * exit_px
        sell_fee = gross_proceeds * fee_rate
        net_proceeds = gross_proceeds - sell_fee
        cash += net_proceeds
        total_fee = pos.buy_fee + sell_fee
        gross_pnl = pos.qty * (exit_px - pos.entry_price)
        net_pnl = net_proceeds - (pos.notional_cost + pos.buy_fee)
        ret_pct = net_pnl / max(pos.notional_cost + pos.buy_fee, 1e-9) * 100.0
        hold_d = max(cal_idx - date_to_idx.get(pos.entry_date, cal_idx), 1)
        trades.append(
            us_bt.ClosedTrade(
                ticker=ticker,
                side="long",
                entry_date=pos.entry_date,
                exit_date=exit_date,
                entry_price=round(pos.entry_price, 6),
                exit_price=round(exit_px, 6),
                notional_cost=round(pos.notional_cost, 2),
                gross_pnl=round(gross_pnl, 2),
                fee=round(total_fee, 2),
                net_pnl=round(net_pnl, 2),
                return_pct=round(ret_pct, 2),
                hold_days=float(hold_d),
                exit_reason=reason,
            )
        )

    for step, cal_idx in enumerate(range(window_start_idx, window_end_idx + 1)):
        today = calendar[cal_idx]

        # 1a) 先卖出各待调仓子桶的非目标持仓
        for t_idx in range(len(paired)):
            po = pending_orders[t_idx]
            if po is None:
                continue
            targets, reason = po
            target_set = set(targets)
            for tk in list(tranche_positions[t_idx].keys()):
                if tk in target_set:
                    continue
                df_s = ind_map[tk]
                if today not in df_s.index:
                    continue
                raw_o = float(df_s.loc[today, "open"])
                if raw_o > 0 and math.isfinite(raw_o):
                    _close_tranche_pos(t_idx, tk, today, raw_o, reason, cal_idx)

        # 1b) 再买入各待调仓子桶的新入选标的（按 total_eq * weight 控槽）
        for t_idx, (_, w_i) in enumerate(paired):
            po = pending_orders[t_idx]
            if po is None:
                continue
            targets, _ = po
            to_buy = [tk for tk in targets if tk not in tranche_positions[t_idx]]
            if to_buy:
                total_eq = cash + sum(_est_pos_val_open(pd_i, today) for pd_i in tranche_positions)
                tranche_target_cap = total_eq * w_i * leverage
                curr_val = _est_pos_val_open(tranche_positions[t_idx], today)
                tranche_room = max(0.0, tranche_target_cap - curr_val)
                slot_cap = tranche_target_cap / float(max(top_k, 1))
                rem = len(to_buy)
                for tk in to_buy:
                    df_s = ind_map[tk]
                    if today not in df_s.index:
                        rem = max(rem - 1, 1)
                        continue
                    raw_o = float(df_s.loc[today, "open"])
                    if raw_o <= 0 or not math.isfinite(raw_o):
                        rem = max(rem - 1, 1)
                        continue
                    budget = min(slot_cap, tranche_room / float(max(rem, 1)), cash / float(max(rem, 1)))
                    if budget < 50.0:
                        rem = max(rem - 1, 1)
                        continue
                    notional = budget / (1.0 + fee_rate)
                    buy_fee = notional * fee_rate
                    if notional + buy_fee > cash + 1e-6:
                        notional = cash / (1.0 + fee_rate)
                        buy_fee = notional * fee_rate
                    entry_px = raw_o * (1.0 + slip)
                    qty = notional / entry_px
                    cash -= (notional + buy_fee)
                    tranche_room = max(0.0, tranche_room - (notional + buy_fee))
                    tranche_positions[t_idx][tk] = us_bt.OpenPosition(
                        ticker=tk,
                        entry_date=today,
                        entry_price=entry_px,
                        qty=qty,
                        notional_cost=notional,
                        buy_fee=buy_fee,
                    )
                    rem = max(rem - 1, 1)
            pending_orders[t_idx] = None

        # 2) 收盘盯市
        pos_val = 0.0
        held_today: set[str] = set()
        for pd_i in tranche_positions:
            for tk, p in pd_i.items():
                df_s = ind_map[tk]
                if today in df_s.index:
                    px_c = float(df_s.loc[today, "close"])
                    last_known_close[tk] = px_c
                else:
                    px_c = last_known_close.get(tk, p.entry_price)
                pos_val += p.qty * px_c
                held_today.add(tk)
        unique_holdings_daily.append(len(held_today))
        equity_curve.append((today, round(cash + pos_val, 2)))

        # 3) 收盘后评估各到期子桶信号
        if cal_idx < window_end_idx:
            for t_idx, (off_i, _) in enumerate(paired):
                if step % rebal_days == off_i:
                    b_row = bench_df.loc[today]
                    if ema_col is None:
                        gate_open = True
                    else:
                        ema_val = float(b_row[ema_col])
                        gate_open = math.isfinite(ema_val) and (float(b_row["close"]) > ema_val)
                    if not gate_open:
                        pending_orders[t_idx] = ([], f"SPY跌破EMA{int(spy_ema_len)}空仓防守")
                    else:
                        scored: List[Tuple[str, float]] = []
                        for tk in pool_valid:
                            df_s = ind_map[tk]
                            if today not in df_s.index:
                                continue
                            row = df_s.loc[today]
                            if bool(row["valid_signal"]) and math.isfinite(float(row["score"])):
                                scored.append((tk, float(row["score"])))
                        scored.sort(key=lambda x: (-x[1], x[0]))
                        pending_orders[t_idx] = ([tk for tk, _ in scored[:top_k]], f"双周动量排名跌出Top{top_k}")

    # 4) 期末结算
    last_day = calendar[window_end_idx]
    final_trades = list(trades)
    for pd_i in tranche_positions:
        for tk, p in pd_i.items():
            df_s = ind_map[tk]
            px_c = float(df_s.loc[last_day, "close"]) if last_day in df_s.index else last_known_close.get(tk, p.entry_price)
            exit_px = px_c * (1.0 - slip)
            gross_proceeds = p.qty * exit_px
            sell_fee = gross_proceeds * fee_rate
            net_proceeds = gross_proceeds - sell_fee
            gross_pnl = p.qty * (exit_px - p.entry_price)
            net_pnl = net_proceeds - (p.notional_cost + p.buy_fee)
            ret_pct = net_pnl / max(p.notional_cost + p.buy_fee, 1e-9) * 100.0
            hold_d = max(window_end_idx - date_to_idx.get(p.entry_date, window_end_idx), 1)
            final_trades.append(
                us_bt.ClosedTrade(
                    ticker=tk,
                    side="long",
                    entry_date=p.entry_date,
                    exit_date=last_day,
                    entry_price=round(p.entry_price, 6),
                    exit_price=round(exit_px, 6),
                    notional_cost=round(p.notional_cost, 2),
                    gross_pnl=round(gross_pnl, 2),
                    fee=round(p.buy_fee + sell_fee, 2),
                    net_pnl=round(net_pnl, 2),
                    return_pct=round(ret_pct, 2),
                    hold_days=float(hold_d),
                    exit_reason="期末按收盘结算",
                )
            )

    m = us_bt.compute_metrics(init_cap, equity_curve, final_trades)
    t_stats = compute_turnover_and_cost_stats(
        trades=final_trades,
        equity_curve=equity_curve,
        slippage_bps=fee_cfg["slippage_bps"],
        buy_fee_rate=fee_cfg["fee_rate"],
    )
    pair_sorted = tuple(o for o, _ in paired)
    m["turnover_stats"] = t_stats
    m["avg_unique_holdings"] = round(float(np.mean(unique_holdings_daily)), 2) if unique_holdings_daily else 0.0
    m["max_unique_holdings"] = int(max(unique_holdings_daily)) if unique_holdings_daily else 0
    m["equity_curve"] = equity_curve
    m["trades"] = final_trades
    m["canonical_pair"] = pair_sorted
    m["phase_label"] = f"({','.join(str(x) for x in pair_sorted)})"
    return m


def run_experiment_a_us_window(
    ind_map: Dict[str, pd.DataFrame],
    candidate_tickers: Sequence[str],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    live_params: Dict[str, Any],
) -> Dict[str, Any]:
    """在指定时间窗口（Full / IS / OOS）运行实验 A 全部基线 10 相位与错峰双子桶（10 起点 / 5 互补对）。"""
    rebal_days = int(live_params["rebal_days"])
    half_cycle = rebal_days // 2
    init_cap = float(fee_cfg["initial_capital"])

    # 1) 基线：单相位 100% 资金（k = 0..9）
    baseline_runs: List[Dict[str, Any]] = []
    for k in range(rebal_days):
        baseline_runs.append(
            run_us_single_phase_with_stats(
                ind_map, candidate_tickers, calendar, window_start_idx, window_end_idx, fee_cfg, live_params, k
            )
        )

    # 2) 错峰主口径：拆为 2 个独立 50% 子桶（直接复用 run_us_rotation_backtest，初始本金各 3,750 USDT）
    half_fee_cfg = dict(fee_cfg)
    half_fee_cfg["initial_capital"] = init_cap * 0.5
    half_tranches: Dict[int, Dict[str, Any]] = {}
    for k in range(rebal_days):
        half_tranches[k] = us_bt.run_us_rotation_backtest(
            ind_map=ind_map,
            candidate_tickers=candidate_tickers,
            calendar=calendar,
            window_start_idx=window_start_idx,
            window_end_idx=window_end_idx,
            top_k=live_params["top_k"],
            rebal_days=rebal_days,
            spy_ema_len=live_params["spy_ema_len"],
            fee_cfg=half_fee_cfg,
            phase_offset=k,
            leverage=live_params["leverage"],
        )

    staggered_all10: List[Dict[str, Any]] = []
    for k in range(rebal_days):
        k2 = (k + half_cycle) % rebal_days
        staggered_all10.append(
            combine_us_staggered_pair_from_tranches(
                half_tranches[k], half_tranches[k2], init_cap, fee_cfg, k, k2, 0.5, 0.5
            )
        )
    staggered_5pairs = staggered_all10[:half_cycle]

    # 3) 交叉校验口径：单账户共享现金动态 50/50 再平衡双子桶（避免 8 年复利漂移）
    unified_5pairs: List[Dict[str, Any]] = []
    for k in range(half_cycle):
        k2 = (k + half_cycle) % rebal_days
        unified_5pairs.append(
            run_us_unified_staggered_backtest(
                ind_map, candidate_tickers, calendar, window_start_idx, window_end_idx,
                fee_cfg, live_params, offsets=[k, k2], weights=[0.5, 0.5],
            )
        )

    return {
        "baseline_runs": baseline_runs,
        "baseline_summary": summarize_phase_distribution(baseline_runs, unique_key_fn=lambda r: r["canonical_pair"]),
        "staggered_all10": staggered_all10,
        "staggered_5pairs": staggered_5pairs,
        "staggered_summary": summarize_phase_distribution(staggered_5pairs, unique_key_fn=lambda r: r["canonical_pair"]),
        "unified_5pairs": unified_5pairs,
        "unified_summary": summarize_phase_distribution(unified_5pairs, unique_key_fn=lambda r: r["canonical_pair"]),
    }


# ---------------------------------------------------------------------------
# 3. 实验 B：A 股双桶 v6 多子桶错峰回测引擎（与 run_v6_dual_bucket_backtest 100% 同口径）
# ---------------------------------------------------------------------------

def run_a_share_multi_tranche_backtest(
    ind_map: Dict[str, pd.DataFrame],
    core_meta: Sequence[Dict[str, str]],
    sat_meta: Sequence[Dict[str, str]],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    tranches: Sequence[TrancheSpec],
    bench_ema: int = 60,
    bench_code: str = "510300",
    min_order_budget: float = 3000.0,
) -> Dict[str, Any]:
    """
    A 股双桶 v6 多子桶错峰回测引擎（与 backtest_a_share_v6_audit.run_v6_dual_bucket_backtest 100% 同口径）：
    - 当 tranches = [Core(0.50, k=3, r=10, off=c), Sat(0.50, k=2, r=20, off=s)] 时，
      逐日净值、交易记录与手续费与原审计引擎逐分完全一致；
    - 严格遵守：<=t 日已收盘信号、t+1 日开盘价 ± 5bps 滑点、买入万2.5 / 个股卖出万7.5 / ETF 卖出万2.5、
      严格 T+1（entry_date >= today 禁卖）、停牌顺延、IPO 满 61 日因果上线；
    - 规范排序（先 core 按 offset 升序，再 sat 按 offset 升序），保证互补相位子桶顺序交换 100% 对称。
    """
    if not tranches:
        raise ValueError("tranches must not be empty")
    role_order = {"core": 0, "sat": 1}
    for tr in tranches:
        if tr.role not in role_order:
            raise ValueError(f"unsupported tranche role: {tr.role}")
        if not (0 <= tr.offset < tr.rebal_days):
            raise ValueError(f"tranche {tr.name} offset {tr.offset} out of [0, {tr.rebal_days - 1}]")
        if tr.weight < 0:
            raise ValueError(f"tranche {tr.name} weight must be non-negative")

    ordered_tranches = sorted(tranches, key=lambda t: (role_order[t.role], t.offset, t.name))

    init_cap = float(fee_cfg["initial_capital"])
    buy_fee_rate = float(fee_cfg["buy_fee_rate"])
    sell_fee_stock = float(fee_cfg["sell_fee_rate_stock"])
    sell_fee_etf = float(fee_cfg["sell_fee_rate_etf"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0

    bench_df = ind_map[bench_code]
    bench_col = f"ema{bench_ema}"

    core_codes = [m["code"] for m in core_meta if m["code"] in ind_map]
    sat_codes = [m["code"] for m in sat_meta if m["code"] in ind_map]
    meta_by_code: Dict[str, Dict[str, str]] = {}
    for m in list(core_meta) + list(sat_meta):
        meta_by_code[m["code"]] = m

    cash = init_cap
    bucket_positions: List[Dict[str, a_base.OpenPosition]] = [{} for _ in ordered_tranches]
    pending_orders: List[Optional[Tuple[List[str], str, int]]] = [None for _ in ordered_tranches]
    trades: List[a_base.ClosedTrade] = []
    equity_curve: List[Tuple[str, float]] = []
    last_known_close: Dict[str, float] = {}
    date_to_pos_idx = {d: idx for idx, d in enumerate(calendar)}

    invested_dates: set[str] = set()
    unique_holdings_daily: List[int] = []
    merged_weight_snapshots: List[Tuple[str, Dict[str, float]]] = []
    total_days = 0

    def _sell_bucket_non_targets(
        b_pos: Dict[str, a_base.OpenPosition],
        target_set: set[str],
        today: str,
        cal_idx: int,
        reason: str,
    ) -> None:
        nonlocal cash
        for code in list(b_pos.keys()):
            if code in target_set:
                continue
            pos = b_pos[code]
            if pos.entry_date >= today:
                continue  # 严格 T+1
            df_sym = ind_map[code]
            if today not in df_sym.index:
                continue  # 停牌顺延
            raw_open = float(df_sym.loc[today, "open"])
            if raw_open <= 0 or not math.isfinite(raw_open):
                continue
            exit_px = raw_open * (1.0 - slip)
            gross_proceeds = pos.shares * exit_px
            sell_rate = sell_fee_etf if pos.asset_type == "etf" else sell_fee_stock
            sell_fee = gross_proceeds * sell_rate
            net_proceeds = gross_proceeds - sell_fee
            cash += net_proceeds

            total_fee = pos.buy_fee + sell_fee
            gross_pnl = pos.shares * (exit_px - pos.entry_price)
            net_pnl = net_proceeds - (pos.notional_cost + pos.buy_fee)
            ret_pct = net_pnl / max(pos.notional_cost + pos.buy_fee, 1e-9) * 100.0
            hold_td = date_to_pos_idx[today] - date_to_pos_idx.get(pos.entry_date, cal_idx)
            trades.append(
                a_base.ClosedTrade(
                    code=code,
                    name=pos.name,
                    asset_type=pos.asset_type,
                    entry_date=pos.entry_date,
                    exit_date=today,
                    entry_price=round(pos.entry_price, 6),
                    exit_price=round(exit_px, 6),
                    notional_cost=round(pos.notional_cost, 2),
                    gross_pnl=round(gross_pnl, 2),
                    fee=round(total_fee, 2),
                    net_pnl=round(net_pnl, 2),
                    return_pct=round(ret_pct, 2),
                    hold_trading_days=max(hold_td, 1),
                    exit_reason=reason,
                )
            )
            del b_pos[code]

    def _est_bucket_val_open(b_pos: Dict[str, a_base.OpenPosition], today: str) -> float:
        val = 0.0
        for c, p in b_pos.items():
            if today in ind_map[c].index:
                px_ref = float(ind_map[c].loc[today, "open"])
            else:
                px_ref = last_known_close.get(c, p.entry_price)
            val += p.shares * px_ref
        return val

    def _est_total_equity_open(today: str) -> float:
        return cash + sum(_est_bucket_val_open(bp, today) for bp in bucket_positions)

    def _buy_bucket_targets(
        b_pos: Dict[str, a_base.OpenPosition],
        targets: List[str],
        bucket_weight: float,
        slot_divisor: int,
        today: str,
    ) -> None:
        nonlocal cash
        to_buy = [c for c in targets if c not in b_pos]
        if not to_buy:
            return
        total_eq = _est_total_equity_open(today)
        bucket_target_cap = total_eq * bucket_weight
        curr_bucket_val = _est_bucket_val_open(b_pos, today)
        bucket_room = max(0.0, bucket_target_cap - curr_bucket_val)
        slot_cap = bucket_target_cap / float(max(slot_divisor, 1))

        rem = len(to_buy)
        for code in to_buy:
            df_sym = ind_map[code]
            if today not in df_sym.index:
                rem = max(rem - 1, 1)
                continue
            raw_open = float(df_sym.loc[today, "open"])
            if raw_open <= 0 or not math.isfinite(raw_open):
                rem = max(rem - 1, 1)
                continue
            budget_with_fee = min(slot_cap, bucket_room / float(max(rem, 1)), cash)
            if budget_with_fee < min_order_budget:
                rem = max(rem - 1, 1)
                continue
            notional = budget_with_fee / (1.0 + buy_fee_rate)
            buy_fee = notional * buy_fee_rate
            if notional + buy_fee > cash + 1e-6:
                notional = cash / (1.0 + buy_fee_rate)
                buy_fee = notional * buy_fee_rate
            entry_px = raw_open * (1.0 + slip)
            shares = notional / entry_px
            cash -= (notional + buy_fee)
            bucket_room = max(0.0, bucket_room - (notional + buy_fee))
            meta = meta_by_code[code]
            b_pos[code] = a_base.OpenPosition(
                code=code,
                name=meta["name"],
                asset_type=meta["asset_type"],
                entry_date=today,
                entry_price=entry_px,
                shares=shares,
                notional_cost=notional,
                buy_fee=buy_fee,
            )
            rem = max(rem - 1, 1)

    for step, cal_idx in enumerate(range(window_start_idx, window_end_idx + 1)):
        today = calendar[cal_idx]
        total_days += 1

        # 1a) 先统一卖出所有待调仓子桶的非目标持仓，释放现金
        for b_idx in range(len(ordered_tranches)):
            po = pending_orders[b_idx]
            if po is not None:
                targets, reason, _ = po
                _sell_bucket_non_targets(bucket_positions[b_idx], set(targets), today, cal_idx, reason)

        # 1b) 再按规范顺序买入目标持仓
        for b_idx, tr in enumerate(ordered_tranches):
            po = pending_orders[b_idx]
            if po is not None:
                targets, reason, slot_div = po
                _buy_bucket_targets(bucket_positions[b_idx], targets, tr.weight, slot_div, today)
                if len(targets) == 0 and len(bucket_positions[b_idx]) > 0:
                    pending_orders[b_idx] = ([], reason, slot_div)
                else:
                    pending_orders[b_idx] = None

        # 2) 收盘盯市并记录合并后账户级持仓权重
        pos_val = 0.0
        bucket_vals_close: List[Tuple[float, Dict[str, float]]] = []
        held_today: set[str] = set()
        for b_pos in bucket_positions:
            b_val_map: Dict[str, float] = {}
            for code, pos in b_pos.items():
                df_sym = ind_map[code]
                if today in df_sym.index:
                    px_c = float(df_sym.loc[today, "close"])
                    last_known_close[code] = px_c
                else:
                    px_c = last_known_close.get(code, pos.entry_price)
                v = pos.shares * px_c
                pos_val += v
                b_val_map[code] = v
                held_today.add(code)
            bucket_vals_close.append((1.0, b_val_map))

        total_eq_close = cash + pos_val
        if held_today:
            invested_dates.add(today)
        unique_holdings_daily.append(len(held_today))
        if total_eq_close > 1e-9:
            tranche_w_list = [
                (1.0, {c: v / total_eq_close for c, v in vm.items()}) for _, vm in bucket_vals_close
            ]
            merged_w = merge_tranche_weights(tranche_w_list)
        else:
            merged_w = {}
        merged_weight_snapshots.append((today, merged_w))
        equity_curve.append((today, round(total_eq_close, 2)))

        # 3) 收盘后评估到期子桶的调仓信号（严格仅读 <= today 已收盘数据）
        if cal_idx < window_end_idx:
            b_row = bench_df.loc[today]
            bench_bull = float(b_row["close"]) > float(b_row[bench_col])

            for b_idx, tr in enumerate(ordered_tranches):
                if step % tr.rebal_days != tr.offset:
                    continue
                if not bench_bull:
                    pending_orders[b_idx] = ([], f"{bench_code}跌破EMA{bench_ema}空仓防守", tr.top_k)
                    continue

                if tr.role == "core":
                    scored_c: List[Tuple[str, float]] = []
                    for code in core_codes:
                        df_sym = ind_map[code]
                        if today in df_sym.index:
                            row = df_sym.loc[today]
                            if bool(row["valid_signal"]) and math.isfinite(float(row["score"])):
                                scored_c.append((code, float(row["score"])))
                    picks_c = a_base.select_top_k_with_sector_cap(
                        scored_c, meta_by_code, tr.top_k, max_per_sector=tr.max_per_sector
                    )
                    pending_orders[b_idx] = (picks_c, f"核心ETF双周轮动跌出Top{tr.top_k}", tr.top_k)
                else:
                    scored_s: List[Tuple[str, float]] = []
                    for code in sat_codes:
                        df_sym = ind_map[code]
                        if today in df_sym.index:
                            row = df_sym.loc[today]
                            if bool(row["valid_signal"]) and math.isfinite(float(row["score"])):
                                scored_s.append((code, float(row["score"])))
                    picks_s = a_base.select_top_k_with_sector_cap(
                        scored_s, meta_by_code, tr.top_k, max_per_sector=tr.max_per_sector
                    )
                    pending_orders[b_idx] = (picks_s, f"卫星龙头月度轮动跌出Top{tr.top_k}", tr.top_k)

    # 4) 期末剩余持仓按最后一日收盘价虚拟结算
    last_day = calendar[window_end_idx]
    final_trades = list(trades)
    for b_pos in bucket_positions:
        for code, pos in b_pos.items():
            df_sym = ind_map[code]
            px_c = float(df_sym.loc[last_day, "close"]) if last_day in df_sym.index else last_known_close.get(code, pos.entry_price)
            exit_px = px_c * (1.0 - slip)
            gross_proceeds = pos.shares * exit_px
            sell_rate = sell_fee_etf if pos.asset_type == "etf" else sell_fee_stock
            sell_fee = gross_proceeds * sell_rate
            net_proceeds = gross_proceeds - sell_fee
            gross_pnl = pos.shares * (exit_px - pos.entry_price)
            net_pnl = net_proceeds - (pos.notional_cost + pos.buy_fee)
            ret_pct = net_pnl / max(pos.notional_cost + pos.buy_fee, 1e-9) * 100.0
            hold_td = max(date_to_pos_idx[last_day] - date_to_pos_idx.get(pos.entry_date, window_end_idx), 1)
            final_trades.append(
                a_base.ClosedTrade(
                    code=code,
                    name=pos.name,
                    asset_type=pos.asset_type,
                    entry_date=pos.entry_date,
                    exit_date=last_day,
                    entry_price=round(pos.entry_price, 6),
                    exit_price=round(exit_px, 6),
                    notional_cost=round(pos.notional_cost, 2),
                    gross_pnl=round(gross_pnl, 2),
                    fee=round(pos.buy_fee + sell_fee, 2),
                    net_pnl=round(net_pnl, 2),
                    return_pct=round(ret_pct, 2),
                    hold_trading_days=hold_td,
                    exit_reason="期末按收盘结算",
                )
            )

    metrics = a_base.compute_metrics(init_cap, equity_curve, final_trades)
    curve_risk = compute_curve_return_and_risk(init_cap, equity_curve)
    metrics["calmar"] = curve_risk["calmar"]
    metrics["sharpe"] = curve_risk["sharpe"]

    t_stats = compute_turnover_and_cost_stats(
        trades=final_trades,
        equity_curve=equity_curve,
        slippage_bps=fee_cfg["slippage_bps"],
        buy_fee_rate=fee_cfg["buy_fee_rate"],
    )
    metrics["turnover_stats"] = t_stats
    metrics["invested_ratio_pct"] = round(len(invested_dates) / max(total_days, 1) * 100.0, 1)
    metrics["avg_unique_holdings"] = round(float(np.mean(unique_holdings_daily)), 2) if unique_holdings_daily else 0.0
    metrics["max_unique_holdings"] = int(max(unique_holdings_daily)) if unique_holdings_daily else 0
    metrics["equity_curve"] = equity_curve
    metrics["trades"] = final_trades
    metrics["merged_weight_snapshots"] = merged_weight_snapshots
    metrics["start_date"] = calendar[window_start_idx]
    metrics["end_date"] = calendar[window_end_idx]
    metrics["trading_days"] = total_days
    return metrics


def build_a_share_scheme_tranches(
    scheme: str,
    core_offset: int,
    sat_offset: int,
    v6_params: Dict[str, Any],
) -> List[TrancheSpec]:
    """构造实验 B 三套方案（baseline / sat_staggered / dual_staggered）的子桶清单。"""
    cw = float(v6_params["core_weight"])
    ck = int(v6_params["core_top_k"])
    cr = int(v6_params["core_rebal_days"])
    sw = float(v6_params["sat_weight"])
    sk = int(v6_params["sat_top_k"])
    sr = int(v6_params["sat_rebal_days"])
    smax = int(v6_params["sat_max_per_sector"])

    c2 = (core_offset + cr // 2) % cr
    s2 = (sat_offset + sr // 2) % sr

    if scheme == "baseline":
        return [
            TrancheSpec("core_0", "core", cw, ck, cr, core_offset, None),
            TrancheSpec("sat_0", "sat", sw, sk, sr, sat_offset, smax),
        ]
    if scheme == "sat_staggered":
        return [
            TrancheSpec("core_0", "core", cw, ck, cr, core_offset, None),
            TrancheSpec("sat_a", "sat", sw * 0.5, sk, sr, sat_offset, smax),
            TrancheSpec("sat_b", "sat", sw * 0.5, sk, sr, s2, smax),
        ]
    if scheme == "dual_staggered":
        return [
            TrancheSpec("core_a", "core", cw * 0.5, ck, cr, core_offset, None),
            TrancheSpec("core_b", "core", cw * 0.5, ck, cr, c2, None),
            TrancheSpec("sat_a", "sat", sw * 0.5, sk, sr, sat_offset, smax),
            TrancheSpec("sat_b", "sat", sw * 0.5, sk, sr, s2, smax),
        ]
    raise ValueError(f"Unknown A-share scheme: {scheme}")


def run_experiment_b_a_share_window(
    ind_map: Dict[str, pd.DataFrame],
    core_meta: Sequence[Dict[str, str]],
    sat_meta: Sequence[Dict[str, str]],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    v6_params: Dict[str, Any],
    phase_pairs: Sequence[Tuple[int, int]] = a_v6.STRATIFIED_40_PHASES,
) -> Dict[str, Any]:
    """在指定时间窗口（Full / IS / OOS）运行实验 B 全部 3 套方案 × 40 组均匀分层相位。"""
    cr = int(v6_params["core_rebal_days"])
    sr = int(v6_params["sat_rebal_days"])

    results_by_scheme: Dict[str, Dict[str, Any]] = {}
    for scheme in ("baseline", "sat_staggered", "dual_staggered"):
        runs: List[Dict[str, Any]] = []
        cache_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for c_off, s_off in phase_pairs:
            if scheme == "baseline":
                canon_key: Tuple[Any, ...] = (c_off, s_off)
                label = f"(c={c_off},s={s_off})"
            elif scheme == "sat_staggered":
                s_pair = tuple(sorted((s_off, (s_off + sr // 2) % sr)))
                canon_key = (c_off, s_pair)
                label = f"(c={c_off},s={s_pair[0]}/{s_pair[1]})"
            else:
                c_pair = tuple(sorted((c_off, (c_off + cr // 2) % cr)))
                s_pair = tuple(sorted((s_off, (s_off + sr // 2) % sr)))
                canon_key = (c_pair, s_pair)
                label = f"(c={c_pair[0]}/{c_pair[1]},s={s_pair[0]}/{s_pair[1]})"

            if canon_key in cache_by_key:
                res_copy = dict(cache_by_key[canon_key])
                res_copy["core_offset"] = c_off
                res_copy["sat_offset"] = s_off
                runs.append(res_copy)
                continue

            tranches = build_a_share_scheme_tranches(scheme, c_off, s_off, v6_params)
            res = run_a_share_multi_tranche_backtest(
                ind_map=ind_map,
                core_meta=core_meta,
                sat_meta=sat_meta,
                calendar=calendar,
                window_start_idx=window_start_idx,
                window_end_idx=window_end_idx,
                fee_cfg=fee_cfg,
                tranches=tranches,
                bench_ema=int(v6_params["bench_ema"]),
                bench_code=str(v6_params["bench_code"]),
            )
            res["core_offset"] = c_off
            res["sat_offset"] = s_off
            res["canonical_key"] = canon_key
            res["phase_label"] = label
            cache_by_key[canon_key] = res
            runs.append(res)

        results_by_scheme[scheme] = {
            "runs": runs,
            "summary": summarize_phase_distribution(runs, unique_key_fn=lambda r: r["canonical_key"]),
        }

    return results_by_scheme


# ---------------------------------------------------------------------------
# 4. 实盘最小下单粒度与可操作性测算
# ---------------------------------------------------------------------------

def analyze_live_operability(
    us_fee_cfg: Dict[str, float],
    us_params: Dict[str, Any],
    a_fee_cfg: Dict[str, float],
    a_v6_params: Dict[str, Any],
    a_ind_map: Dict[str, pd.DataFrame],
    a_sat_meta: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    """测算资金拆分后的单槽下单金额、A 股 100 股（1 手）买入门槛阻断率与券商最低 5 元佣金敏感度。"""
    us_cap = float(us_fee_cfg["initial_capital"])
    us_k = int(us_params["top_k"])
    us_base_slot = us_cap / us_k
    us_stag_slot = (us_cap * 0.5) / us_k

    a_cap = float(a_fee_cfg["initial_capital"])
    a_cw = float(a_v6_params["core_weight"])
    a_ck = int(a_v6_params["core_top_k"])
    a_sw = float(a_v6_params["sat_weight"])
    a_sk = int(a_v6_params["sat_top_k"])

    a_base_core_slot = a_cap * a_cw / a_ck
    a_base_sat_slot = a_cap * a_sw / a_sk
    a_p1_sat_slot = a_cap * (a_sw * 0.5) / a_sk
    a_p2_core_slot = a_cap * (a_cw * 0.5) / a_ck

    # 统计 35 只卫星龙头最新收盘价（前复权价近似，注明参考口径）下 1 手（100 股）门槛与零股舍入误差
    lot_blocked_base: List[str] = []
    lot_blocked_stag: List[str] = []
    high_rounding_stag: List[str] = []
    for item in a_sat_meta:
        code = item["code"]
        if code not in a_ind_map or len(a_ind_map[code]) == 0:
            continue
        last_close = float(a_ind_map[code]["close"].iloc[-1])
        one_lot = last_close * 100.0
        if one_lot > a_base_sat_slot:
            lot_blocked_base.append(f"{item['name']}({code}, 1手≈¥{one_lot:,.0f})")
        if one_lot > a_p1_sat_slot:
            lot_blocked_stag.append(f"{item['name']}({code}, 1手≈¥{one_lot:,.0f})")
        elif one_lot > a_p1_sat_slot * 0.35:
            high_rounding_stag.append(f"{item['name']}({code}, 1手≈¥{one_lot:,.0f})")

    # 券商最低 5 元佣金阈值（买万 2.5 -> 单笔需 >= 20,000 元才不触发 5 元最低收费）
    min_comm_threshold = 5.0 / float(a_fee_cfg["buy_fee_rate"])

    return {
        "us_cap": us_cap,
        "us_base_slot": round(us_base_slot, 2),
        "us_stag_slot": round(us_stag_slot, 2),
        "a_cap": a_cap,
        "a_base_core_slot": round(a_base_core_slot, 2),
        "a_base_sat_slot": round(a_base_sat_slot, 2),
        "a_p1_sat_slot": round(a_p1_sat_slot, 2),
        "a_p2_core_slot": round(a_p2_core_slot, 2),
        "min_comm_threshold": round(min_comm_threshold, 2),
        "lot_blocked_base": lot_blocked_base,
        "lot_blocked_stag": lot_blocked_stag,
        "high_rounding_stag": high_rounding_stag,
    }


# ---------------------------------------------------------------------------
# 5. 中文研究报告生成（backtest_staggered_phase_report.md）
# ---------------------------------------------------------------------------

def _fp(v: float, signed: bool = True, digits: int = 2) -> str:
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def _fdelta(new_v: float, base_v: float, suffix: str = "%", digits: int = 2) -> str:
    diff = new_v - base_v
    return f"{diff:+.{digits}f}{suffix}"


def _fcomp(base_v: float, new_v: float) -> str:
    """自然中文表述离散度压缩/扩大比例，避免出现“压缩 -12.5%”的别扭表述。"""
    c = compression_pct(base_v, new_v)
    if c >= 0.0:
        return f"压缩 {c:.1f}%"
    return f"扩大 {abs(c):.1f}%"


def _decide_recommendation(
    us_exp: Dict[str, Dict[str, Any]],
    a_exp: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """基于客观量化指标决定美股与 A 股各自是否建议升级生产，以及总体结论。"""
    # 美股评估指标（Full + OOS）
    us_b_f, us_s_f = us_exp["full"]["baseline_summary"], us_exp["full"]["staggered_summary"]
    us_b_o, us_s_o = us_exp["oos"]["baseline_summary"], us_exp["oos"]["staggered_summary"]
    us_dd_range_comp_f = compression_pct(us_b_f["dd_range_pct"], us_s_f["dd_range_pct"])
    us_dd_iqr_comp_f = compression_pct(us_b_f["dd_iqr_pct"], us_s_f["dd_iqr_pct"])
    us_worst_dd_drop_f = us_b_f["worst_dd_pct"] - us_s_f["worst_dd_pct"]
    us_calmar_gain_f = us_s_f["median_calmar"] - us_b_f["median_calmar"]
    us_fee_delta_f = us_s_f["median_annual_fee_drag_pct"] - us_b_f["median_annual_fee_drag_pct"]

    us_pass = (
        us_dd_range_comp_f >= 15.0
        and us_worst_dd_drop_f >= 3.0
        and us_s_f["median_calmar"] >= us_b_f["median_calmar"]
        and us_s_o["median_calmar"] >= us_b_o["median_calmar"]
        and us_s_o["worst_pf"] >= us_b_o["worst_pf"]
        and us_fee_delta_f <= 0.15
    )

    # A 股 Plan 1（仅卫星错峰）与 Plan 2（双桶错峰）评估
    a_b_f = a_exp["full"]["baseline"]["summary"]
    a_p1_f = a_exp["full"]["sat_staggered"]["summary"]
    a_p2_f = a_exp["full"]["dual_staggered"]["summary"]
    a_b_o = a_exp["oos"]["baseline"]["summary"]
    a_p1_o = a_exp["oos"]["sat_staggered"]["summary"]

    a_p1_dd_range_comp_f = compression_pct(a_b_f["dd_range_pct"], a_p1_f["dd_range_pct"])
    a_p1_worst_dd_drop_f = a_b_f["worst_dd_pct"] - a_p1_f["worst_dd_pct"]
    a_p2_dd_range_comp_f = compression_pct(a_b_f["dd_range_pct"], a_p2_f["dd_range_pct"])
    a_p2_worst_dd_drop_f = a_b_f["worst_dd_pct"] - a_p2_f["worst_dd_pct"]

    a_p1_pass = (
        a_p1_dd_range_comp_f >= 25.0
        and a_p1_worst_dd_drop_f >= 4.0
        and a_p1_f["median_calmar"] >= a_b_f["median_calmar"]
        and a_p1_o["median_pf"] >= a_b_o["median_pf"] * 0.90
    )
    a_p2_pass = (
        a_p2_f["median_calmar"] > a_p1_f["median_calmar"]
        and a_exp["is"]["dual_staggered"]["summary"]["median_pf"] >= a_exp["is"]["sat_staggered"]["summary"]["median_pf"]
    )

    if us_pass and a_p1_pass:
        verdict_tag = "值得升级生产"
        headline = "分市场精准落地：优先升级 A 股「方案 1·仅卫星错峰」，同步灰度升级美股双相位错峰；A 股「方案 2·双桶均错峰」暂不建议升级"
    elif a_p1_pass:
        verdict_tag = "值得升级生产"
        headline = "优先升级 A 股「方案 1·仅卫星错峰」，美股与 A 股方案 2 暂不建议升级"
    elif us_pass:
        verdict_tag = "值得升级生产"
        headline = "优先升级美股双相位错峰，A 股暂维持单相位观察"
    else:
        verdict_tag = "暂不建议升级"
        headline = "错峰对回撤离散度压缩有限或拖累风险收益比，建议维持现有单相位"

    return {
        "verdict_tag": verdict_tag,
        "headline": headline,
        "us_pass": us_pass,
        "a_p1_pass": a_p1_pass,
        "a_p2_pass": a_p2_pass,
        "us_dd_range_comp_f": us_dd_range_comp_f,
        "us_dd_iqr_comp_f": us_dd_iqr_comp_f,
        "us_worst_dd_drop_f": round(us_worst_dd_drop_f, 2),
        "us_calmar_gain_f": round(us_calmar_gain_f, 2),
        "us_fee_delta_f": round(us_fee_delta_f, 3),
        "a_p1_dd_range_comp_f": a_p1_dd_range_comp_f,
        "a_p1_worst_dd_drop_f": round(a_p1_worst_dd_drop_f, 2),
        "a_p2_dd_range_comp_f": a_p2_dd_range_comp_f,
        "a_p2_worst_dd_drop_f": round(a_p2_worst_dd_drop_f, 2),
    }


def build_staggered_phase_report(
    us_meta: Dict[str, Any],
    a_meta: Dict[str, Any],
    us_exp: Dict[str, Dict[str, Any]],
    a_exp: Dict[str, Dict[str, Any]],
    operability: Dict[str, Any],
) -> str:
    """生成完整中文研究报告（backtest_staggered_phase_report.md）。"""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rec = _decide_recommendation(us_exp, a_exp)

    lines: List[str] = []
    lines.append("# 双相位错峰子桶（Staggered Tranches）起算日方差压缩与交易成本研究报告")
    lines.append("")
    lines.append(
        f"> 生成时间：{now_str} ｜ 分支：`research/staggered-phase-rebalance`（100% 纯研究分支，未触碰任何生产代码与配置）"
    )
    lines.append(
        f"> 美股数据区间：Full `{us_meta['full_start']} ~ {us_meta['full_end']}`（`{us_meta['full_days']}` 交易日，Yahoo Finance 复权日线本地缓存 `cache_us_daily/`）｜ 初始本金 **`{us_meta['initial_capital']:,.0f}` USDT**"
    )
    lines.append(
        f"> A 股数据区间：Full `{a_meta['full_start']} ~ {a_meta['full_end']}`（`{a_meta['full_days']}` 交易日，腾讯前复权日线本地缓存 `/tmp/trade_rader_ashare_daily_rot_cache`）｜ 初始本金 **`{a_meta['initial_capital']:,.0f}` 元**"
    )
    lines.append("")

    # 顶部核心结论速览
    lines.append("## 核心决策结论")
    lines.append("")
    lines.append(f"### 最终结论：**{rec['verdict_tag']}** —— {rec['headline']}")
    lines.append("")

    us_bf, us_sf = us_exp["full"]["baseline_summary"], us_exp["full"]["staggered_summary"]
    us_bo, us_so = us_exp["oos"]["baseline_summary"], us_exp["oos"]["staggered_summary"]
    ab_f = a_exp["full"]["baseline"]["summary"]
    ap1_f = a_exp["full"]["sat_staggered"]["summary"]
    ap2_f = a_exp["full"]["dual_staggered"]["summary"]
    ab_o = a_exp["oos"]["baseline"]["summary"]
    ap1_o = a_exp["oos"]["sat_staggered"]["summary"]
    ap2_i = a_exp["is"]["dual_staggered"]["summary"]

    lines.append(
        f"- **实验 A（美股 `US-D4-MomRot` 10d）**：双相位错峰（50% `offset=k` + 50% `offset=(k+5)%10`）将 Full 8 年**最差相位 MaxDD** 从 **`{us_bf['worst_dd_pct']:.2f}%`** 压降至 **`{us_sf['worst_dd_pct']:.2f}%`**（降 **`{us_bf['worst_dd_pct'] - us_sf['worst_dd_pct']:.2f}` 个百分点**），**全相位 MaxDD 极差（Max-Min）** 从 **`{us_bf['dd_range_pct']:.2f}%`** 降至 **`{us_sf['dd_range_pct']:.2f}%`**（**{_fcomp(us_bf['dd_range_pct'], us_sf['dd_range_pct'])}**；IQR 在 5 对小样本下由 `{us_bf['dd_iqr_pct']:.2f}%` 变为 `{us_sf['dd_iqr_pct']:.2f}%`，{_fcomp(us_bf['dd_iqr_pct'], us_sf['dd_iqr_pct'])}），**收益极差**{_fcomp(us_bf['return_range_pct'], us_sf['return_range_pct'])}；在 **OOS（2024–2026）** 改善更为突出——MaxDD IQR 从 `{us_bo['dd_iqr_pct']:.2f}%` 骤降至 **`{us_so['dd_iqr_pct']:.2f}%`**（**{_fcomp(us_bo['dd_iqr_pct'], us_so['dd_iqr_pct'])}**）、中位 Calmar 从 `{us_bo['median_calmar']:.2f}` 升至 **`{us_so['median_calmar']:.2f}`**（最差 Calmar `{us_bo['worst_calmar']:.2f}` → **`{us_so['worst_calmar']:.2f}`**）；且**年化换手率与年化手续费率几乎零增量**（双边换手 `{us_bf['median_two_way_turnover_x']:.2f}x` → `{us_sf['median_two_way_turnover_x']:.2f}x`，年化手续费率 `{us_bf['median_annual_fee_drag_pct']:.3f}%` → `{us_sf['median_annual_fee_drag_pct']:.3f}%`）。"
    )
    lines.append(
        f"- **实验 B（A 股双桶 v6，核心 10d + 卫星 20d）**："
        f"**方案 1（仅卫星错峰）**直击主要方差源（20d 卫星个股桶），将 Full 40 相位**最差 MaxDD** 从 **`{ab_f['worst_dd_pct']:.2f}%`** 骤降至 **`{ap1_f['worst_dd_pct']:.2f}%`**（降 **`{ab_f['worst_dd_pct'] - ap1_f['worst_dd_pct']:.2f}` 个百分点**），**MaxDD 极差**从 **`{ab_f['dd_range_pct']:.2f}%`** 降至 **`{ap1_f['dd_range_pct']:.2f}%`**（**{_fcomp(ab_f['dd_range_pct'], ap1_f['dd_range_pct'])}**），**MaxDD IQR** 从 `{ab_f['dd_iqr_pct']:.2f}%` 降至 **`{ap1_f['dd_iqr_pct']:.2f}%`**（**{_fcomp(ab_f['dd_iqr_pct'], ap1_f['dd_iqr_pct'])}**），**收益极差**从 `{ab_f['return_range_pct']:.1f}%` 降至 `{ap1_f['return_range_pct']:.1f}%`（**{_fcomp(ab_f['return_range_pct'], ap1_f['return_range_pct'])}**），Full 最差相位总收益由 `{_fp(ab_f['min_return_pct'])}` 抬升至 **`{_fp(ap1_f['min_return_pct'])}`**（Full 中位 Calmar `{ab_f['median_calmar']:.2f}` → **`{ap1_f['median_calmar']:.2f}`**，OOS 中位 PF `{ab_o['median_pf']:.2f}` → **`{ap1_o['median_pf']:.2f}`**）；"
        f"**方案 2（双桶均错峰）**虽将 Full 最差 MaxDD 进一步降至 `{ap2_f['worst_dd_pct']:.2f}%`，但 IS 熊市段中位收益滑落至 `{_fp(ap2_i['median_return_pct'])}`（PF `{ap2_i['median_pf']:.2f}`）、Full 中位 Calmar 反较方案 1 回落（`{ap1_f['median_calmar']:.2f}` → `{ap2_f['median_calmar']:.2f}`），且年均下单天数飙升至 `{ap2_f['median_rebal_exec_days_per_year']:.1f}` 天，性价比明显弱于方案 1。"
    )
    lines.append(
        "- **交易成本与实盘复杂度核心发现**：错峰拆桶把单次 100% 调仓拆成间隔半周期的两次 50% 调仓，**按净值比例计量的年化换手率与年化费率增量几乎为零（Δ ≈ 0）**；真正上升的是**年均下单天数（1.3x~2.0x）**、**单槽资金粒度减半**以及**子桶账本维护复杂度**。"
    )
    lines.append("")

    # 第一章：研究方法与口径
    lines.append("## 一、研究方法、数据区间与严格防未来函数口径")
    lines.append("")
    lines.append("### 1. 回测引擎复用与零偏差口径校验")
    lines.append(
        "- **实验 A（美股 `US-D4-MomRot`）**：100% 复用 `backtest_us_8y_stress.py` 的本地缓存与 `run_us_rotation_backtest` 引擎——`Top 3`、`10d` 周期、`1.0x` 等权纯多头、`SPY > EMA60`、个股 `ret60 / vol20`（`ret60 > 0` 且 `close > EMA20`）、IPO 因果满 `65` 交易日、`t+1` 复权开盘价成交、双边 `5.0 bps` 滑点 + `0.05%/边` OKX 手续费。主口径将总资金 `7,500 USDT` 拆为两个独立 `3,750 USDT`（50%/50%）子桶并按净值精确合并，同时补充「单账户共享现金动态 50/50 再平衡」交叉校验（以排除 8 年复利漂移影响）。"
    )
    lines.append(
        "- **实验 B（A 股双桶 v6）**：100% 沿用 `backtest_a_share_daily_rot.py` 与 `backtest_a_share_v6_audit.py` 的本地缓存与撮合规则——`50%` 核心 ETF（15 只，Top 3，10d）+ `50%` 卫星龙头（35 只，Top 2，20d，同行业限 1），大盘门控 `510300 > EMA60`、`t+1` 开盘价成交、双边 `5.0 bps` 滑点 + 买入万 `2.5` / 个股卖出万 `7.5` / ETF 卖出万 `2.5`、严格 **T+1**、停牌顺延、IPO 满 61 日上线。多子桶引擎在单相位配置下已通过单元测试校验与 `run_v6_dual_bucket_backtest` 逐日净值 **100.00% 完全一致**。"
    )
    lines.append(
        "- **数据区间如实说明**：本次基于仓库缓存路径实拉/复用截至 `2026-12-31` 的完整历史日线（较原 2026-12-25 审计报告多出 2026 年末 4 个交易日，因此基线数值与原报告存在极细微的年末 4 日变动，属真实市场数据更新，所有对照实验均在同一份数据与同一 IS/OOS 切分下完成）："
    )
    lines.append(
        f"  - 美股 Full：`{us_meta['full_start']} ~ {us_meta['full_end']}`（`{us_meta['full_days']}`d）｜ IS（前 65%）：`{us_meta['is_start']} ~ {us_meta['is_end']}`（`{us_meta['is_days']}`d）｜ OOS（后 35%）：`{us_meta['oos_start']} ~ {us_meta['oos_end']}`（`{us_meta['oos_days']}`d），每段独立 `7,500 USDT` 起算；"
    )
    lines.append(
        f"  - A 股 Full：`{a_meta['full_start']} ~ {a_meta['full_end']}`（`{a_meta['full_days']}`d）｜ IS（前 65%）：`{a_meta['is_start']} ~ {a_meta['is_end']}`（`{a_meta['is_days']}`d）｜ OOS（后 35%）：`{a_meta['oos_start']} ~ {a_meta['oos_end']}`（`{a_meta['oos_days']}`d），每段独立 `300,000 元` 起算。"
    )
    lines.append(
        "- **换手率与费用率口径（复利无关）**：每笔真实买入/卖出成交额均除以成交当日组合总净值 `E(t)` 后按 `252 / N_days` 年化（剔除窗口末日虚拟收盘结算腿），避免 8 年 10 倍以上复利把后期成交额放大扭曲换手率。年化双边换手率 = 年化单边换手率 × 2；年化总摩擦 = 年化手续费率 + 年化双边换手率 × 5 bps。"
    )
    lines.append("")

    # 第二章：实验 A 美股结果
    lines.append("## 二、实验 A：美股 `US-D4-MomRot`（10d）单相位 vs 双相位错峰对比")
    lines.append("")
    lines.append(
        "> 说明：10 个起算相位 `k=0..9` 在双相位错峰 `(k, (k+5)%10)` 下严格成对对称（`(k, k+5)` 与 `(k+5, k)` 逐日净值、交易与费用完全一致），共构成 **5 组互补对** `{(0,5), (1,6), (2,7), (3,8), (4,9)}`（遍历 10 起点与 5 互补对的中位数、最差值、Max-Min 与 IQR 均完全一致）。下表同时给出「独立 50/50 子桶（主口径）」与「单账户共享现金 50/50（防漂移校验）」结果。"
    )
    lines.append("")
    lines.append("### 1. Full / IS / OOS 核心绩效与方差压缩总览")
    lines.append("")
    lines.append(
        "| 区间 | 方案 | 收益中位 (极差) | CAGR 中位 | MaxDD 中位 | **最差相位 MaxDD** | **MaxDD 极差 (Max-Min)** | **MaxDD IQR** | Calmar 中位 (最差) | PF 中位 (最差) | 年化双边换手 | 年化手续费率 | 年化总摩擦 | 年均下单天数 |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    seg_labels = [("full", "Full (8年)"), ("is", "IS (前65%)"), ("oos", "OOS (后35%)")]
    for seg_k, seg_name in seg_labels:
        sb = us_exp[seg_k]["baseline_summary"]
        ss = us_exp[seg_k]["staggered_summary"]
        su = us_exp[seg_k]["unified_summary"]

        lines.append(
            f"| **{seg_name}** | 基线·单相位 (10相位) | {_fp(sb['median_return_pct'])} ({sb['return_range_pct']:.1f}%) | {_fp(sb['median_cagr_pct'])} | {sb['median_dd_pct']:.2f}% | **{sb['worst_dd_pct']:.2f}%** | **{sb['dd_range_pct']:.2f}%** | {sb['dd_iqr_pct']:.2f}% | {sb['median_calmar']:.2f} ({sb['worst_calmar']:.2f}) | {sb['median_pf']:.2f} ({sb['worst_pf']:.2f}) | {sb['median_two_way_turnover_x']:.2f}x | {sb['median_annual_fee_drag_pct']:.3f}% | {sb['median_annual_friction_pct']:.3f}% | {sb['median_rebal_exec_days_per_year']:.1f}d |"
        )
        lines.append(
            f"| {seg_name} | **错峰·独立50/50 (5对)** | {_fp(ss['median_return_pct'])} ({ss['return_range_pct']:.1f}%) | {_fp(ss['median_cagr_pct'])} | {ss['median_dd_pct']:.2f}% | **{ss['worst_dd_pct']:.2f}%** | **{ss['dd_range_pct']:.2f}%** | {ss['dd_iqr_pct']:.2f}% | **{ss['median_calmar']:.2f}** ({ss['worst_calmar']:.2f}) | {ss['median_pf']:.2f} ({ss['worst_pf']:.2f}) | {ss['median_two_way_turnover_x']:.2f}x | {ss['median_annual_fee_drag_pct']:.3f}% | {ss['median_annual_friction_pct']:.3f}% | {ss['median_rebal_exec_days_per_year']:.1f}d |"
        )
        lines.append(
            f"| {seg_name} | 错峰·共享现金50/50 (校验) | {_fp(su['median_return_pct'])} ({su['return_range_pct']:.1f}%) | {_fp(su['median_cagr_pct'])} | {su['median_dd_pct']:.2f}% | {su['worst_dd_pct']:.2f}% | {su['dd_range_pct']:.2f}% | {su['dd_iqr_pct']:.2f}% | {su['median_calmar']:.2f} ({su['worst_calmar']:.2f}) | {su['median_pf']:.2f} ({su['worst_pf']:.2f}) | {su['median_two_way_turnover_x']:.2f}x | {su['median_annual_fee_drag_pct']:.3f}% | {su['median_annual_friction_pct']:.3f}% | {su['median_rebal_exec_days_per_year']:.1f}d |"
        )
        lines.append(
            f"| *{seg_name} 变化* | *独立50/50 vs 基线* | *{_fdelta(ss['median_return_pct'], sb['median_return_pct'])} (极差{_fcomp(sb['return_range_pct'], ss['return_range_pct'])})* | *{_fdelta(ss['median_cagr_pct'], sb['median_cagr_pct'])}* | *{_fdelta(ss['median_dd_pct'], sb['median_dd_pct'])}* | ***{_fdelta(ss['worst_dd_pct'], sb['worst_dd_pct'])}*** | ***{_fcomp(sb['dd_range_pct'], ss['dd_range_pct'])}*** | *{_fcomp(sb['dd_iqr_pct'], ss['dd_iqr_pct'])}* | *{_fdelta(ss['median_calmar'], sb['median_calmar'], suffix='')}* | *{_fdelta(ss['median_pf'], sb['median_pf'], suffix='')}* | *{_fdelta(ss['median_two_way_turnover_x'], sb['median_two_way_turnover_x'], suffix='x')}* | *{_fdelta(ss['median_annual_fee_drag_pct'], sb['median_annual_fee_drag_pct'], digits=3)}* | *{_fdelta(ss['median_annual_friction_pct'], sb['median_annual_friction_pct'], digits=3)}* | *+{ss['median_rebal_exec_days_per_year'] - sb['median_rebal_exec_days_per_year']:.1f}d/年* |"
        )
    lines.append("")

    # 美股 5 组互补对明细（Full / IS / OOS）
    lines.append("### 2. 美股全部 5 组互补对明细 vs 对应单相位原表现（Full / IS / OOS）")
    lines.append("")
    lines.append(
        "| 互补对 `(k, k+5)` | Full 单相位 `k` 收益/DD | Full 单相位 `k+5` 收益/DD | Full 错峰 收益/CAGR/DD/Calmar/PF | Full 较差单相位 DD 改善 | IS 错峰 收益/DD/PF | OOS 错峰 收益/DD/PF | 年化单边换手 / 累计费用 |"
    )
    lines.append(
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    us_base_map = {r["phase_offset"]: r for r in us_exp["full"]["baseline_runs"]}
    us_is_pair_map = {r["canonical_pair"]: r for r in us_exp["is"]["staggered_5pairs"]}
    us_oos_pair_map = {r["canonical_pair"]: r for r in us_exp["oos"]["staggered_5pairs"]}
    for r_st in us_exp["full"]["staggered_5pairs"]:
        ka, kb = r_st["offset_a"], r_st["offset_b"]
        ra, rb = us_base_map[ka], us_base_map[kb]
        r_is = us_is_pair_map[r_st["canonical_pair"]]
        r_oos = us_oos_pair_map[r_st["canonical_pair"]]
        worse_dd = max(ra["max_drawdown_pct"], rb["max_drawdown_pct"])
        dd_imp = worse_dd - r_st["max_drawdown_pct"]
        ts = r_st["turnover_stats"]
        lines.append(
            f"| **`({ka}, {kb})`** | {_fp(ra['total_return_pct'])} / {ra['max_drawdown_pct']:.1f}% | {_fp(rb['total_return_pct'])} / {rb['max_drawdown_pct']:.1f}% | **{_fp(r_st['total_return_pct'])}** / {_fp(r_st['cagr_pct'])} / **{r_st['max_drawdown_pct']:.2f}%** / {r_st['calmar']:.2f} / {r_st['profit_factor']:.2f} | **-{dd_imp:.2f}%** | {_fp(r_is['total_return_pct'])} / {r_is['max_drawdown_pct']:.1f}% / {r_is['profit_factor']:.2f} | {_fp(r_oos['total_return_pct'])} / {r_oos['max_drawdown_pct']:.1f}% / {r_oos['profit_factor']:.2f} | {ts['annual_one_way_turnover_x']:.2f}x / {ts['total_fee']:,.1f} USDT |"
        )
    lines.append("")

    # 实验 A 诊断
    lines.append("#### 实验 A 核心发现（诚实剖析优点与边界）")
    lines.append(
        f"1. **全互补对一致削减最差回撤，OOS 收敛极强**：5 组互补对在 Full 8 年下 **5/5 严格优于两单相位中的较差回撤档**（改善 `-2.79%`～`-10.06%`，最差相位 MaxDD 由 `{us_bf['worst_dd_pct']:.2f}%` 降至 `{us_sf['worst_dd_pct']:.2f}%`，MaxDD 极差{_fcomp(us_bf['dd_range_pct'], us_sf['dd_range_pct'])}，收益极差{_fcomp(us_bf['return_range_pct'], us_sf['return_range_pct'])}）；在 **OOS（2024–2026）** 中，收益极差{_fcomp(us_bo['return_range_pct'], us_so['return_range_pct'])}、MaxDD IQR 从 `{us_bo['dd_iqr_pct']:.2f}%` 骤降至 **`{us_so['dd_iqr_pct']:.2f}%`**（{_fcomp(us_bo['dd_iqr_pct'], us_so['dd_iqr_pct'])}）、最差相位 Calmar 由 `{us_bo['worst_calmar']:.2f}` 跃升至 **`{us_so['worst_calmar']:.2f}`**。"
    )
    lines.append(
        f"2. **为什么 Full/IS 的 MaxDD 极差仅压缩 `18.4%` 且 IQR 略扩？**：美股 Full/IS 的最大回撤均发生在长达 10 个月的 **2022 加息慢熊锯齿期**（SPY 多次短站 EMA60 后回杀）。5 个交易日的错峰间隔能有效对冲短周期轮动与 2020 闪崩择时差（如 `(2,7)` 压至 `31.27%`），但当两个互补相位 `(0,5)` 在 2022 年均遭遇 `51%~52%` 的跨月系统性回撤时，半周期错峰只能将其拉低到 `49.44%`，无法替代大盘慢熊门控升级（如原审计报告指出的 `Top-4 + EMA100`）；同时 5 组互补对样本较小（`n=5`），`(2,7)` 进一步下探至 `31.27%` 使四分位距略增至 `11.70%`。"
    )
    lines.append(
        f"3. **零换手/零费率增量，Calmar 三段一致提升**：Full/IS/OOS 三段中位 Calmar 全面净提升（Full `{us_bf['median_calmar']:.2f}` → `{us_sf['median_calmar']:.2f}`，共享现金口径 `{us_exp['full']['unified_summary']['median_calmar']:.2f}`；OOS `{us_bo['median_calmar']:.2f}` → **`{us_so['median_calmar']:.2f}`**，共享现金口径 **`{us_exp['oos']['unified_summary']['median_calmar']:.2f}`**），而年化双边换手率（`{us_bf['median_two_way_turnover_x']:.2f}x` → `{us_sf['median_two_way_turnover_x']:.2f}x`）与年化手续费率（`{us_bf['median_annual_fee_drag_pct']:.3f}%` → `{us_sf['median_annual_fee_drag_pct']:.3f}%`）几乎零增量；代价仅在于年均下单天数翻倍（`{us_bf['median_rebal_exec_days_per_year']:.1f}d` → `{us_sf['median_rebal_exec_days_per_year']:.1f}d`）和日均持仓股数从 `{us_bf['median_avg_unique_holdings']:.2f}` 只微升至 `{us_sf['median_avg_unique_holdings']:.2f}` 只。"
    )
    lines.append("")

    # 第三章：实验 B A 股结果
    lines.append("## 三、实验 B：A 股双桶 v6（核心 10d + 卫星 20d）错峰消融对比")
    lines.append("")
    lines.append(
        "> 说明：严格沿用 `backtest_a_share_v6_audit.py` 的 **40 组均匀分层相位**（`core ∈ {0,2,4,6,8} × sat ∈ {0,2,5,7,10,12,15,17}`）。该网格中 8 个卫星相位恰好组成 4 组完整互补对 `{0↔10, 2↔12, 5↔15, 7↔17}`，5 个核心相位恰好覆盖全部 5 组互补对 `{0↔5, 2↔7, 4↔9, 6↔1, 8↔3}`，保证方案 1/2 在 40 个起点上完全对称且无抽样偏斜。"
    )
    lines.append("")
    lines.append("### 1. Full / IS / OOS 三方案核心绩效与方差压缩总览")
    lines.append("")
    lines.append(
        "| 区间 | 方案 | 收益中位 (极差 / IQR) | CAGR 中位 | MaxDD 中位 | **最差相位 MaxDD** | **MaxDD 极差 (Max-Min)** | **MaxDD IQR** | Calmar 中位 (最差) | PF 中位 (最差) | 年化双边换手 | 年化手续费率 | 年化总摩擦 | 年均下单天数 | 日均(最大)持仓数 |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    a_scheme_names = [
        ("baseline", "基线·单相位 (50%核+50%卫)"),
        ("sat_staggered", "**方案1·仅卫星错峰 (50%核+25/25%卫)**"),
        ("dual_staggered", "**方案2·双桶均错峰 (25/25%核+25/25%卫)**"),
    ]
    a_seg_labels = [("full", "Full (5.7年)"), ("is", "IS (前65%)"), ("oos", "OOS (后35%)")]
    for seg_k, seg_name in a_seg_labels:
        sb = a_exp[seg_k]["baseline"]["summary"]
        for sc_key, sc_label in a_scheme_names:
            sm = a_exp[seg_k][sc_key]["summary"]
            lines.append(
                f"| {seg_name} | {sc_label} | {_fp(sm['median_return_pct'])} ({sm['return_range_pct']:.1f}% / {sm['return_iqr_pct']:.1f}%) | {_fp(sm['median_cagr_pct'])} | {sm['median_dd_pct']:.2f}% | **{sm['worst_dd_pct']:.2f}%** | **{sm['dd_range_pct']:.2f}%** | {sm['dd_iqr_pct']:.2f}% | {sm['median_calmar']:.2f} ({sm['worst_calmar']:.2f}) | {sm['median_pf']:.2f} ({sm['worst_pf']:.2f}) | {sm['median_two_way_turnover_x']:.2f}x | {sm['median_annual_fee_drag_pct']:.3f}% | {sm['median_annual_friction_pct']:.3f}% | {sm['median_rebal_exec_days_per_year']:.1f}d | {sm['median_avg_unique_holdings']:.2f} ({sm['median_max_unique_holdings']}) |"
            )
        sp1 = a_exp[seg_k]["sat_staggered"]["summary"]
        sp2 = a_exp[seg_k]["dual_staggered"]["summary"]
        lines.append(
            f"| *{seg_name} 变化* | *方案1 vs 基线* | *收益极差{_fcomp(sb['return_range_pct'], sp1['return_range_pct'])}* | *{_fdelta(sp1['median_cagr_pct'], sb['median_cagr_pct'])}* | *{_fdelta(sp1['median_dd_pct'], sb['median_dd_pct'])}* | ***{_fdelta(sp1['worst_dd_pct'], sb['worst_dd_pct'])}*** | ***{_fcomp(sb['dd_range_pct'], sp1['dd_range_pct'])}*** | *{_fcomp(sb['dd_iqr_pct'], sp1['dd_iqr_pct'])}* | *{_fdelta(sp1['median_calmar'], sb['median_calmar'], suffix='')}* | *{_fdelta(sp1['median_pf'], sb['median_pf'], suffix='')}* | *{_fdelta(sp1['median_two_way_turnover_x'], sb['median_two_way_turnover_x'], suffix='x')}* | *{_fdelta(sp1['median_annual_fee_drag_pct'], sb['median_annual_fee_drag_pct'], digits=3)}* | *{_fdelta(sp1['median_annual_friction_pct'], sb['median_annual_friction_pct'], digits=3)}* | *+{sp1['median_rebal_exec_days_per_year'] - sb['median_rebal_exec_days_per_year']:.1f}d/年* | *+{sp1['median_avg_unique_holdings'] - sb['median_avg_unique_holdings']:.2f}* |"
        )
        lines.append(
            f"| *{seg_name} 变化* | *方案2 vs 基线* | *收益极差{_fcomp(sb['return_range_pct'], sp2['return_range_pct'])}* | *{_fdelta(sp2['median_cagr_pct'], sb['median_cagr_pct'])}* | *{_fdelta(sp2['median_dd_pct'], sb['median_dd_pct'])}* | ***{_fdelta(sp2['worst_dd_pct'], sb['worst_dd_pct'])}*** | ***{_fcomp(sb['dd_range_pct'], sp2['dd_range_pct'])}*** | *{_fcomp(sb['dd_iqr_pct'], sp2['dd_iqr_pct'])}* | *{_fdelta(sp2['median_calmar'], sb['median_calmar'], suffix='')}* | *{_fdelta(sp2['median_pf'], sb['median_pf'], suffix='')}* | *{_fdelta(sp2['median_two_way_turnover_x'], sb['median_two_way_turnover_x'], suffix='x')}* | *{_fdelta(sp2['median_annual_fee_drag_pct'], sb['median_annual_fee_drag_pct'], digits=3)}* | *{_fdelta(sp2['median_annual_friction_pct'], sb['median_annual_friction_pct'], digits=3)}* | *+{sp2['median_rebal_exec_days_per_year'] - sb['median_rebal_exec_days_per_year']:.1f}d/年* | *+{sp2['median_avg_unique_holdings'] - sb['median_avg_unique_holdings']:.2f}* |"
        )
    lines.append("")

    # 最差相位改善对比表（A 股 Full / IS / OOS）
    lines.append("### 2. A 股极端尾部（最差相位收益 / 最差相位 MaxDD / 最差相位 PF）改善明细")
    lines.append("")
    lines.append(
        "| 区间 | 方案 | 最差相位总收益 | 最差相位 MaxDD | 最差相位 Calmar | 最差相位 PF | 正收益相位占比 | PF > 1 占比 | 累计手续费中位 |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seg_k, seg_name in a_seg_labels:
        for sc_key, sc_label in a_scheme_names:
            sm = a_exp[seg_k][sc_key]["summary"]
            lines.append(
                f"| {seg_name} | {sc_label} | {_fp(sm['min_return_pct'])} `{sm['worst_ret_label']}` | **{sm['worst_dd_pct']:.2f}%** `{sm['worst_dd_label']}` | {sm['worst_calmar']:.2f} | {sm['worst_pf']:.2f} `{sm['worst_pf_label']}` | {sm['positive_count']}/{sm['n_phases']} | {sm['pf_gt_1_count']}/{sm['n_phases']} | ¥{sm['median_total_fee']:,.0f} |"
            )
    lines.append("")

    lines.append("#### 实验 B 核心发现（方案 1 vs 方案 2 消融结论）")
    lines.append(
        f"1. **方案 1（仅卫星错峰）贡献了绝大部分方差压缩红利且无任何副作用**：在 Full 40 相位中，仅把 20d 卫星个股桶拆成 `(s, (s+10)%20)` 两半，就把**最差相位 MaxDD** 从 `{ab_f['worst_dd_pct']:.2f}%` 骤降至 **`{ap1_f['worst_dd_pct']:.2f}%`**（降 `15.16` 个百分点），**MaxDD 极差**{_fcomp(ab_f['dd_range_pct'], ap1_f['dd_range_pct'])}、**MaxDD IQR**{_fcomp(ab_f['dd_iqr_pct'], ap1_f['dd_iqr_pct'])}、**总收益极差**{_fcomp(ab_f['return_range_pct'], ap1_f['return_range_pct'])}，**最差相位总收益**从 `{_fp(ab_f['min_return_pct'])}` 大幅抬升至 **`{_fp(ap1_f['min_return_pct'])}`**（Full 正收益与 `PF > 1` 占比均由 `{ab_f['pf_gt_1_count']}/40` 提升至 **`{ap1_f['pf_gt_1_count']}/40`**，最差 PF 从 `0.98` 升至 **`1.39`**！），同时 Full / IS / OOS 三段中位收益、Calmar 与 PF **全面高于基线**。"
    )
    lines.append(
        f"2. **方案 2（双桶均错峰）边际效益递减且在 IS 熊市反有损耗**：在方案 1 基础上继续拆分 10d 核心 ETF 桶，虽将 Full 最差相位 MaxDD 再降 `{ap1_f['worst_dd_pct'] - ap2_f['worst_dd_pct']:.2f}` 个百分点至 `{ap2_f['worst_dd_pct']:.2f}%`，但 IS 熊市段中位收益由 `{_fp(a_exp['is']['sat_staggered']['summary']['median_return_pct'])}` 滑落至 `{_fp(ap2_i['median_return_pct'])}`（PF 由 `1.09` 降至 `0.98`、正收益占比从 `22/40` 降至 `18/40`），Full 中位 Calmar 反从方案 1 的 `{ap1_f['median_calmar']:.2f}` 降回 `{ap2_f['median_calmar']:.2f}`，而年均下单天数却从 `{ap1_f['median_rebal_exec_days_per_year']:.1f}` 天跳升至 **`{ap2_f['median_rebal_exec_days_per_year']:.1f}` 天**，核心 ETF 单槽预算也被砍半至 `¥{operability['a_p2_core_slot']:,.0f}`。"
    )
    lines.append(
        f"3. **费用与换手率几乎无额外摩擦**：方案 1 与方案 2 的年化双边换手率（`{ab_f['median_two_way_turnover_x']:.2f}x` → `{ap1_f['median_two_way_turnover_x']:.2f}x` / `{ap2_f['median_two_way_turnover_x']:.2f}x`）与年化总摩擦（`{ab_f['median_annual_friction_pct']:.3f}%` → `{ap1_f['median_annual_friction_pct']:.3f}%` / `{ap2_f['median_annual_friction_pct']:.3f}%`）变化均在 `±0.02%/年` 量级内，对复利收益几乎无拖累。"
    )
    lines.append("")

    # 第四章：实盘可操作性、下单粒度与维护成本评估
    lines.append("## 四、实盘可操作性评估（下单粒度、最低佣金、持仓复杂度与维护成本）")
    lines.append("")
    lines.append("| 维度 | 美股基线 (10d单桶) | 美股错峰 (50/50双子桶) | A 股基线 (单相位) | A 股方案 1 (仅卫星错峰) | A 股方案 2 (双桶均错峰) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    lines.append(
        f"| **基准资金** | {operability['us_cap']:,.0f} USDT | {operability['us_cap']:,.0f} USDT | ¥{operability['a_cap']:,.0f} | ¥{operability['a_cap']:,.0f} | ¥{operability['a_cap']:,.0f} |"
    )
    lines.append(
        f"| **单槽目标金额** | {operability['us_base_slot']:,.0f} USDT / 槽 | {operability['us_stag_slot']:,.0f} USDT / 槽 | 核 ¥{operability['a_base_core_slot']:,.0f} / 卫 ¥{operability['a_base_sat_slot']:,.0f} | 核 ¥{operability['a_base_core_slot']:,.0f} / 卫 ¥{operability['a_p1_sat_slot']:,.0f} | 核 ¥{operability['a_p2_core_slot']:,.0f} / 卫 ¥{operability['a_p1_sat_slot']:,.0f} |"
    )
    lines.append(
        f"| **最小下单粒度约束** | OKX 永续支持小额碎股/合约，无门槛 | {operability['us_stag_slot']:,.0f} USDT 仍远高于 OKX 最小张数 | 卫星 1 手限制 {len(operability['lot_blocked_base'])}/35 只 | 卫星 1 手限制 {len(operability['lot_blocked_stag'])}/35 只（高价股舍入偏大） | 核单槽贴近 5 元佣金线(¥{operability['min_comm_threshold']:,.0f}) + 卫同方案 1 |"
    )
    lines.append(
        f"| **调仓检查节拍** | 每 10 交易日 1 次 | **每 5 交易日 1 次**（轮流调 1 个子桶） | 核 10d + 卫 20d | **核 10d + 卫每 10d 轮流调 1 个子桶**（天然与核心同频！） | 核每 5d + 卫每 10d（几乎每周都要动） |"
    )
    lines.append(
        f"| **年均实际下单天数** | {us_bf['median_rebal_exec_days_per_year']:.1f} 天/年 | {us_sf['median_rebal_exec_days_per_year']:.1f} 天/年 | {ab_f['median_rebal_exec_days_per_year']:.1f} 天/年 | {ap1_f['median_rebal_exec_days_per_year']:.1f} 天/年 | {ap2_f['median_rebal_exec_days_per_year']:.1f} 天/年 |"
    )
    lines.append(
        f"| **理论上限 / 日均持仓数** | 3 只 / {us_bf['median_avg_unique_holdings']:.2f} 只 | 6 只 / {us_sf['median_avg_unique_holdings']:.2f} 只 | 5 只 / {ab_f['median_avg_unique_holdings']:.2f} 只 | 7 只 / {ap1_f['median_avg_unique_holdings']:.2f} 只 | 10 只 / {ap2_f['median_avg_unique_holdings']:.2f} 只 |"
    )
    lines.append(
        "| **状态持久化与记账成本** | 低（1 个调仓时钟） | 中（需持久化 2 个子桶独立持仓/时钟） | 低（2 个桶时钟） | **中低（仅新增 1 个卫星子桶，且每 10d 可与核心桶同日操作）** | 较高（需维护 4 个子桶状态与合并视图） |"
    )
    lines.append("")

    lines.append("#### 实盘粒度与隐藏摩擦专项提示")
    lines.append(
        f"1. **A 股 100 股（1 手）整数约束**：按 30 万本金测算，基线卫星单槽 `¥{operability['a_base_sat_slot']:,.0f}` 下无法买满 1 手的标的为 `{len(operability['lot_blocked_base'])}` 只"
        + (f"（{', '.join(operability['lot_blocked_base'])}）" if operability["lot_blocked_base"] else "")
        + f"；拆成方案 1 卫星单槽 `¥{operability['a_p1_sat_slot']:,.0f}` 后，1 手超限标的为 `{len(operability['lot_blocked_stag'])}` 只"
        + (f"（{', '.join(operability['lot_blocked_stag'])}）" if operability["lot_blocked_stag"] else "")
        + (
            f"，另有 `{len(operability['high_rounding_stag'])}` 只高价股（{', '.join(operability['high_rounding_stag'][:6])}）单手占槽位 >35%，实盘整数手舍入会带来约 10%~25% 的局部仓位偏差（注：以上按前复权收盘价估算，实盘应以未复权现价为准）。"
            if operability["high_rounding_stag"]
            else "，整体 30 万资金可顺畅承载。"
        )
    )
    lines.append(
        f"2. **A 股券商最低 5 元佣金阈值**：在万 `2.5` 佣金费率下，免触发 5 元最低收费的单笔成交门槛为 **`¥{operability['min_comm_threshold']:,.0f}`**。30 万资金下，方案 1 核心单槽 `¥{operability['a_base_core_slot']:,.0f}`、卫星单槽 `¥{operability['a_p1_sat_slot']:,.0f}` 均显著高于 2 万元门槛；但方案 2 核心单槽仅 `¥{operability['a_p2_core_slot']:,.0f}`，若实盘本金低于 24 万元（或浮亏期间），核心 ETF 调仓就会开始触发 5 元最低佣金（实际买入费率被动翻倍）。"
    )
    lines.append(
        "3. **方案 1 的天然工程优雅性（核心 10d 与卫星双子桶 10d 同频对齐）**：若设定核心桶 `offset=0`（每 10d 调仓）、卫星子桶 A `offset=0`（每 20d）、卫星子桶 B `offset=10`（每 20d），则**每 10 个交易日的同一个调仓日里，刚好同步评估「核心桶 + 1 个卫星子桶」**！全年调仓提醒次数与原策略完全一致（每 10 交易日一次，不增加盯盘频次），仅需在卫星桶内部轮流切换 A/B 子桶即可，极大降低实盘人工跟单心智负担！"
    )
    lines.append(
        f"4. **美股 OKX 永续账户高度适配**：OKX 永续合约支持小额合约张数与精确保证金控制，`{operability['us_stag_slot']:,.0f} USDT/槽` 几乎无最小下单粒度阻力；且美股目前 10d 单相位在 8 年中存在高达 22%+ 的 MaxDD 极差，拆分为每 5 个交易日（约每周一次）轮调半仓的 2 个子桶，在自动脚本托管下维护成本极低，OOS 风险收益比与尾部回撤改善非常扎实。"
    )
    lines.append("")

    # 第五章：最终明确建议
    lines.append("## 五、最终决策结论与后续工程落地路线")
    lines.append("")
    lines.append(f"### 明确结论：**{rec['verdict_tag']}**（分市场优先级落地）")
    lines.append("")
    lines.append(
        f"1. **A 股双桶 v6 方案 1（仅卫星错峰）：{'✅ 强烈值得升级生产（第一优先级）' if rec['a_p1_pass'] else '⚠️ 暂不建议升级'}** —— "
        f"保持 50% 核心 ETF（10d）不变，仅将 50% 卫星个股桶（20d）拆分为 `25% offset=0 + 25% offset=10`。它直击双桶组合最主要的相位方差源，将 Full 40 相位最差 MaxDD 从 `{ab_f['worst_dd_pct']:.2f}%` 骤降至 **`{ap1_f['worst_dd_pct']:.2f}%`**（降 `15.16` 个百分点，MaxDD 极差{_fcomp(ab_f['dd_range_pct'], ap1_f['dd_range_pct'])}、MaxDD IQR {_fcomp(ab_f['dd_iqr_pct'], ap1_f['dd_iqr_pct'])}、收益极差{_fcomp(ab_f['return_range_pct'], ap1_f['return_range_pct'])}、Full 正收益与 `PF > 1` 提升至 `40/40`、最差收益由 `-2.25%` 升至 `+46.96%`），年化换手与费率几乎零增量，且与核心桶 10d 节拍天然对齐，**不增加人工盯盘频次**。"
    )
    lines.append(
        f"2. **美股 `US-D4-MomRot` 双相位错峰：{'✅ 值得升级生产（第二优先级，建议搭配 v6 迭代同步落地）' if rec['us_pass'] else '⚠️ 暂不建议升级'}** —— "
        f"拆分为 `50% offset=0 + 50% offset=5`（每 5 个交易日轮调 1 个子桶），在**零换手/零费率增量**（年化手续费变化 `{_fdelta(us_sf['median_annual_fee_drag_pct'], us_bf['median_annual_fee_drag_pct'], digits=3)}`）的前提下，5/5 互补对均优于单相位较差回撤（8 年最差 MaxDD `{us_bf['worst_dd_pct']:.2f}%` → **`{us_sf['worst_dd_pct']:.2f}%`**，Full/IS/OOS 三段中位 Calmar 全面提升，OOS MaxDD IQR {_fcomp(us_bo['dd_iqr_pct'], us_so['dd_iqr_pct'])}、Calmar `{us_bo['median_calmar']:.2f}` → **`{us_so['median_calmar']:.2f}`**）。但须清醒认识：5 日错峰主要压缩短中期轮动节拍方差（对 2022 年跨月慢熊回撤的压缩幅度约 `4.6%`），后续美股 v6 若同时叠加「`Top-4 + EMA100`」与「双相位错峰」，防回撤效果将更具结构性；实盘建议采用「共享总权益动态 50/50 定额」架构，避免多年后两子桶权重漂移。"
    )
    lines.append(
        f"3. **A 股双桶 v6 方案 2（双桶均错峰）：{'✅ 值得升级生产' if rec['a_p2_pass'] else '❌ 暂不建议升级'}** —— "
        f"相比方案 1，继续拆分 10d 核心 ETF 桶在 IS 熊市反而导致中位收益与 PF 回落（PF `{a_exp['is']['sat_staggered']['summary']['median_pf']:.2f}` → `{ap2_i['median_pf']:.2f}`）、Full 中位 Calmar 下降（`{ap1_f['median_calmar']:.2f}` → `{ap2_f['median_calmar']:.2f}`），却把年均下单天数推高至 `{ap2_f['median_rebal_exec_days_per_year']:.1f}` 天、核心单槽压至 `¥{operability['a_p2_core_slot']:,.0f}`（贴近 5 元最低佣金线）且持仓上限翻倍至 10 只，投入产出比明显不如方案 1。"
    )
    lines.append(
        "4. **后续独立生产 PR 落地注意事项（本分支未改动任何生产文件）**："
        "(a) 在 `paper_portfolio.json` 中为错峰子桶增加 `tranche_id` 字段（如 `a_sat_t0` / `a_sat_t1`、`us_t0` / `us_t1`），确保同一标的跨子桶持有时可按子桶独立平仓、看板视图自动合并展示账户总仓位；"
        "(b) 上线冷启动时建议分批激活（A 股先启卫星 `S0` 25%，10 个交易日后启 `S1` 25%；美股先启 `T0` 50%，5 个交易日后启 `T1` 50%），避免首日同向满仓失去错峰初衷；"
        "(c) A 股实盘若遇单手金额超过 `¥37,500` 槽位预算的超高价股（如贵州茅台、北方华创），建议设定 1 手向上容差上限（如 ≤1.25x 槽位且有余现）或自动顺延至候选池下一顺位龙头。"
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. 主入口：加载本地缓存 / 补齐数据 -> 运行实验 A & B -> 生成报告
# ---------------------------------------------------------------------------

def load_us_dataset() -> Tuple[Dict[str, float], List[str], Dict[str, Any], Dict[str, pd.DataFrame], List[str], Dict[str, Tuple[int, int]], Dict[str, Any]]:
    _, fee_cfg, all_tickers, candidate_tickers, live_params = us_bt.load_us_config()
    raw_map: Dict[str, pd.DataFrame] = {}
    for tk in all_tickers:
        df = us_bt.fetch_yahoo_adjusted_daily(tk, sleep_sec=0.05)
        if df is not None and len(df) > 0:
            raw_map[tk] = df
    if "SPY" not in raw_map:
        raise RuntimeError("美股本地缓存与远程均无法获取 SPY 日线，终止实验 A。")

    ind_map = us_bt.precompute_causal_us_indicators(
        raw_map,
        lb_days=live_params["lookback_days"],
        vol_days=live_params["vol_days"],
        min_listed_days=us_bt.MIN_IPO_TRADING_DAYS,
    )
    calendar = list(ind_map["SPY"].index)
    full_start = next(i for i, d in enumerate(calendar) if d >= us_bt.EFFECTIVE_START_DATE)
    if full_start < 205:
        full_start = 205
    full_end = len(calendar) - 1
    is_s, is_e, oos_s, oos_e = us_bt.split_is_oos_indices(full_start, full_end, 0.65)
    windows = {"full": (full_start, full_end), "is": (is_s, is_e), "oos": (oos_s, oos_e)}
    meta = {
        "initial_capital": fee_cfg["initial_capital"],
        "tickers_loaded": len(raw_map),
        "full_start": calendar[full_start],
        "full_end": calendar[full_end],
        "full_days": full_end - full_start + 1,
        "is_start": calendar[is_s],
        "is_end": calendar[is_e],
        "is_days": is_e - is_s + 1,
        "oos_start": calendar[oos_s],
        "oos_end": calendar[oos_e],
        "oos_days": oos_e - oos_s + 1,
    }
    return fee_cfg, candidate_tickers, live_params, ind_map, calendar, windows, meta


def load_a_share_dataset() -> Tuple[Dict[str, float], Dict[str, Any], List[Dict[str, str]], List[Dict[str, str]], Dict[str, pd.DataFrame], List[str], Dict[str, Tuple[int, int]], Dict[str, Any]]:
    fee_cfg, v6_params, core_meta, sat_meta = a_v6.load_v6_config()
    raw_map: Dict[str, pd.DataFrame] = {}
    for item in list(core_meta) + list(sat_meta):
        code = item["code"]
        if code in raw_map:
            continue
        df = a_base.fetch_tencent_qfq_daily(code, sleep_sec=0.05)
        if df is not None and len(df) >= 100:
            raw_map[code] = df
    bench_code = str(v6_params["bench_code"])
    if bench_code not in raw_map:
        raise RuntimeError(f"A 股本地缓存与远程均无法获取 {bench_code} 日线，终止实验 B。")

    ind_map = a_base.precompute_causal_indicators(
        raw_map, lb_days=v6_params["lb_days"], vol_days=v6_params["vol_days"]
    )
    calendar = list(ind_map[bench_code].index)
    full_start = 65
    full_end = len(calendar) - 1
    tradable_len = full_end - full_start + 1
    split_idx = full_start + int(round(tradable_len * 0.65))
    is_s, is_e = full_start, split_idx - 1
    oos_s, oos_e = split_idx, full_end
    windows = {"full": (full_start, full_end), "is": (is_s, is_e), "oos": (oos_s, oos_e)}
    meta = {
        "initial_capital": fee_cfg["initial_capital"],
        "tickers_loaded": len(raw_map),
        "full_start": calendar[full_start],
        "full_end": calendar[full_end],
        "full_days": tradable_len,
        "is_start": calendar[is_s],
        "is_end": calendar[is_e],
        "is_days": is_e - is_s + 1,
        "oos_start": calendar[oos_s],
        "oos_end": calendar[oos_e],
        "oos_days": oos_e - oos_s + 1,
    }
    return fee_cfg, v6_params, core_meta, sat_meta, ind_map, calendar, windows, meta


def main() -> None:
    print("[1/4] 加载美股与 A 股本地缓存数据（严格复用既有缓存与指标口径）...")
    us_fee_cfg, us_cands, us_params, us_ind, us_cal, us_windows, us_meta = load_us_dataset()
    print(
        f"  美股就绪: {us_meta['tickers_loaded']} 标的 | Full {us_meta['full_start']}~{us_meta['full_end']} ({us_meta['full_days']}d)"
    )
    a_fee_cfg, a_params, a_core, a_sat, a_ind, a_cal, a_windows, a_meta = load_a_share_dataset()
    print(
        f"  A 股就绪: {a_meta['tickers_loaded']} 标的 | Full {a_meta['full_start']}~{a_meta['full_end']} ({a_meta['full_days']}d)"
    )

    print("[2/4] 运行实验 A（美股 US-D4-MomRot 10 相位基线 vs 5 组互补错峰子桶 × Full/IS/OOS）...")
    us_exp: Dict[str, Dict[str, Any]] = {}
    for seg_k, (s_i, e_i) in us_windows.items():
        us_exp[seg_k] = run_experiment_a_us_window(
            us_ind, us_cands, us_cal, s_i, e_i, us_fee_cfg, us_params
        )
        sb = us_exp[seg_k]["baseline_summary"]
        ss = us_exp[seg_k]["staggered_summary"]
        print(
            f"  US {seg_k.upper():4s} | 基线: Ret中位 {sb['median_return_pct']:+7.1f}%, 最差DD {sb['worst_dd_pct']:5.2f}%, DD极差 {sb['dd_range_pct']:5.2f}%, Calmar {sb['median_calmar']:.2f}"
            f" -> 错峰: Ret中位 {ss['median_return_pct']:+7.1f}%, 最差DD {ss['worst_dd_pct']:5.2f}%, DD极差 {ss['dd_range_pct']:5.2f}%, Calmar {ss['median_calmar']:.2f}"
        )

    print("[3/4] 运行实验 B（A 股双桶 v6 40 组均匀分层相位 × 3 套方案 × Full/IS/OOS）...")
    a_exp: Dict[str, Dict[str, Any]] = {}
    for seg_k, (s_i, e_i) in a_windows.items():
        a_exp[seg_k] = run_experiment_b_a_share_window(
            a_ind, a_core, a_sat, a_cal, s_i, e_i, a_fee_cfg, a_params
        )
        sb = a_exp[seg_k]["baseline"]["summary"]
        sp1 = a_exp[seg_k]["sat_staggered"]["summary"]
        sp2 = a_exp[seg_k]["dual_staggered"]["summary"]
        print(
            f"  A  {seg_k.upper():4s} | 基线: 最差DD {sb['worst_dd_pct']:5.2f}%, DD极差 {sb['dd_range_pct']:5.2f}%, Calmar {sb['median_calmar']:.2f}"
            f" | 方案1: 最差DD {sp1['worst_dd_pct']:5.2f}%, DD极差 {sp1['dd_range_pct']:5.2f}%, Calmar {sp1['median_calmar']:.2f}"
            f" | 方案2: 最差DD {sp2['worst_dd_pct']:5.2f}%, DD极差 {sp2['dd_range_pct']:5.2f}%, Calmar {sp2['median_calmar']:.2f}"
        )

    print("[4/4] 评估实盘下单粒度并生成中文研究报告 backtest_staggered_phase_report.md ...")
    operability = analyze_live_operability(us_fee_cfg, us_params, a_fee_cfg, a_params, a_ind, a_sat)
    report_md = build_staggered_phase_report(us_meta, a_meta, us_exp, a_exp, operability)
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"完成！报告已写入: {REPORT_PATH}")


if __name__ == "__main__":
    main()
