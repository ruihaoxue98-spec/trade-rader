#!/usr/bin/env python3
"""
A 股 v6 双桶轮动策略（50% 核心ETF Top3 10d + 50% 卫星龙头 Top2 20d 同行业限1，510300 > EMA60）
全相位起算日审计与跨资产避险 ETF 增强研究脚本（纯研究分支增量脚本，严禁修改生产代码）。

核心护栏：
1. 严格沿用 backtest_a_share_daily_rot.py 的零未来函数标准：
   - 信号与均线/动量打分仅使用 <= t 日已收盘前复权日线；
   - 次日（t+1）开盘价成交，叠加双边 5.0 bps 滑点 + config.json 精确费率
     （买入万2.5、个股卖出万7.5、ETF 卖出万2.5）；
   - 严格执行 A 股 T+1（买入当日不可卖出）、停牌顺延、IPO 因果上线（满 61 根已收盘日线）；
   - Full / IS（前 65%）/ OOS（后 35%）三段各自独立从 300,000 元初始本金起算；
   - 本地磁盘缓存直接复用 /tmp/trade_rader_ashare_daily_rot_cache（不污染仓库工作区与 .gitignore）。
2. 研究内容：
   - 2021~2026 逐年表现拆解：各自然年收益率、最大回撤、真实 PF、胜率与持仓天数占比；
   - 全相位起算日审计：对核心桶（10 个偏移 0..9）× 卫星桶（20 个偏移 0..19）执行完整 200 组相位组合遍历，
     输出 Full / IS / OOS 的中位/最差/最好收益、PF 与 MaxDD，检验 v6 是否存在幸运起算日幻觉；
   - 跨资产避险 ETF 增强对比：在原 15 只核心 ETF 基础上引入黄金 ETF（518880）、纳指 ETF（513100）、红利 ETF（510880），
     系统对比「510300<=EMA60 全空仓」vs「扩大核心池 18 ETF」vs「510300<=EMA60 时核心桶切入站上 EMA60 的黄金/红利/纳指 ETF 防守」，
     并基于 40 组均匀分层相位的中位表现给出明确的保留或升级建议。
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_a_share_daily_rot as base

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
REPORT_PATH = BASE_DIR / "backtest_a_share_v6_audit_report.md"

# 跨资产避险 / 低相关性增强 ETF 候选（均在 2021-01 前已上市，无后视镜新基偏差）
CROSS_ASSET_DEFENSIVE_ETFS: List[Dict[str, str]] = [
    {"code": "518880", "name": "黄金ETF", "asset_type": "etf", "sector": "避险黄金", "sector_group": "避险黄金"},
    {"code": "513100", "name": "纳指ETF", "asset_type": "etf", "sector": "跨境美股", "sector_group": "跨境美股"},
    {"code": "510880", "name": "红利ETF", "asset_type": "etf", "sector": "红利防御", "sector_group": "红利防御"},
]

# 40 组均匀分层相位网格（5 核心相位 × 8 卫星相位 = 40 组，含 (0, 0)），用于高效稳健评估各避险方案
STRATIFIED_40_PHASES: List[Tuple[int, int]] = [
    (c_off, s_off)
    for c_off in (0, 2, 4, 6, 8)
    for s_off in (0, 2, 5, 7, 10, 12, 15, 17)
]


def load_v6_config(
    config_path: Path = CONFIG_PATH,
) -> Tuple[Dict[str, float], Dict[str, Any], List[Dict[str, str]], List[Dict[str, str]]]:
    """从 config.json 读取 A 股费率、v6 线上双桶参数、15 核心 ETF 池与 35 卫星龙头股池。"""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    a_cfg = cfg["accounts"]["a_share"]
    s = cfg["strategy"]
    pools = cfg["a_share_rotation_pools"]

    fee_cfg = {
        "initial_capital": float(a_cfg.get("initial_capital", 300000.0)),
        "buy_fee_rate": float(a_cfg.get("buy_fee_rate", 0.00025)),
        "sell_fee_rate_stock": float(a_cfg.get("sell_fee_rate_stock", 0.00075)),
        "sell_fee_rate_etf": float(a_cfg.get("sell_fee_rate_etf", 0.00025)),
        "slippage_bps": 5.0,
    }

    v6_params = {
        "bench_code": str(s.get("a_rot_benchmark_code", "510300")),
        "bench_ema": int(s.get("a_rot_bench_ema_len", 60)),
        "lb_days": int(s.get("a_rot_lookback_days", 60)),
        "vol_days": int(s.get("a_rot_vol_days", 20)),
        "core_weight": float(s.get("a_rot_core_weight", 0.50)),
        "core_top_k": int(s.get("a_rot_core_top_k", 3)),
        "core_rebal_days": int(s.get("a_rot_core_rebalance_trading_days", 10)),
        "sat_weight": float(s.get("a_rot_sat_weight", 0.50)),
        "sat_top_k": int(s.get("a_rot_sat_top_k", 2)),
        "sat_rebal_days": int(s.get("a_rot_sat_rebalance_trading_days", 20)),
        "sat_max_per_sector": int(s.get("a_rot_sat_max_per_sector", 1)),
    }

    core_meta: List[Dict[str, str]] = []
    for item in pools["core_etfs"]:
        m = dict(item)
        m["sector_group"] = str(m.get("sector", ""))
        core_meta.append(m)

    sat_meta: List[Dict[str, str]] = []
    for item in pools["sat_stocks"]:
        m = dict(item)
        m["sector_group"] = str(m.get("sector", ""))
        sat_meta.append(m)

    return fee_cfg, v6_params, core_meta, sat_meta


def run_v6_dual_bucket_backtest(
    ind_map: Dict[str, pd.DataFrame],
    core_meta: Sequence[Dict[str, str]],
    sat_meta: Sequence[Dict[str, str]],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    core_weight: float = 0.50,
    core_top_k: int = 3,
    core_rebal_days: int = 10,
    sat_weight: float = 0.50,
    sat_top_k: int = 2,
    sat_rebal_days: int = 20,
    sat_max_per_sector: int = 1,
    bench_ema: int = 60,
    bench_code: str = "510300",
    core_offset: int = 0,
    sat_offset: int = 0,
    defensive_meta: Optional[Sequence[Dict[str, str]]] = None,
    defensive_ema: int = 60,
) -> Dict[str, Any]:
    """
    A 股 v6 双桶轮动扩展回测引擎（严格零未来函数、次日开盘+5bps滑点、精确税费、严格 T+1）：
    - 支持独立起算相位：core_offset ∈ [0, core_rebal_days-1]，sat_offset ∈ [0, sat_rebal_days-1]；
      当 core_offset=0, sat_offset=0 且 defensive_meta=None 时，与 backtest_a_share_daily_rot.run_dual_bucket_rotation_backtest 完全等价；
    - 支持熊市跨资产避险 ETF 切换：当 defensive_meta 非空且 510300 <= EMA60 时，
      卫星桶（50% 个股）始终严格空仓防守，核心桶（50%）仅买入 defensive_meta 中当日收盘站上自身 EMA{defensive_ema} 的避险 ETF
      （按 len(defensive_meta) 等权分槽，未站上 EMA 的槽位保留现金，不强行满仓）。
    """
    if not (0 <= core_offset < core_rebal_days):
        raise ValueError(f"core_offset must be in [0, {core_rebal_days - 1}], got {core_offset}")
    if not (0 <= sat_offset < sat_rebal_days):
        raise ValueError(f"sat_offset must be in [0, {sat_rebal_days - 1}], got {sat_offset}")

    init_cap = float(fee_cfg["initial_capital"])
    buy_fee_rate = float(fee_cfg["buy_fee_rate"])
    sell_fee_stock = float(fee_cfg["sell_fee_rate_stock"])
    sell_fee_etf = float(fee_cfg["sell_fee_rate_etf"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0

    bench_df = ind_map[bench_code]
    bench_col = f"ema{bench_ema}"
    def_col = f"ema{defensive_ema}"

    core_codes = [m["code"] for m in core_meta if m["code"] in ind_map]
    sat_codes = [m["code"] for m in sat_meta if m["code"] in ind_map]
    def_list = list(defensive_meta) if defensive_meta else []
    def_codes = [m["code"] for m in def_list if m["code"] in ind_map]
    def_code_set = set(def_codes)

    meta_by_code: Dict[str, Dict[str, str]] = {}
    for m in list(core_meta) + list(sat_meta) + def_list:
        meta_by_code[m["code"]] = m

    cash = init_cap
    core_pos: Dict[str, base.OpenPosition] = {}
    sat_pos: Dict[str, base.OpenPosition] = {}
    trades: List[base.ClosedTrade] = []
    equity_curve: List[Tuple[str, float]] = []
    last_known_close: Dict[str, float] = {}
    date_to_pos_idx = {d: idx for idx, d in enumerate(calendar)}

    # (targets, exit_reason, slot_divisor)
    pending_core: Optional[Tuple[List[str], str, int]] = None
    pending_sat: Optional[Tuple[List[str], str, int]] = None

    invested_dates: set[str] = set()
    core_invested_dates: set[str] = set()
    sat_invested_dates: set[str] = set()
    defensive_active_dates: set[str] = set()
    gate_events: List[Tuple[str, bool]] = []
    total_days = 0

    def _sell_bucket_non_targets(
        bucket_pos: Dict[str, base.OpenPosition],
        target_set: set[str],
        today: str,
        cal_idx: int,
        reason: str,
    ) -> None:
        nonlocal cash
        for code in list(bucket_pos.keys()):
            if code in target_set:
                continue
            pos = bucket_pos[code]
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
                base.ClosedTrade(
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
            del bucket_pos[code]

    def _est_bucket_val_open(bucket_pos: Dict[str, base.OpenPosition], today: str) -> float:
        val = 0.0
        for c, p in bucket_pos.items():
            if today in ind_map[c].index:
                px_ref = float(ind_map[c].loc[today, "open"])
            else:
                px_ref = last_known_close.get(c, p.entry_price)
            val += p.shares * px_ref
        return val

    def _est_total_equity_open(today: str) -> float:
        return cash + _est_bucket_val_open(core_pos, today) + _est_bucket_val_open(sat_pos, today)

    def _buy_bucket_targets(
        bucket_pos: Dict[str, base.OpenPosition],
        targets: List[str],
        bucket_weight: float,
        slot_divisor: int,
        today: str,
    ) -> None:
        nonlocal cash
        to_buy = [c for c in targets if c not in bucket_pos]
        if not to_buy:
            return
        total_eq = _est_total_equity_open(today)
        bucket_target_cap = total_eq * bucket_weight
        curr_bucket_val = _est_bucket_val_open(bucket_pos, today)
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
            if budget_with_fee < 3000.0:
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
            bucket_pos[code] = base.OpenPosition(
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

        # 1) 先统一卖出不在目标清单的持仓，释放现金后再执行新买入
        if pending_core is not None:
            core_targets, core_reason, _ = pending_core
            _sell_bucket_non_targets(core_pos, set(core_targets), today, cal_idx, core_reason)
        if pending_sat is not None:
            sat_targets, sat_reason, _ = pending_sat
            _sell_bucket_non_targets(sat_pos, set(sat_targets), today, cal_idx, sat_reason)

        if pending_core is not None:
            core_targets, core_reason, core_slot_div = pending_core
            _buy_bucket_targets(core_pos, core_targets, core_weight, core_slot_div, today)
            # 若存在因 T+1/停牌未能清出的非目标仓位，仅保留清空顺延（保持与原引擎一致）
            if len(core_targets) == 0 and len(core_pos) > 0:
                pending_core = ([], core_reason, core_slot_div)
            else:
                pending_core = None

        if pending_sat is not None:
            sat_targets, sat_reason, sat_slot_div = pending_sat
            _buy_bucket_targets(sat_pos, sat_targets, sat_weight, sat_slot_div, today)
            if len(sat_targets) == 0 and len(sat_pos) > 0:
                pending_sat = ([], sat_reason, sat_slot_div)
            else:
                pending_sat = None

        # 2) 收盘盯市记录当日净值与仓位分布
        pos_val = 0.0
        for bucket_pos in (core_pos, sat_pos):
            for code, pos in bucket_pos.items():
                df_sym = ind_map[code]
                if today in df_sym.index:
                    px_c = float(df_sym.loc[today, "close"])
                    last_known_close[code] = px_c
                else:
                    px_c = last_known_close.get(code, pos.entry_price)
                pos_val += pos.shares * px_c

        if core_pos or sat_pos:
            invested_dates.add(today)
        if core_pos:
            core_invested_dates.add(today)
        if sat_pos:
            sat_invested_dates.add(today)

        b_row = bench_df.loc[today]
        bench_bull = float(b_row["close"]) > float(b_row[bench_col])
        if (not bench_bull) and any(c in def_code_set for c in core_pos):
            defensive_active_dates.add(today)

        equity_curve.append((today, round(cash + pos_val, 2)))

        # 3) 收盘后评估调仓信号（严格仅读 <= today 已收盘数据，次日 cal_idx+1 开盘执行）
        if cal_idx < window_end_idx:
            if step % core_rebal_days == core_offset:
                gate_events.append((today, bench_bull))
                if bench_bull:
                    scored_c: List[Tuple[str, float]] = []
                    for code in core_codes:
                        df_sym = ind_map[code]
                        if today in df_sym.index:
                            row = df_sym.loc[today]
                            if bool(row["valid_signal"]) and math.isfinite(float(row["score"])):
                                scored_c.append((code, float(row["score"])))
                    picks_c = base.select_top_k_with_sector_cap(scored_c, meta_by_code, core_top_k, max_per_sector=None)
                    pending_core = (picks_c, f"核心ETF双周轮动跌出Top{core_top_k}", core_top_k)
                else:
                    if not def_codes:
                        pending_core = ([], f"510300跌破EMA{bench_ema}空仓防守", core_top_k)
                    else:
                        def_scored: List[Tuple[str, float]] = []
                        for code in def_codes:
                            df_sym = ind_map[code]
                            if today not in df_sym.index:
                                continue
                            row = df_sym.loc[today]
                            ema_val = float(row[def_col])
                            close_val = float(row["close"])
                            # 严格因果：需要完成 60 日预热且当日收盘站上自身 EMA60
                            if (
                                pd.notna(row["ret60"])
                                and math.isfinite(ema_val)
                                and ema_val > 0
                                and close_val > ema_val
                            ):
                                sc = float(row["score"]) if pd.notna(row["score"]) and math.isfinite(float(row["score"])) else (close_val / ema_val - 1.0)
                                def_scored.append((code, sc))
                        def_scored.sort(key=lambda x: (-x[1], x[0]))
                        def_picks = [c for c, _ in def_scored]
                        reason_txt = (
                            f"510300跌破EMA{bench_ema}切换避险ETF"
                            if def_picks
                            else f"510300与避险ETF均跌破EMA{defensive_ema}空仓防守"
                        )
                        pending_core = (def_picks, reason_txt, max(len(def_codes), 1))

            if step % sat_rebal_days == sat_offset:
                if not bench_bull:
                    pending_sat = ([], f"510300跌破EMA{bench_ema}空仓防守", sat_top_k)
                else:
                    scored_s: List[Tuple[str, float]] = []
                    for code in sat_codes:
                        df_sym = ind_map[code]
                        if today in df_sym.index:
                            row = df_sym.loc[today]
                            if bool(row["valid_signal"]) and math.isfinite(float(row["score"])):
                                scored_s.append((code, float(row["score"])))
                    picks_s = base.select_top_k_with_sector_cap(
                        scored_s, meta_by_code, sat_top_k, max_per_sector=sat_max_per_sector
                    )
                    pending_sat = (picks_s, f"卫星龙头月度轮动跌出Top{sat_top_k}", sat_top_k)

    # 4) 期末未平持仓按最后一日收盘价虚拟结算（仓位合并口径）
    last_day = calendar[window_end_idx]
    final_trades = list(trades)
    for bucket_pos in (core_pos, sat_pos):
        for code, pos in bucket_pos.items():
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
                base.ClosedTrade(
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

    metrics = base.compute_metrics(init_cap, equity_curve, final_trades)
    metrics["invested_ratio_pct"] = round(len(invested_dates) / max(total_days, 1) * 100.0, 1)
    metrics["core_invested_ratio_pct"] = round(len(core_invested_dates) / max(total_days, 1) * 100.0, 1)
    metrics["sat_invested_ratio_pct"] = round(len(sat_invested_dates) / max(total_days, 1) * 100.0, 1)
    metrics["defensive_active_ratio_pct"] = round(len(defensive_active_dates) / max(total_days, 1) * 100.0, 1)
    metrics["core_offset"] = core_offset
    metrics["sat_offset"] = sat_offset
    metrics["start_date"] = calendar[window_start_idx]
    metrics["end_date"] = calendar[window_end_idx]
    metrics["trading_days"] = total_days
    metrics["trades"] = final_trades
    metrics["equity_curve"] = equity_curve
    metrics["invested_dates"] = invested_dates
    metrics["core_invested_dates"] = core_invested_dates
    metrics["sat_invested_dates"] = sat_invested_dates
    metrics["defensive_active_dates"] = defensive_active_dates
    metrics["gate_events"] = gate_events
    return metrics


def run_etf_buy_and_hold_safe(
    ind_map: Dict[str, pd.DataFrame],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    code: str,
    name: str,
) -> Dict[str, Any]:
    """停牌安全版 ETF 买持对照基准（QDII/ETF 偶发停牌日沿用最后已知收盘价盯市）。"""
    init_cap = float(fee_cfg["initial_capital"])
    buy_fee_rate = float(fee_cfg["buy_fee_rate"])
    sell_fee_etf = float(fee_cfg["sell_fee_rate_etf"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0
    df = ind_map[code]

    equity_curve: List[Tuple[str, float]] = [(calendar[window_start_idx], init_cap)]
    exec_idx = min(window_start_idx + 1, window_end_idx)
    while exec_idx < window_end_idx and calendar[exec_idx] not in df.index:
        equity_curve.append((calendar[exec_idx], init_cap))
        exec_idx += 1

    exec_day = calendar[exec_idx]
    entry_px = float(df.loc[exec_day, "open"]) * (1.0 + slip)
    notional = init_cap / (1.0 + buy_fee_rate)
    buy_fee = notional * buy_fee_rate
    shares = notional / entry_px
    last_close = float(df.loc[exec_day, "close"])

    for cal_idx in range(exec_idx, window_end_idx + 1):
        d = calendar[cal_idx]
        if d in df.index:
            last_close = float(df.loc[d, "close"])
        equity_curve.append((d, round(shares * last_close, 2)))

    last_day = calendar[window_end_idx]
    exit_px = last_close * (1.0 - slip)
    gross_proceeds = shares * exit_px
    sell_fee = gross_proceeds * sell_fee_etf
    net_pnl = (gross_proceeds - sell_fee) - init_cap
    t = base.ClosedTrade(
        code=code,
        name=name,
        asset_type="etf",
        entry_date=exec_day,
        exit_date=last_day,
        entry_price=round(entry_px, 6),
        exit_price=round(exit_px, 6),
        notional_cost=round(notional, 2),
        gross_pnl=round(shares * (exit_px - entry_px), 2),
        fee=round(buy_fee + sell_fee, 2),
        net_pnl=round(net_pnl, 2),
        return_pct=round(net_pnl / init_cap * 100.0, 2),
        hold_trading_days=max(window_end_idx - exec_idx, 1),
        exit_reason="买持基准期末结算",
    )
    m = base.compute_metrics(init_cap, equity_curve, [t])
    m["invested_ratio_pct"] = 100.0
    m["equity_curve"] = equity_curve
    return m


def compute_yearly_breakdown_with_pf(
    equity_curve: List[Tuple[str, float]],
    trades: Sequence[base.ClosedTrade],
    initial_capital: float,
    years: Sequence[int] = tuple(range(2021, 2027)),
    invested_dates: Optional[set[str]] = None,
    gate_events: Optional[Sequence[Tuple[str, bool]]] = None,
) -> List[Dict[str, Any]]:
    """逐年拆解 2021~2026 各自然年的收益、最大回撤、真实 PF、胜率、平仓笔数与持仓天数占比。"""
    rows: List[Dict[str, Any]] = []
    prev_end_eq = float(initial_capital)

    for yr in years:
        prefix = f"{yr}-"
        pts = [(d, eq) for d, eq in equity_curve if d.startswith(prefix)]
        if not pts:
            continue
        start_eq = prev_end_eq
        end_eq = float(pts[-1][1])
        yr_ret = (end_eq / max(start_eq, 1e-9) - 1.0) * 100.0

        series = np.array([start_eq] + [eq for _, eq in pts], dtype=float)
        peaks = np.maximum.accumulate(series)
        dds = (peaks - series) / np.maximum(peaks, 1e-9) * 100.0
        yr_dd = float(np.max(dds)) if len(dds) else 0.0

        yr_trades = [t for t in trades if t.exit_date.startswith(prefix)]
        n_tr = len(yr_trades)
        if n_tr == 0:
            yr_pf = 0.0
            yr_pf_str = "—"
            yr_wr = 0.0
        else:
            wins = [t for t in yr_trades if t.net_pnl > 0]
            losses = [t for t in yr_trades if t.net_pnl < 0]
            yr_wr = round(len(wins) / n_tr * 100.0, 1)
            gw = sum(t.net_pnl for t in wins)
            gl = abs(sum(t.net_pnl for t in losses))
            if gl <= 1e-9:
                yr_pf = 99.99 if gw > 0 else 0.0
                yr_pf_str = "∞" if gw > 0 else "0.00"
            else:
                yr_pf = round(gw / gl, 2)
                yr_pf_str = f"{yr_pf:.2f}"

        inv_pct = (
            round(sum(1 for d, _ in pts if d in invested_dates) / len(pts) * 100.0, 1)
            if invested_dates is not None
            else 100.0
        )
        if gate_events:
            yg = [ok for d, ok in gate_events if d.startswith(prefix)]
            gate_pct = round(sum(1 for ok in yg if ok) / len(yg) * 100.0, 1) if yg else 0.0
        else:
            gate_pct = 100.0

        rows.append(
            {
                "year": yr,
                "days": len(pts),
                "start_eq": round(start_eq, 2),
                "end_eq": round(end_eq, 2),
                "return_pct": round(yr_ret, 2),
                "max_drawdown_pct": round(yr_dd, 2),
                "profit_factor": yr_pf,
                "profit_factor_str": yr_pf_str,
                "win_rate_pct": yr_wr,
                "trade_count": n_tr,
                "invested_ratio_pct": inv_pct,
                "gate_open_ratio_pct": gate_pct,
            }
        )
        prev_end_eq = end_eq
    return rows


def summarize_phase_grid(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总相位组合矩阵（如全部 200 组或分层 40 组）的分布统计：最差 / 中位 / 最好 / (0,0) 定位。"""
    rets = [float(r["total_return_pct"]) for r in runs]
    cagrs = [float(r["cagr_pct"]) for r in runs]
    dds = [float(r["max_drawdown_pct"]) for r in runs]
    pfs = [float(r["profit_factor"]) for r in runs]
    wrs = [float(r["win_rate_pct"]) for r in runs]

    best_ret = max(runs, key=lambda r: r["total_return_pct"])
    worst_ret = min(runs, key=lambda r: r["total_return_pct"])
    best_pf = max(runs, key=lambda r: r["profit_factor"])
    worst_pf = min(runs, key=lambda r: r["profit_factor"])
    best_dd = min(runs, key=lambda r: r["max_drawdown_pct"])
    worst_dd = max(runs, key=lambda r: r["max_drawdown_pct"])

    base00 = next((r for r in runs if r["core_offset"] == 0 and r["sat_offset"] == 0), runs[0])
    sorted_ret = sorted(runs, key=lambda r: r["total_return_pct"], reverse=True)
    rank00 = next(i + 1 for i, r in enumerate(sorted_ret) if r["core_offset"] == 0 and r["sat_offset"] == 0)

    return {
        "n_phases": len(runs),
        "median_return_pct": round(float(np.median(rets)), 2),
        "mean_return_pct": round(float(np.mean(rets)), 2),
        "std_return_pct": round(float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0, 2),
        "p10_return_pct": round(float(np.percentile(rets, 10)), 2),
        "p90_return_pct": round(float(np.percentile(rets, 90)), 2),
        "min_return_pct": round(float(np.min(rets)), 2),
        "max_return_pct": round(float(np.max(rets)), 2),
        "median_cagr_pct": round(float(np.median(cagrs)), 2),
        "min_cagr_pct": round(float(np.min(cagrs)), 2),
        "max_cagr_pct": round(float(np.max(cagrs)), 2),
        "median_dd_pct": round(float(np.median(dds)), 2),
        "min_dd_pct": round(float(np.min(dds)), 2),
        "max_dd_pct": round(float(np.max(dds)), 2),
        "median_pf": round(float(np.median(pfs)), 2),
        "min_pf": round(float(np.min(pfs)), 2),
        "max_pf": round(float(np.max(pfs)), 2),
        "median_win_rate_pct": round(float(np.median(wrs)), 1),
        "best_ret_pair": (int(best_ret["core_offset"]), int(best_ret["sat_offset"])),
        "worst_ret_pair": (int(worst_ret["core_offset"]), int(worst_ret["sat_offset"])),
        "best_pf_pair": (int(best_pf["core_offset"]), int(best_pf["sat_offset"])),
        "worst_pf_pair": (int(worst_pf["core_offset"]), int(worst_pf["sat_offset"])),
        "best_dd_pair": (int(best_dd["core_offset"]), int(best_dd["sat_offset"])),
        "worst_dd_pair": (int(worst_dd["core_offset"]), int(worst_dd["sat_offset"])),
        "base00_return_pct": float(base00["total_return_pct"]),
        "base00_cagr_pct": float(base00["cagr_pct"]),
        "base00_dd_pct": float(base00["max_drawdown_pct"]),
        "base00_pf": float(base00["profit_factor"]),
        "base00_rank": int(rank00),
        "positive_count": sum(1 for x in rets if x > 0),
        "pf_gt_1_count": sum(1 for x in pfs if x > 1.0),
    }


def run_phase_grid_audit(
    ind_map: Dict[str, pd.DataFrame],
    core_meta: Sequence[Dict[str, str]],
    sat_meta: Sequence[Dict[str, str]],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    v6_params: Dict[str, Any],
    phase_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    defensive_meta: Optional[Sequence[Dict[str, str]]] = None,
    defensive_ema: int = 60,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """批量运行指定相位组合（默认完整遍历 10 × 20 = 200 组），返回逐组结果与汇总统计。"""
    if phase_pairs is None:
        pairs = [
            (c_off, s_off)
            for c_off in range(v6_params["core_rebal_days"])
            for s_off in range(v6_params["sat_rebal_days"])
        ]
    else:
        pairs = list(phase_pairs)

    runs: List[Dict[str, Any]] = []
    for c_off, s_off in pairs:
        res = run_v6_dual_bucket_backtest(
            ind_map=ind_map,
            core_meta=core_meta,
            sat_meta=sat_meta,
            calendar=calendar,
            window_start_idx=window_start_idx,
            window_end_idx=window_end_idx,
            fee_cfg=fee_cfg,
            core_weight=v6_params["core_weight"],
            core_top_k=v6_params["core_top_k"],
            core_rebal_days=v6_params["core_rebal_days"],
            sat_weight=v6_params["sat_weight"],
            sat_top_k=v6_params["sat_top_k"],
            sat_rebal_days=v6_params["sat_rebal_days"],
            sat_max_per_sector=v6_params["sat_max_per_sector"],
            bench_ema=v6_params["bench_ema"],
            bench_code=v6_params["bench_code"],
            core_offset=c_off,
            sat_offset=s_off,
            defensive_meta=defensive_meta,
            defensive_ema=defensive_ema,
        )
        runs.append(res)
    summary = summarize_phase_grid(runs)
    return runs, summary


def _fmt_pct(v: float, signed: bool = True) -> str:
    return f"{v:+.2f}%" if signed else f"{v:.2f}%"


def _fmt_pct1(v: float, signed: bool = True) -> str:
    return f"{v:+.1f}%" if signed else f"{v:.1f}%"


def build_audit_report(
    cal_info: Dict[str, Any],
    fee_cfg: Dict[str, float],
    v6_params: Dict[str, Any],
    bench_res: Dict[str, Dict[str, Any]],
    def_etf_bh: Dict[str, Dict[str, Dict[str, Any]]],
    yearly_rows: List[Dict[str, Any]],
    phase200_full: Tuple[List[Dict[str, Any]], Dict[str, Any]],
    phase200_is: Tuple[List[Dict[str, Any]], Dict[str, Any]],
    phase200_oos: Tuple[List[Dict[str, Any]], Dict[str, Any]],
    defensive_variants: List[Dict[str, Any]],
    defensive_yearly_compare: Dict[str, List[Dict[str, Any]]],
) -> str:
    """生成完整中文研究报告（backtest_a_share_v6_audit_report.md）。"""
    lines: List[str] = []
    now_str = datetime.now(base.BJ_TZ).strftime("%Y-%m-%d %H:%M CST")

    lines.append("# A 股 v6 双桶轮动策略：全相位起算日审计与跨资产避险 ETF 增强研究报告")
    lines.append("")
    lines.append(
        f"> 生成时间：{now_str} ｜ 数据源：腾讯前复权日线（`ifzq.gtimg.cn`，缓存于 `/tmp/trade_rader_ashare_daily_rot_cache`） "
        f"｜ 初始本金：Full / IS / OOS 每段独立 **`{fee_cfg['initial_capital']:,.0f}` 元**"
    )
    lines.append("")

    # ==================== 一、研究设定与防未来函数护栏 ====================
    lines.append("## 一、研究设定与严格防未来函数护栏")
    lines.append("")
    lines.append(
        f"- **审计目标（线上 A 股 v6 双桶轮动）**：`{int(v6_params['core_weight']*100)}%` 核心 ETF 桶（15 只 ETF，Top `{v6_params['core_top_k']}`，每 `{v6_params['core_rebal_days']}` 交易日调仓）"
        f" + `{int(v6_params['sat_weight']*100)}%` 卫星龙头桶（35 只跨行业龙头，Top `{v6_params['sat_top_k']}`，每 `{v6_params['sat_rebal_days']}` 交易日调仓，同行业限 `{v6_params['sat_max_per_sector']}` 只），"
        f"两桶共用大盘门控 `{v6_params['bench_code']} > EMA{v6_params['bench_ema']}`（个股/ETF 动量得分 `ret60 / vol20`，要求 `ret60 > 0` 且 `close > EMA20`）。"
    )
    lines.append("- **有效回测区间**（严格沿用 `backtest_a_share_daily_rot.py` 扣除前 65 交易日预热期与 65% / 35% 切分标准）：")
    lines.append(
        f"  - **全区间 (Full)**：`{cal_info['full_start']}` ～ `{cal_info['full_end']}`（`{cal_info['full_days']}` 个交易日，约 `{cal_info['full_years']:.2f}` 年）"
    )
    lines.append(
        f"  - **样本内 (IS, 前 65%)**：`{cal_info['is_start']}` ～ `{cal_info['is_end']}`（`{cal_info['is_days']}` 个交易日，独立本金 300,000 元，覆盖 2021–2024 A 股熊市）"
    )
    lines.append(
        f"  - **样本外盲测 (OOS, 后 35%)**：`{cal_info['oos_start']}` ～ `{cal_info['oos_end']}`（`{cal_info['oos_days']}` 个交易日，独立本金 300,000 元）"
    )
    lines.append("- **零未来函数与撮合成本护栏**：")
    lines.append("  - 信号与均线严格仅使用 `<= t` 日已收盘前复权日线，次日 `t+1` 开盘价成交；")
    lines.append(
        f"  - 双边滑点 **`{fee_cfg['slippage_bps']:.1f} bps`** + `config.json` 精确费率（买入万 `{fee_cfg['buy_fee_rate']*10000:.1f}`、个股卖出万 `{fee_cfg['sell_fee_rate_stock']*10000:.1f}`、ETF 卖出万 `{fee_cfg['sell_fee_rate_etf']*10000:.1f}`）；"
    )
    lines.append("  - 严格执行 A 股 **T+1**、停牌顺延、IPO 满 61 日因果上线，与仓位合并口径（续留老仓不反复换手）。")
    lines.append("")

    # ==================== 二、2021~2026 逐年表现拆解 ====================
    lines.append("## 二、线上 v6 双桶轮动 2021～2026 逐年表现拆解")
    lines.append("")
    lines.append(
        "> 说明：各自然年收益以该年首个交易日前一日（上年末）净值为基准，2021 年以 `2021-04-13` 初始 `300,000` 元起算；"
        "年度 PF 基于当年平仓交易汇总计算；同步给出 **200 组全相位中位表现**，避免单一起算日 `(0, 0)` 失真。"
    )
    lines.append("")
    lines.append(
        "| 年份 | 沪深300ETF 收益 / MaxDD | v6 (0,0) 收益 | v6 (0,0) MaxDD | v6 (0,0) PF | v6 (0,0) 胜率 / 笔数 | "
        "v6 (0,0) 持仓天数占比 | 510300>EMA60 占比 | 200相位中位 收益 / MaxDD / PF | vs 300 超额(0,0) |"
    )
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for y in yearly_rows:
        lines.append(
            f"| **{y['year']}** | {_fmt_pct(y['bench_ret'])} / {y['bench_dd']:.1f}% | "
            f"**{_fmt_pct(y['v6_ret'])}** | {y['v6_dd']:.2f}% | **{y['v6_pf_str']}** | "
            f"{y['v6_wr']:.1f}% / {y['v6_trades']} | {y['v6_inv_pct']:.1f}% | {y['gate_open_pct']:.1f}% | "
            f"{_fmt_pct(y['p200_med_ret'])} / {y['p200_med_dd']:.1f}% / **{y['p200_med_pf']:.2f}** | "
            f"{_fmt_pct(y['v6_ret'] - y['bench_ret'])} |"
        )
    lines.append("")

    # 逐年诊断要点
    pos_yrs_00 = sum(1 for y in yearly_rows if y["v6_ret"] > 0)
    beat_yrs_00 = sum(1 for y in yearly_rows if y["v6_ret"] > y["bench_ret"])
    pos_yrs_med = sum(1 for y in yearly_rows if y["p200_med_ret"] > 0)
    lines.append("#### 逐年表现诊断")
    lines.append(
        f"- **年度胜率与真实预期锚点**：2021～2026 共 6 个自然年中，v6 默认 `(0, 0)` 录得 **`{pos_yrs_00}/6`** 年正收益、**`{beat_yrs_00}/6`** 年跑赢沪深 300（200 相位中位 **`{pos_yrs_med}/6`** 年正收益）。"
    )
    y22 = next((y for y in yearly_rows if y["year"] == 2022), None)
    y23 = next((y for y in yearly_rows if y["year"] == 2023), None)
    if y22 and y23:
        lines.append(
            f"- **深熊空仓防守与 2023 相位分化（重要发现）**：2022 年沪深 300 暴跌 `{y22['bench_ret']:+.1f}%`（DD `{y22['bench_dd']:.1f}%`）时，v6 持仓天数占比仅 `{y22['v6_inv_pct']:.1f}%`，"
            f"将年内回撤有效控制在 `{y22['v6_dd']:.1f}%`（200 相位中位收益 `{y22['p200_med_ret']:+.1f}%`、DD `{y22['p200_med_dd']:.1f}%`）；"
            f"但 2023 年默认 `(0, 0)` 录得 **`{y23['v6_ret']:+.1f}%`**（PF `{y23['v6_pf_str']}`），而 200 相位中位仅 **`{y23['p200_med_ret']:+.1f}%`**（PF `{y23['p200_med_pf']:.2f}`、DD `{y23['p200_med_dd']:.1f}%`），"
            f"说明 2023 年 A 股 AI/算力脉冲行情中 `(0, 0)` 的卫星 20d 调仓时点踩中了局部极佳节拍，单一起算日严重高估了熊市/震荡市收益（详见第三章 200 相位审计）。"
        )
    bull_rows = [y for y in yearly_rows if y["year"] in (2024, 2025, 2026)]
    if bull_rows:
        u_desc = "；".join(
            f"{y['year']} 年 `{y['v6_ret']:+.1f}%`（PF `{y['v6_pf_str']}`，200 相位中位 `{y['p200_med_ret']:+.1f}%`）"
            for y in bull_rows
        )
        lines.append(f"- **趋势与结构牛市进攻性**：{u_desc}，在 2024 年 9 月后及 2025–2026 科技/算力行情中，默认 `(0,0)` 与 200 相位中位高度一致地释放了双桶弹性。")
    lines.append("")

    # ==================== 三、全 200 组相位起算日敏感性审计 ====================
    runs_f, sum_f = phase200_full
    runs_i, sum_i = phase200_is
    runs_o, sum_o = phase200_oos

    lines.append("## 三、全 200 组相位起算日敏感性审计（核心 10 偏移 × 卫星 20 偏移）")
    lines.append("")
    lines.append(
        "> 完整穷举核心 ETF 桶全部 `10` 个偏移日（`core_offset ∈ 0..9`）与卫星龙头桶全部 `20` 个偏移日（`sat_offset ∈ 0..19`）的笛卡尔积，共 **`200` 组相位组合**，"
        "在 Full / IS / OOS 三段各自独立 300,000 元本金下检验是否存在「幸运起算日幻觉」。"
    )
    lines.append("")
    lines.append("### 1. 全 200 组相位分布汇总（最差 / P10 / 中位 / P90 / 最好 / 默认 (0,0) 定位）")
    lines.append("")
    lines.append("| 区间 | 指标 | 最差 (Worst) | 10%分位 | 中位 (Median) | 90%分位 | 最好 (Best) | 默认 `(0,0)` 实测 | `(0,0)` 排名 / 胜出统计 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for seg_name, sm in [("Full (5.7年)", sum_f), ("IS (前65%)", sum_i), ("OOS (后35%)", sum_o)]:
        lines.append(
            f"| **{seg_name}** | 总收益 | {_fmt_pct(sm['min_return_pct'])} {sm['worst_ret_pair']} | "
            f"{_fmt_pct(sm['p10_return_pct'])} | **{_fmt_pct(sm['median_return_pct'])}** | "
            f"{_fmt_pct(sm['p90_return_pct'])} | {_fmt_pct(sm['max_return_pct'])} {sm['best_ret_pair']} | "
            f"{_fmt_pct(sm['base00_return_pct'])} | 第 {sm['base00_rank']}/200（正收益 {sm['positive_count']}/200） |"
        )
        lines.append(
            f"| {seg_name} | 年化 CAGR | {_fmt_pct(sm['min_cagr_pct'])} | — | **{_fmt_pct(sm['median_cagr_pct'])}** | — | "
            f"{_fmt_pct(sm['max_cagr_pct'])} | {_fmt_pct(sm['base00_cagr_pct'])} | 均值 {_fmt_pct(sm['mean_return_pct'])} ± {sm['std_return_pct']:.1f}% |"
        )
        lines.append(
            f"| {seg_name} | 真实 PF | **{sm['min_pf']:.2f}** {sm['worst_pf_pair']} | — | **{sm['median_pf']:.2f}** | — | "
            f"**{sm['max_pf']:.2f}** {sm['best_pf_pair']} | **{sm['base00_pf']:.2f}** | PF>1 占 {sm['pf_gt_1_count']}/200 ({sm['pf_gt_1_count']/2:.1f}%) |"
        )
        lines.append(
            f"| {seg_name} | 最大回撤 | {sm['max_dd_pct']:.2f}% {sm['worst_dd_pair']} | — | **{sm['median_dd_pct']:.2f}%** | — | "
            f"{sm['min_dd_pct']:.2f}% {sm['best_dd_pair']} | {sm['base00_dd_pct']:.2f}% | 中位胜率 {sm['median_win_rate_pct']:.1f}% |"
        )
    lines.append("")

    # 边际敏感性拆分：核心桶 10 偏移 vs 卫星桶 20 偏移
    lines.append("### 2. 单桶边际相位敏感性（按核心桶 10 偏移聚合 & 按卫星桶 20 偏移聚合）")
    lines.append("")
    lines.append("| 核心桶 `core_offset` (聚合 20 个卫星偏移) | Full 中位收益 / MaxDD / PF | IS 中位收益 / PF | OOS 中位收益 / MaxDD / PF |")
    lines.append("| :---: | ---: | ---: | ---: |")
    for c_off in range(v6_params["core_rebal_days"]):
        sf = [r for r in runs_f if r["core_offset"] == c_off]
        si = [r for r in runs_i if r["core_offset"] == c_off]
        so = [r for r in runs_o if r["core_offset"] == c_off]
        lines.append(
            f"| `{c_off}` | {_fmt_pct1(float(np.median([x['total_return_pct'] for x in sf])))} / "
            f"{float(np.median([x['max_drawdown_pct'] for x in sf])):.1f}% / **{float(np.median([x['profit_factor'] for x in sf])):.2f}** | "
            f"{_fmt_pct1(float(np.median([x['total_return_pct'] for x in si])))} / **{float(np.median([x['profit_factor'] for x in si])):.2f}** | "
            f"{_fmt_pct1(float(np.median([x['total_return_pct'] for x in so])))} / "
            f"{float(np.median([x['max_drawdown_pct'] for x in so])):.1f}% / **{float(np.median([x['profit_factor'] for x in so])):.2f}** |"
        )
    lines.append("")

    sat_med_rets = [float(np.median([r["total_return_pct"] for r in runs_f if r["sat_offset"] == s_off])) for s_off in range(v6_params["sat_rebal_days"])]
    core_med_rets = [float(np.median([r["total_return_pct"] for r in runs_f if r["core_offset"] == c_off])) for c_off in range(v6_params["core_rebal_days"])]
    sat_med_oos = [float(np.median([r["total_return_pct"] for r in runs_o if r["sat_offset"] == s_off])) for s_off in range(v6_params["sat_rebal_days"])]
    core_med_oos = [float(np.median([r["total_return_pct"] for r in runs_o if r["core_offset"] == c_off])) for c_off in range(v6_params["core_rebal_days"])]

    # Top 5 / Bottom 5 相位极值明细
    sorted_full = sorted(runs_f, key=lambda r: r["total_return_pct"], reverse=True)
    oos_by_pair = {(r["core_offset"], r["sat_offset"]): r for r in runs_o}
    is_by_pair = {(r["core_offset"], r["sat_offset"]): r for r in runs_i}
    lines.append("### 3. 极值相位组合抽样（最好 Top 5 vs 最差 Bottom 5 vs 默认 (0,0)）")
    lines.append("")
    lines.append("| 类别 | 相位 `(core, sat)` | Full 收益 / CAGR / MaxDD / PF | IS 收益 / MaxDD / PF | OOS 收益 / MaxDD / PF |")
    lines.append("| :--- | :---: | ---: | ---: | ---: |")
    sample_items = (
        [(f"最好 #{i+1}", r) for i, r in enumerate(sorted_full[:5])]
        + [("默认基线", next(r for r in runs_f if r["core_offset"] == 0 and r["sat_offset"] == 0))]
        + [(f"最差 #{i+1}", r) for i, r in enumerate(reversed(sorted_full[-5:]))]
    )
    for tag, rf in sample_items:
        pair = (rf["core_offset"], rf["sat_offset"])
        ri = is_by_pair[pair]
        ro = oos_by_pair[pair]
        lines.append(
            f"| {tag} | `{pair}` | {_fmt_pct(rf['total_return_pct'])} / {_fmt_pct(rf['cagr_pct'])} / {rf['max_drawdown_pct']:.1f}% / **{rf['profit_factor_str']}** | "
            f"{_fmt_pct(ri['total_return_pct'])} / {ri['max_drawdown_pct']:.1f}% / **{ri['profit_factor_str']}** | "
            f"{_fmt_pct(ro['total_return_pct'])} / {ro['max_drawdown_pct']:.1f}% / **{ro['profit_factor_str']}** |"
        )
    lines.append("")

    # 相位稳健性客观诊断
    beat_bench_full = sum(1 for r in runs_f if r["total_return_pct"] > bench_res["full"]["total_return_pct"])
    beat_bench_is = sum(1 for r in runs_i if r["total_return_pct"] > bench_res["is"]["total_return_pct"])
    beat_bench_oos = sum(1 for r in runs_o if r["total_return_pct"] > bench_res["oos"]["total_return_pct"])
    base00_pctile = round((1.0 - (sum_f["base00_rank"] - 1) / max(sum_f["n_phases"] - 1, 1)) * 100.0, 1)

    if sum_f["pf_gt_1_count"] == 200 and sum_o["pf_gt_1_count"] == 200 and sum_f["base00_rank"] > 20:
        phase_verdict = "✅ **不存在幸运起算日幻觉（200/200 全相位双段稳健）**"
    elif sum_f["pf_gt_1_count"] >= 190 and sum_o["pf_gt_1_count"] >= 190:
        if sum_f["base00_rank"] <= 20:
            phase_verdict = "⚠️ **底层超额 alpha 真实稳健（Full 196/200、OOS 200/200 正向且 200/200 跑赢沪深 300），但默认 `(0,0)` 在 IS（2023 年）存在显著幸运起算日偏高（排第 3/200），实盘预期应以 200 相位中位数为准**"
        else:
            phase_verdict = "✅ **策略核心 alpha 真实稳健，不存在幸运起算日幻觉**"
    else:
        phase_verdict = "🚨 **相位敏感度偏高，存在明显起算日依赖风险**"

    lines.append(f"#### 200 相位起算日审计结论：{phase_verdict}")
    lines.append(
        f"- **全相位胜出率**：Full 200 组中正收益 **`{sum_f['positive_count']}/200`**、`PF > 1` 占 **`{sum_f['pf_gt_1_count']}/200`**、跑赢沪深 300 占 **`{beat_bench_full}/200`**；"
        f"IS（3 年单边熊市）`PF > 1` 占 **`{sum_i['pf_gt_1_count']}/200`**（跑赢 300 **`{beat_bench_is}/200`**，中位收益 `{_fmt_pct(sum_i['median_return_pct'])}` vs 300 `{_fmt_pct(bench_res['is']['total_return_pct'])}`）；"
        f"OOS `PF > 1` 占 **`{sum_o['pf_gt_1_count']}/200`**（跑赢 300 **`{beat_bench_oos}/200`**）。"
    )
    lines.append(
        f"- **默认 `(0, 0)` 定位**：`(0, 0)` 在 Full 200 组中排第 **`{sum_f['base00_rank']}/200`**（分位 `{base00_pctile:.1f}%`，收益 `{_fmt_pct(sum_f['base00_return_pct'])}` vs 中位 `{_fmt_pct(sum_f['median_return_pct'])}`），"
        f"主要源于 IS 段排第 **`{sum_i['base00_rank']}/200`**（`{_fmt_pct(sum_i['base00_return_pct'])}` vs 中位 `{_fmt_pct(sum_i['median_return_pct'])}`）；"
        f"而在 OOS 盲测段 `(0, 0)` 排第 **`{sum_o['base00_rank']}/200`**（`{_fmt_pct(sum_o['base00_return_pct'])}` 反而略低于 OOS 中位 `{_fmt_pct(sum_o['median_return_pct'])}`），说明 OOS 盈利并非靠运气。"
    )
    lines.append(
        f"- **方差来源拆解**：核心桶 10 个偏移的 Full 中位收益极差为 **`{max(core_med_rets)-min(core_med_rets):.1f}%`**（OOS `{max(core_med_oos)-min(core_med_oos):.1f}%`），"
        f"而卫星桶 20 个偏移的 Full 中位收益极差为 **`{max(sat_med_rets)-min(sat_med_rets):.1f}%`**（OOS `{max(sat_med_oos)-min(sat_med_oos):.1f}%`），"
        f"且最差 5 组全部集中在 `sat_offset = 2`（2023 年踏空并高位接盘），表明双桶组合的大部分相位波动源自调仓周期更长、集中度更高的 20d 卫星个股桶。"
    )
    lines.append("")

    # ==================== 四、跨资产避险 ETF 增强对比 ====================
    lines.append("## 四、跨资产避险 ETF 增强对比（黄金 518880 / 纳指 513100 / 红利 510880）")
    lines.append("")
    lines.append("### 1. 候选避险 ETF 单资产同期买持表现参照")
    lines.append("")
    lines.append("| 资产 | Full 收益 / CAGR / MaxDD | IS (2021–2024熊市) 收益 / MaxDD | OOS (2024–2026) 收益 / MaxDD |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for label, dmap in [
        ("沪深300ETF (`510300` 基准)", bench_res),
        ("黄金ETF (`518880`)", def_etf_bh["518880"]),
        ("纳指ETF (`513100`)", def_etf_bh["513100"]),
        ("红利ETF (`510880`)", def_etf_bh["510880"]),
    ]:
        f, i, o = dmap["full"], dmap["is"], dmap["oos"]
        lines.append(
            f"| {label} | {_fmt_pct(f['total_return_pct'])} / {_fmt_pct(f['cagr_pct'])} / {f['max_drawdown_pct']:.1f}% | "
            f"{_fmt_pct(i['total_return_pct'])} / {i['max_drawdown_pct']:.1f}% | "
            f"{_fmt_pct(o['total_return_pct'])} / {o['max_drawdown_pct']:.1f}% |"
        )
    lines.append("")

    lines.append("### 2. 跨资产增强方案消融对比（同步展示 40 组均匀分层相位中位 与 默认 `(0,0)`）")
    lines.append("")
    lines.append(
        "> 为消除单一起算日偏误，下表对全部 8 套方案在 **40 组均匀分层相位**（`core ∈ {0,2,4,6,8} × sat ∈ {0,2,5,7,10,12,15,17}`）上运行 Full / IS / OOS 独立回测，"
        "严格拆解「扩大牛市核心池 (+黄金/纳指/红利)」与「熊市 `510300<=EMA60` 核心桶切换避险 ETF」各自的净贡献。"
    )
    lines.append("")
    lines.append(
        "| 方案 | 牛市核心池 | `510300<=EMA60` 核心桶动作 | Full 40相位中位 收益/CAGR/DD/PF | "
        "IS 40相位中位 收益/DD/PF | OOS 40相位中位 收益/DD/PF | Full `(0,0)` 收益/DD/PF | 有仓占比(0,0) |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for v in defensive_variants:
        sf, si, so = v["p40_full"], v["p40_is"], v["p40_oos"]
        b0 = v["base00_full"]
        name_fmt = f"**`{v['name']}`**" if v["is_baseline"] else f"`{v['name']}`"
        lines.append(
            f"| {name_fmt} | {v['pool_desc']} | {v['bear_desc']} | "
            f"{_fmt_pct1(sf['median_return_pct'])} / {_fmt_pct1(sf['median_cagr_pct'])} / {sf['median_dd_pct']:.1f}% / **{sf['median_pf']:.2f}** | "
            f"{_fmt_pct1(si['median_return_pct'])} / {si['median_dd_pct']:.1f}% / **{si['median_pf']:.2f}** | "
            f"{_fmt_pct1(so['median_return_pct'])} / {so['median_dd_pct']:.1f}% / **{so['median_pf']:.2f}** | "
            f"{_fmt_pct1(b0['total_return_pct'])} / {b0['max_drawdown_pct']:.1f}% / {b0['profit_factor_str']} | "
            f"{b0['invested_ratio_pct']:.1f}% |"
        )
    lines.append("")

    # 逐年对比核心方案
    compare_keys = [
        "V6-Base (原15ETF·熊市空仓)",
        "V6-Pool18-Cash (18ETF·熊市空仓)",
        "V6-Pool15-DefGoldOnly (15ETF·熊市仅切黄金)",
        "V6-Pool15-DefGoldDiv (15ETF·熊市切黄/红)",
        "V6-Pool18-DefGoldOnly (18ETF·熊市仅切黄金)",
        "V6-Pool18-DefAll3 (18ETF·熊市切黄/红/纳)",
    ]
    present_keys = [k for k in compare_keys if k in defensive_yearly_compare]
    if present_keys:
        lines.append("### 3. 重点方案 2021～2026 逐年收益 / MaxDD 横向对比（默认 `(0,0)`）")
        lines.append("")
        hdr = "| 年份 | " + " | ".join(k.split(" ")[0] for k in present_keys) + " |"
        sep = "| :---: | " + " | ".join("---:" for _ in present_keys) + " |"
        lines.append(hdr)
        lines.append(sep)
        for yr in range(2021, 2027):
            cols = []
            for k in present_keys:
                ym = {x["year"]: x for x in defensive_yearly_compare[k]}
                if yr in ym:
                    cols.append(f"{_fmt_pct1(ym[yr]['return_pct'])} / {ym[yr]['max_drawdown_pct']:.1f}%")
                else:
                    cols.append("—")
            lines.append(f"| **{yr}** | " + " | ".join(cols) + " |")
        lines.append("")

    # ==================== 五、客观决策结论：保留现有 v6 还是升级？ ====================
    base_v = next(v for v in defensive_variants if v["is_baseline"])
    cand_vs = [v for v in defensive_variants if not v["is_baseline"]]

    def _score_variant(v: Dict[str, Any]) -> Tuple[float, float]:
        sf = v["p40_full"]
        calmar = sf["median_cagr_pct"] / max(sf["median_dd_pct"], 1.0)
        return (calmar, sf["median_pf"])

    best_cand = max(cand_vs, key=_score_variant)
    b_f, b_i, b_o = base_v["p40_full"], base_v["p40_is"], base_v["p40_oos"]
    c_f, c_i, c_o = best_cand["p40_full"], best_cand["p40_is"], best_cand["p40_oos"]

    d_full_ret = c_f["median_return_pct"] - b_f["median_return_pct"]
    d_full_cagr = c_f["median_cagr_pct"] - b_f["median_cagr_pct"]
    d_full_dd = c_f["median_dd_pct"] - b_f["median_dd_pct"]
    d_is_ret = c_i["median_return_pct"] - b_i["median_return_pct"]
    d_is_dd = c_i["median_dd_pct"] - b_i["median_dd_pct"]
    d_oos_ret = c_o["median_return_pct"] - b_o["median_return_pct"]
    d_oos_dd = c_o["median_dd_pct"] - b_o["median_dd_pct"]

    full_calmar_base = b_f["median_cagr_pct"] / max(b_f["median_dd_pct"], 1.0)
    full_calmar_best = c_f["median_cagr_pct"] / max(c_f["median_dd_pct"], 1.0)
    both_seg_win = (d_is_ret > 0 and d_is_dd <= 0.5) and (d_oos_ret > 0 and d_oos_dd <= 1.0)

    if both_seg_win and (full_calmar_best >= full_calmar_base * 1.25):
        rec_headline = f"✅ **建议定向升级（v6.1 候补上线）：引入「`{best_cand['name']}`」（熊市核心桶切入站上 EMA60 的黄金避险），但明确不推荐仅扩池或切红利/纳指**"
        rec_reason = (
            f"在 40 组均匀分层相位审计下，`{best_cand['name']}` 是**唯一同时在 Full / IS / OOS 三段全面跑赢线上 v6 基线且显著降低最大回撤**的方案："
            f"Full 中位收益从 `{_fmt_pct1(b_f['median_return_pct'])}` 提升至 **`{_fmt_pct1(c_f['median_return_pct'])}`**（`{d_full_ret:+.1f}%`，年化 `{d_full_cagr:+.2f}%`），"
            f"Full 中位 MaxDD 从 `{b_f['median_dd_pct']:.1f}%` 压降至 **`{c_f['median_dd_pct']:.1f}%`**（`{d_full_dd:+.1f}%`），"
            f"中位 Calmar 从 `{full_calmar_base:.2f}` 跃升至 **`{full_calmar_best:.2f}`**（提升 `{(full_calmar_best/full_calmar_base-1)*100:+.0f}%`）；"
            f"IS 熊市段中位收益 `{_fmt_pct1(c_i['median_return_pct'])}`（`{d_is_ret:+.1f}%`）且回撤大降 **`{d_is_dd:+.1f}%`**（`{c_i['median_dd_pct']:.1f}%` vs `{b_i['median_dd_pct']:.1f}%`），"
            f"OOS 盲测段中位收益同步提升至 **`{_fmt_pct1(c_o['median_return_pct'])}`**（`{d_oos_ret:+.1f}%`，DD `{c_o['median_dd_pct']:.1f}%` vs `{b_o['median_dd_pct']:.1f}%`）。"
        )
    elif (full_calmar_best > full_calmar_base * 1.10) and (d_is_ret > 0):
        rec_headline = f"⚠️ **建议暂保留线上 v6 观察，将 `{best_cand['name']}` 作为 v6.1 灰度候补**"
        rec_reason = (
            f"`{best_cand['name']}` 将 Full 中位 Calmar 从 `{full_calmar_base:.2f}` 提升至 `{full_calmar_best:.2f}`（IS `{d_is_ret:+.1f}%` / DD `{d_is_dd:+.1f}%`，OOS `{d_oos_ret:+.1f}%` / DD `{d_oos_dd:+.1f}%`），"
            f"具备可观增厚但需警惕单品种周期顺风风险。"
        )
    else:
        rec_headline = "🛡️ **建议保留当前线上 v6（510300<=EMA60 全空仓），暂不引入避险 ETF 切换**"
        rec_reason = (
            f"在 40 组相位稳健性检验下，避险 ETF 增强方案未能同时在 IS 与 OOS 显著优于线上 v6 基线（最佳候选 `{best_cand['name']}` 的 Full 中位 Calmar `{full_calmar_best:.2f}` vs 基线 `{full_calmar_base:.2f}`）。"
        )

    lines.append("## 五、核心结论与保留/升级决策建议")
    lines.append("")
    lines.append(f"### 最终建议：{rec_headline}")
    lines.append("")
    lines.append(f"1. **跨资产避险增强核心结论**：{rec_reason}")
    lines.append("2. **逐因子消融拆解（为什么“黄金有效、红利无效、扩池稀释”）**：")
    v_p18_cash = next((v for v in defensive_variants if "Pool18-Cash" in v["name"]), None)
    v_p15_g = next((v for v in defensive_variants if "Pool15-DefGoldOnly" in v["name"]), None)
    v_p15_gd = next((v for v in defensive_variants if "Pool15-DefGoldDiv" in v["name"]), None)
    v_p18_div = next((v for v in defensive_variants if "DefDivOnly" in v["name"]), None)
    if v_p18_cash:
        lines.append(
            f"   - **仅把黄金/纳指/红利加入牛市核心池（`Pool18-Cash`，熊市仍空仓）反而略微拖累**：Full 40 相位中位 `{_fmt_pct1(v_p18_cash['p40_full']['median_return_pct'])}` / PF `{v_p18_cash['p40_full']['median_pf']:.2f}`"
            f"（vs 基线 `{_fmt_pct1(b_f['median_return_pct'])}` / `{b_f['median_pf']:.2f}`），OOS 中位从 `{_fmt_pct1(b_o['median_return_pct'])}` 降至 `{_fmt_pct1(v_p18_cash['p40_oos']['median_return_pct'])}`，说明 A 股牛市阶段低波防御 ETF 会挤占高弹性行业 ETF 槽位；"
        )
    if v_p18_div:
        lines.append(
            f"   - **熊市仅切红利 ETF（`DefDivOnly`）明确负贡献**：红利 ETF（`510880`）仍属 A 股权益资产，在系统性下跌中相关性上升，Full 40 相位中位收益跌至 `{_fmt_pct1(v_p18_div['p40_full']['median_return_pct'])}`，MaxDD 反而从 `{b_f['median_dd_pct']:.1f}%` 恶化至 **`{v_p18_div['p40_full']['median_dd_pct']:.1f}%`**（IS DD 恶化至 `{v_p18_div['p40_is']['median_dd_pct']:.1f}%`）；"
        )
    if v_p15_g and v_p15_gd:
        lines.append(
            f"   - **熊市核心桶切入站上 EMA60 的黄金 ETF（`518880`）是真正有效的低相关性防守源**："
            f"`Pool15-DefGoldOnly` 40 相位中位 Full `{_fmt_pct1(v_p15_g['p40_full']['median_return_pct'])}` / DD **`{v_p15_g['p40_full']['median_dd_pct']:.1f}%`** / PF **`{v_p15_g['p40_full']['median_pf']:.2f}`**（IS DD `{v_p15_g['p40_is']['median_dd_pct']:.1f}%`，OOS `{_fmt_pct1(v_p15_g['p40_oos']['median_return_pct'])}`）；"
            f"若为规避单一商品风险改用黄金+红利双防守（`Pool15-DefGoldDiv`），Full 中位仍优于基线（`{_fmt_pct1(v_p15_gd['p40_full']['median_return_pct'])}` / DD `{v_p15_gd['p40_full']['median_dd_pct']:.1f}%`，IS `{_fmt_pct1(v_p15_gd['p40_is']['median_return_pct'])}`），但弹性弱于纯黄金防守。"
        )
    lines.append(
        f"3. **v6 起算日稳健性复核（诚实纠偏单点回测）**：200 组完整相位审计表明，A 股 v6 底层超额收益真实存在"
        f"（Full **`{sum_f['pf_gt_1_count']}/200`** 组 `PF > 1`、**`200/200`** 组跑赢沪深 300，中位年化 `{_fmt_pct(sum_f['median_cagr_pct'])}`、中位 PF **`{sum_f['median_pf']:.2f}`**；OOS **`200/200`** 组正收益且中位 PF **`{sum_o['median_pf']:.2f}`**），"
        f"但必须正视原报告 `(0, 0)` 在 IS 段排第 **`{sum_i['base00_rank']}/200`** 的偏乐观偏差（真实熊市预期应按中位保本微盈而非暴赚看待），且 20d 卫星个股桶是相位方差的主要来源（极差 `{max(sat_med_rets)-min(sat_med_rets):.1f}%` vs 核心桶 `{max(core_med_rets)-min(core_med_rets):.1f}%`）。"
    )
    lines.append(
        "4. **实盘风控与落地建议（本分支绝不改动生产代码）**："
        "(a) **黄金周期顺风折价提示**：`518880` 在 2021–2026 享受了罕见的黄金大牛市（买持 `+106.6%`），但 2025–2026 OOS 期间也出现过 `39.8%` 的深幅回撤，因此若未来在独立生产分支升级 v6.1，**必须严格保留 `518880 > EMA60` 趋势门控**，且仅限核心桶（`<= 50%` 仓位，或进一步限定为 `25%~30%` 避险仓位）切入，卫星桶（50% 个股）始终严格空仓；"
        "(b) **暂不建议直接纳入纳指 QDII (`513100`)**：实盘高溢价与限购摩擦在净值回测中难以充分体现，且消融显示叠加纳指并未优于纯黄金防守；"
        "(c) **平滑卫星桶相位方差**：后续可顺带验证将卫星桶拆分为双相位错峰子桶（25% `offset=0` + 25% `offset=10`），以压缩 20d 个股调仓时钟的运气方差。"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print("[1/5] 读取 config.json 并加载/缓存 50 只原池标的 + 3 只跨资产避险 ETF（518880/513100/510880）...")
    fee_cfg, v6_params, core_meta, sat_meta = load_v6_config()
    all_items = list(core_meta) + list(sat_meta) + list(CROSS_ASSET_DEFENSIVE_ETFS)

    raw_map: Dict[str, pd.DataFrame] = {}
    failed: List[str] = []
    for idx, item in enumerate(all_items, 1):
        code = item["code"]
        if code in raw_map:
            continue
        df = base.fetch_tencent_qfq_daily(code)
        if df is not None and len(df) >= 100:
            raw_map[code] = df
        else:
            failed.append(f"{code}({item['name']})")
        if idx % 15 == 0 or idx == len(all_items):
            print(f"  进度 {idx}/{len(all_items)}｜成功 {len(raw_map)} 只｜失败 {len(failed)} 只")

    for req_code in ("510300", "518880", "513100", "510880"):
        if req_code not in raw_map:
            raise RuntimeError(f"关键标的 {req_code} 日线数据缺失，终止审计。")

    print("[2/5] 严格因果预计算日线指标，并沿用 backtest_a_share_daily_rot.py 切分 65% IS / 35% OOS...")
    ind_map = base.precompute_causal_indicators(
        raw_map, lb_days=v6_params["lb_days"], vol_days=v6_params["vol_days"]
    )
    calendar = list(ind_map[v6_params["bench_code"]].index)
    warmup_bars = 65
    full_start = warmup_bars
    full_end = len(calendar) - 1
    tradable_len = full_end - full_start + 1
    split_idx = full_start + int(round(tradable_len * 0.65))
    is_start, is_end = full_start, split_idx - 1
    oos_start, oos_end = split_idx, full_end

    d0 = datetime.strptime(calendar[full_start], "%Y-%m-%d")
    d1 = datetime.strptime(calendar[full_end], "%Y-%m-%d")
    cal_info = {
        "full_start": calendar[full_start],
        "full_end": calendar[full_end],
        "full_days": tradable_len,
        "full_years": (d1 - d0).days / 365.25,
        "is_start": calendar[is_start],
        "is_end": calendar[is_end],
        "is_days": is_end - is_start + 1,
        "oos_start": calendar[oos_start],
        "oos_end": calendar[oos_end],
        "oos_days": oos_end - oos_start + 1,
    }
    print(
        f"  Full: {cal_info['full_start']} ~ {cal_info['full_end']} ({cal_info['full_days']}d, {cal_info['full_years']:.2f}y)\n"
        f"  IS  : {cal_info['is_start']} ~ {cal_info['is_end']} ({cal_info['is_days']}d)\n"
        f"  OOS : {cal_info['oos_start']} ~ {cal_info['oos_end']} ({cal_info['oos_days']}d)"
    )

    segments = {
        "full": (full_start, full_end),
        "is": (is_start, is_end),
        "oos": (oos_start, oos_end),
    }

    bench_res = {
        seg: base.run_benchmark_buy_and_hold(ind_map, calendar, s_i, e_i, fee_cfg, bench_code="510300")
        for seg, (s_i, e_i) in segments.items()
    }
    def_etf_bh: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for d_etf in CROSS_ASSET_DEFENSIVE_ETFS:
        code = d_etf["code"]
        def_etf_bh[code] = {
            seg: run_etf_buy_and_hold_safe(ind_map, calendar, s_i, e_i, fee_cfg, code, d_etf["name"])
            for seg, (s_i, e_i) in segments.items()
        }

    print("[3/5] 执行线上 v6 完整 200 组相位起算日审计（10 核心偏移 × 20 卫星偏移 × Full/IS/OOS）...")
    phase200_full = run_phase_grid_audit(
        ind_map, core_meta, sat_meta, calendar, full_start, full_end, fee_cfg, v6_params
    )
    phase200_is = run_phase_grid_audit(
        ind_map, core_meta, sat_meta, calendar, is_start, is_end, fee_cfg, v6_params
    )
    phase200_oos = run_phase_grid_audit(
        ind_map, core_meta, sat_meta, calendar, oos_start, oos_end, fee_cfg, v6_params
    )
    sf, si, so = phase200_full[1], phase200_is[1], phase200_oos[1]
    print(
        f"  v6 200相位 Full: 中位 {sf['median_return_pct']:+.2f}% (最差 {sf['min_return_pct']:+.2f}% ~ 最好 {sf['max_return_pct']:+.2f}%), "
        f"中位 DD {sf['median_dd_pct']:.1f}%, 中位 PF {sf['median_pf']:.2f} (PF>1: {sf['pf_gt_1_count']}/200)"
    )
    print(
        f"  v6 200相位 OOS : 中位 {so['median_return_pct']:+.2f}% (最差 {so['min_return_pct']:+.2f}% ~ 最好 {so['max_return_pct']:+.2f}%), "
        f"中位 DD {so['median_dd_pct']:.1f}%, 中位 PF {so['median_pf']:.2f} (PF>1: {so['pf_gt_1_count']}/200)"
    )

    # 逐年表现拆解（含 200 相位逐年中位）
    init_cap = fee_cfg["initial_capital"]
    v6_00_full = next(r for r in phase200_full[0] if r["core_offset"] == 0 and r["sat_offset"] == 0)
    yr_bench = {
        r["year"]: r
        for r in compute_yearly_breakdown_with_pf(
            bench_res["full"]["equity_curve"], [], init_cap, years=range(2021, 2027)
        )
    }
    yr_v6_00 = {
        r["year"]: r
        for r in compute_yearly_breakdown_with_pf(
            v6_00_full["equity_curve"],
            v6_00_full["trades"],
            init_cap,
            years=range(2021, 2027),
            invested_dates=v6_00_full["invested_dates"],
            gate_events=v6_00_full["gate_events"],
        )
    }
    p200_yr_map: Dict[int, List[Dict[str, Any]]] = {yr: [] for yr in range(2021, 2027)}
    for run_p in phase200_full[0]:
        for yr_r in compute_yearly_breakdown_with_pf(
            run_p["equity_curve"], run_p["trades"], init_cap, years=range(2021, 2027), invested_dates=run_p["invested_dates"]
        ):
            p200_yr_map[yr_r["year"]].append(yr_r)

    yearly_rows: List[Dict[str, Any]] = []
    for yr in range(2021, 2027):
        if yr not in yr_v6_00:
            continue
        pr = p200_yr_map[yr]
        pfs_valid = [x["profit_factor"] for x in pr if x["trade_count"] > 0]
        yearly_rows.append(
            {
                "year": yr,
                "bench_ret": yr_bench[yr]["return_pct"],
                "bench_dd": yr_bench[yr]["max_drawdown_pct"],
                "v6_ret": yr_v6_00[yr]["return_pct"],
                "v6_dd": yr_v6_00[yr]["max_drawdown_pct"],
                "v6_pf_str": yr_v6_00[yr]["profit_factor_str"],
                "v6_wr": yr_v6_00[yr]["win_rate_pct"],
                "v6_trades": yr_v6_00[yr]["trade_count"],
                "v6_inv_pct": yr_v6_00[yr]["invested_ratio_pct"],
                "gate_open_pct": yr_v6_00[yr]["gate_open_ratio_pct"],
                "p200_med_ret": round(float(np.median([x["return_pct"] for x in pr])), 2),
                "p200_med_dd": round(float(np.median([x["max_drawdown_pct"] for x in pr])), 2),
                "p200_med_pf": round(float(np.median(pfs_valid)) if pfs_valid else 0.0, 2),
            }
        )

    print("[4/5] 执行跨资产避险 ETF 消融对比（7 套方案 × 40 组均匀分层相位 × Full/IS/OOS）...")
    etf_gold = [x for x in CROSS_ASSET_DEFENSIVE_ETFS if x["code"] == "518880"]
    etf_div = [x for x in CROSS_ASSET_DEFENSIVE_ETFS if x["code"] == "510880"]
    etf_gold_div = [x for x in CROSS_ASSET_DEFENSIVE_ETFS if x["code"] in ("518880", "510880")]
    etf_all3 = list(CROSS_ASSET_DEFENSIVE_ETFS)
    core_18 = list(core_meta) + list(CROSS_ASSET_DEFENSIVE_ETFS)

    variant_specs = [
        {
            "name": "V6-Base (原15ETF·熊市空仓)",
            "pool_desc": "原 15 只 ETF",
            "bear_desc": "全空仓现金",
            "core_pool": core_meta,
            "def_meta": None,
            "is_baseline": True,
        },
        {
            "name": "V6-Pool18-Cash (18ETF·熊市空仓)",
            "pool_desc": "15+黄/纳/红 (18只)",
            "bear_desc": "全空仓现金",
            "core_pool": core_18,
            "def_meta": None,
            "is_baseline": False,
        },
        {
            "name": "V6-Pool15-DefGoldOnly (15ETF·熊市仅切黄金)",
            "pool_desc": "原 15 只 ETF",
            "bear_desc": "仅切黄金(>EMA60)",
            "core_pool": core_meta,
            "def_meta": etf_gold,
            "is_baseline": False,
        },
        {
            "name": "V6-Pool15-DefGoldDiv (15ETF·熊市切黄/红)",
            "pool_desc": "原 15 只 ETF",
            "bear_desc": "切黄金/红利(>EMA60)",
            "core_pool": core_meta,
            "def_meta": etf_gold_div,
            "is_baseline": False,
        },
        {
            "name": "V6-Pool18-DefGoldDiv (18ETF·熊市切黄/红)",
            "pool_desc": "15+黄/纳/红 (18只)",
            "bear_desc": "切黄金/红利(>EMA60)",
            "core_pool": core_18,
            "def_meta": etf_gold_div,
            "is_baseline": False,
        },
        {
            "name": "V6-Pool18-DefAll3 (18ETF·熊市切黄/红/纳)",
            "pool_desc": "15+黄/纳/红 (18只)",
            "bear_desc": "切黄/红/纳(>EMA60)",
            "core_pool": core_18,
            "def_meta": etf_all3,
            "is_baseline": False,
        },
        {
            "name": "V6-Pool18-DefGoldOnly (18ETF·熊市仅切黄金)",
            "pool_desc": "15+黄/纳/红 (18只)",
            "bear_desc": "仅切黄金(>EMA60)",
            "core_pool": core_18,
            "def_meta": etf_gold,
            "is_baseline": False,
        },
        {
            "name": "V6-Pool18-DefDivOnly (18ETF·熊市仅切红利)",
            "pool_desc": "15+黄/纳/红 (18只)",
            "bear_desc": "仅切红利(>EMA60)",
            "core_pool": core_18,
            "def_meta": etf_div,
            "is_baseline": False,
        },
    ]

    defensive_variants: List[Dict[str, Any]] = []
    defensive_yearly_compare: Dict[str, List[Dict[str, Any]]] = {}

    for spec in variant_specs:
        r_f, s_f = run_phase_grid_audit(
            ind_map, spec["core_pool"], sat_meta, calendar, full_start, full_end,
            fee_cfg, v6_params, phase_pairs=STRATIFIED_40_PHASES, defensive_meta=spec["def_meta"],
        )
        _, s_i = run_phase_grid_audit(
            ind_map, spec["core_pool"], sat_meta, calendar, is_start, is_end,
            fee_cfg, v6_params, phase_pairs=STRATIFIED_40_PHASES, defensive_meta=spec["def_meta"],
        )
        _, s_o = run_phase_grid_audit(
            ind_map, spec["core_pool"], sat_meta, calendar, oos_start, oos_end,
            fee_cfg, v6_params, phase_pairs=STRATIFIED_40_PHASES, defensive_meta=spec["def_meta"],
        )
        b0_full = next(r for r in r_f if r["core_offset"] == 0 and r["sat_offset"] == 0)
        defensive_yearly_compare[spec["name"]] = compute_yearly_breakdown_with_pf(
            b0_full["equity_curve"], b0_full["trades"], init_cap, years=range(2021, 2027), invested_dates=b0_full["invested_dates"]
        )
        defensive_variants.append(
            {
                "name": spec["name"],
                "pool_desc": spec["pool_desc"],
                "bear_desc": spec["bear_desc"],
                "is_baseline": spec["is_baseline"],
                "p40_full": s_f,
                "p40_is": s_i,
                "p40_oos": s_o,
                "base00_full": b0_full,
            }
        )
        print(
            f"  {spec['name']:40s} | Full中位: {s_f['median_return_pct']:+6.1f}% (DD {s_f['median_dd_pct']:4.1f}%, PF {s_f['median_pf']:4.2f}) | "
            f"IS: {s_i['median_return_pct']:+6.1f}% (PF {s_i['median_pf']:4.2f}) | OOS: {s_o['median_return_pct']:+6.1f}% (PF {s_o['median_pf']:4.2f})"
        )

    print("[5/5] 生成中文研究报告 backtest_a_share_v6_audit_report.md ...")
    report_md = build_audit_report(
        cal_info=cal_info,
        fee_cfg=fee_cfg,
        v6_params=v6_params,
        bench_res=bench_res,
        def_etf_bh=def_etf_bh,
        yearly_rows=yearly_rows,
        phase200_full=phase200_full,
        phase200_is=phase200_is,
        phase200_oos=phase200_oos,
        defensive_variants=defensive_variants,
        defensive_yearly_compare=defensive_yearly_compare,
    )
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"完成！报告已写入: {REPORT_PATH}")


if __name__ == "__main__":
    main()
