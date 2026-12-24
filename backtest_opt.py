#!/usr/bin/env python3
"""
策略优化受控对比实验与样本外盲测验证脚本（backtest_opt.py）

严格约束与防未来函数保证：
1. 绝不修改 monitor.py 和 config.json，直接复用 monitor.py 指标/入场/风控逻辑与 backtest.py 数据缓存与组B引擎；
2. 保持与 backtest.py 完全一致的实盘贴近设定：
   - 逐根 K 线推进（零未来函数）；
   - 次根开盘价 + 5 bps（0.05%）双边滑点 + 真实税费/印花税；
   - 盘中 high/low 保守止损校验 + 开盘跳空穿止损修正；
   - A 股严格 T+1 + 腾讯前复权对齐；
3. 严格的样本内 / 样本外时间切分（防止过拟合）：
   - 前 65% 时间为样本内（IS），后 35% 时间为样本外盲测（OOS）；
   - 全区间 / 样本内 / 样本外三组均从各自独立初始资金起步（样本外保留切分前历史 K 线仅用于指标热身，
     交易从切分点净资金起步，杜绝样本内暴赚/暴亏污染样本外仓位尺度）；
   - C3 选择 C1/C2 较优底座时严格只看样本内（IS）表现，严禁偷看样本外。
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

import backtest
import monitor

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OPT_REPORT_PATH = BASE_DIR / "backtest_opt_report.md"
BJ_TZ = monitor.BJ_TZ
NY_TZ = monitor.NY_TZ


# ==================== 严格因果技术指标扩展（ADX / EMA60） ====================
def compute_adx_causal(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """严格因果 Wilder 平滑 ADX(14)（与 monitor.py 的 ATR/RSI 采用相同 alpha=1/period 递推）。"""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index, dtype=float)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index, dtype=float)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / float(period)
    atr = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr.replace(0.0, np.nan)
    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / denom).fillna(0.0)
    adx = dx.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)
    return adx


def enrich_htf_indicators(df_htf: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """在 monitor.compute_indicators 基础上追加严格因果的 ADX(14) 与 EMA60。"""
    ind = monitor.compute_indicators(df_htf, cfg)
    ind["adx_14"] = compute_adx_causal(df_htf, period=14)
    ind["ema_60"] = df_htf["close"].astype(float).ewm(span=60, adjust=False).mean()
    return ind


# ==================== OKX 周期聚合（1H -> 2H，4H -> 1D，严格仅保留完整收盘棒） ====================
def resample_okx_bars(df: pd.DataFrame, target_bar_ms: int, expected_sub_bars: int) -> pd.DataFrame:
    """
    将 OKX 低周期已收盘 K 线无损聚合为更高周期（例如 1H->2H, 4H->1D）。
    只保留完整包含 expected_sub_bars 根子 K 线的桶，杜绝残缺棒和未来函数。
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "confirm"])
    tmp = df.sort_values("ts").copy()
    tmp["bucket"] = (tmp["ts"].astype(np.int64) // int(target_bar_ms)) * int(target_bar_ms)
    agg = (
        tmp.groupby("bucket", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            cnt=("close", "count"),
        )
        .reset_index()
        .rename(columns={"bucket": "ts"})
    )
    agg = agg[agg["cnt"] == int(expected_sub_bars)].drop(columns=["cnt"]).reset_index(drop=True)
    agg["confirm"] = 1
    return agg[["ts", "open", "high", "low", "close", "volume", "confirm"]]


def _compute_24h_rebound_generic(
    df_ltf: pd.DataFrame,
    exit_bar_idx: int,
    exit_close_ms: int,
    entry_price: float,
    init_risk: float,
    side: str,
    is_a_share: bool,
    ltf_bar_ms: int = 3600_000,
) -> Dict[str, Any]:
    """适配 1H / 2H / 4H / A股60m 的硬止损后 24 小时反弹洗出诊断。"""
    n = len(df_ltf)
    if exit_bar_idx + 1 >= n:
        return {"rebounded_24h": False, "rebounded_1td": False, "reached_1r_24h": False, "has_followup": False}

    cutoff_24h_ms = exit_close_ms + 24 * 3600_000
    target_1r = (entry_price + init_risk) if side == "long" else (entry_price - init_risk)
    bars_in_24h = 4 if is_a_share else max(1, int(round(24 * 3600_000 / max(ltf_bar_ms, 1))))

    rebounded_24h = False
    rebounded_1td = False
    reached_1r_24h = False
    checked_24h = 0
    checked_1td = 0

    for j in range(exit_bar_idx + 1, min(n, exit_bar_idx + bars_in_24h + 10)):
        row = df_ltf.iloc[j]
        bar_close_ms = int(row["ts"]) if is_a_share else int(row["ts"]) + int(ltf_bar_ms)
        hi = float(row["high"])
        lo = float(row["low"])
        hit_entry = (hi >= entry_price) if side == "long" else (lo <= entry_price)
        hit_1r = (hi >= target_1r) if side == "long" else (lo <= target_1r)

        if bar_close_ms <= cutoff_24h_ms:
            checked_24h += 1
            if hit_entry:
                rebounded_24h = True
            if hit_1r:
                reached_1r_24h = True

        if j <= exit_bar_idx + bars_in_24h:
            checked_1td += 1
            if hit_entry:
                rebounded_1td = True

    return {
        "rebounded_24h": rebounded_24h,
        "rebounded_1td": rebounded_1td,
        "reached_1r_24h": reached_1r_24h,
        "has_followup": (checked_1td > 0 if is_a_share else checked_24h > 0),
    }


# ==================== 受控参数实验配置与单窗回测引擎 ====================
@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    label: str
    market: str
    desc: str
    tp_mode: str = "A"  # "A" 当前版 / "B" 平滑分批版
    ltf_label: str = "1H"
    htf_label: str = "4H"
    ltf_bar_ms: int = 3600_000
    htf_bar_ms: int = 14400_000
    max_entry_ema10_atr_dist: Optional[float] = None
    min_stop_pct_override: Optional[float] = None
    hard_stop_atr_mult_override: Optional[float] = None
    htf_adx_min: Optional[float] = None
    htf_ema_stack: bool = False


def run_variant_backtest(
    spec: ExperimentSpec,
    symbol_data: Dict[str, Dict[str, Any]],
    base_cfg: Dict[str, Any],
    benchmark_daily: pd.DataFrame,
    macro_htf_map: Optional[Dict[str, pd.DataFrame]] = None,
    start_ts_ms: Optional[int] = None,
    end_ts_ms: Optional[int] = None,
    slippage_bps: float = 5.0,
) -> backtest.MarketBacktestResult:
    """
    在完全复用 monitor.py 与 backtest.py 逻辑的前提下，按 ExperimentSpec 执行指定时间窗口 [start_ts_ms, end_ts_ms)
    的严格无未来函数逐根 K 线回测。
    """
    cfg = copy.deepcopy(base_cfg)
    if spec.hard_stop_atr_mult_override is not None:
        cfg["strategy"]["hard_stop_atr_mult"] = float(spec.hard_stop_atr_mult_override)

    market = spec.market
    is_a_share = market == "a_share"
    acc_key = "a_share" if is_a_share else "okx"
    unit = "元" if is_a_share else "USDT"
    slip_rate = max(float(slippage_bps), 0.0) / 10000.0
    base_allow_short = False if is_a_share else bool(cfg["accounts"]["okx"]["allow_short"])
    us_min_stop = float(cfg["strategy"].get("min_stop_pct_okx_us_stock", 1.8))
    max_new_per_bar = 0 if is_a_share else int(cfg["accounts"]["okx"].get("max_new_entries_per_run_per_market", 2))
    enable_macro_filter = bool(cfg["strategy"].get("enable_macro_short_filter", True))
    ltf_bar_ms = int(spec.ltf_bar_ms)
    htf_bar_ms = int(spec.htf_bar_ms)

    # 1) 严格因果预计算各标的 LTF/HTF 指标（含 ADX14 & EMA60）
    precomp: Dict[str, Dict[str, Any]] = {}
    all_close_ts: Set[int] = set()

    for sym, info in symbol_data.items():
        df_ltf = info["df_ltf"].reset_index(drop=True)
        df_htf = info["df_htf"].reset_index(drop=True)
        if len(df_ltf) < 40 or len(df_htf) < 25:
            continue

        ltf_ind = monitor.compute_indicators(df_ltf, cfg, same_slot_vol=is_a_share)
        htf_ind = enrich_htf_indicators(df_htf, cfg)

        if is_a_share:
            ltf_close_ms = df_ltf["ts"].astype(np.int64).values
            ltf_open_ms = ltf_close_ms - 3600_000
            htf_dates = df_htf["ts"].astype(str).str.slice(0, 10).values
            htf_close_ms = np.array(
                [
                    int(datetime.strptime(d, "%Y-%m-%d").replace(hour=15, minute=0, tzinfo=BJ_TZ).timestamp() * 1000)
                    for d in htf_dates
                ],
                dtype=np.int64,
            )
        else:
            ltf_open_ms = df_ltf["ts"].astype(np.int64).values
            ltf_close_ms = ltf_open_ms + ltf_bar_ms
            htf_close_ms = df_htf["ts"].astype(np.int64).values + htf_bar_ms

        close_to_idx = {int(t): idx for idx, t in enumerate(ltf_close_ms)}
        for idx, t in enumerate(ltf_close_ms):
            ti = int(t)
            if idx < 35:
                continue
            if start_ts_ms is not None and ti < start_ts_ms:
                continue
            if end_ts_ms is not None and ti >= end_ts_ms:
                continue
            all_close_ts.add(ti)

        precomp[sym] = {
            "name": info["name"],
            "asset_type": info["asset_type"],
            "role": info.get("role", ""),
            "df_ltf": df_ltf,
            "df_htf": df_htf,
            "ltf_ind": ltf_ind,
            "htf_ind": htf_ind,
            "ltf_arr": {
                col: ltf_ind[col].to_numpy(dtype=float)
                for col in (
                    "open", "high", "low", "close", "volume", "vol_sma",
                    "ema_fast", "ema_mid", "atr", "rsi", "low_3", "high_3", "prev_high", "prev_low",
                )
            },
            "htf_arr": {
                col: htf_ind[col].to_numpy(dtype=float)
                for col in ("close", "ema_fast", "ema_mid", "ema_60", "adx_14")
            },
            "ltf_open_ms": ltf_open_ms,
            "ltf_close_ms": ltf_close_ms,
            "htf_close_ms": htf_close_ms,
            "close_to_idx": close_to_idx,
        }

    # 2) 大盘共振过滤（严格因果）
    macro_precomp: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if macro_htf_map and enable_macro_filter:
        for m_key, m_df in macro_htf_map.items():
            if m_df is not None and len(m_df) >= 25:
                m_ind = monitor.compute_indicators(m_df, cfg)
                m_close_ms = m_df["ts"].astype(np.int64).values + htf_bar_ms
                above_arr = m_ind["close"].values >= m_ind["ema_mid"].values
                macro_precomp[m_key] = (m_close_ms, above_arr)

    def _macro_blocks_short(m_key: str, decision_ts_ms: int) -> bool:
        if not enable_macro_filter:
            return False
        item = macro_precomp.get(m_key)
        if item is None:
            return True
        m_close_ms, above_arr = item
        pos_idx = int(np.searchsorted(m_close_ms, decision_ts_ms, side="right")) - 1
        if pos_idx < 21:
            return True
        return bool(above_arr[pos_idx])

    # 3) 基准趋势分段（与 backtest.py 完全一致）
    up_thr = 3.0 if market in ("a_share", "okx_us_stock") else 5.0
    down_thr = -3.0 if market in ("a_share", "okx_us_stock") else -5.0
    regime_map = backtest.build_daily_regime_map(benchmark_daily, up_ret_pct=up_thr, down_ret_pct=down_thr)
    sorted_regime_days = sorted(regime_map.keys())

    timeline = sorted(all_close_ts)
    if not timeline:
        init_cap = float(cfg["accounts"][acc_key]["initial_capital"])
        return backtest.MarketBacktestResult(
            market=market, acc_key=acc_key, unit=unit,
            initial_capital=init_cap, final_equity=init_cap,
            start_date="", end_date="", symbols=list(precomp.keys()),
            benchmark_daily=benchmark_daily,
        )

    start_dt = datetime.fromtimestamp(timeline[0] / 1000.0, tz=BJ_TZ)
    portfolio = backtest._make_empty_portfolio(cfg, start_dt)
    init_cap = float(portfolio[acc_key]["initial_capital"])
    clock_box: Dict[str, datetime] = {"bj": start_dt}

    closed_trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []
    pos_meta: Dict[str, Dict[str, Any]] = {}
    symbol_order = list(precomp.keys())

    with backtest.patched_monitor_runtime(clock_box):
        for ts_ms in timeline:
            closed_this_run: Set[str] = set()
            dt_close_bj = datetime.fromtimestamp(ts_ms / 1000.0, tz=BJ_TZ)

            # ---- Step A: 管理已有持仓 ----
            for sym in list(portfolio[acc_key]["positions"].keys()):
                pc = precomp.get(sym)
                if pc is None:
                    continue
                k = pc["close_to_idx"].get(ts_ms)
                if k is None:
                    continue

                pos = portfolio[acc_key]["positions"][sym]
                meta = pos_meta.get(sym, {})
                if k < int(meta.get("entry_bar_idx", 0)):
                    continue

                clock_box["bj"] = dt_close_bj + (timedelta(minutes=2) if is_a_share else timedelta(seconds=0))
                old_trail_stop = float(pos["trail_stop"])
                pos_snapshot = copy.deepcopy(pos)
                bar_open = float(pc["df_ltf"].iloc[k]["open"])

                s_idx = max(0, k - 70 + 1)
                df_slice = pc["ltf_ind"].iloc[s_idx : k + 1].copy()
                df_slice["ts"] = df_slice["ts"].astype(np.int64) + 1
                df_slice.attrs["_bt_precomputed_ind"] = True

                entry_dt = datetime.fromisoformat(pos["entry_time"])
                is_t0_etf = is_a_share and monitor.is_a_share_t0_etf(sym, str(pos.get("name", "")))
                is_t1_blocked_today = is_a_share and (not is_t0_etf) and (entry_dt.date() == clock_box["bj"].date())

                if spec.tp_mode == "B":
                    backtest.manage_open_position_smooth_tp(portfolio, acc_key, sym, df_slice, cfg, closed_this_run)
                else:
                    monitor.manage_open_position(portfolio, acc_key, sym, df_slice, cfg, closed_this_run)

                if is_t1_blocked_today and sym in portfolio[acc_key]["positions"]:
                    bar_open_ms_shifted = int(df_slice["ts"].iloc[-1]) - 3600_000
                    portfolio[acc_key]["positions"][sym]["last_checked_ts"] = max(
                        int(portfolio[acc_key]["positions"][sym].get("last_checked_ts", 0)),
                        bar_open_ms_shifted,
                    )

                if portfolio.get("pending_trades"):
                    for raw_row in portfolio["pending_trades"]:
                        adj_row = backtest._apply_exit_slippage_and_gap(
                            portfolio=portfolio,
                            acc_key=acc_key,
                            symbol=sym,
                            pos_snapshot=pos_snapshot,
                            trade_row=raw_row,
                            bar_open=bar_open,
                            old_trail_stop=old_trail_stop,
                            slip_rate=slip_rate,
                            cfg=cfg,
                        )
                        adj_row["entry_quarter"] = meta.get("entry_quarter", backtest.ts_ms_to_quarter(ts_ms))
                        adj_row["exit_quarter"] = backtest.ts_ms_to_quarter(ts_ms)
                        adj_row["entry_regime"] = meta.get("entry_regime", "高位宽幅震荡")
                        adj_row["ema10_atr_dist"] = meta.get("ema10_atr_dist", np.nan)
                        adj_row["entry_seq_id"] = meta.get("entry_seq_id", "")
                        adj_row["is_partial_leg"] = (adj_row["exit_category"] == "分批止盈")
                        adj_row["exit_bar_idx"] = k
                        adj_row["exit_close_ms"] = ts_ms
                        adj_row["init_risk"] = float(pos_snapshot.get("init_risk", 0.0))
                        adj_row["stop_pct"] = (
                            float(pos_snapshot.get("init_risk", 0.0))
                            / max(float(pos_snapshot.get("entry_price", 1.0)), 1e-9)
                            * 100.0
                        )
                        adj_row["market_init_cap"] = init_cap
                        adj_row["pnl_cap_pct"] = float(adj_row["net_pnl"]) / init_cap * 100.0 if init_cap > 0 else 0.0

                        if adj_row["exit_category"] == "初始硬止损":
                            reb = _compute_24h_rebound_generic(
                                df_ltf=pc["df_ltf"],
                                exit_bar_idx=k,
                                exit_close_ms=ts_ms,
                                entry_price=float(adj_row["entry_price"]),
                                init_risk=float(pos_snapshot.get("init_risk", 0.0)),
                                side=adj_row["side"],
                                is_a_share=is_a_share,
                                ltf_bar_ms=ltf_bar_ms,
                            )
                            adj_row.update(reb)
                        else:
                            adj_row.update(
                                {"rebounded_24h": None, "rebounded_1td": None, "reached_1r_24h": None, "has_followup": None}
                            )
                        closed_trades.append(adj_row)
                    portfolio["pending_trades"] = []

                if sym not in portfolio[acc_key]["positions"]:
                    pos_meta.pop(sym, None)

            # ---- Step B: 扫描新开仓信号 ----
            new_entries_this_bar = 0
            for sym in symbol_order:
                if max_new_per_bar > 0 and new_entries_this_bar >= max_new_per_bar:
                    break
                if sym in portfolio[acc_key]["positions"] or sym in closed_this_run:
                    continue
                pc = precomp[sym]
                i = pc["close_to_idx"].get(ts_ms)
                if i is None or i < 34 or i + 1 >= len(pc["df_ltf"]):
                    continue

                # 防止在窗口最后一根 K 线开盘到窗口之外建仓（保持样本内严格闭合在 end_ts_ms 之前）
                if end_ts_ms is not None and int(pc["ltf_close_ms"][i + 1]) >= end_ts_ms:
                    continue

                next_row = pc["df_ltf"].iloc[i + 1]
                next_open = float(next_row["open"])
                next_bar_open_ms = int(pc["ltf_open_ms"][i + 1])

                if is_a_share:
                    next_close_dt = datetime.fromtimestamp(int(next_row["ts"]) / 1000.0, tz=BJ_TZ)
                    hhmm_next = next_close_dt.strftime("%H:%M")
                    if hhmm_next == "10:30":
                        exec_dt = next_close_dt.replace(hour=9, minute=35, second=0, microsecond=0)
                    elif hhmm_next == "11:30":
                        exec_dt = next_close_dt.replace(hour=10, minute=32, second=0, microsecond=0)
                    elif hhmm_next == "14:00":
                        exec_dt = next_close_dt.replace(hour=13, minute=5, second=0, microsecond=0)
                    else:
                        exec_dt = next_close_dt.replace(hour=14, minute=2, second=0, microsecond=0)
                    clock_box["bj"] = exec_dt
                    if not monitor.is_a_share_entry_time():
                        continue
                else:
                    exec_dt = datetime.fromtimestamp(next_bar_open_ms / 1000.0, tz=BJ_TZ)
                    clock_box["bj"] = exec_dt
                    if market == "okx_us_stock":
                        if not monitor.is_us_stock_entry_time(cfg, dt_ny=exec_dt.astimezone(NY_TZ)):
                            continue

                htf_idx = int(np.searchsorted(pc["htf_close_ms"], ts_ms, side="right")) - 1
                if htf_idx < 21:
                    continue

                # 实验新增过滤器 1：大周期 ADX(14) 趋势强度过滤（严格使用已收盘 HTF 棒 htf_idx）
                if spec.htf_adx_min is not None:
                    if float(pc["htf_arr"]["adx_14"][htf_idx]) < float(spec.htf_adx_min):
                        continue

                allow_short_here = base_allow_short
                if market == "okx_crypto" and _macro_blocks_short("BTC", ts_ms):
                    allow_short_here = False
                elif market == "okx_us_stock":
                    base_sym = monitor.extract_okx_base(sym)
                    if _macro_blocks_short("SPY", ts_ms) or (
                        base_sym in monitor.CRYPTO_LINKED_US_STOCKS and _macro_blocks_short("BTC", ts_ms)
                    ):
                        allow_short_here = False

                if not backtest._causal_entry_prefilter(pc["ltf_arr"], i, pc["htf_arr"], htf_idx, allow_short_here, cfg):
                    continue

                l_start = max(0, i - 70 + 1)
                h_start = max(0, htf_idx - 35 + 1)
                df_ltf_closed = pc["ltf_ind"].iloc[l_start : i + 1]
                df_htf_closed = pc["htf_ind"].iloc[h_start : htf_idx + 1]
                df_htf_closed.attrs["_bt_precomputed_ind"] = True

                live_rec = {c: np.nan for c in df_ltf_closed.columns}
                live_rec.update({"open": next_open, "high": next_open, "low": next_open, "close": next_open, "volume": 0.0})
                if is_a_share:
                    live_rec["ts"] = int(next_row["ts"])
                    live_rec["ts_str"] = str(next_row["ts_str"])
                else:
                    live_rec["ts"] = next_bar_open_ms
                    live_rec["confirm"] = 0
                df_ltf_eval = pd.concat([df_ltf_closed, pd.DataFrame([live_rec])], ignore_index=True)
                df_ltf_eval.attrs["_bt_precomputed_ind"] = True

                if spec.min_stop_pct_override is not None:
                    min_sp = float(spec.min_stop_pct_override)
                else:
                    min_sp = us_min_stop if market == "okx_us_stock" else 0.0

                sig = monitor.evaluate_entry_signal(
                    df_ltf=df_ltf_eval,
                    df_htf=df_htf_closed,
                    allow_short=allow_short_here,
                    cfg=cfg,
                    min_stop_pct=min_sp,
                    same_slot_vol=is_a_share,
                )
                if not sig:
                    continue

                # 实验新增过滤器 2：大周期 EMA10 / EMA20 / EMA60 多空顺排过滤（严格因果）
                if spec.htf_ema_stack:
                    e10 = float(pc["htf_arr"]["ema_fast"][htf_idx])
                    e20 = float(pc["htf_arr"]["ema_mid"][htf_idx])
                    e60 = float(pc["htf_arr"]["ema_60"][htf_idx])
                    if sig["side"] == "long" and not (e10 > e20 > e60):
                        continue
                    if sig["side"] == "short" and not (e10 < e20 < e60):
                        continue

                # 计算严格因果的信号 K 线偏离 EMA10 的 ATR 倍数
                sig_atr = float(pc["ltf_arr"]["atr"][i])
                sig_close = float(pc["ltf_arr"]["close"][i])
                sig_ema10 = float(pc["ltf_arr"]["ema_fast"][i])
                dist_atr = (
                    ((sig_close - sig_ema10) / sig_atr if sig["side"] == "long" else (sig_ema10 - sig_close) / sig_atr)
                    if sig_atr > 0
                    else np.nan
                )

                # 实验新增过滤器 3：反追高上限 max_entry_ema10_atr_dist
                if spec.max_entry_ema10_atr_dist is not None:
                    if not math.isfinite(dist_atr) or dist_atr > float(spec.max_entry_ema10_atr_dist):
                        continue

                # 叠加开仓单边滑点
                raw_entry = float(sig["price"])
                fill_price = raw_entry * (1.0 + slip_rate) if sig["side"] == "long" else raw_entry * (1.0 - slip_rate)
                stop_price = float(sig["stop_price"])
                if (sig["side"] == "long" and fill_price <= stop_price) or (
                    sig["side"] == "short" and fill_price >= stop_price
                ):
                    continue
                sig = dict(sig)
                sig["price"] = fill_price
                sig["stop_pct"] = abs(fill_price - stop_price) / fill_price * 100.0

                opened = monitor.open_paper_position(
                    portfolio=portfolio,
                    acc_key=acc_key,
                    market=market,
                    symbol=sym,
                    name=pc["name"],
                    source_tag=pc["role"],
                    sig=sig,
                    cfg=cfg,
                    asset_type=pc["asset_type"],
                )
                if opened:
                    new_entries_this_bar += 1
                    pos = portfolio[acc_key]["positions"][sym]
                    pos["entry_time"] = exec_dt.isoformat()
                    pos["last_checked_ts"] = next_bar_open_ms
                    pos["init_notional"] = float(pos["notional"])
                    pos["init_margin"] = float(pos["margin_used"])
                    pos["partial_1_done"] = False
                    pos["partial_2_done"] = False
                    pos["stop_tightened_08r"] = False

                    entry_ts_ref = int(exec_dt.timestamp() * 1000)
                    pos_meta[sym] = {
                        "entry_bar_idx": i + 1,
                        "entry_quarter": backtest.ts_ms_to_quarter(entry_ts_ref),
                        "entry_regime": backtest.lookup_regime(entry_ts_ref, regime_map, sorted_regime_days),
                        "ema10_atr_dist": round(float(dist_atr), 4) if math.isfinite(dist_atr) else np.nan,
                        "entry_seq_id": f"{sym}|{exec_dt.strftime('%Y-%m-%d %H:%M')}",
                    }

            # ---- Step C: 盯市权益快照 ----
            eq = monitor.calc_account_equity(portfolio[acc_key])
            equity_curve.append(
                {
                    "ts_ms": ts_ms,
                    "dt": dt_close_bj.strftime("%Y-%m-%d %H:%M"),
                    "quarter": backtest.ts_ms_to_quarter(ts_ms),
                    "regime": backtest.lookup_regime(ts_ms, regime_map, sorted_regime_days),
                    "equity": round(eq, 2),
                    "open_positions": len(portfolio[acc_key]["positions"]),
                }
            )

    final_eq = equity_curve[-1]["equity"] if equity_curve else init_cap
    start_date = datetime.fromtimestamp(timeline[0] / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")
    end_date = datetime.fromtimestamp(timeline[-1] / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")

    return backtest.MarketBacktestResult(
        market=market,
        acc_key=acc_key,
        unit=unit,
        initial_capital=init_cap,
        final_equity=final_eq,
        start_date=start_date,
        end_date=end_date,
        symbols=symbol_order,
        trades=closed_trades,
        equity_curve=equity_curve,
        open_positions_at_end=len(portfolio[acc_key]["positions"]),
        benchmark_daily=benchmark_daily,
    )


# ==================== 样本内/样本外切分与指标汇总 ====================
def compute_split_timestamp(
    symbol_data: Dict[str, Dict[str, Any]],
    is_a_share: bool,
    start_ts_ms: Optional[int] = None,
    ltf_bar_ms: int = 3600_000,
    is_ratio: float = 0.65,
) -> Tuple[int, int, int]:
    """严格按时间顺序切分前 65%（IS）与后 35%（OOS），返回 (t_start, t_split, t_end)。"""
    all_ts: Set[int] = set()
    for info in symbol_data.values():
        df_ltf = info["df_ltf"]
        close_ms = df_ltf["ts"].astype(np.int64).values if is_a_share else (df_ltf["ts"].astype(np.int64).values + int(ltf_bar_ms))
        for idx, t in enumerate(close_ms):
            ti = int(t)
            if idx >= 35 and (start_ts_ms is None or ti >= start_ts_ms):
                all_ts.add(ti)
    timeline = sorted(all_ts)
    if len(timeline) < 10:
        raise ValueError("有效历史时间轴长度不足，无法切分样本内/样本外")
    split_idx = int(len(timeline) * is_ratio)
    split_idx = max(1, min(len(timeline) - 1, split_idx))
    return timeline[0], timeline[split_idx], timeline[-1]


def summarize_window_result(res: backtest.MarketBacktestResult) -> Dict[str, Any]:
    """计算单个回测窗口（Full / IS / OOS）的完整核心指标（独立开仓单口径 + 24h洗出率 + 盯市收益/回撤）。"""
    tr_df = pd.DataFrame(res.trades)
    pos_df = backtest.merge_positions_level(tr_df)
    pos_st = backtest.calc_trade_stats(pos_df)
    tr_st = backtest.calc_trade_stats(tr_df)

    tot_ret = (res.final_equity - res.initial_capital) / res.initial_capital * 100.0 if res.initial_capital > 0 else 0.0
    mdd = backtest.calc_max_drawdown_pct([x["equity"] for x in res.equity_curve])

    # 24h 硬止损被洗出率（A 股采用 1 交易日 / 4 根 60m 口径与自然 24h 对齐，OKX 采用 24 自然小时）
    hs_count = 0
    shakeout_pct = None
    if not tr_df.empty:
        hs = tr_df[(tr_df["exit_category"] == "初始硬止损") & (tr_df["has_followup"] == True)]
        hs_count = int(len(hs))
        if hs_count > 0:
            col = "rebounded_1td" if res.market == "a_share" else "rebounded_24h"
            shakeout_pct = float((hs[col] == True).mean() * 100.0)

    # 高位宽幅震荡期净盈亏（重点用于 C3 评估）
    chop_pnl = 0.0
    chop_count = 0
    if not tr_df.empty:
        chop = tr_df[tr_df["entry_regime"] == "高位宽幅震荡"]
        chop_pnl = float(chop["net_pnl"].sum())
        chop_count = int(chop["entry_seq_id"].nunique())

    return {
        "start_date": res.start_date,
        "end_date": res.end_date,
        "unit": res.unit,
        "initial_capital": res.initial_capital,
        "final_equity": res.final_equity,
        "pos_count": pos_st["count"],
        "trade_count": tr_st["count"],
        "pos_win_rate_pct": pos_st["win_rate_pct"],
        "pos_payoff_str": pos_st["payoff_str"],
        "pf_num": pos_st["pf_num"],       # 合并独立单真实盈利因子 PF
        "pf_str": pos_st["pf_str"],
        "leg_pf_num": tr_st["pf_num"],    # 账本成交口径 PF（供交叉校验）
        "leg_pf_str": tr_st["pf_str"],
        "total_ret_pct": tot_ret,
        "max_dd_pct": mdd,
        "hs_count": hs_count,
        "shakeout_24h_pct": shakeout_pct,
        "chop_pnl": chop_pnl,
        "chop_pos_count": chop_count,
    }


def evaluate_overfit_and_readiness(
    market: str,
    is_m: Dict[str, Any],
    oos_m: Dict[str, Any],
    base_oos_m: Dict[str, Any],
) -> Dict[str, Any]:
    """
    严格按用户要求执行过拟合预警与上线标准判定：
    - 过拟合预警 1：IS PF > 1.3 且 OOS PF < 1.1；
    - 过拟合预警 2：OOS 独立开仓单数不足（股票 < 8 笔 / 币圈 < 25 笔）；
    - 上线标准：无过拟合预警 + OOS PF >= 1.2 + OOS 回撤显著收敛（较 Baseline 缩小 >= 15% 相对幅度或 >= 2pp）。
    """
    min_oos_trades = 25 if market == "okx_crypto" else 8
    warnings: List[str] = []

    is_pf = float(is_m["pf_num"])
    oos_pf = float(oos_m["pf_num"])
    oos_n = int(oos_m["pos_count"])

    if is_pf > 1.3 and oos_n > 0 and oos_pf < 1.1:
        warnings.append(f"过拟合衰减(IS PF={is_m['pf_str']} > 1.3 但 OOS PF={oos_m['pf_str']} < 1.1)")
    if oos_n < min_oos_trades:
        warnings.append(f"样本外单数不足(OOS 仅 {oos_n} 笔 < {min_oos_trades} 笔)")

    base_dd = float(base_oos_m["max_dd_pct"])
    cur_dd = float(oos_m["max_dd_pct"])
    dd_reduced_abs = base_dd - cur_dd
    dd_reduced_rel = (dd_reduced_abs / base_dd * 100.0) if base_dd > 0 else 0.0
    dd_converged = (dd_reduced_abs >= 2.0) or (dd_reduced_rel >= 15.0)

    pass_oos_pf = (oos_pf >= 1.2) and (oos_n >= min_oos_trades)
    ready_for_prod = (len(warnings) == 0) and pass_oos_pf and dd_converged and (oos_m["total_ret_pct"] > 0)

    return {
        "warnings": warnings,
        "has_warning": len(warnings) > 0,
        "pass_oos_pf": pass_oos_pf,
        "dd_converged": dd_converged,
        "dd_reduced_abs": dd_reduced_abs,
        "dd_reduced_rel": dd_reduced_rel,
        "ready_for_prod": ready_for_prod,
    }


def _eval_single_experiment_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """供多进程并行执行的单组（Full + IS + OOS）完整实验入口。"""
    spec, sym_data, base_cfg, bench_daily, macro_map, t_start, t_split, slippage_bps = args
    t0 = time.time()
    res_full = run_variant_backtest(
        spec=spec, symbol_data=sym_data, base_cfg=base_cfg,
        benchmark_daily=bench_daily, macro_htf_map=macro_map,
        start_ts_ms=t_start, end_ts_ms=None, slippage_bps=slippage_bps,
    )
    res_is = run_variant_backtest(
        spec=spec, symbol_data=sym_data, base_cfg=base_cfg,
        benchmark_daily=bench_daily, macro_htf_map=macro_map,
        start_ts_ms=t_start, end_ts_ms=t_split, slippage_bps=slippage_bps,
    )
    res_oos = run_variant_backtest(
        spec=spec, symbol_data=sym_data, base_cfg=base_cfg,
        benchmark_daily=bench_daily, macro_htf_map=macro_map,
        start_ts_ms=t_split, end_ts_ms=None, slippage_bps=slippage_bps,
    )
    elapsed = time.time() - t0
    return {
        "spec": spec,
        "full": summarize_window_result(res_full),
        "is": summarize_window_result(res_is),
        "oos": summarize_window_result(res_oos),
        "elapsed": elapsed,
    }


def _select_best_by_is(records: List[Dict[str, Any]], min_is_trades: int = 20) -> Dict[str, Any]:
    """严格仅凭样本内（IS）表现挑选最优底座（严禁读取 OOS 任何字段）。"""
    def _score(rec: Dict[str, Any]) -> Tuple[int, float, float, float]:
        m = rec["is"]
        enough = 1 if m["pos_count"] >= min_is_trades else 0
        pf = m["pf_num"] if math.isfinite(m["pf_num"]) else 5.0
        # 综合 IS PF、IS 总收益率、IS 回撤（越小越好）
        return (enough, round(pf, 4), float(m["total_ret_pct"]), -float(m["max_dd_pct"]))

    return max(records, key=_score)


# ==================== 报告渲染（backtest_opt_report.md） ====================
def _fmt_shake(val: Optional[float]) -> str:
    return f"{val:.1f}%" if val is not None else "—"


def _render_market_tables(
    market_title: str,
    market_key: str,
    records: List[Dict[str, Any]],
    t_start_str: str,
    t_split_str: str,
    t_end_str: str,
    extra_notes: Optional[List[str]] = None,
) -> Tuple[List[str], List[Tuple[str, str, List[str]]], Dict[str, Any]]:
    """输出单个市场的 IS vs OOS 并列对比表、全区间表、震荡期对比表（币圈）并返回过拟合清单与达标候选。"""
    base_rec = records[0]
    base_oos = base_rec["oos"]
    lines: List[str] = [
        f"## {market_title}",
        "",
        f"> 时间切分（前 65% 样本内 / 后 35% 样本外盲测）：**样本内 IS** `{t_start_str}` ~ `{t_split_str}` ｜ **样本外 OOS** `{t_split_str}` ~ `{t_end_str}`（两段均从独立初始本金起步，杜绝样本内净值变化污染样本外仓位尺度）。",
        "",
    ]
    if extra_notes:
        for n in extra_notes:
            lines.append(f"> {n}")
        lines.append("")

    # 1) 核心表：样本内 (IS) vs 样本外 (OOS) 并列对比
    lines.extend(
        [
            "### 样本内（IS）vs 样本外盲测（OOS）核心对比表",
            "",
            "| 组别 | 参数说明 | 独立单 (IS / OOS) | 独立单胜率 (IS / OOS) | 均盈亏比 (IS / OOS) | 真实 PF (IS / OOS) | 总收益率 (IS / OOS) | 最大回撤 (IS / OOS) | 24h硬止损洗出率 (IS / OOS) | 预警/状态 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    warnings_found: List[Tuple[str, str, List[str]]] = []
    evaluations: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for rec in records:
        sp: ExperimentSpec = rec["spec"]
        m_is = rec["is"]
        m_oos = rec["oos"]
        ev = evaluate_overfit_and_readiness(market_key, m_is, m_oos, base_oos)
        evaluations.append((rec, ev))
        if sp.exp_id != "Baseline" and ev["has_warning"]:
            warnings_found.append((market_key, f"{sp.exp_id}（{sp.label}）", ev["warnings"]))

        if sp.exp_id == "Baseline":
            status = "基准"
        elif ev["ready_for_prod"]:
            status = "✅ 达标"
        elif ev["has_warning"]:
            status = "⚠️ 预警"
        else:
            status = "未达标"

        lines.append(
            f"| **{sp.exp_id}** | {sp.desc} "
            f"| {m_is['pos_count']} / {m_oos['pos_count']} "
            f"| {m_is['pos_win_rate_pct']:.1f}% / {m_oos['pos_win_rate_pct']:.1f}% "
            f"| {m_is['pos_payoff_str']} / {m_oos['pos_payoff_str']} "
            f"| `{m_is['pf_str']}` / **`{m_oos['pf_str']}`** "
            f"| {m_is['total_ret_pct']:+.2f}% / **{m_oos['total_ret_pct']:+.2f}%** "
            f"| -{m_is['max_dd_pct']:.2f}% / **-{m_oos['max_dd_pct']:.2f}%** "
            f"| {_fmt_shake(m_is['shakeout_24h_pct'])} / {_fmt_shake(m_oos['shakeout_24h_pct'])} "
            f"| {status} |"
        )

    # 2) 全区间参考表（确保三组全区间 / IS / OOS 完整呈现）
    lines.extend(
        [
            "",
            "### 全区间完整指标对照（仅作长期参考，不作为调参依据）",
            "",
            "| 组别 | 独立单数 | 独立单胜率 | 单笔均盈亏比 | 真实 PF (独立单) | 账本 PF | 总收益率 | 最大回撤 | 24h洗出率 | 高位震荡期净盈亏(单数) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rec in records:
        sp = rec["spec"]
        mf = rec["full"]
        lines.append(
            f"| **{sp.exp_id}** | {mf['pos_count']} | {mf['pos_win_rate_pct']:.1f}% | {mf['pos_payoff_str']} "
            f"| **{mf['pf_str']}** | {mf['leg_pf_str']} | **{mf['total_ret_pct']:+.2f}%** "
            f"| -{mf['max_dd_pct']:.2f}% | {_fmt_shake(mf['shakeout_24h_pct'])} "
            f"| {mf['chop_pnl']:+.2f} {mf['unit']} ({mf['chop_pos_count']}单) |"
        )

    lines.append("")
    # 找出最佳达标组（若有）与最佳 OOS 表现组（供总结说明）
    ready_cands = [(r, e) for r, e in evaluations if r["spec"].exp_id != "Baseline" and e["ready_for_prod"]]
    best_ready = max(ready_cands, key=lambda x: (x[0]["oos"]["pf_num"], x[0]["oos"]["total_ret_pct"])) if ready_cands else None
    non_base = [(r, e) for r, e in evaluations if r["spec"].exp_id != "Baseline"]
    best_non_warn = [x for x in non_base if not x[1]["has_warning"]]
    best_overall = (
        max(best_non_warn, key=lambda x: (x[0]["oos"]["pf_num"] if math.isfinite(x[0]["oos"]["pf_num"]) else 5.0, x[0]["oos"]["total_ret_pct"]))
        if best_non_warn
        else (max(non_base, key=lambda x: (x[0]["oos"]["total_ret_pct"])) if non_base else None)
    )

    summary_info = {
        "base": base_rec,
        "best_ready": best_ready,
        "best_overall": best_overall,
        "evaluations": evaluations,
    }
    return lines, warnings_found, summary_info


def generate_opt_report(
    a_records: List[Dict[str, Any]],
    us_records: List[Dict[str, Any]],
    crypto_records: List[Dict[str, Any]],
    splits: Dict[str, Tuple[int, int, int]],
    c1_best_id: str,
    c2_best_id: str,
    slippage_bps: float,
    report_path: Path,
) -> None:
    now_str = datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
    fmt_d = lambda ms: datetime.fromtimestamp(ms / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")

    lines: List[str] = [
        "# 跨市场超短线策略受控优化与样本外盲测报告",
        "",
        f"> 生成时间：`{now_str}` (Asia/Shanghai) ｜ 验证引擎：[`backtest_opt.py`](backtest_opt.py)（基于 [`backtest.py`](backtest.py) 复用 [`monitor.py`](monitor.py) 与 [`config.json`](config.json)，**未修改任何线上策略文件**）",
        "",
        "## 一、实验设计与防过拟合纪律",
        "",
        "- **执行口径一致性**：严格保持逐根 K 线推进（零未来函数）、次根开盘价 + 单边 **`5.0 bps`（`0.05%`）双边滑点**、真实税费/印花税、盘中 `high/low` 保守止损与跳空修正、A 股严格 T+1 及新浪 60m 前复权对齐。",
        "- **风控口径说明**：以损定仓规则严格沿用 `config.json`（A 股 `risk_per_trade_pct = 1.5%`，OKX 账户 `risk_per_trade_pct = 1.0%`），所有实验组与 Baseline 保持 100% 同口径对照，不靠放大仓位“凑收益”。",
        "- **独立样本内 / 样本外盲测**：按时间先后切分前 **65%** 为样本内（IS）、后 **35%** 为样本外（OOS）。每个窗口均从独立初始本金起步（样本外保留切分前历史数据仅作指标热身），彻底消除样本内净值缩放对样本外的路径污染。",
        "- **核心口径**：为避免 `1.2R/0.8R` 分批止盈把 1 笔盈利单拆成多条记录虚增胜率，下表核心指标统一采用**合并后的独立开仓单口径**（独立单数、独立单胜率、单笔均盈亏比、独立单真实 PF），全区间表同时附注账本 PF 供交叉对照。",
        "- **过拟合与上线门槛**：",
        "  - 过拟合预警：① `IS PF > 1.3` 且 `OOS PF < 1.1`；② 样本外独立单数不足（A 股/OKX 美股 `< 8` 笔，OKX 币圈 `< 25` 笔）。",
        "  - **上线硬标准**：无过拟合预警 + **样本外 `PF >= 1.2`** + 样本外总收益为正 + **样本外最大回撤较 Baseline 显著收敛**（回撤绝对缩小 `>= 2.0pp` 或相对缩小 `>= 15%`）。",
        "",
    ]

    all_warnings: List[Tuple[str, str, List[str]]] = []

    # 二、A 股实验结果
    a_s, a_sp, a_e = splits["a_share"]
    a_lines, a_warns, a_sum = _render_market_tables(
        market_title="二、A 股受控优化实验（Baseline / S1 / S2 / S3）",
        market_key="a_share",
        records=a_records,
        t_start_str=fmt_d(a_s),
        t_split_str=fmt_d(a_sp),
        t_end_str=fmt_d(a_e),
        extra_notes=["标的池：002281、301165、588000、510300、159915、512480（60m 前复权 + 日线，初始资金 300,000 元）；24h 硬止损洗出率按 1 个交易日（4 根 60m）口径计算。"],
    )
    lines.extend(a_lines)
    all_warnings.extend(a_warns)

    # 三、OKX 美股实验结果
    us_s, us_sp, us_e = splits["okx_us_stock"]
    us_lines, us_warns, us_sum = _render_market_tables(
        market_title="三、OKX 美股受控优化实验（Baseline / S1 / S2 / S3）",
        market_key="okx_us_stock",
        records=us_records,
        t_start_str=fmt_d(us_s),
        t_split_str=fmt_d(us_sp),
        t_end_str=fmt_d(us_e),
        extra_notes=[
            "标的池：NVDA/MU/SPY/AAPL/META/TSLA-USDT-SWAP（1H + 4H，初始资金 7,500 USDT，含 SPY 4H 大盘禁空共振）。",
            "注：按上轮 A/B 结论，OKX 美股在 S2 阶段保留组 A（1.2R 平 50% + 真保本），故美股 `S2` 与 `S1` 配置一致并在表中合并标注为 `S1/S2`。",
        ],
    )
    lines.extend(us_lines)
    all_warnings.extend(us_warns)

    # 四、OKX 币圈实验结果
    c_s, c_sp, c_e = splits["okx_crypto"]
    c_lines, c_warns, c_sum = _render_market_tables(
        market_title="四、OKX 币圈受控优化实验（Baseline / C1 / C2 / C3）",
        market_key="okx_crypto",
        records=crypto_records,
        t_start_str=fmt_d(c_s),
        t_split_str=fmt_d(c_sp),
        t_end_str=fmt_d(c_e),
        extra_notes=[
            "标的池：BTC/ETH/SOL/XRP/DOGE-USDT-SWAP（近 18 个月全量数据，初始资金 7,500 USDT，严格遵循 config.json 单笔风险 1.0% 以损定仓）。",
            f"C3 底座严格仅凭样本内（IS）表现选出（未偷看 OOS）：C1 样本内较优组 = **`{c1_best_id}`**，C2 样本内较优组 = **`{c2_best_id}`**。",
        ],
    )
    lines.extend(c_lines)
    all_warnings.extend(c_warns)

    # 补充 C3 专项表：高位宽幅震荡期亏损是否被有效砍掉（IS vs OOS）
    lines.extend(
        [
            "### 币圈高位宽幅震荡期失血专项对比（IS / OOS / 全区间）",
            "",
            "| 组别 | 样本内震荡期净盈亏(单数) | 样本外震荡期净盈亏(单数) | 全区间震荡期净盈亏(单数) | 较 Baseline 全区间减亏 |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    base_chop_full = crypto_records[0]["full"]["chop_pnl"]
    for rec in crypto_records:
        sp = rec["spec"]
        mi, mo, mf = rec["is"], rec["oos"], rec["full"]
        saved = mf["chop_pnl"] - base_chop_full
        lines.append(
            f"| **{sp.exp_id}** | {mi['chop_pnl']:+.2f} U ({mi['chop_pos_count']}单) "
            f"| {mo['chop_pnl']:+.2f} U ({mo['chop_pos_count']}单) "
            f"| **{mf['chop_pnl']:+.2f} U** ({mf['chop_pos_count']}单) "
            f"| {('基准' if sp.exp_id == 'Baseline' else f'{saved:+.2f} U')} |"
        )
    lines.append("")

    # 五、过拟合与样本量风险预警汇总
    lines.extend(
        [
            "## 五、过拟合与样本量预警清单（不建议直接上线）",
            "",
        ]
    )
    if all_warnings:
        lines.extend(
            [
                "| 市场 | 触发预警组别 | 具体风险原因 |",
                "| :--- | :--- | :--- |",
            ]
        )
        for mkt_k, grp_name, reasons in all_warnings:
            lines.append(f"| {backtest.MARKET_LABELS[mkt_k]} | **{grp_name}** | {'；'.join(reasons)} |")
    else:
        lines.append("> 本轮无实验组触发过拟合或样本量预警。")
    lines.append("")

    # 六、最终上线评估与拟改动参数清单
    lines.extend(
        [
            "## 六、最终上线达标评估与拟改动参数清单（先不改线上代码）",
            "",
            "> 评估标准：无过拟合/样本量预警 + **样本外 `PF >= 1.2`** + 样本外正收益 + **样本外最大回撤较 Baseline 显著收敛**（缩小 `>= 2pp` 或相对缩小 `>= 15%`）。",
            "",
        ]
    )

    param_proposals: List[str] = []
    for mkt_k, mkt_cn, m_sum in [
        ("a_share", "A 股", a_sum),
        ("okx_us_stock", "OKX 美股", us_sum),
        ("okx_crypto", "OKX 币圈", c_sum),
    ]:
        base_oos = m_sum["base"]["oos"]
        br = m_sum["best_ready"]
        bo = m_sum["best_overall"]

        if br is not None:
            rec, ev = br
            sp: ExperimentSpec = rec["spec"]
            mo, mi = rec["oos"], rec["is"]
            lines.append(f"### {mkt_cn}：✅ 达到上线标准（推荐方案：`{sp.exp_id}` · {sp.label}）")
            lines.append(
                f"- **样本外盲测验证**：OOS 独立开仓 `{mo['pos_count']}` 笔、胜率 `{mo['pos_win_rate_pct']:.1f}%`、真实 PF **`{mo['pf_str']}`**（Baseline `{base_oos['pf_str']}`）、总收益率 **`{mo['total_ret_pct']:+.2f}%`**（Baseline `{base_oos['total_ret_pct']:+.2f}%`）、最大回撤 **`-{mo['max_dd_pct']:.2f}%`**（Baseline `-{base_oos['max_dd_pct']:.2f}%`，收窄 `{ev['dd_reduced_abs']:.2f}pp` / 相对降幅 `{ev['dd_reduced_rel']:.1f}%`）；"
                f"样本内 IS PF 为 `{mi['pf_str']}`，无过拟合衰减。"
            )
            lines.append(f"- **拟改动内容**：{sp.desc}。")
            lines.append("")
            param_proposals.append(f"| {mkt_cn} | ✅ 建议上线 | `{sp.exp_id}` | {sp.desc} |")
        else:
            lines.append(f"### {mkt_cn}：❌ 暂未达到直接上线标准（建议暂缓改线上参数）")
            if bo is not None:
                rec, ev = bo
                sp = rec["spec"]
                mo, mi = rec["oos"], rec["is"]
                reasons = []
                if ev["has_warning"]:
                    reasons.extend(ev["warnings"])
                if not ev["pass_oos_pf"]:
                    if mo["pos_count"] == 0:
                        reasons.append("样本外区间（如单边熊市）0 开仓，虽客观空仓避开了 Baseline 亏损，但无法在样本外验证正 PF >= 1.2")
                    else:
                        reasons.append(f"样本外 PF={mo['pf_str']} 未达 >= 1.2 门槛")
                if mo["pos_count"] > 0 and mo["total_ret_pct"] <= 0:
                    reasons.append(f"样本外总收益为负({mo['total_ret_pct']:+.2f}%)")
                if not ev["dd_converged"]:
                    reasons.append(f"样本外回撤较 Baseline 仅收窄 {ev['dd_reduced_abs']:.2f}pp（未显著收敛）")
                lines.append(
                    f"- **当前相对较优候选**：`{sp.exp_id}`（{sp.desc}），IS PF `{mi['pf_str']}` / OOS PF **`{mo['pf_str']}`**，OOS 收益 `{mo['total_ret_pct']:+.2f}%`（Baseline `{base_oos['total_ret_pct']:+.2f}%`），OOS 回撤 `-{mo['max_dd_pct']:.2f}%`（Baseline `-{base_oos['max_dd_pct']:.2f}%`），OOS 单数 `{mo['pos_count']}` 笔。"
                )
                lines.append(f"- **未达标原因**：{'；'.join(reasons)}。")
            lines.append("- **后续建议**：保留当前线上防御姿态（或先降风险预算观察），继续针对根因做下一步研究，切勿在样本外未过关的情况下直接上线。")
            lines.append("")
            cand_txt = f"候选参考 `{bo[0]['spec'].exp_id}`（暂不上线）" if bo else "保持 Baseline"
            param_proposals.append(f"| {mkt_cn} | ❌ 暂缓上线 | {cand_txt} | 不修改线上配置（等待样本外达标方案） |")

    lines.extend(
        [
            "### 拟改动参数清单汇总（待你确认后再执行）",
            "",
            "| 市场 | 上线判定 | 对应实验组 | 拟改动参数 / 逻辑清单 |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    lines.extend(param_proposals)
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


# ==================== 实验编排入口 ====================
def build_a_share_specs() -> List[ExperimentSpec]:
    return [
        ExperimentSpec("Baseline", "当前线上版(组A)", "a_share", "组A(1.2R平50%+保本)，无反追高，无ADX", tp_mode="A", ltf_label="60m", htf_label="1D"),
        ExperimentSpec("S1a", "纯反追高 1.0 ATR", "a_share", "组A + `max_entry_ema10_atr_dist=1.0`", tp_mode="A", ltf_label="60m", htf_label="1D", max_entry_ema10_atr_dist=1.0),
        ExperimentSpec("S1b", "纯反追高 1.2 ATR", "a_share", "组A + `max_entry_ema10_atr_dist=1.2`", tp_mode="A", ltf_label="60m", htf_label="1D", max_entry_ema10_atr_dist=1.2),
        ExperimentSpec("S2a", "反追高1.0 + 组B平滑止盈", "a_share", "组B(0.8R平25%缩-0.5R/1.5R平25%保本) + `max_entry_ema10_atr_dist=1.0`", tp_mode="B", ltf_label="60m", htf_label="1D", max_entry_ema10_atr_dist=1.0),
        ExperimentSpec("S2b", "反追高1.2 + 组B平滑止盈", "a_share", "组B(0.8R平25%缩-0.5R/1.5R平25%保本) + `max_entry_ema10_atr_dist=1.2`", tp_mode="B", ltf_label="60m", htf_label="1D", max_entry_ema10_atr_dist=1.2),
        ExperimentSpec("S3a", "S2a + 日线ADX>=20", "a_share", "S2a + 日线 `ADX(14)>=20`", tp_mode="B", ltf_label="60m", htf_label="1D", max_entry_ema10_atr_dist=1.0, htf_adx_min=20.0),
        ExperimentSpec("S3b", "S2b + 日线ADX>=20", "a_share", "S2b + 日线 `ADX(14)>=20`", tp_mode="B", ltf_label="60m", htf_label="1D", max_entry_ema10_atr_dist=1.2, htf_adx_min=20.0),
    ]


def build_us_stock_specs() -> List[ExperimentSpec]:
    return [
        ExperimentSpec("Baseline", "当前线上版(组A)", "okx_us_stock", "组A(1.2R平50%+保本)，无反追高，无ADX", tp_mode="A", ltf_label="1H", htf_label="4H"),
        ExperimentSpec("S1/S2", "反追高 1.5 ATR(保留组A)", "okx_us_stock", "组A + `max_entry_ema10_atr_dist=1.5`（美股按上轮结论保留组A）", tp_mode="A", ltf_label="1H", htf_label="4H", max_entry_ema10_atr_dist=1.5),
        ExperimentSpec("S3", "S2 + 4H ADX>=20", "okx_us_stock", "S1/S2 + 4H `ADX(14)>=20`", tp_mode="A", ltf_label="1H", htf_label="4H", max_entry_ema10_atr_dist=1.5, htf_adx_min=20.0),
    ]


def run_all_optimization_experiments(
    months: int = 18,
    slippage_bps: float = 5.0,
    cache_dir: Path = backtest.DEFAULT_CACHE_DIR,
    report_path: Path = DEFAULT_OPT_REPORT_PATH,
    workers: int = 4,
    use_cache: bool = True,
) -> None:
    t_total = time.time()
    cfg = monitor.load_config()
    now_ms = int(time.time() * 1000)
    crypto_start_ms = now_ms - int(months * 30.5 * 86400 * 1000)

    print("[1/5] 加载三大市场历史缓存数据（与 backtest.py 100% 同源）...")
    crypto_1h_4h: Dict[str, Dict[str, Any]] = {}
    crypto_2h_4h: Dict[str, Dict[str, Any]] = {}
    crypto_2h_1d: Dict[str, Dict[str, Any]] = {}
    crypto_4h_1d: Dict[str, Dict[str, Any]] = {}
    for inst_id, base in backtest.OKX_CRYPTO_UNIVERSE:
        df_1h = backtest.fetch_okx_history_candles(inst_id, "1H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        df_4h = backtest.fetch_okx_history_candles(inst_id, "4H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        df_2h = resample_okx_bars(df_1h, 2 * 3600_000, expected_sub_bars=2)
        df_1d = resample_okx_bars(df_4h, 24 * 3600_000, expected_sub_bars=6)
        meta = {"name": base, "asset_type": "perp", "role": "币圈主流"}
        crypto_1h_4h[inst_id] = {**meta, "df_ltf": df_1h, "df_htf": df_4h}
        crypto_2h_4h[inst_id] = {**meta, "df_ltf": df_2h, "df_htf": df_4h}
        crypto_2h_1d[inst_id] = {**meta, "df_ltf": df_2h, "df_htf": df_1d}
        crypto_4h_1d[inst_id] = {**meta, "df_ltf": df_4h, "df_htf": df_1d}
        print(f"  - {inst_id}: 1H={len(df_1h)}, 2H={len(df_2h)}, 4H={len(df_4h)}, 1D={len(df_1d)}")

    us_data: Dict[str, Dict[str, Any]] = {}
    for inst_id, base in backtest.OKX_US_STOCK_UNIVERSE:
        df_1h = backtest.fetch_okx_history_candles(inst_id, "1H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        df_4h = backtest.fetch_okx_history_candles(inst_id, "4H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        us_data[inst_id] = {"name": base, "asset_type": "perp", "role": "OKX美股", "df_ltf": df_1h, "df_htf": df_4h}

    a_data: Dict[str, Dict[str, Any]] = {}
    for item in backtest.A_SHARE_UNIVERSE:
        df_d, df_m, _ = backtest.fetch_a_share_history(item["code"], cache_dir=cache_dir, use_cache=use_cache)
        a_data[item["code"]] = {
            "name": item["name"], "asset_type": item["asset_type"], "role": item["role"],
            "df_ltf": df_m, "df_htf": df_d,
        }

    btc_4h = crypto_1h_4h["BTC-USDT-SWAP"]["df_htf"]
    btc_1d = crypto_4h_1d["BTC-USDT-SWAP"]["df_htf"]
    spy_4h = us_data["SPY-USDT-SWAP"]["df_htf"]
    btc_daily = backtest.okx_4h_to_daily(btc_4h)
    spy_daily = backtest.okx_4h_to_daily(spy_4h)
    hs300_daily = a_data["510300"]["df_htf"]

    # 统一计算三大市场的 65% / 35% 严格时间切分点
    us_start_ms = int(spy_4h["ts"].iloc[25]) if len(spy_4h) > 30 else None
    splits = {
        "a_share": compute_split_timestamp(a_data, is_a_share=True, start_ts_ms=None, is_ratio=0.65),
        "okx_us_stock": compute_split_timestamp(us_data, is_a_share=False, start_ts_ms=us_start_ms, is_ratio=0.65),
        "okx_crypto": compute_split_timestamp(crypto_1h_4h, is_a_share=False, start_ts_ms=crypto_start_ms, is_ratio=0.65),
    }
    for k, (ts0, tsp, ts1) in splits.items():
        d0 = datetime.fromtimestamp(ts0 / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")
        dp = datetime.fromtimestamp(tsp / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")
        d1 = datetime.fromtimestamp(ts1 / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")
        print(f"  - [{k}] 样本内 IS: {d0}..{dp} | 样本外 OOS: {dp}..{d1}")

    def _run_batch(jobs: List[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
        results_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as ex:
            futs = {ex.submit(_eval_single_experiment_worker, job): (job[0].market, job[0].exp_id) for job in jobs}
            for fut in as_completed(futs):
                rec = fut.result()
                sp = rec["spec"]
                results_by_key[(sp.market, sp.exp_id)] = rec
                print(
                    f"  -> [{sp.market}:{sp.exp_id}] ({rec['elapsed']:.1f}s) "
                    f"IS: {rec['is']['pos_count']}单 PF={rec['is']['pf_str']} 收益={rec['is']['total_ret_pct']:+.1f}% DD=-{rec['is']['max_dd_pct']:.1f}% | "
                    f"OOS: {rec['oos']['pos_count']}单 PF={rec['oos']['pf_str']} 收益={rec['oos']['total_ret_pct']:+.1f}% DD=-{rec['oos']['max_dd_pct']:.1f}%"
                )
        return [results_by_key[(job[0].market, job[0].exp_id)] for job in jobs]

    # [2/5] A 股 & OKX 美股受控实验
    print("[2/5] 并行执行 A 股（7组）与 OKX 美股（3组）全区间 + IS + OOS 实验...")
    a_t0, a_sp, _ = splits["a_share"]
    us_t0, us_sp, _ = splits["okx_us_stock"]
    a_jobs = [(sp, a_data, cfg, hs300_daily, None, a_t0, a_sp, slippage_bps) for sp in build_a_share_specs()]
    us_jobs = [(sp, us_data, cfg, spy_daily, {"SPY": spy_4h, "BTC": btc_4h}, us_t0, us_sp, slippage_bps) for sp in build_us_stock_specs()]
    stock_recs = _run_batch(a_jobs + us_jobs)
    a_records = [r for r in stock_recs if r["spec"].market == "a_share"]
    us_records = [r for r in stock_recs if r["spec"].market == "okx_us_stock"]

    # [3/5] OKX 币圈 Baseline + C1 + C2 实验
    print("[3/5] 并行执行 OKX 币圈 Baseline + C1(防插针止损) + C2(升周期降频) 实验...")
    c_t0, c_sp, _ = splits["okx_crypto"]
    c_stage1_specs: List[Tuple[ExperimentSpec, Dict[str, Any], Dict[str, pd.DataFrame]]] = [
        (
            ExperimentSpec("Baseline", "当前1H线上版(组A)", "okx_crypto", "1H+4H，组A，`hard_stop_atr_mult=1.5`，无最小止损", ltf_label="1H", htf_label="4H", ltf_bar_ms=3600_000, htf_bar_ms=14400_000),
            crypto_1h_4h, {"BTC": btc_4h},
        ),
        (
            ExperimentSpec("C1a", "1H 防插针(min1.8%/2ATR)", "okx_crypto", "1H+4H，`min_stop_pct=1.8%` + `hard_stop_atr_mult=2.0`", ltf_label="1H", htf_label="4H", ltf_bar_ms=3600_000, htf_bar_ms=14400_000, min_stop_pct_override=1.8, hard_stop_atr_mult_override=2.0),
            crypto_1h_4h, {"BTC": btc_4h},
        ),
        (
            ExperimentSpec("C1b", "1H 防插针(min2.2%/2ATR)", "okx_crypto", "1H+4H，`min_stop_pct=2.2%` + `hard_stop_atr_mult=2.0`", ltf_label="1H", htf_label="4H", ltf_bar_ms=3600_000, htf_bar_ms=14400_000, min_stop_pct_override=2.2, hard_stop_atr_mult_override=2.0),
            crypto_1h_4h, {"BTC": btc_4h},
        ),
        (
            ExperimentSpec("C2a", "2H+4H 降频(min2.0%)", "okx_crypto", "2H+4H，`min_stop_pct=2.0%`", ltf_label="2H", htf_label="4H", ltf_bar_ms=2 * 3600_000, htf_bar_ms=14400_000, min_stop_pct_override=2.0),
            crypto_2h_4h, {"BTC": btc_4h},
        ),
        (
            ExperimentSpec("C2b", "2H+1D 降频(min2.0%)", "okx_crypto", "2H+1D，`min_stop_pct=2.0%`", ltf_label="2H", htf_label="1D", ltf_bar_ms=2 * 3600_000, htf_bar_ms=24 * 3600_000, min_stop_pct_override=2.0),
            crypto_2h_1d, {"BTC": btc_1d},
        ),
        (
            ExperimentSpec("C2c", "4H+1D 降频(min2.0%)", "okx_crypto", "4H+1D，`min_stop_pct=2.0%`", ltf_label="4H", htf_label="1D", ltf_bar_ms=4 * 3600_000, htf_bar_ms=24 * 3600_000, min_stop_pct_override=2.0),
            crypto_4h_1d, {"BTC": btc_1d},
        ),
    ]
    c_stage1_jobs = [(sp, data, cfg, btc_daily, mmap, c_t0, c_sp, slippage_bps) for sp, data, mmap in c_stage1_specs]
    c_stage1_recs = _run_batch(c_stage1_jobs)

    # 严格仅凭样本内（IS）表现选出 C1 较优组与 C2 较优组进入 C3（绝不偷看 OOS）
    c1_best = _select_best_by_is([r for r in c_stage1_recs if r["spec"].exp_id.startswith("C1")], min_is_trades=20)
    c2_best = _select_best_by_is([r for r in c_stage1_recs if r["spec"].exp_id.startswith("C2")], min_is_trades=20)
    c1_sp: ExperimentSpec = c1_best["spec"]
    c2_sp: ExperimentSpec = c2_best["spec"]
    print(f"[4/5] 严格按样本内(IS)选出 C3 底座：C1={c1_sp.exp_id}(IS PF={c1_best['is']['pf_str']}) | C2={c2_sp.exp_id}(IS PF={c2_best['is']['pf_str']})，开始执行 C3 实验...")

    data_map_by_id = {sp.exp_id: (data, mmap) for sp, data, mmap in c_stage1_specs}
    c1_data, c1_mmap = data_map_by_id[c1_sp.exp_id]
    c2_data, c2_mmap = data_map_by_id[c2_sp.exp_id]

    c3_items = [
        (
            ExperimentSpec(
                f"C3-{c1_sp.exp_id}-ADX", f"{c1_sp.exp_id} + {c1_sp.htf_label} ADX>=20", "okx_crypto",
                f"{c1_sp.ltf_label}+{c1_sp.htf_label}，`min_stop_pct={c1_sp.min_stop_pct_override}%` + `hard_stop_atr_mult={c1_sp.hard_stop_atr_mult_override}` + {c1_sp.htf_label} `ADX(14)>=20`",
                tp_mode=c1_sp.tp_mode, ltf_label=c1_sp.ltf_label, htf_label=c1_sp.htf_label,
                ltf_bar_ms=c1_sp.ltf_bar_ms, htf_bar_ms=c1_sp.htf_bar_ms,
                min_stop_pct_override=c1_sp.min_stop_pct_override,
                hard_stop_atr_mult_override=c1_sp.hard_stop_atr_mult_override,
                htf_adx_min=20.0,
            ),
            c1_data, c1_mmap,
        ),
        (
            ExperimentSpec(
                f"C3-{c1_sp.exp_id}-EMA", f"{c1_sp.exp_id} + {c1_sp.htf_label} EMA顺排", "okx_crypto",
                f"{c1_sp.ltf_label}+{c1_sp.htf_label}，`min_stop_pct={c1_sp.min_stop_pct_override}%` + `hard_stop_atr_mult={c1_sp.hard_stop_atr_mult_override}` + {c1_sp.htf_label} `EMA10/20/60` 多空顺排",
                tp_mode=c1_sp.tp_mode, ltf_label=c1_sp.ltf_label, htf_label=c1_sp.htf_label,
                ltf_bar_ms=c1_sp.ltf_bar_ms, htf_bar_ms=c1_sp.htf_bar_ms,
                min_stop_pct_override=c1_sp.min_stop_pct_override,
                hard_stop_atr_mult_override=c1_sp.hard_stop_atr_mult_override,
                htf_ema_stack=True,
            ),
            c1_data, c1_mmap,
        ),
        (
            ExperimentSpec(
                f"C3-{c2_sp.exp_id}-ADX", f"{c2_sp.exp_id} + {c2_sp.htf_label} ADX>=20", "okx_crypto",
                f"{c2_sp.ltf_label}+{c2_sp.htf_label}，`min_stop_pct={c2_sp.min_stop_pct_override}%` + {c2_sp.htf_label} `ADX(14)>=20`",
                tp_mode=c2_sp.tp_mode, ltf_label=c2_sp.ltf_label, htf_label=c2_sp.htf_label,
                ltf_bar_ms=c2_sp.ltf_bar_ms, htf_bar_ms=c2_sp.htf_bar_ms,
                min_stop_pct_override=c2_sp.min_stop_pct_override,
                hard_stop_atr_mult_override=c2_sp.hard_stop_atr_mult_override,
                htf_adx_min=20.0,
            ),
            c2_data, c2_mmap,
        ),
        (
            ExperimentSpec(
                f"C3-{c2_sp.exp_id}-EMA", f"{c2_sp.exp_id} + {c2_sp.htf_label} EMA顺排", "okx_crypto",
                f"{c2_sp.ltf_label}+{c2_sp.htf_label}，`min_stop_pct={c2_sp.min_stop_pct_override}%` + {c2_sp.htf_label} `EMA10/20/60` 多空顺排",
                tp_mode=c2_sp.tp_mode, ltf_label=c2_sp.ltf_label, htf_label=c2_sp.htf_label,
                ltf_bar_ms=c2_sp.ltf_bar_ms, htf_bar_ms=c2_sp.htf_bar_ms,
                min_stop_pct_override=c2_sp.min_stop_pct_override,
                hard_stop_atr_mult_override=c2_sp.hard_stop_atr_mult_override,
                htf_ema_stack=True,
            ),
            c2_data, c2_mmap,
        ),
    ]
    c3_jobs = [(sp, data, cfg, btc_daily, mmap, c_t0, c_sp, slippage_bps) for sp, data, mmap in c3_items]
    c3_recs = _run_batch(c3_jobs)
    crypto_records = c_stage1_recs + c3_recs

    print("[5/5] 生成优化验证与样本外盲测对比报告...")
    generate_opt_report(
        a_records=a_records,
        us_records=us_records,
        crypto_records=crypto_records,
        splits=splits,
        c1_best_id=c1_sp.exp_id,
        c2_best_id=c2_sp.exp_id,
        slippage_bps=slippage_bps,
        report_path=report_path,
    )
    print(f"全部受控优化实验完成（耗时 {time.time()-t_total:.1f}s），报告已输出：{report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trade-Radar 受控优化与样本外盲测验证脚本")
    parser.add_argument("--months", type=int, default=18, help="OKX 历史月数（默认 18）")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="单边滑点 bps（默认 5.0）")
    parser.add_argument("--cache-dir", type=Path, default=backtest.DEFAULT_CACHE_DIR, help="K 线缓存目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OPT_REPORT_PATH, help="输出报告路径")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数（默认 4）")
    parser.add_argument("--no-cache", action="store_true", help="强制重新拉取行情")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all_optimization_experiments(
        months=args.months,
        slippage_bps=args.slippage_bps,
        cache_dir=args.cache_dir,
        report_path=args.output,
        workers=args.workers,
        use_cache=not args.no_cache,
    )
