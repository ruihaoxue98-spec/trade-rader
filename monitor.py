#!/usr/bin/env python3
"""
跨市场超短线雷达 + 自动模拟盘系统 v3（A股 / OKX美股 / OKX币圈 - 微信 PushPlus 版）
v3 审计全量加固：
1. 信号用已收盘 K 线 iloc[-2]，模拟盘成交价用实时价 iloc[-1] + 滑点校验 + K 线去重与当轮平仓冷却
2. 支撑/压力多空完全对称（3.0*ATR 兜底），修复做空突破盈亏比误杀
3. A 股/美股时间止损按真实工作日（扣除周末）计算；A 股 60m 失败不回退日线，并校验最新 K 线日期防节假日误扫
4. 美股开仓窗口改用 America/New_York (09:45-15:30)，自动适配冬夏令时
5. 鱼尾止盈改用已收盘 K 线；A 股 T+1 提前拦截不发无效保本提示；1R 保本与平仓不冲突；逐仓穿仓封底 (-margin_used)
6. 每次开平仓实时落盘；周报按 ISO 周去重 + 分近7天/累计 + 按规范分类分组 + 全胜盈亏比显示 ∞
7. 价格自适应格式化（杜绝科学计数法）、RSI 连续上涨修正为 100.0、ETF 卖出免印花税
"""

import csv
import json
import math
import os
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
DATA_DIR = BASE_DIR / "data"
PORTFOLIO_PATH = DATA_DIR / "paper_portfolio.json"
TRADES_CSV_PATH = DATA_DIR / "trades_history.csv"
WEEKLY_REPORT_PATH = DATA_DIR / "weekly_report.md"

BJ_TZ = ZoneInfo("Asia/Shanghai")
NY_TZ = ZoneInfo("America/New_York")
OKX_DOMAINS = ["https://www.okx.com", "https://aws.okx.com"]
CRYPTO_LINKED_US_STOCKS = {"MSTR", "COIN"}


def now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def now_ny() -> datetime:
    return datetime.now(NY_TZ)


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_price(val: float) -> str:
    """按价格量级格式化：大数不用科学计数法，极小币价（如 0.0000012）也能保留有效精度。"""
    a = abs(val)
    if a == 0:
        return "0.00"
    if a >= 1000:
        return f"{val:.2f}"
    if a >= 10:
        return f"{val:.3f}"
    if a >= 1:
        return f"{val:.4f}"
    if a >= 0.01:
        return f"{val:.5f}"
    import math
    digits = max(5, -int(math.floor(math.log10(a))) + 3)
    return f"{val:.{min(digits, 10)}f}"


# 轻量级内置美股 NYSE / A股主要法定节假日（2026–2027），避免引入重型日历包破坏 CI 依赖
US_HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}
US_HALF_DAYS = {"2026-11-27", "2026-12-24", "2027-11-26"}
CN_HOLIDAYS = {
    "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-04-06", "2026-05-01", "2026-05-04",
    "2026-05-05", "2026-06-19", "2026-09-25", "2026-10-01", "2026-10-02",
    "2026-10-05", "2026-10-06", "2026-10-07",
    "2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",
    "2027-02-11", "2027-04-05", "2027-05-03", "2027-05-04", "2027-10-01",
}


def count_trading_days(start_dt: datetime, end_dt: datetime, market: str = "a_share") -> int:
    """按真实交易日计数（扣除周末及内置中美主要法定节假日）。"""
    d1, d2 = start_dt.date(), end_dt.date()
    if d2 <= d1:
        return 0
    holidays = US_HOLIDAYS if market == "okx_us_stock" else CN_HOLIDAYS
    days = 0
    cur = d1 + timedelta(days=1)
    while cur <= d2:
        if cur.weekday() < 5 and cur.isoformat() not in holidays:
            days += 1
        cur += timedelta(days=1)
    return days


# ==================== 微信 PushPlus 推送模块 ====================
def format_positions_snapshot_lines(portfolio: Dict[str, Any]) -> List[str]:
    """生成可直接附在微信推送末尾的当前持仓与盈亏明细 Markdown 表格。"""
    if not isinstance(portfolio, dict):
        return []

    mkt_label = {"a_share": "A股", "okx_us_stock": "OKX美股", "okx_crypto": "OKX币圈"}
    mkt_order = {"a_share": 0, "okx_us_stock": 1, "okx_crypto": 2}

    summary_lines: List[str] = ["", "---", "### 当前持仓与盈亏明细", ""]
    table_rows: List[Tuple[int, str, str]] = []

    for acc_key, acc_cn, unit, short_unit in (
        ("a_share", "A股账户", "元", "元"),
        ("okx", "OKX账户", "USDT", "U"),
    ):
        acc = portfolio.get(acc_key)
        if not isinstance(acc, dict):
            continue
        positions = acc.get("positions") or {}
        init_cap = float(acc.get("initial_capital", 0.0))
        cash = float(acc.get("cash", 0.0))
        realized = float(acc.get("realized_pnl", 0.0))
        unrl_sum = sum(float(p.get("unrealized_pnl", 0.0)) for p in positions.values())
        equity = cash + sum(
            float(p.get("margin_used", 0.0)) + float(p.get("unrealized_pnl", 0.0))
            for p in positions.values()
        )
        total_ret_pct = ((equity - init_cap) / init_cap * 100.0) if init_cap > 0 else 0.0
        summary_lines.append(
            f"- **{acc_cn}**：权益 `{equity:,.2f} {unit}`（累计 `{total_ret_pct:+.2f}%`｜已实现 `{realized:+.2f}`｜浮盈亏 `{unrl_sum:+.2f}`｜持仓 `{len(positions)}` 笔）"
        )

        for sym, pos in positions.items():
            mkt = str(pos.get("market") or ("a_share" if acc_key == "a_share" else "okx_crypto"))
            raw_name = re.sub(r"\s+", "", str(pos.get("name") or sym)).replace("|", "/")
            side_cn = "多" if pos.get("side") == "long" else "空"
            lev = float(pos.get("leverage", 1.0))
            lev_txt = f"{int(round(lev))}x" if acc_key == "okx" and lev > 1.0 else ""
            half_txt = "·余半" if pos.get("partial_tp_done") else ""
            tag_txt = f"{raw_name}({side_cn}{lev_txt}{half_txt})"

            entry_p = float(pos.get("entry_price", 0.0))
            last_p = float(pos.get("last_price", entry_p))
            stop_p = float(pos.get("trail_stop", pos.get("init_stop", 0.0)))
            lock_icon = "🔒" if pos.get("be_moved") else ""

            unrl = float(pos.get("unrealized_pnl", 0.0))
            margin = float(pos.get("margin_used", 0.0))
            ret_pct = (unrl / margin * 100.0) if margin > 0 else 0.0

            row_md = (
                f"| {mkt_label.get(mkt, mkt)} | {tag_txt} "
                f"| {fmt_price(entry_p)} → {fmt_price(last_p)} "
                f"| {fmt_price(stop_p)}{lock_icon} "
                f"| {unrl:+.2f} {short_unit} ({ret_pct:+.2f}%) |"
            )
            table_rows.append((mkt_order.get(mkt, 9), str(sym), row_md))

    if table_rows:
        table_rows.sort(key=lambda x: (x[0], x[1]))
        summary_lines.extend(
            [
                "",
                "| 市场 | 标的(方向) | 成本 → 现价 | 止损位 | 浮盈亏(收益%) |",
                "| :--- | :--- | :--- | :--- | ---: |",
            ]
        )
        summary_lines.extend(r[2] for r in table_rows)
    else:
        summary_lines.extend(["", "> 当前空仓（A股 0 笔｜OKX 0 笔）"])

    return summary_lines


def send_wechat_push(title: str, lines: List[str], portfolio: Optional[Dict[str, Any]] = None) -> None:
    token = os.environ.get("PUSHPLUS_TOKEN", "").strip()
    body_lines = list(lines)
    if portfolio is not None:
        body_lines.extend(format_positions_snapshot_lines(portfolio))
    footer = f"\n\n> 扫描时间：{now_bj().strftime('%Y-%m-%d %H:%M:%S')} (UTC+8) ｜ v3 模拟盘已同步"
    md_content = "\n".join(body_lines) + footer

    if not token:
        if os.environ.get("GITHUB_ACTIONS", "").lower() == "true":
            print("::warning::未检测到 PUSHPLUS_TOKEN Secret，GitHub Actions 本轮仅模拟输出，微信不会收到消息！")
        print(f"\n[微信推送模拟输出] {title}\n{md_content}\n")
        return

    payload = {
        "token": token,
        "title": title,
        "content": md_content,
        "template": "markdown",
    }
    try:
        resp = requests.post("https://www.pushplus.plus/send", json=payload, timeout=10)
        res = resp.json() if resp.status_code == 200 else {"code": resp.status_code, "msg": resp.text}
        if res.get("code") != 200:
            print(f"[PushPlus Error] {res}")
    except Exception as exc:
        print(f"[PushPlus Exception] {exc}")


# ==================== 技术指标与形态引擎 ====================
def compute_indicators(df: pd.DataFrame, cfg: Dict[str, Any], same_slot_vol: bool = False) -> pd.DataFrame:
    s = cfg["strategy"]
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=s["ema_fast"], adjust=False).mean()
    out["ema_mid"] = out["close"].ewm(span=s["ema_mid"], adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=int(s.get("ema_slow", 60)), adjust=False).mean()
    base_vol_sma = out["volume"].rolling(s["vol_len"]).mean()
    if same_slot_vol and "ts" in out.columns and pd.api.types.is_numeric_dtype(out["ts"]):
        # A 股 60m 首小时(10:30)成交量天然显著高于午后，按同一交易时段分别求均量消除时段偏斜
        slot_len = max(5, int(s.get("a_share_same_slot_vol_len", 10)))
        ts_dt = pd.to_datetime(out["ts"], unit="ms", utc=True, errors="coerce")
        slot_key = ts_dt.dt.tz_convert(BJ_TZ).dt.strftime("%H:%M")
        slot_sma = out["volume"].groupby(slot_key).transform(
            lambda ser: ser.rolling(slot_len, min_periods=3).mean()
        )
        out["vol_sma"] = slot_sma.fillna(base_vol_sma)
    else:
        out["vol_sma"] = base_vol_sma

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1.0 / s["atr_len"], adjust=False).mean()

    # 修复 RSI：连续上涨 avg_loss == 0 且 avg_gain > 0 时应为 100.0，而非 50.0
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / s["rsi_len"], adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / s["rsi_len"], adjust=False).mean()
    rsi = pd.Series(50.0, index=out.index, dtype=float)
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    loss_zero = (avg_loss == 0) & (avg_gain > 0)
    normal = avg_loss > 0
    rsi[normal] = 100.0 - (100.0 / (1.0 + (avg_gain[normal] / avg_loss[normal])))
    rsi[loss_zero] = 100.0
    rsi[both_zero] = 50.0
    out["rsi"] = rsi

    out["prev_high"] = out["high"].rolling(s["breakout_len"]).max().shift(1)
    out["prev_low"] = out["low"].rolling(s["breakout_len"]).min().shift(1)
    out["low_3"] = out["low"].rolling(3).min()
    out["high_3"] = out["high"].rolling(3).max()
    out["swing_low_5"] = out["low"].rolling(5).min()
    out["swing_high_5"] = out["high"].rolling(5).max()
    return out


def calc_support_resistance(
    df: pd.DataFrame, price: float, atr: float, min_atr_dist: float = 1.0
) -> Tuple[float, float]:
    """多空完全对称的支撑位 / 压力位估算（过滤距现价不足 min_atr_dist*ATR 的近距毛刺极值；无有效极值时对称使用 3.0*ATR 兜底）。"""
    window = df.tail(60)
    highs = window["high"].values
    lows = window["low"].values

    pivot_highs, pivot_lows = [], []
    for i in range(2, len(window) - 2):
        if highs[i] >= max(highs[i - 2 : i + 3]):
            pivot_highs.append(float(highs[i]))
        if lows[i] <= min(lows[i - 2 : i + 3]):
            pivot_lows.append(float(lows[i]))

    min_dist = max(price * 0.003, max(float(min_atr_dist), 0.0) * max(float(atr), 0.0))
    fallback_dist = max(price * 0.01, min_dist)

    resistances = sorted([r for r in pivot_highs if r >= price + min_dist])
    supports = sorted([s for s in pivot_lows if s <= price - min_dist], reverse=True)

    if resistances:
        nearest_res = resistances[0]
    else:
        max60 = float(window["high"].max())
        nearest_res = max60 if max60 >= price + fallback_dist else price + 3.0 * atr

    if supports:
        nearest_sup = supports[0]
    else:
        min60 = float(window["low"].min())
        nearest_sup = min60 if min60 <= price - fallback_dist else max(price - 3.0 * atr, price * 0.5)

    return round(nearest_sup, 6), round(nearest_res, 6)


def check_fishtail(df_closed: pd.DataFrame, side: str, res: float, sup: float, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    """仅使用已收盘 K 线（df_closed = ltf.iloc[:-1]）检测鱼尾滞涨/过热，避免盘中量比失真。"""
    if len(df_closed) < 5:
        return False, ""
    s = cfg["strategy"]
    last = df_closed.iloc[-1]
    prev = df_closed.iloc[-2]
    atr = float(last["atr"])
    if atr <= 0:
        return False, ""

    body = abs(float(last["close"]) - float(last["open"]))
    upper_wick = float(last["high"]) - max(float(last["open"]), float(last["close"]))
    lower_wick = min(float(last["open"]), float(last["close"])) - float(last["low"])
    vol_ratio = float(last["volume"]) / max(float(last["vol_sma"]), 1e-9)

    if side == "long":
        dist_ema = (float(last["close"]) - float(last["ema_fast"])) / atr
        reasons = []
        if float(last["rsi"]) >= s["fishtail_rsi_high"] or dist_ema >= s["fishtail_ema_atr_dist"]:
            reasons.append(f"短线过热(RSI {last['rsi']:.1f} / 偏离EMA10 {dist_ema:.1f}ATR)")
        if upper_wick >= max(body * 1.5, atr * 0.6) and vol_ratio >= 1.4:
            reasons.append(f"高位放量长上影(量比 {vol_ratio:.1f}x)")
        if float(last["high"]) >= res * 0.99 and float(last["close"]) < float(last["open"]) and vol_ratio >= 1.3:
            reasons.append(f"触及压力位 {fmt_price(res)} 放量收阴")
        if float(prev["rsi"]) >= s["fishtail_rsi_high"] and float(last["rsi"]) < float(prev["rsi"]):
            reasons.append("RSI高位钝化拐头")
        if len(reasons) >= 2:
            return True, " + ".join(reasons)
    else:
        dist_ema = (float(last["ema_fast"]) - float(last["close"])) / atr
        reasons = []
        if float(last["rsi"]) <= s["fishtail_rsi_low"] or dist_ema >= s["fishtail_ema_atr_dist"]:
            reasons.append(f"短线超卖(RSI {last['rsi']:.1f} / 偏离EMA10 {dist_ema:.1f}ATR)")
        if lower_wick >= max(body * 1.5, atr * 0.6) and vol_ratio >= 1.4:
            reasons.append(f"低位放量长下影(量比 {vol_ratio:.1f}x)")
        if float(last["low"]) <= sup * 1.01 and float(last["close"]) > float(last["open"]) and vol_ratio >= 1.3:
            reasons.append(f"触及支撑位 {fmt_price(sup)} 放量反抽")
        if float(prev["rsi"]) <= s["fishtail_rsi_low"] and float(last["rsi"]) > float(prev["rsi"]):
            reasons.append("RSI低位拐头")
        if len(reasons) >= 2:
            return True, " + ".join(reasons)

    return False, ""


def split_confirmed_and_live(df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """
    区分“已确认收盘 K 线”和“当前最新价”：
    - OKX 数据自带 confirm 列：仅保留 confirm == 1 的已收盘 K 线；
    - A 股 60m（数值时间戳 ms，代表收盘时刻）：仅保留 ts <= now - 60s 的已收盘 K 线，不盲目丢弃已完成 K 线；
    - A 股日线（YYYY-MM-DD 字符串）：仅在盘中（<15:00）且最后一根为今日未收盘日线时剔除最后一根；
    - 实时价统一取原始数据最后一根的 close。
    """
    live_price = float(df.iloc[-1]["close"])
    if "confirm" in df.columns:
        confirmed = df[df["confirm"] == 1]
        if len(confirmed) >= 25:
            return confirmed.reset_index(drop=True), live_price
    elif "ts" in df.columns and pd.api.types.is_numeric_dtype(df["ts"]):
        now_ms = int(now_bj().timestamp() * 1000)
        confirmed = df[df["ts"] <= now_ms - 60_000]
        if len(confirmed) >= 25:
            return confirmed.reset_index(drop=True), live_price
    elif "ts" in df.columns:
        dt_now = now_bj()
        last_ts = str(df["ts"].iloc[-1])[:10]
        if last_ts == dt_now.strftime("%Y-%m-%d") and dt_now.hour < 15:
            return df.iloc[:-1].reset_index(drop=True), live_price
        return df.reset_index(drop=True), live_price
    return df.iloc[:-1].reset_index(drop=True), live_price


def evaluate_entry_signal(
    df_ltf: pd.DataFrame,
    df_htf: pd.DataFrame,
    allow_short: bool,
    cfg: Dict[str, Any],
    min_stop_pct: float = 0.0,
    same_slot_vol: bool = False,
    max_ema10_atr_dist: Optional[float] = None,
    require_htf_ema_align: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    信号形态用已收盘 K 线 iloc[-2] 确认（不重绘），
    但模拟盘成交价取当前实时价 iloc[-1]["close"]，并做偏离/止损有效性校验。
    """
    if len(df_ltf) < 35 or len(df_htf) < 25:
        return None

    s = cfg["strategy"]
    ltf = compute_indicators(df_ltf, cfg, same_slot_vol=same_slot_vol)
    htf = compute_indicators(df_htf, cfg)

    htf_closed, _ = split_confirmed_and_live(htf)
    ltf_closed, live_price = split_confirmed_and_live(ltf)
    if len(ltf_closed) < 25 or len(htf_closed) < 22:
        return None

    h_cur, h_prev = htf_closed.iloc[-1], htf_closed.iloc[-2]
    htf_bull = float(h_cur["close"]) > float(h_cur["ema_mid"]) and float(h_cur["ema_mid"]) > float(h_prev["ema_mid"])
    htf_bear = float(h_cur["close"]) < float(h_cur["ema_mid"]) and float(h_cur["ema_mid"]) < float(h_prev["ema_mid"])
    if require_htf_ema_align:
        h_e10 = float(h_cur["ema_fast"])
        h_e20 = float(h_cur["ema_mid"])
        h_e60 = float(h_cur["ema_slow"])
        htf_bull = htf_bull and (h_e10 > h_e20 > h_e60)
        htf_bear = htf_bear and (h_e10 < h_e20 < h_e60)

    cur, prev = ltf_closed.iloc[-1], ltf_closed.iloc[-2]
    sig_price = float(cur["close"])
    atr = float(cur["atr"])
    vol_ratio = float(cur["volume"]) / max(float(cur["vol_sma"]), 1e-9)
    rsi = float(cur["rsi"])
    signal_bar_id = str(cur["ts"]) if "ts" in cur and pd.notna(cur["ts"]) else f"idx_{len(ltf_closed)-1}_{sig_price:.4f}"

    if sig_price <= 0 or live_price <= 0 or atr <= 0:
        return None

    # 滑点/追高校验：现价偏离信号收盘价过大则放弃追单
    max_slip = float(s.get("max_entry_slippage_pct", 1.5))
    body = abs(sig_price - float(cur["open"]))
    upper_wick = float(cur["high"]) - max(float(cur["open"]), sig_price)
    lower_wick = min(float(cur["open"]), sig_price) - float(cur["low"])
    min_sr_atr = float(s.get("min_sr_atr_dist", 1.0))
    sup, res = calc_support_resistance(ltf_closed, live_price, atr, min_atr_dist=min_sr_atr)

    if htf_bull:
        long_pullback = (
            float(cur["low_3"]) <= float(cur["ema_mid"]) * 1.005
            and sig_price > float(cur["open"])
            and sig_price > float(cur["ema_mid"])
            and sig_price > float(prev["high"])
            and vol_ratio >= s["pullback_vol_mult"]
            and 50.0 <= rsi <= 72.0
        )
        long_breakout = (
            sig_price > float(cur["prev_high"])
            and sig_price > float(cur["open"])
            and upper_wick <= body * 0.5
            and vol_ratio >= s["breakout_vol_mult"]
            and 55.0 <= rsi <= 72.0
        )
        if long_breakout or long_pullback:
            # 防追高过滤：已收盘信号 K 线偏离 EMA10 超过阈值 ATR 倍数则放弃追高
            if max_ema10_atr_dist is not None:
                dist_ema10_atr = (sig_price - float(cur["ema_fast"])) / atr
                if dist_ema10_atr > float(max_ema10_atr_dist):
                    return None
            # 双向滑点校验：既不追高，也不在假突破反向暴跌时硬接飞刀
            if abs(live_price - sig_price) / sig_price * 100.0 > max_slip:
                return None
            struct_stop = float(cur["swing_low_5"]) - 0.5 * atr
            # 现价已跌破信号结构止损位，说明突破失效，直接放弃
            if live_price <= struct_stop:
                return None
            raw_stop = max(struct_stop, live_price - s["hard_stop_atr_mult"] * atr)
            if raw_stop >= live_price * 0.996:
                raw_stop = live_price - 1.0 * atr
            if min_stop_pct > 0 and (live_price - raw_stop) / live_price * 100.0 < min_stop_pct:
                raw_stop = live_price * (1.0 - min_stop_pct / 100.0)
            if live_price <= raw_stop:
                return None
            stop_pct = (live_price - raw_stop) / live_price * 100.0
            rr = max(res - live_price, 0.0) / max(live_price - raw_stop, 1e-9)
            if rr < s["min_rr_ratio"]:
                return None

            tag = "买点B-放量突破" if long_breakout else "买点A-顺势回踩"
            reason = (
                f"大周期站稳EMA20多头；{'放量突破近20根高点' if long_breakout else '回踩EMA20企稳放量'}"
                f"(量比 {vol_ratio:.1f}x，RSI {rsi:.1f})"
            )
            return {
                "side": "long", "tag": tag, "price": live_price, "stop_price": raw_stop,
                "stop_pct": stop_pct, "atr": atr, "support": sup, "resistance": res,
                "rr": rr, "reason": reason, "signal_bar_id": signal_bar_id,
            }

    if allow_short and htf_bear:
        short_pullback = (
            float(cur["high_3"]) >= float(cur["ema_mid"]) * 0.995
            and sig_price < float(cur["open"])
            and sig_price < float(cur["ema_mid"])
            and sig_price < float(prev["low"])
            and vol_ratio >= s["pullback_vol_mult"]
            and 28.0 <= rsi <= 50.0
        )
        short_breakout = (
            sig_price < float(cur["prev_low"])
            and sig_price < float(cur["open"])
            and lower_wick <= body * 0.5
            and vol_ratio >= s["breakout_vol_mult"]
            and 28.0 <= rsi <= 45.0
        )
        if short_breakout or short_pullback:
            # 对称防追空过滤：已收盘信号 K 线向下偏离 EMA10 超过阈值 ATR 倍数则放弃追空
            if max_ema10_atr_dist is not None:
                dist_ema10_atr = (float(cur["ema_fast"]) - sig_price) / atr
                if dist_ema10_atr > float(max_ema10_atr_dist):
                    return None
            # 双向滑点校验：既不追空，也不在假破位反向暴拉时硬扛空单
            if abs(live_price - sig_price) / sig_price * 100.0 > max_slip:
                return None
            struct_stop = float(cur["swing_high_5"]) + 0.5 * atr
            # 现价已涨破信号结构止损位，说明破位失效，直接放弃
            if live_price >= struct_stop:
                return None
            raw_stop = min(struct_stop, live_price + s["hard_stop_atr_mult"] * atr)
            if raw_stop <= live_price * 1.004:
                raw_stop = live_price + 1.0 * atr
            if min_stop_pct > 0 and (raw_stop - live_price) / live_price * 100.0 < min_stop_pct:
                raw_stop = live_price * (1.0 + min_stop_pct / 100.0)
            if live_price >= raw_stop:
                return None
            stop_pct = (raw_stop - live_price) / live_price * 100.0
            rr = max(live_price - sup, 0.0) / max(raw_stop - live_price, 1e-9)
            if rr < s["min_rr_ratio"]:
                return None

            tag = "空点B-放量破位" if short_breakout else "空点A-反弹受阻"
            reason = (
                f"大周期位于EMA20下方空头；{'放量跌破近20根低点' if short_breakout else '反弹EMA20受阻放量'}"
                f"(量比 {vol_ratio:.1f}x，RSI {rsi:.1f})"
            )
            return {
                "side": "short", "tag": tag, "price": live_price, "stop_price": raw_stop,
                "stop_pct": stop_pct, "atr": atr, "support": sup, "resistance": res,
                "rr": rr, "reason": reason, "signal_bar_id": signal_bar_id,
            }

    return None


# ==================== 时间窗口与大盘共振过滤 ====================
def parse_hhmm(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 100 + int(m)


def is_us_stock_entry_time(cfg: Dict[str, Any], dt_ny: Optional[datetime] = None) -> bool:
    """按美东时间 America/New_York 判断常规盘开仓窗口（默认 09:45–15:30），自动适配冬夏令时、节假日与半日市。"""
    if not cfg["strategy"].get("enable_us_stock_session_filter", True):
        return True
    cur = dt_ny or now_ny()
    if cur.weekday() >= 5 or cur.date().isoformat() in US_HOLIDAYS:
        return False
    win = cfg["strategy"].get("us_stock_entry_window_ny", ["09:45", "15:30"])
    start_hm, end_hm = parse_hhmm(win[0]), parse_hhmm(win[1])
    if cur.date().isoformat() in US_HALF_DAYS:
        end_hm = min(end_hm, 1230)
    hm = cur.hour * 100 + cur.minute
    return start_hm <= hm <= end_hm


def is_htf_bull(df_4h: Optional[pd.DataFrame], cfg: Dict[str, Any]) -> Optional[bool]:
    if df_4h is None or len(df_4h) < 25:
        return None
    htf = compute_indicators(df_4h, cfg)
    htf_closed, _ = split_confirmed_and_live(htf)
    if len(htf_closed) < 22:
        return None
    h_cur, h_prev = htf_closed.iloc[-1], htf_closed.iloc[-2]
    return float(h_cur["close"]) > float(h_cur["ema_mid"]) and float(h_cur["ema_mid"]) > float(h_prev["ema_mid"])


def is_htf_above_ema(df_4h: Optional[pd.DataFrame], cfg: Dict[str, Any]) -> Optional[bool]:
    """判断大盘 4H 收盘是否仍位于 EMA20 上方（站稳或高位横盘均视为偏多，不逆势做空）。"""
    if df_4h is None or len(df_4h) < 25:
        return None
    htf = compute_indicators(df_4h, cfg)
    htf_closed, _ = split_confirmed_and_live(htf)
    if len(htf_closed) < 22:
        return None
    h_cur = htf_closed.iloc[-1]
    return float(h_cur["close"]) >= float(h_cur["ema_mid"])


def get_macro_bull_flags(cfg: Dict[str, Any], us_targets: Optional[List[Tuple[str, str]]] = None) -> Tuple[bool, bool]:
    """返回 (spy_block_short, btc_block_short)；大盘大周期仍在 EMA20 上方或数据不可用时均暂停逆势做空（Fail-Safe）。"""
    if not cfg["strategy"].get("enable_macro_short_filter", True):
        return False, False
    spy_inst = "SPY-USDT-SWAP"
    if us_targets:
        for inst_id, _ in us_targets:
            if extract_okx_base(inst_id) == "SPY":
                spy_inst = inst_id
                break
    crypto_htf_bar = str(cfg["strategy"].get("crypto_htf_bar", "1Dutc"))
    spy_4h = fetch_okx_candles(spy_inst, bar="4H", limit=60)
    btc_htf = fetch_okx_candles("BTC-USDT-SWAP", bar=crypto_htf_bar, limit=100)
    spy_above = is_htf_above_ema(spy_4h, cfg)
    btc_above = is_htf_above_ema(btc_htf, cfg)
    if spy_above is None:
        print(f"[大盘共振告警] 无法拉取 {spy_inst} 4H 数据，安全起见本轮暂停美股做空（Fail-Safe）")
    if btc_above is None:
        print(f"[大盘共振告警] 无法拉取 BTC-USDT-SWAP {crypto_htf_bar} 数据，安全起见本轮暂停币圈做空（Fail-Safe）")
    spy_block = True if spy_above is None else spy_above
    btc_block = True if btc_above is None else btc_above
    print(f"[大盘共振过滤] SPY({spy_inst})禁空={spy_block}(4H站上EMA20={spy_above}) | BTC禁空={btc_block}({crypto_htf_bar}站上EMA20={btc_above})")
    return spy_block, btc_block


# ==================== OKX 公开数据获取 ====================
def extract_okx_base(inst_id: str) -> str:
    """兼容 NVDA-USDT-SWAP、ANTUSD-UM-XPERP、ptSNDK-XP-PERP 等 OKX 命名，不误伤 PYUSD/PTB 等币种。"""
    raw_head = inst_id.split("-")[0]
    if raw_head.startswith("pt") and len(raw_head) > 2:
        raw_head = raw_head[2:]
    head = raw_head.upper()
    if head.endswith("XPERP") and len(head) > 5:
        head = head[:-5]
    if ("XPERP" in inst_id.upper() or "-UM-" in inst_id.upper()) and head.endswith("USD") and len(head) > 3:
        head = head[:-3]
    return head


def okx_get(path: str, params: Optional[Dict[str, Any]] = None) -> Optional[List[Any]]:
    for domain in OKX_DOMAINS:
        try:
            r = requests.get(f"{domain}{path}", params=params, timeout=10)
            if r.status_code == 200:
                j = r.json()
                if j.get("code") == "0":
                    return j.get("data", [])
        except Exception:
            continue
    return None


def _okx_bar_max_age_ms(bar: str) -> int:
    """按 K 线周期动态返回行情新鲜度阈值（ms），防止 2H / 1D / 1Dutc 正常 K 线被误判为过期跳过。"""
    norm = str(bar or "1H").strip()
    if norm == "1H":
        return 3 * 3600 * 1000
    if norm == "2H":
        return 6 * 3600 * 1000
    if norm == "4H":
        return 12 * 3600 * 1000
    if norm in ("1D", "1Dutc"):
        return 48 * 3600 * 1000
    return 12 * 3600 * 1000


def fetch_okx_candles(inst_id: str, bar: str = "1H", limit: int = 100) -> Optional[pd.DataFrame]:
    req_limit = max(int(limit), 100) if str(bar).strip() in ("1D", "1Dutc") else int(limit)
    data = okx_get("/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": str(req_limit)})
    if not data or len(data) < 30:
        return None
    rows = [
        {
            "ts": int(item[0]),
            "open": float(item[1]),
            "high": float(item[2]),
            "low": float(item[3]),
            "close": float(item[4]),
            "volume": float(item[5]),
            "confirm": int(item[8]) if len(item) > 8 else 1,
        }
        for item in reversed(data)
    ]
    df = pd.DataFrame(rows)
    # 行情新鲜度校验：按周期动态放宽上限（1H->3h, 2H->6h, 4H->12h, 1D/1Dutc->48h）
    max_age_ms = _okx_bar_max_age_ms(bar)
    now_ms = int(time.time() * 1000)
    if now_ms - int(df["ts"].iloc[-1]) > max_age_ms:
        print(f"[OKX Stale Skip] {inst_id} ({bar}) 最新 K 线已过期，跳过")
        return None
    return df


def discover_okx_targets(cfg: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    tickers = okx_get("/api/v5/market/tickers", {"instType": "SWAP"})
    if not tickers:
        print("[OKX] 无法拉取全市场 SWAP tickers")
        return [], []

    core_us = set(cfg["core_watchlist"]["okx_us_stock"])
    us_prefixes = (
        (set(cfg["hot_scan"]["okx_us_stock_known_prefixes"]) | core_us)
        if cfg["hot_scan"].get("okx_us_stock_full_scan", True)
        else core_us
    )
    core_crypto = set(cfg["core_watchlist"]["okx_crypto"])
    us_list: List[Tuple[str, str]] = []
    crypto_pool = []

    for t in tickers:
        inst_id = t.get("instId", "")
        if not (inst_id.endswith("-USDT-SWAP") or "XPERP" in inst_id or "PERP" in inst_id):
            continue
        base = extract_okx_base(inst_id)
        last = float(t.get("last") or 0)
        open24 = float(t.get("open24h") or last or 1)
        vol_quote = float(t.get("volCcy24h") or 0) * last
        chg_pct = (last - open24) / open24 * 100.0 if open24 > 0 else 0.0

        if base in us_prefixes:
            tag = "核心美股" if base in core_us else "OKX美股全扫"
            us_list.append((inst_id, tag))
        elif inst_id.endswith("-USDT-SWAP"):
            crypto_pool.append((inst_id, base, vol_quote, abs(chg_pct)))

    crypto_pool.sort(key=lambda x: x[2], reverse=True)
    top_vol = crypto_pool[: cfg["hot_scan"]["okx_crypto_vol_rank_limit"]]
    top_movers = sorted(top_vol, key=lambda x: x[3], reverse=True)[: cfg["hot_scan"]["okx_crypto_top_movers"]]

    crypto_map: Dict[str, str] = {}
    for inst_id, base, _, _ in crypto_pool:
        if base in core_crypto:
            crypto_map[inst_id] = "核心币种"
    for inst_id, base, _, _ in top_movers:
        if inst_id not in crypto_map:
            crypto_map[inst_id] = "全市场热点币"

    return us_list, list(crypto_map.items())


# ==================== A股公开数据获取 ====================
# 严格 T+0 品种白名单前缀/代码（跨境 QDII 513xxx/520xxx、现货黄金商品 ETF 518xxx/159934/159937 等），
# 明确排除“黄金股ETF”等投资股票的 T+1 行业 ETF，避免误判交易规则。
T0_ETF_PREFIXES = ("513", "518", "520")
T0_ETF_EXACT_CODES = {
    "159934", "159937", "159941", "159605", "159607", "159632", "159659", "159509", "159501", "159513",
}


def is_a_share_t0_etf(code: str, name: str = "") -> bool:
    if "黄金股" in name:
        return False
    return code in T0_ETF_EXACT_CODES or code.startswith(T0_ETF_PREFIXES)


def run_with_timeout(fn, *args, timeout: int = 20, **kwargs):
    """使用守护线程（daemon=True）执行耗时网络请求：超时立即抛出且进程退出时绝不死等挂起线程。"""
    result: List[Any] = []
    err: List[BaseException] = []

    def _worker() -> None:
        try:
            result.append(fn(*args, **kwargs))
        except BaseException as exc:
            err.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        raise TimeoutError(f"{getattr(fn, '__name__', 'call')} timed out after {timeout}s")
    if err:
        raise err[0]
    return result[0] if result else None


def is_a_share_trading_time() -> bool:
    """A 股连续竞价盯盘窗口（持仓管理）。"""
    if os.environ.get("FORCE_ASHARE", "false").lower() == "true":
        return True
    dt = now_bj()
    if dt.weekday() >= 5 or dt.date().isoformat() in CN_HOLIDAYS:
        return False
    hm = dt.hour * 100 + dt.minute
    return (930 <= hm <= 1130) or (1300 <= hm <= 1500)


def is_a_share_entry_time() -> bool:
    """A 股新开仓窗口：避开开盘前 5 分钟与收盘前 5 分钟（09:35–11:25，13:05–14:55）。"""
    if os.environ.get("FORCE_ASHARE", "false").lower() == "true":
        return True
    dt = now_bj()
    if dt.weekday() >= 5 or dt.date().isoformat() in CN_HOLIDAYS:
        return False
    hm = dt.hour * 100 + dt.minute
    return (935 <= hm <= 1125) or (1305 <= hm <= 1455)


A_SHARE_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}


def a_share_prefix(code: str) -> str:
    """将 6 位 A 股/ETF 代码转为腾讯/新浪带交易所前缀格式（sh/sz/bj）。"""
    c = re.sub(r"\D", "", str(code)).zfill(6)
    if c.startswith(("5", "6", "9")) and not c.startswith("92"):
        return f"sh{c}"
    if c.startswith(("4", "8", "92")):
        return f"bj{c}"
    return f"sz{c}"


def _parse_a_share_ts_ms(ts_series: pd.Series) -> pd.Series:
    """兼容 YYYYMMDDHHMM（腾讯）与 YYYY-MM-DD HH:MM:SS（新浪/东财），转为东八区毫秒时间戳。"""
    def _norm(val: Any) -> str:
        s = str(val).strip()
        if len(s) == 12 and s.isdigit():
            return f"{s[0:4]}-{s[4:6]}-{s[6:8]} {s[8:10]}:{s[10:12]}:00"
        return s

    cleaned = ts_series.map(_norm)
    ts_parsed = pd.to_datetime(cleaned, errors="coerce")
    ts_localized = ts_parsed.dt.tz_localize(BJ_TZ, nonexistent="shift_forward", ambiguous="NaT")
    return ts_localized.map(lambda x: int(x.timestamp() * 1000) if pd.notna(x) else np.nan)


def _fetch_a_share_tencent(code: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """主数据源：腾讯财经零鉴权 JSON 接口（GitHub Actions 海外节点稳定不封 IP）。"""
    sym = a_share_prefix(code)
    # 1) 前复权日线（字段顺序：[日期, 开盘, 收盘, 最高, 最低, 成交量]）
    d_rows = []
    for host in ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn"):
        try:
            d_url = f"{host}/appstock/app/fqkline/get?param={sym},day,,,140,qfq"
            r_d = requests.get(d_url, headers=A_SHARE_HTTP_HEADERS, timeout=12)
            r_d.raise_for_status()
            j_d = r_d.json()
            node_d = (j_d.get("data") or {}).get(sym) or {}
            d_rows = node_d.get("qfqday") or node_d.get("day") or []
            if len(d_rows) >= 35:
                break
        except Exception:
            continue
    if len(d_rows) < 35:
        return None, None

    df_daily = pd.DataFrame(
        [
            {
                "ts": str(row[0])[:10],
                "open": float(row[1]),
                "close": float(row[2]),
                "high": float(row[3]),
                "low": float(row[4]),
                "volume": float(row[5]),
            }
            for row in d_rows
            if len(row) >= 6
        ]
    ).dropna().reset_index(drop=True)

    # 2) 60 分钟 K 线（字段顺序：[YYYYMMDDHHMM, 开盘, 收盘, 最高, 最低, 成交量]）
    m_rows = []
    for host in ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn"):
        try:
            m_url = f"{host}/appstock/app/kline/mkline?param={sym},m60,,120"
            r_m = requests.get(m_url, headers=A_SHARE_HTTP_HEADERS, timeout=12)
            r_m.raise_for_status()
            j_m = r_m.json()
            node_m = (j_m.get("data") or {}).get(sym) or {}
            m_rows = node_m.get("m60") or []
            if len(m_rows) >= 35:
                break
        except Exception:
            continue

    if len(m_rows) < 35:
        return None, None

    raw_m = pd.DataFrame(
        [
            {
                "ts_str": str(row[0]),
                "open": float(row[1]),
                "close": float(row[2]),
                "high": float(row[3]),
                "low": float(row[4]),
                "volume": float(row[5]),
            }
            for row in m_rows
            if len(row) >= 6
        ]
    )
    raw_m["ts"] = _parse_a_share_ts_ms(raw_m["ts_str"])
    df_60m = raw_m[["ts", "ts_str", "open", "high", "low", "close", "volume"]].tail(120).dropna().reset_index(drop=True)
    if len(df_daily) < 35 or len(df_60m) < 35:
        return None, None
    return df_daily, df_60m


def _fetch_a_share_sina(code: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """备用数据源 #1：新浪财经公开 JSON K 线接口（日线 scale=240 + 60m scale=60）。"""
    sym = a_share_prefix(code)
    base_url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    r_d = requests.get(base_url, params={"symbol": sym, "scale": "240", "ma": "no", "datalen": "140"}, headers=A_SHARE_HTTP_HEADERS, timeout=12)
    r_d.raise_for_status()
    d_json = r_d.json()
    if not isinstance(d_json, list) or len(d_json) < 35:
        return None, None

    r_m = requests.get(base_url, params={"symbol": sym, "scale": "60", "ma": "no", "datalen": "120"}, headers=A_SHARE_HTTP_HEADERS, timeout=12)
    r_m.raise_for_status()
    m_json = r_m.json()
    if not isinstance(m_json, list) or len(m_json) < 35:
        return None, None

    df_daily = pd.DataFrame(
        [
            {
                "ts": str(item["day"])[:10],
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item["volume"]),
            }
            for item in d_json
        ]
    ).dropna().reset_index(drop=True)

    raw_m = pd.DataFrame(
        [
            {
                "ts_str": str(item["day"]),
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item["volume"]),
            }
            for item in m_json
        ]
    )
    raw_m["ts"] = _parse_a_share_ts_ms(raw_m["ts_str"])
    df_60m = raw_m[["ts", "ts_str", "open", "high", "low", "close", "volume"]].tail(120).dropna().reset_index(drop=True)
    if len(df_daily) < 35 or len(df_60m) < 35:
        return None, None
    return df_daily, df_60m


def _fetch_a_share_eastmoney(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """备用数据源 #2：东方财富（兼容 akshare >= 1.20.46 的 stock_zh_a_hist_em 更名）。"""
    import akshare as ak
    start_date = (now_bj() - timedelta(days=140)).strftime("%Y%m%d")
    end_date = now_bj().strftime("%Y%m%d")

    if asset_type == "etf":
        d_raw = run_with_timeout(ak.fund_etf_hist_em, symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq", timeout=15)
        m_raw = run_with_timeout(ak.fund_etf_hist_min_em, symbol=code, period="60", adjust="qfq", timeout=15)
    else:
        hist_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist")
        d_raw = run_with_timeout(hist_fn, symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq", timeout=15)
        m_raw = run_with_timeout(ak.stock_zh_a_hist_min_em, symbol=code, period="60", adjust="qfq", timeout=15)

    if d_raw is None or len(d_raw) < 35 or m_raw is None or len(m_raw) < 35:
        return None, None

    df_daily = pd.DataFrame({
        "ts": d_raw["日期"].astype(str).str[:10],
        "open": pd.to_numeric(d_raw["开盘"]), "high": pd.to_numeric(d_raw["最高"]),
        "low": pd.to_numeric(d_raw["最低"]), "close": pd.to_numeric(d_raw["收盘"]),
        "volume": pd.to_numeric(d_raw["成交量"]),
    }).dropna().reset_index(drop=True)

    df_60m = pd.DataFrame({
        "ts": _parse_a_share_ts_ms(m_raw["时间"]),
        "ts_str": m_raw["时间"].astype(str),
        "open": pd.to_numeric(m_raw["开盘"]), "high": pd.to_numeric(m_raw["最高"]),
        "low": pd.to_numeric(m_raw["最低"]), "close": pd.to_numeric(m_raw["收盘"]),
        "volume": pd.to_numeric(m_raw["成交量"]),
    }).tail(120).dropna().reset_index(drop=True)

    if len(df_daily) < 35 or len(df_60m) < 35:
        return None, None
    return df_daily, df_60m


def _filter_hot_etfs(etf_df: pd.DataFrame, cfg: Dict[str, Any], targets: Dict[str, Dict[str, str]]) -> int:
    """从全市场 ETF 行情表筛选热点 ETF 并合并进 targets，返回新增数量。"""
    if etf_df is None or etf_df.empty:
        return 0
    df = etf_df.copy()
    if "成交额" not in df.columns or "代码" not in df.columns or "名称" not in df.columns:
        return 0
    df["成交额"] = pd.to_numeric(df["成交额"], errors="coerce").fillna(0)
    if "涨跌幅" in df.columns:
        df["涨跌幅"] = pd.to_numeric(df["涨跌幅"].astype(str).str.replace("%", "", regex=False), errors="coerce").fillna(0)
    elif "最新价" in df.columns and "昨收" in df.columns:
        last_p = pd.to_numeric(df["最新价"], errors="coerce")
        prev_c = pd.to_numeric(df["昨收"], errors="coerce")
        df["涨跌幅"] = ((last_p - prev_c) / prev_c * 100.0).fillna(0)
    else:
        return 0

    min_turn = cfg["hot_scan"]["a_share_etf_min_turnover_cny"]
    hot = df[
        (df["成交额"] >= min_turn)
        & (df["涨跌幅"] >= 1.2)
        & (~df["名称"].astype(str).str.contains("债|货币|添益|日利|银华日|国债", na=False))
    ].sort_values(by="涨跌幅", ascending=False).head(cfg["hot_scan"]["a_share_etf_top_n"])

    added = 0
    for _, row in hot.iterrows():
        code = re.sub(r"\D", "", str(row["代码"])).zfill(6)
        if len(code) == 6 and code not in targets:
            targets[code] = {
                "code": code, "name": str(row["名称"]), "asset_type": "etf",
                "source_tag": f"全市场热点ETF(今日+{row['涨跌幅']:.1f}%)",
            }
            added += 1
    return added


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(str(val).replace("%", "").strip())
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _fetch_hs300_spot_sina(limit: int = 100) -> List[Dict[str, Any]]:
    """拉取新浪财经沪深 300 成分股实时行情（按成交额降序，海外节点稳定且含总市值与 PE）。"""
    url = (
        "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"Market_Center.getHQNodeData?page=1&num={int(limit)}&sort=amount&asc=0&node=hs300&_s_r_a=page"
    )
    resp = requests.get(url, headers=A_SHARE_HTTP_HEADERS, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


def _filter_hot_stocks(
    rows: List[Dict[str, Any]], cfg: Dict[str, Any], targets: Dict[str, Dict[str, str]]
) -> int:
    """
    从沪深 300 成分股行情中筛选高流动性优质活跃个股，坚决排除垃圾股与追高陷阱：
    - 仅保留沪深主板/创业板/科创板 6 位个股（排除北交所、ST/*ST/退市）；
    - 总市值 >= a_share_stock_min_mktcap_yi（默认 300 亿，新浪 mktcap 单位为万元）；
    - 成交额 >= a_share_stock_min_turnover_cny（默认 1 亿）；
    - 盈利底线：默认要求 PE > 0（剔除亏损股），不设 PE 上限以保留高成长科技龙头（可在 config 中选配上限）；
    - 当日涨幅位于 [min_chg_pct, max_chg_pct]（默认 0.5% ~ 6.0%，防 T+1 追涨停站岗）；
    - 按成交额降序取 top_n 只，合并进 targets（不覆盖已有核心自选）。
    """
    hot_cfg = cfg.get("hot_scan", {})
    top_n = int(hot_cfg.get("a_share_stock_top_n", 8))
    if not rows or top_n <= 0:
        return 0

    min_mktcap_yi = float(hot_cfg.get("a_share_stock_min_mktcap_yi", 300.0))
    min_turn = float(hot_cfg.get("a_share_stock_min_turnover_cny", 100000000))
    min_chg = float(hot_cfg.get("a_share_stock_min_chg_pct", 0.5))
    max_chg = float(hot_cfg.get("a_share_stock_max_chg_pct", 6.0))
    require_pos_pe = bool(hot_cfg.get("a_share_stock_require_positive_pe", True))
    max_pe_raw = hot_cfg.get("a_share_stock_max_pe", None)
    max_pe = float(max_pe_raw) if max_pe_raw is not None else None

    candidates: List[Tuple[float, str, str, float, float]] = []
    seen_codes: Set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        code = re.sub(r"\D", "", str(row.get("code") or row.get("symbol") or "")).zfill(6)
        if len(code) != 6 or code in seen_codes or code in targets:
            continue
        if not code.startswith(("0", "3", "6")) or code.startswith(("4", "8", "92")):
            continue
        name = str(row.get("name") or "").strip()
        if not name or re.search(r"st|退|pt", name, re.IGNORECASE):
            continue

        trade = _safe_float(row.get("trade"), 0.0)
        amount = _safe_float(row.get("amount"), 0.0)
        mktcap_yi = _safe_float(row.get("mktcap"), 0.0) / 10000.0
        per = _safe_float(row.get("per"), 0.0)
        chg = _safe_float(row.get("changepercent"), -999.0)

        if trade <= 0 or amount < min_turn or mktcap_yi < min_mktcap_yi:
            continue
        if require_pos_pe and per <= 0:
            continue
        if max_pe is not None and per > max_pe:
            continue
        if not (min_chg <= chg <= max_chg):
            continue

        seen_codes.add(code)
        candidates.append((amount, code, name, mktcap_yi, chg))

    candidates.sort(key=lambda x: x[0], reverse=True)
    added = 0
    for _, code, name, mktcap_yi, chg in candidates[:top_n]:
        targets[code] = {
            "code": code,
            "name": name,
            "asset_type": "stock",
            "source_tag": f"沪深300活跃龙头(市值{mktcap_yi:.0f}亿/今日{chg:+.1f}%)",
        }
        added += 1
    return added


def discover_a_share_targets(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    targets: Dict[str, Dict[str, str]] = {}
    for item in cfg["core_watchlist"]["a_share"]:
        targets[item["code"]] = {
            "code": item["code"], "name": item["name"],
            "asset_type": item["asset_type"], "source_tag": "核心自选",
        }

    # 1) 沪深 300 活跃优质龙头股扫描（新浪财经，排雷：市值/盈利/非ST/防追高）
    if int(cfg.get("hot_scan", {}).get("a_share_stock_top_n", 8)) > 0:
        try:
            hs300_rows = _fetch_hs300_spot_sina(limit=100)
            added_stocks = _filter_hot_stocks(hs300_rows, cfg, targets)
            print(f"[A股沪深300龙头扫描] 新浪财经成功，新增优质活跃个股 {added_stocks} 只")
        except Exception as exc:
            print(f"[A-Share HS300 Scan Sina Warning] {exc}")

    # 2) 主源：新浪财经全市场 ETF（GitHub Actions 海外节点稳定）；备用：东方财富
    scan_ok = False
    try:
        import akshare as ak
        etf_df = run_with_timeout(ak.fund_etf_category_sina, symbol="ETF基金", timeout=20)
        if etf_df is not None and not etf_df.empty:
            added = _filter_hot_etfs(etf_df, cfg, targets)
            print(f"[A股热点ETF扫描] 新浪财经成功，新增热点 ETF {added} 只")
            scan_ok = True
    except Exception as exc:
        print(f"[A-Share ETF Scan Sina Warning] {exc}")

    if not scan_ok:
        try:
            import akshare as ak
            etf_df = run_with_timeout(ak.fund_etf_spot_em, timeout=15)
            if etf_df is not None and not etf_df.empty:
                added = _filter_hot_etfs(etf_df, cfg, targets)
                print(f"[A股热点ETF扫描] 东方财富备用源成功，新增热点 ETF {added} 只")
        except Exception as exc:
            print(f"[A-Share ETF Scan EM Warning] {exc}")

    return list(targets.values())


def fetch_a_share_klines(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    多源容灾拉取 A 股日线 + 60m K 线（优先级：腾讯财经 -> 新浪财经 -> 东方财富）：
    - 若 60m 失败，直接返回 (None, None)，绝不静默回退日线污染 ATR 与入场价；
    - 校验最新日线日期距今 <= 5 个自然日（除非 FORCE_ASHARE=true），防止停牌股误扫。
    """
    df_daily, df_60m = None, None
    errors: List[str] = []

    for src_name, fetcher in (
        ("腾讯", lambda: _fetch_a_share_tencent(code)),
        ("新浪", lambda: _fetch_a_share_sina(code)),
        ("东财", lambda: _fetch_a_share_eastmoney(code, asset_type)),
    ):
        try:
            d, m = fetcher()
            if d is not None and m is not None and len(d) >= 35 and len(m) >= 35:
                df_daily, df_60m = d, m
                break
            errors.append(f"{src_name}:数据不足")
        except Exception as exc:
            errors.append(f"{src_name}:{exc}")

    if df_daily is None or df_60m is None:
        print(f"[A-Share Kline Warning] {code} 三源均失败: {' | '.join(errors)}")
        return None, None

    # 停牌/过期校验（法定节假日已由 CN_HOLIDAYS 拦截，此处允许盘中接口未含当日未收盘日线的情况，最多容忍 5 个自然日）
    latest_date = str(df_daily["ts"].iloc[-1])[:10]
    try:
        gap_days = (now_bj().date() - datetime.strptime(latest_date, "%Y-%m-%d").date()).days
    except Exception:
        gap_days = 0
    if os.environ.get("FORCE_ASHARE", "false").lower() != "true" and gap_days > 5:
        print(f"[A-Share Stale/Halted Skip] {code} 最新日线为 {latest_date}（距今 {gap_days} 天），疑似停牌，跳过")
        return None, None

    return df_daily, df_60m


# ==================== 模拟盘账本与仓位计算 ====================
def normalize_portfolio(pf: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """兼容旧版 paper_portfolio.json，自动补全缺失字段防止 KeyError。"""
    pf.setdefault("signal_history", {})
    pf.setdefault("last_weekly_report_week", "")
    pf.setdefault("pending_trades", [])
    for acc_key in ("a_share", "okx"):
        init_cap = cfg["accounts"][acc_key]["initial_capital"]
        acc = pf.setdefault(acc_key, {"initial_capital": init_cap, "cash": init_cap, "realized_pnl": 0.0, "positions": {}})
        acc.setdefault("positions", {})
        for sym, pos in acc["positions"].items():
            ep = float(pos.get("entry_price", 0.0))
            sp = float(pos.get("init_stop", ep * 0.97))
            pos.setdefault("last_price", ep)
            pos.setdefault("extreme_price", float(pos.get("last_price", ep)))
            pos.setdefault("adverse_price", min(ep, float(pos.get("last_price", ep))) if pos.get("side") == "long" else max(ep, float(pos.get("last_price", ep))))
            pos.setdefault("trail_stop", sp)
            pos.setdefault("init_risk", abs(ep - sp))
            pos.setdefault("be_moved", False)
            pos.setdefault("partial_tp_done", False)
            pos.setdefault("step_lock_level", 0)
            pos.setdefault("last_checked_ts", 0)
            pos.setdefault("leverage", 1.0)
            pos.setdefault("entry_rr", "")
            pos.setdefault("asset_type", ("etf" if sym.startswith(("5", "1")) else "stock") if acc_key == "a_share" else "perp")
    return pf


def init_or_load_portfolio(cfg: Dict[str, Any]) -> Dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if PORTFOLIO_PATH.exists() and PORTFOLIO_PATH.stat().st_size > 0:
        with open(PORTFOLIO_PATH, "r", encoding="utf-8") as f:
            pf = json.load(f)
        return normalize_portfolio(pf, cfg)
    return {
        "created_at": now_bj().isoformat(),
        "updated_at": now_bj().isoformat(),
        "last_weekly_report_week": "",
        "pending_trades": [],
        "signal_history": {},
        "a_share": {
            "initial_capital": cfg["accounts"]["a_share"]["initial_capital"],
            "cash": cfg["accounts"]["a_share"]["initial_capital"],
            "realized_pnl": 0.0,
            "positions": {},
        },
        "okx": {
            "initial_capital": cfg["accounts"]["okx"]["initial_capital"],
            "cash": cfg["accounts"]["okx"]["initial_capital"],
            "realized_pnl": 0.0,
            "positions": {},
        },
    }


def save_portfolio(portfolio: Dict[str, Any]) -> None:
    """原子写入账本：先写临时文件再 os.replace，避免中途被杀导致 JSON 损坏。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    portfolio["updated_at"] = now_bj().isoformat()
    tmp_path = PORTFOLIO_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(portfolio, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, PORTFOLIO_PATH)


def append_trade_history(row: Dict[str, Any]) -> None:
    """幂等写入平仓历史：支持 trade_id 去重与空文件补表头。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    trade_id = row.get("trade_id") or f"{row.get('symbol')}|{row.get('entry_time')}|{row.get('close_time')}"
    row["trade_id"] = trade_id

    fieldnames = [
        "trade_id", "close_time", "market", "symbol", "name", "side", "entry_tag",
        "entry_time", "entry_price", "exit_price", "leverage", "notional",
        "margin_used", "hold_hours", "exit_category", "exit_reason",
        "gross_pnl", "fee", "net_pnl", "return_on_margin_pct", "entry_rr",
    ]
    file_has_content = TRADES_CSV_PATH.exists() and TRADES_CSV_PATH.stat().st_size > 0
    if file_has_content:
        with open(TRADES_CSV_PATH, "r", encoding="utf-8-sig") as f:
            existing_lines = f.read().splitlines()
        if existing_lines:
            existing_header = existing_lines[0].strip().split(",")
            sig_key = f"{row.get('symbol')},{row.get('name')},{row.get('side')},{row.get('entry_tag')},{row.get('entry_time')}"
            for ln in existing_lines[1:]:
                if trade_id in ln or (row.get("close_time", "") in ln and sig_key in ln):
                    return
            fieldnames = existing_header
    enc = "utf-8" if file_has_content else "utf-8-sig"
    with open(TRADES_CSV_PATH, "a", encoding=enc, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_has_content:
            writer.writeheader()
        writer.writerow(row)


def flush_pending_trades(portfolio: Dict[str, Any]) -> None:
    """将尚未落盘到 CSV 的待写平仓记录幂等刷入 trades_history.csv，防止中途崩溃丢单。"""
    pending = portfolio.get("pending_trades", [])
    if not pending:
        return
    remaining = []
    for row in pending:
        try:
            append_trade_history(row)
        except Exception as exc:
            print(f"[CSV Outbox Warning] 写入失败，留待下次重试: {exc}")
            remaining.append(row)
    if len(remaining) != len(pending):
        portfolio["pending_trades"] = remaining
        save_portfolio(portfolio)


def calc_account_equity(acc_state: Dict[str, Any]) -> float:
    eq = float(acc_state["cash"])
    for p in acc_state["positions"].values():
        eq += float(p["margin_used"]) + float(p.get("unrealized_pnl", 0.0))
    return eq


def size_a_share_position(portfolio: Dict[str, Any], stop_pct: float, cfg: Dict[str, Any]) -> Optional[Dict[str, float]]:
    acc_cfg = cfg["accounts"]["a_share"]
    acc = portfolio["a_share"]
    if len(acc["positions"]) >= acc_cfg["max_positions"]:
        return None
    equity = calc_account_equity(acc)
    risk_money = equity * (acc_cfg["risk_per_trade_pct"] / 100.0)
    raw_notional = risk_money / max(stop_pct / 100.0, 0.005)
    max_single = equity * (acc_cfg["max_single_weight_pct"] / 100.0)
    notional = min(raw_notional, max_single, acc["cash"] * 0.98)
    if notional < 3000:
        return None
    return {
        "equity": equity, "notional": round(notional, 2), "margin_used": round(notional, 2),
        "weight_pct": round(notional / equity * 100.0, 1), "leverage": 1.0,
        "risk_money": round(notional * stop_pct / 100.0, 2),
    }


def size_okx_position(portfolio: Dict[str, Any], market: str, stop_pct: float, cfg: Dict[str, Any]) -> Optional[Dict[str, float]]:
    acc_cfg = cfg["accounts"]["okx"]
    acc = portfolio["okx"]
    mkt_count = sum(1 for p in acc["positions"].values() if p["market"] == market)
    limit = acc_cfg["max_positions_us_stock"] if market == "okx_us_stock" else acc_cfg["max_positions_crypto"]
    if mkt_count >= limit:
        return None

    equity = calc_account_equity(acc)
    used_margin = sum(float(p["margin_used"]) for p in acc["positions"].values())
    max_total_margin = equity * (acc_cfg["max_total_margin_pct"] / 100.0)
    avail_margin = min(acc["cash"] * 0.98, max(0.0, max_total_margin - used_margin))
    if avail_margin < 50:
        return None

    risk_money = equity * (acc_cfg["risk_per_trade_pct"] / 100.0)
    target_notional = risk_money / max(stop_pct / 100.0, 0.005)
    safe_lev = max(1, min(int(acc_cfg["max_leverage"]), int(math.floor(18.0 / max(stop_pct, 0.5)))))
    required_margin = target_notional / safe_lev

    max_single_margin = equity * (acc_cfg.get("max_single_margin_pct", 20.0) / 100.0)
    capped_margin = min(required_margin, max_single_margin, avail_margin)
    if capped_margin < 50:
        return None
    final_notional = capped_margin * safe_lev

    return {
        "equity": equity, "notional": round(final_notional, 2), "margin_used": round(capped_margin, 2),
        "notional_pct": round(final_notional / equity * 100.0, 1), "margin_pct": round(capped_margin / equity * 100.0, 1),
        "leverage": float(safe_lev), "risk_money": round(final_notional * stop_pct / 100.0, 2),
    }


def _calc_trade_pnl_and_fee(
    acc_key: str,
    symbol: str,
    pos: Dict[str, Any],
    notional: float,
    margin_used: float,
    pnl_ratio: float,
    cfg: Dict[str, Any],
) -> Tuple[float, float, float, float, str]:
    """统一计算单笔（全仓或分批）结算毛盈亏、税费、净盈亏、保证金收益率与币种单位。"""
    gross_pnl = notional * pnl_ratio
    if acc_key == "a_share":
        is_etf = pos.get("asset_type") == "etf" or symbol.startswith(("5", "1"))
        sell_rate = cfg["accounts"]["a_share"]["sell_fee_rate_etf"] if is_etf else cfg["accounts"]["a_share"]["sell_fee_rate_stock"]
        fee = notional * cfg["accounts"]["a_share"]["buy_fee_rate"] + max(notional + gross_pnl, 0.0) * sell_rate
        unit = "元"
        net_pnl = round(max(gross_pnl - fee, -margin_used), 2)
    else:
        fee = notional * cfg["accounts"]["okx"]["fee_rate"] * 2.0
        unit = "USDT"
        # 逐仓最大亏损封底为 -margin_used，绝不倒扣可用现金
        net_pnl = round(max(gross_pnl - fee, -margin_used), 2)
    ret_margin_pct = round(net_pnl / max(margin_used, 1e-9) * 100.0, 2)
    return gross_pnl, fee, net_pnl, ret_margin_pct, unit


def manage_open_position(
    portfolio: Dict[str, Any],
    acc_key: str,
    symbol: str,
    df_ltf: pd.DataFrame,
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> None:
    acc = portfolio[acc_key]
    pos = acc["positions"].get(symbol)
    if not pos or len(df_ltf) < 25:
        return

    ltf = compute_indicators(df_ltf, cfg, same_slot_vol=(acc_key == "a_share"))
    closed_df, price = split_confirmed_and_live(ltf)
    if len(closed_df) < 20:
        return
    atr = float(closed_df.iloc[-1]["atr"])
    side, entry_price = pos["side"], float(pos["entry_price"])
    init_risk, notional, margin_used = float(pos["init_risk"]), float(pos["notional"]), float(pos["margin_used"])

    pnl_ratio = (price - entry_price) / entry_price if side == "long" else (entry_price - price) / entry_price
    pos["unrealized_pnl"] = round(max(notional * pnl_ratio, -margin_used), 2)
    pos["last_price"] = price
    prev_adv = float(pos.get("adverse_price", entry_price))
    pos["adverse_price"] = min(prev_adv, price) if side == "long" else max(prev_adv, price)

    entry_dt = datetime.fromisoformat(pos["entry_time"])
    now_dt = now_bj()
    hours_held = (now_dt - entry_dt).total_seconds() / 3600.0

    # A 股 T+1 提前拦截（跨境/黄金等 T+0 ETF 放行）：买入当日只更新浮盈与极值，不发保本提示也不平仓
    is_t0_etf = (acc_key == "a_share") and is_a_share_t0_etf(symbol, str(pos.get("name", "")))
    if acc_key == "a_share" and (not is_t0_etf) and entry_dt.date() == now_dt.date():
        if side == "long":
            pos["extreme_price"] = max(float(pos["extreme_price"]), price)
        else:
            pos["extreme_price"] = min(float(pos["extreme_price"]), price)
        return

    # 1) 先用“上一轮旧止损价”检查上次扫描后新增的已收盘 K 线是否盘中击穿止损
    #    （避免把刚上移的新保本/吊灯止损回溯套用到早期历史 K 线导致误平盈利单）
    old_trail_stop = float(pos["trail_stop"])
    entry_ms = int(entry_dt.timestamp() * 1000)
    last_checked_ts = int(pos.get("last_checked_ts") or entry_ms)
    check_after_ms = max(entry_ms, last_checked_ts)
    intrabar_hit = False
    latest_closed_ts = last_checked_ts
    if "ts" in closed_df.columns and pd.api.types.is_numeric_dtype(closed_df["ts"]):
        # 统一以 K 线开盘时刻作为基准（东方财富 A 股 60m ts 为收盘时刻，减 1h 对齐为开盘时刻），
        # last_checked_ts 也存开盘时刻，避免相邻两根 60m K 线（如 10:30 与 11:30）因 > 比较漏检
        bar_open_ts = (closed_df["ts"] - 3600_000) if acc_key == "a_share" else closed_df["ts"]
        latest_closed_ts = max(last_checked_ts, int(bar_open_ts.iloc[-1]))
        new_bars = closed_df[bar_open_ts > check_after_ms]
        if not new_bars.empty:
            if side == "long" and float(new_bars["low"].min()) <= old_trail_stop:
                intrabar_hit = True
            elif side != "long" and float(new_bars["high"].max()) >= old_trail_stop:
                intrabar_hit = True
    pos["last_checked_ts"] = latest_closed_ts

    # 2) 若盘中已触发止损，则不再更新极值与锁盈位（避免反弹后把硬止损误标成移动止盈）
    s = cfg["strategy"]
    partial_r = float(s.get("partial_tp_r_mult", 1.2))
    partial_ratio = min(max(float(s.get("partial_tp_ratio", 0.5)), 0.0), 0.9)
    be_buf_pct = float(s.get("be_buffer_pct", 0.35)) / 100.0
    be_lock_r = float(s.get("be_lock_r_mult", 0.25))
    lock_2r_floor = float(s.get("step_lock_2r_floor", 1.0))
    lock_3r_floor = float(s.get("step_lock_3r_floor", 2.0))
    trail_mult_base = float(s.get("trail_atr_mult", 2.0))
    trail_mult_tight = float(s.get("trail_atr_mult_tight", 1.5))

    just_moved_be = False
    cur_r = 0.0
    ext_r = 0.0
    if not intrabar_hit:
        if side == "long":
            pos["extreme_price"] = max(float(pos["extreme_price"]), price)
            if init_risk > 0:
                cur_r = (price - entry_price) / init_risk
                ext_r = (float(pos["extreme_price"]) - entry_price) / init_risk
            if ext_r >= partial_r:
                if not pos["be_moved"]:
                    pos["be_moved"] = True
                    just_moved_be = True
                be_offset = max(entry_price * be_buf_pct, be_lock_r * init_risk)
                pos["trail_stop"] = max(float(pos["trail_stop"]), entry_price + be_offset)
            if ext_r >= 2.0 and lock_2r_floor > 0:
                pos["be_moved"] = True
                pos["trail_stop"] = max(float(pos["trail_stop"]), entry_price + lock_2r_floor * init_risk)
                pos["step_lock_level"] = max(int(pos.get("step_lock_level", 0)), 2)
            if ext_r >= 3.0 and lock_3r_floor > 0:
                pos["be_moved"] = True
                pos["trail_stop"] = max(float(pos["trail_stop"]), entry_price + lock_3r_floor * init_risk)
                pos["step_lock_level"] = max(int(pos.get("step_lock_level", 0)), 3)
            if pos["be_moved"]:
                active_trail_mult = trail_mult_tight if ext_r >= 3.0 else trail_mult_base
                pos["trail_stop"] = max(float(pos["trail_stop"]), float(pos["extreme_price"]) - atr * active_trail_mult)
            stop_hit = price <= float(pos["trail_stop"])
        else:
            pos["extreme_price"] = min(float(pos["extreme_price"]), price)
            if init_risk > 0:
                cur_r = (entry_price - price) / init_risk
                ext_r = (entry_price - float(pos["extreme_price"])) / init_risk
            if ext_r >= partial_r:
                if not pos["be_moved"]:
                    pos["be_moved"] = True
                    just_moved_be = True
                be_offset = max(entry_price * be_buf_pct, be_lock_r * init_risk)
                pos["trail_stop"] = min(float(pos["trail_stop"]), entry_price - be_offset)
            if ext_r >= 2.0 and lock_2r_floor > 0:
                pos["be_moved"] = True
                pos["trail_stop"] = min(float(pos["trail_stop"]), entry_price - lock_2r_floor * init_risk)
                pos["step_lock_level"] = max(int(pos.get("step_lock_level", 0)), 2)
            if ext_r >= 3.0 and lock_3r_floor > 0:
                pos["be_moved"] = True
                pos["trail_stop"] = min(float(pos["trail_stop"]), entry_price - lock_3r_floor * init_risk)
                pos["step_lock_level"] = max(int(pos.get("step_lock_level", 0)), 3)
            if pos["be_moved"]:
                active_trail_mult = trail_mult_tight if ext_r >= 3.0 else trail_mult_base
                pos["trail_stop"] = min(float(pos["trail_stop"]), float(pos["extreme_price"]) + atr * active_trail_mult)
            stop_hit = price >= float(pos["trail_stop"])
    else:
        stop_hit = True

    # 鱼尾检测改用已收盘 K 线（closed_df）
    min_sr_atr = float(s.get("min_sr_atr_dist", 1.0))
    sup, res = calc_support_resistance(closed_df, price, atr, min_atr_dist=min_sr_atr)
    fishtail_hit, fishtail_reason = check_fishtail(closed_df, side, res, sup, cfg)
    fishtail_exit = fishtail_hit and pnl_ratio > 0.015

    # 时间止损：A股/OKX美股按真实工作日计算（扣除周末），币圈按 72 自然小时
    if pos["market"] in ("a_share", "okx_us_stock"):
        max_td = int(s.get("max_hold_trading_days_stock", 3))
        td_held = count_trading_days(entry_dt, now_dt, market=pos["market"])
        time_stop_hit = (td_held >= max_td) and (not pos["be_moved"])
        time_label = f"满{max_td}个交易日未脱离成本"
    else:
        max_h = int(s.get("max_hold_hours_crypto", 72))
        time_stop_hit = (hours_held >= max_h) and (not pos["be_moved"])
        time_label = f"满{max_h}h未脱离成本"

    exit_category = None
    exit_reason = None
    if fishtail_exit:
        exit_category = "鱼尾止盈"
        exit_reason = f"鱼尾止盈({fishtail_reason})"
    elif stop_hit:
        exit_category = "吊灯移动止盈" if pos["be_moved"] else "初始硬止损"
        exit_reason = exit_category
    elif time_stop_hit:
        exit_category = "时间止损"
        exit_reason = f"{time_label}(时间止损)"

    # 若未触发全仓平仓：优先处理 1.2R 分批止盈（先平半仓落袋，剩余仓位用真保本+阶梯吊灯博趋势）
    if not exit_reason:
        can_partial = (
            (not intrabar_hit)
            and (not pos.get("partial_tp_done", False))
            and partial_ratio > 0.0
            and cur_r >= partial_r
            and pnl_ratio > 0.0
        )
        if can_partial:
            close_notional = round(notional * partial_ratio, 2)
            close_margin = round(margin_used * partial_ratio, 2)
            rem_notional = round(notional - close_notional, 2)
            rem_margin = round(margin_used - close_margin, 2)
            min_rem_ok = (rem_notional >= 3000.0) if acc_key == "a_share" else (rem_margin >= 50.0)
            if min_rem_ok and close_notional > 0 and close_margin > 0:
                p_gross, p_fee, p_net, p_rom, unit = _calc_trade_pnl_and_fee(
                    acc_key, symbol, pos, close_notional, close_margin, pnl_ratio, cfg
                )
                pct_int = int(round(partial_ratio * 100))
                p_reason = f"分批止盈({partial_r:.1f}R平{pct_int}%)"
                p_row = {
                    "trade_id": f"{symbol}|{entry_dt.strftime('%Y-%m-%d %H:%M')}|{now_dt.strftime('%Y-%m-%d %H:%M')}|partial",
                    "close_time": now_dt.strftime("%Y-%m-%d %H:%M"), "market": pos["market"],
                    "symbol": symbol, "name": pos["name"], "side": side, "entry_tag": pos["entry_tag"],
                    "entry_time": entry_dt.strftime("%Y-%m-%d %H:%M"), "entry_price": round(entry_price, 6),
                    "exit_price": round(price, 6), "leverage": pos["leverage"], "notional": close_notional,
                    "margin_used": close_margin, "hold_hours": round(hours_held, 1),
                    "exit_category": "分批止盈", "exit_reason": p_reason,
                    "gross_pnl": round(p_gross, 2), "fee": round(p_fee, 2), "net_pnl": p_net,
                    "return_on_margin_pct": p_rom, "entry_rr": pos.get("entry_rr", ""),
                }
                acc["cash"] = round(float(acc["cash"]) + close_margin + p_net, 2)
                acc["realized_pnl"] = round(float(acc["realized_pnl"]) + p_net, 2)
                pos["notional"] = rem_notional
                pos["margin_used"] = rem_margin
                pos["unrealized_pnl"] = round(max(rem_notional * pnl_ratio, -rem_margin), 2)
                pos["partial_tp_done"] = True
                pos["be_moved"] = True
                portfolio.setdefault("pending_trades", []).append(p_row)
                save_portfolio(portfolio)
                flush_pending_trades(portfolio)

                side_txt = "多单" if side == "long" else "空单"
                send_wechat_push(
                    f"【分批止盈+锁盈】{pos['name']} ({symbol}) {side_txt}",
                    [
                        f"- **触发条件**：{p_reason}（当前浮盈 `+{pnl_ratio*100:.2f}%` / `{cur_r:.2f}R`）",
                        f"- **半仓落袋**：净盈亏 **`{'+' if p_net >= 0 else ''}{p_net:.2f} {unit}`**（保证金收益 `{p_rom:+.2f}%`，已扣税费）",
                        f"- **剩余仓位**：名义 `{rem_notional:.0f} {unit}`｜止损已锁至 **`{fmt_price(pos['trail_stop'])}`**（覆盖手续费与滑点，开启阶梯移动止盈）",
                    ],
                    portfolio=portfolio,
                )
                return

        if just_moved_be:
            save_portfolio(portfolio)
            side_txt = "多单" if side == "long" else "空单"
            send_wechat_push(
                f"【{partial_r:.1f}R锁盈提醒】{pos['name']} ({symbol}) {side_txt}",
                [
                    f"- **当前价**：`{fmt_price(price)}`（浮盈 `+{pnl_ratio*100:.2f}%` / `{cur_r:.2f}R`）",
                    f"- **动作建议**：已达 {partial_r:.1f}R 利润，止损已移至 **`{fmt_price(pos['trail_stop'])}`**（覆盖手续费），开启阶梯移动止盈。",
                ],
                portfolio=portfolio,
            )
        return

    # 若由盘中破止损触发（且后续反弹），按止损价与现价中更差者结算（既还原真实止损价，也保留跳空滑点）
    exit_price = price
    if intrabar_hit and exit_category in ("初始硬止损", "吊灯移动止盈"):
        exit_price = min(price, old_trail_stop) if side == "long" else max(price, old_trail_stop)
        pnl_ratio = (exit_price - entry_price) / entry_price if side == "long" else (entry_price - exit_price) / entry_price

    # 结算盈亏（含 ETF 免印花税 + 逐仓穿仓封底 -margin_used）
    gross_pnl, fee, net_pnl, ret_margin_pct, unit = _calc_trade_pnl_and_fee(
        acc_key, symbol, pos, notional, margin_used, pnl_ratio, cfg
    )
    trade_row = {
        "trade_id": f"{symbol}|{entry_dt.strftime('%Y-%m-%d %H:%M')}|{now_dt.strftime('%Y-%m-%d %H:%M')}",
        "close_time": now_dt.strftime("%Y-%m-%d %H:%M"), "market": pos["market"],
        "symbol": symbol, "name": pos["name"], "side": side, "entry_tag": pos["entry_tag"],
        "entry_time": entry_dt.strftime("%Y-%m-%d %H:%M"), "entry_price": round(entry_price, 6),
        "exit_price": round(exit_price, 6), "leverage": pos["leverage"], "notional": notional,
        "margin_used": margin_used, "hold_hours": round(hours_held, 1),
        "exit_category": exit_category, "exit_reason": exit_reason,
        "gross_pnl": round(gross_pnl, 2), "fee": round(fee, 2), "net_pnl": net_pnl,
        "return_on_margin_pct": ret_margin_pct, "entry_rr": pos.get("entry_rr", ""),
    }
    acc["cash"] = round(float(acc["cash"]) + margin_used + net_pnl, 2)
    acc["realized_pnl"] = round(float(acc["realized_pnl"]) + net_pnl, 2)
    del acc["positions"][symbol]
    closed_this_run.add(symbol)
    portfolio.setdefault("pending_trades", []).append(trade_row)
    save_portfolio(portfolio)
    flush_pending_trades(portfolio)

    side_cn = "多单" if side == "long" else "空单"
    send_wechat_push(
        f"【卖出/平仓】{pos['name']} ({symbol}) {side_cn}",
        [
            f"- **触发原因**：{exit_reason}",
            f"- **价格变化**：入场 `{fmt_price(entry_price)}` → 结算价 `{fmt_price(exit_price)}`（现价 `{fmt_price(price)}`，持仓 `{hours_held:.1f}` 小时）",
            f"- **模拟盘结算**：净盈亏 **`{'+' if net_pnl >= 0 else ''}{net_pnl:.2f} {unit}`**（保证金收益率 `{ret_margin_pct:+.2f}%`，已扣税费）",
            f"- **累计已实现**：`{acc['realized_pnl']:+.2f} {unit}`｜可用资金 `{acc['cash']:.2f} {unit}`",
        ],
        portfolio=portfolio,
    )


def open_paper_position(
    portfolio: Dict[str, Any], acc_key: str, market: str, symbol: str,
    name: str, source_tag: str, sig: Dict[str, Any], cfg: Dict[str, Any],
    asset_type: str = "perp",
) -> bool:
    acc = portfolio[acc_key]
    if symbol in acc["positions"]:
        return False

    # 同一根信号 K 线去重（防止 30 分钟后或刚止损后按同一根旧 K 线重复建仓）
    if portfolio.get("signal_history", {}).get(symbol) == sig["signal_bar_id"]:
        return False

    if acc_key == "a_share":
        sizing = size_a_share_position(portfolio, sig["stop_pct"], cfg)
        unit = "元"
    else:
        sizing = size_okx_position(portfolio, market, sig["stop_pct"], cfg)
        unit = "USDT"
    if not sizing:
        return False

    price, stop_price = sig["price"], sig["stop_price"]
    init_risk = abs(price - stop_price)
    partial_r = float(cfg["strategy"].get("partial_tp_r_mult", 1.2))
    tp_target = price + init_risk * partial_r if sig["side"] == "long" else price - init_risk * partial_r

    acc["cash"] = round(float(acc["cash"]) - sizing["margin_used"], 2)
    acc["positions"][symbol] = {
        "market": market, "name": name, "asset_type": asset_type,
        "side": sig["side"], "entry_tag": sig["tag"],
        "entry_time": now_bj().isoformat(), "last_checked_ts": int(time.time() * 1000), "entry_price": price, "last_price": price,
        "extreme_price": price, "adverse_price": price, "init_stop": stop_price, "trail_stop": stop_price,
        "init_risk": init_risk, "be_moved": False, "partial_tp_done": False, "step_lock_level": 0,
        "notional": sizing["notional"], "margin_used": sizing["margin_used"], "leverage": sizing["leverage"],
        "unrealized_pnl": 0.0, "entry_rr": round(sig["rr"], 2),
    }
    portfolio.setdefault("signal_history", {})[symbol] = sig["signal_bar_id"]
    # 立即落盘，防止后半段异常导致丢账重复开仓
    save_portfolio(portfolio)

    side_cn = "做多" if sig["side"] == "long" else "做空"
    mkt_cn = {"a_share": "A股", "okx_us_stock": "OKX美股", "okx_crypto": "OKX币圈"}[market]
    if acc_key == "a_share":
        t_rule = "T+0 跨境/商品ETF，支持当日止损止盈" if is_a_share_t0_etf(symbol, name) else "现货 T+1，当日不可卖出、硬止损需次日执行，请注意隔夜跳空风险"
        pos_line = f"- **建议仓位**：总资金 **`{sizing['weight_pct']}%`**（约 `{sizing['notional']:.0f} 元`，{t_rule}）"
    else:
        pos_line = (
            f"- **建议仓位**：名义仓位 **`{sizing['notional_pct']}%`**（`{sizing['notional']:.0f} U`）"
            f"｜建议 **逐仓 `{int(sizing['leverage'])}x`**（占用保证金 `{sizing['margin_pct']}%` / `{sizing['margin_used']:.0f} U`）"
        )

    send_wechat_push(
        f"【{mkt_cn}·{side_cn}】{name} ({symbol})｜{sig['tag']}",
        [
            f"- **来源分类**：{source_tag}",
            f"- **触发原因**：{sig['reason']}",
            f"- **支撑与压力**：支撑 `{fmt_price(sig['support'])}`｜压力 `{fmt_price(sig['resistance'])}`｜盈亏比 **`{sig['rr']:.2f} : 1`**",
            pos_line,
            f"- **风控执行**：现价 `{fmt_price(price)}`｜硬止损 **`{fmt_price(stop_price)}`**（`-{sig['stop_pct']:.2f}%`，预计风险 `{sizing['risk_money']:.1f} {unit}`，不含跳空滑点）｜{partial_r:.1f}R分批锁盈位 `{fmt_price(tp_target)}`",
            f"- **模拟盘回执**：已建仓｜当前持仓 `{len(acc['positions'])}` 笔｜可用 `{acc['cash']:.1f} {unit}`",
        ],
        portfolio=portfolio,
    )
    return True


def format_pf_ratio(df: pd.DataFrame) -> str:
    """单笔均盈亏比（Payoff Ratio：平均盈利% / 平均亏损%）。"""
    wins = df[df["net_pnl"] > 0]
    strict_losses = df[df["net_pnl"] < 0]
    if len(wins) == 0:
        return "0.00 : 1"
    if len(strict_losses) == 0:
        return "∞（全胜）" if len(wins) == len(df) else "∞（无亏损）"
    avg_w = wins["return_on_margin_pct"].mean()
    avg_l = abs(strict_losses["return_on_margin_pct"].mean())
    return f"{(avg_w / avg_l):.2f} : 1" if avg_l > 0 else "∞（无亏损）"


def format_profit_factor(df: pd.DataFrame) -> str:
    """真实盈利因子（Profit Factor = 总盈利金额 / 总亏损金额）。"""
    wins = df[df["net_pnl"] > 0]
    gross_win = float(wins["net_pnl"].sum())
    gross_loss = abs(float(df.loc[df["net_pnl"] < 0, "net_pnl"].sum()))
    if gross_win <= 0:
        return "0.00"
    if gross_loss <= 0:
        return "∞（全胜）" if len(wins) == len(df) else "∞（无亏损）"
    return f"{(gross_win / gross_loss):.2f}"


def generate_weekly_report(portfolio: Dict[str, Any]) -> None:
    if not TRADES_CSV_PATH.exists() or TRADES_CSV_PATH.stat().st_size == 0:
        send_wechat_push(
            "【策略复盘周报】暂无已平仓记录",
            [
                f"- **A股账户净值**：`{calc_account_equity(portfolio['a_share']):.2f} 元`｜持仓 `{len(portfolio['a_share']['positions'])}` 笔",
                f"- **OKX账户净值**：`{calc_account_equity(portfolio['okx']):.2f} USDT`｜持仓 `{len(portfolio['okx']['positions'])}` 笔",
            ],
            portfolio=portfolio,
        )
        return

    try:
        df = pd.read_csv(TRADES_CSV_PATH)
    except pd.errors.EmptyDataError:
        return
    if df.empty:
        return

    if "exit_category" not in df.columns:
        df["exit_category"] = df["exit_reason"].astype(str).apply(lambda x: x.split("(")[0])
    else:
        df["exit_category"] = df["exit_category"].fillna(df["exit_reason"].astype(str).apply(lambda x: x.split("(")[0]))

    df["close_dt"] = pd.to_datetime(df["close_time"], errors="coerce")
    cutoff = pd.Timestamp(now_bj().replace(tzinfo=None) - timedelta(days=7))
    df_7d = df[df["close_dt"] >= cutoff]

    total = len(df)
    win_rate = (df["net_pnl"] > 0).mean() * 100.0
    pf_all = format_pf_ratio(df)

    lines = [
        f"- **累计平仓**：`{total}` 笔｜总胜率 **`{win_rate:.1f}%`**｜单笔盈亏比 **`{pf_all}`**",
        f"- **近 7 天平仓**：`{len(df_7d)}` 笔" + (
            f"｜胜率 `{(df_7d['net_pnl']>0).mean()*100:.1f}%`｜单笔盈亏比 `{format_pf_ratio(df_7d)}`" if len(df_7d) else "（本周暂无平仓）"
        ),
        f"- **A股净值**：`{calc_account_equity(portfolio['a_share']):.2f} 元`（已实现 `{portfolio['a_share']['realized_pnl']:+.2f} 元`）",
        f"- **OKX净值**：`{calc_account_equity(portfolio['okx']):.2f} USDT`（已实现 `{portfolio['okx']['realized_pnl']:+.2f} USDT`）",
        "\n**分市场累计表现（含真实盈利因子 PF）**：",
    ]
    for mkt, grp in df.groupby("market"):
        unit = "元" if mkt == "a_share" else "USDT"
        lines.append(
            f"- `{mkt}`：{len(grp)} 笔｜胜率 `{(grp['net_pnl']>0).mean()*100:.1f}%`｜盈利因子 PF `{format_profit_factor(grp)}`｜净盈亏 `{grp['net_pnl'].sum():+.2f} {unit}`"
        )

    lines.append("\n**按买点类型**：")
    for tag, grp in df.groupby("entry_tag"):
        lines.append(f"- `{tag}`：{len(grp)} 笔｜胜率 `{(grp['net_pnl']>0).mean()*100:.1f}%`｜均收益 `{grp['return_on_margin_pct'].mean():+.2f}%`")

    lines.append("\n**按离场分类**：")
    for cat, grp in df.groupby("exit_category"):
        lines.append(f"- `{cat}`：{len(grp)} 笔｜均收益 `{grp['return_on_margin_pct'].mean():+.2f}%`")

    WEEKLY_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    send_wechat_push("【超短策略模拟盘·复盘周报】", lines, portfolio=portfolio)



# ==================== v5 新增：美股双周日线动量轮动 & A 股大盘防守/RS 过滤 ====================
def _fetch_yahoo_daily_fallback(ticker: str, days: int = 160) -> Optional[pd.DataFrame]:
    """当 OKX 美股永续日线历史不足 65 根时，回退 Yahoo Finance 获取日线收盘序列用于动量/均线计算。"""
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        r = requests.get(
            url,
            params={"range": "1y", "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12,
        )
        if r.status_code != 200:
            return None
        res = (r.json().get("chart") or {}).get("result") or []
        if not res:
            return None
        ts_list = res[0].get("timestamp") or []
        q = ((res[0].get("indicators") or {}).get("quote") or [{}])[0]
        rows = []
        for i, t in enumerate(ts_list):
            c = (q.get("close") or [None])[i]
            o = (q.get("open") or [None])[i]
            h = (q.get("high") or [None])[i]
            l = (q.get("low") or [None])[i]
            v = (q.get("volume") or [0])[i]
            if c is None or o is None or h is None or l is None:
                continue
            rows.append({
                "ts": int(t) * 1000,
                "open": float(o), "high": float(h), "low": float(l),
                "close": float(c), "volume": float(v or 0.0), "confirm": 1,
            })
        if len(rows) < 65:
            return None
        df = pd.DataFrame(rows).drop_duplicates("ts").sort_values("ts").tail(days).reset_index(drop=True)
        return df
    except Exception:
        return None


def _fetch_us_daily_for_rotation(inst_id: str, ticker: str) -> Tuple[Optional[pd.DataFrame], Optional[float]]:
    """
    获取美股日线序列（优先 OKX 1Dutc，不足 65 根时自动回退 Yahoo 1D）及 OKX 当前最新成交价。
    返回 (df_daily_closed, okx_live_price)。
    """
    df_okx = fetch_okx_candles(inst_id, bar="1Dutc", limit=100)
    live_px = None
    if df_okx is not None and len(df_okx) >= 2:
        live_px = float(df_okx.iloc[-1]["close"])
        df_closed, _ = split_confirmed_and_live(df_okx)
        if len(df_closed) >= 65:
            return df_closed, live_px

    df_yf = _fetch_yahoo_daily_fallback(ticker)
    if df_yf is not None and len(df_yf) >= 65:
        if live_px is None:
            live_px = float(df_yf.iloc[-1]["close"])
        return df_yf.iloc[:-1].reset_index(drop=True), live_px
    return None, live_px


def _close_us_rotation_position(
    portfolio: Dict[str, Any],
    symbol: str,
    exit_price: float,
    reason: str,
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> None:
    acc = portfolio["okx"]
    pos = acc["positions"].get(symbol)
    if not pos or exit_price <= 0:
        return
    entry_price = float(pos["entry_price"])
    notional = float(pos["notional"])
    margin_used = float(pos["margin_used"])
    side = pos.get("side", "long")
    pnl_ratio = (exit_price - entry_price) / entry_price if side == "long" else (entry_price - exit_price) / entry_price
    gross, fee, net, rom, unit = _calc_trade_pnl_and_fee("okx", symbol, pos, notional, margin_used, pnl_ratio, cfg)
    now_dt = now_bj()
    entry_dt = datetime.fromisoformat(pos["entry_time"])
    hours_held = max((now_dt - entry_dt).total_seconds() / 3600.0, 0.0)
    row = {
        "trade_id": f"{symbol}|{entry_dt.strftime('%Y-%m-%d %H:%M')}|{now_dt.strftime('%Y-%m-%d %H:%M')}|rot",
        "close_time": now_dt.strftime("%Y-%m-%d %H:%M"),
        "market": "okx_us_stock",
        "symbol": symbol,
        "name": pos["name"],
        "side": side,
        "entry_tag": pos.get("entry_tag", "US-D4动量轮动"),
        "entry_time": entry_dt.strftime("%Y-%m-%d %H:%M"),
        "entry_price": round(entry_price, 6),
        "exit_price": round(exit_price, 6),
        "leverage": pos.get("leverage", 1),
        "notional": notional,
        "margin_used": margin_used,
        "hold_hours": round(hours_held, 1),
        "exit_category": "动量轮动换仓",
        "exit_reason": reason,
        "gross_pnl": round(gross, 2),
        "fee": round(fee, 2),
        "net_pnl": net,
        "return_on_margin_pct": rom,
        "entry_rr": "",
    }
    acc["cash"] = round(float(acc["cash"]) + margin_used + net, 2)
    acc["realized_pnl"] = round(float(acc["realized_pnl"]) + net, 2)
    del acc["positions"][symbol]
    closed_this_run.add(symbol)
    portfolio.setdefault("pending_trades", []).append(row)
    save_portfolio(portfolio)
    flush_pending_trades(portfolio)
    send_wechat_push(
        f"【美股动量轮动平仓】{pos['name']} ({symbol})",
        [
            f"- **原因**：{reason}",
            f"- **入场 / 平仓价**：`{fmt_price(entry_price)}` → `{fmt_price(exit_price)}`",
            f"- **净盈亏**：**`{'+' if net >= 0 else ''}{net:.2f} {unit}`**（收益率 `{rom:+.2f}%`，已扣手续费）",
        ],
        portfolio=portfolio,
    )


def run_us_stock_daily_rotation(
    portfolio: Dict[str, Any],
    us_targets: List[Tuple[str, str]],
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> None:
    """
    v5 美股双周日线横截面动量轮动（US-D4-MomRot, 1x 纯做多）：
    - 仅在美股常规盘窗口内且距离上次调仓 >= 10 个美股交易日时执行调仓；
    - SPY 日线收盘 > EMA60：等权持有 60 日风险调整动量（ret60 / vol20）前 K 强股（要求 ret60 > 0 且 close > EMA20）；
    - SPY 日线收盘 <= EMA60：全仓退出美股轮动持仓，空仓防守。
    - 非调仓日仅刷新持仓盯市浮盈浮亏，不做小时级噪声止损。
    """
    acc = portfolio["okx"]
    s = cfg["strategy"]
    top_k = int(s.get("us_rot_top_k", 3))
    rebal_td = int(s.get("us_rot_rebalance_trading_days", 10))
    rot_lev = float(s.get("us_rot_leverage", 1.0))
    lb_days = int(s.get("us_rot_lookback_days", 60))
    vol_days = int(s.get("us_rot_vol_days", 20))
    spy_ema_len = int(s.get("us_rot_spy_ema_len", 60))

    # 1) 刷新现有美股持仓的盯市浮盈浮亏
    us_open_syms = [
        sym for sym, p in acc["positions"].items()
        if str(p.get("market") or "") == "okx_us_stock"
    ]
    live_px_cache: Dict[str, float] = {}
    for sym in us_open_syms:
        try:
            df_1h = fetch_okx_candles(sym, bar="1H", limit=5)
            if df_1h is not None and len(df_1h) > 0:
                px = float(df_1h.iloc[-1]["close"])
                live_px_cache[sym] = px
                pos = acc["positions"][sym]
                pos["last_price"] = px
                ep = float(pos["entry_price"])
                pnl_r = (px - ep) / ep if pos.get("side", "long") == "long" else (ep - px) / ep
                pos["unrealized_pnl"] = round(max(float(pos["notional"]) * pnl_r, -float(pos["margin_used"])), 2)
        except Exception as exc:
            print(f"[美股轮动盯市跳过] {sym}: {exc}")
        time.sleep(0.1)

    if not is_us_stock_entry_time(cfg):
        return

    dt_ny_now = now_ny()
    today_ny_str = dt_ny_now.date().isoformat()
    last_rebal_str = portfolio.get("us_rot_last_rebalance_date")
    if last_rebal_str:
        try:
            last_dt = datetime.fromisoformat(last_rebal_str).replace(tzinfo=NY_TZ)
            td_since = count_trading_days(last_dt, dt_ny_now, market="okx_us_stock")
            if td_since < rebal_td:
                print(f"[美股动量轮动] 距上次调仓({last_rebal_str})仅 {td_since}/{rebal_td} 个交易日，维持当前持仓。")
                return
        except Exception:
            pass

    print(f"[美股动量轮动] 触发双周调仓评估（Top {top_k}, 杠杆 {rot_lev:.1f}x）...")
    spy_inst = next((inst for inst, _ in us_targets if extract_okx_base(inst) == "SPY"), "SPY-USDT-SWAP")
    df_spy, _ = _fetch_us_daily_for_rotation(spy_inst, "SPY")
    if df_spy is None or len(df_spy) < spy_ema_len + 2:
        print("[美股动量轮动告警] 无法获取完整 SPY 日线数据，本轮跳过调仓（Fail-Safe）。")
        return

    spy_ema = float(df_spy["close"].ewm(span=spy_ema_len, adjust=False).mean().iloc[-1])
    spy_close = float(df_spy["close"].iloc[-1])
    spy_healthy = spy_close > spy_ema
    print(f"[美股动量轮动] SPY 日线收盘 {spy_close:.2f} vs EMA{spy_ema_len} {spy_ema:.2f} -> {'多头开启' if spy_healthy else '防守空仓'}")

    target_entries: List[Tuple[str, str, float, float]] = []  # (inst_id, ticker, live_px, score)
    if spy_healthy:
        for inst_id, _ in us_targets:
            ticker = extract_okx_base(inst_id)
            if ticker in ("SPY", "QQQ"):
                continue
            df_d, live_px = _fetch_us_daily_for_rotation(inst_id, ticker)
            if df_d is None or live_px is None or len(df_d) < lb_days + 2:
                continue
            c = df_d["close"].astype(float)
            ret60 = float(c.iloc[-1] / c.iloc[-1 - lb_days] - 1.0)
            vol20 = float(c.pct_change().tail(vol_days).std())
            ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
            if ret60 > 0 and float(c.iloc[-1]) > ema20 and vol20 > 1e-9:
                score = ret60 / vol20
                target_entries.append((inst_id, ticker, live_px, score))
            time.sleep(0.1)
        target_entries.sort(key=lambda x: x[3], reverse=True)
        target_entries = target_entries[:top_k]

    target_syms = {x[0] for x in target_entries}
    # 2) 平掉不在目标清单中的美股持仓
    for sym in list(us_open_syms):
        if sym not in target_syms:
            px = live_px_cache.get(sym)
            if px is None:
                df_tmp = fetch_okx_candles(sym, bar="1H", limit=2)
                px = float(df_tmp.iloc[-1]["close"]) if df_tmp is not None and len(df_tmp) > 0 else float(acc["positions"][sym].get("last_price", 0))
            reason = "SPY跌破EMA60触发空仓防守" if not spy_healthy else "双周动量排名跌出Top3"
            _close_us_rotation_position(portfolio, sym, px, reason, cfg, closed_this_run)

    # 3) 建仓新入选的强动量美股（1x 等权，受单仓保证金上限约束）
    eq = calc_account_equity(acc)
    max_single_pct = float(cfg["accounts"]["okx"].get("max_single_margin_pct", 20.0)) / 100.0
    slot_margin = round(min(eq * max_single_pct, (eq * 0.60) / max(top_k, 1)), 2)

    for inst_id, ticker, live_px, score in target_entries:
        if inst_id in acc["positions"]:
            continue
        if float(acc["cash"]) < slot_margin or slot_margin < 50.0:
            print(f"[美股动量轮动] 可用保证金不足（cash={acc['cash']:.1f} < {slot_margin:.1f}），跳过 {ticker}")
            continue
        notional = round(slot_margin * rot_lev, 2)
        acc["cash"] = round(float(acc["cash"]) - slot_margin, 2)
        now_iso = now_bj().isoformat(timespec="seconds")
        acc["positions"][inst_id] = {
            "market": "okx_us_stock",
            "symbol": inst_id,
            "name": ticker,
            "asset_type": "perp",
            "side": "long",
            "entry_tag": "US-D4双周动量轮动",
            "source_tag": "US-D4-MomRot",
            "entry_time": now_iso,
            "entry_price": round(live_px, 6),
            "last_price": round(live_px, 6),
            "stop_price": round(live_px * 0.85, 6),
            "trail_stop": round(live_px * 0.85, 6),
            "init_risk": round(live_px * 0.15, 6),
            "extreme_price": round(live_px, 6),
            "be_moved": False,
            "partial_tp_done": True,
            "step_lock_level": 0,
            "leverage": rot_lev,
            "notional": notional,
            "margin_used": slot_margin,
            "unrealized_pnl": 0.0,
            "entry_rr": f"Score:{score:.1f}",
            "last_checked_ts": int(time.time() * 1000),
        }
        send_wechat_push(
            f"【美股动量轮动建仓】{ticker} ({inst_id}) 多单",
            [
                f"- **策略**：v5 双周风险调整动量 Top {top_k}（夏普动量得分 `{score:.2f}`，SPY 站上 EMA{spy_ema_len}）",
                f"- **成交参考价**：`{fmt_price(live_px)}`｜**名义仓位**：`{notional:.0f} USDT`（`{rot_lev:.1f}x` 保证金 `{slot_margin:.0f} USDT`）",
            ],
            portfolio=portfolio,
        )

    portfolio["us_rot_last_rebalance_date"] = today_ny_str
    save_portfolio(portfolio)
    print(f"[美股动量轮动] 本轮调仓完成，目标持仓：{[x[1] for x in target_entries]}")


def evaluate_a_share_market_gate_and_rs(
    a_targets: List[Dict[str, str]],
    cfg: Dict[str, Any],
) -> Tuple[bool, List[Tuple[Dict[str, str], pd.DataFrame, pd.DataFrame]]]:
    """
    v5 A 股大盘防守门控（沪深300 > EMA20 且 池内宽度 >= 40%）与 20 日横截面 RS 前 30% 筛选。
    一次性拉取并缓存 K 线，避免重复请求外部接口。
    """
    s = cfg["strategy"]
    enable_gate = bool(s.get("enable_a_share_market_gate", True))
    enable_rs = bool(s.get("enable_a_share_rs_filter", True))
    bench_code = str(s.get("a_share_benchmark_code", "510300"))
    min_breadth = float(s.get("a_share_breadth_min", 0.40))
    rs_lb = int(s.get("a_share_rs_lookback_days", 20))
    rs_top_pct = float(s.get("a_share_rs_top_pct", 0.30))

    bench_ret20: Optional[float] = None
    bench_bull = True
    if enable_gate or enable_rs:
        df_b_d, _ = fetch_a_share_klines(bench_code, "etf")
        if df_b_d is None or len(df_b_d) < max(25, rs_lb + 2):
            print(f"[A股防守门控告警] 无法拉取基准 {bench_code} 日线，安全起见本轮暂停 A 股新开仓（Fail-Safe）。")
            return False, []
        b_ind = compute_indicators(df_b_d, cfg)
        b_closed, _ = split_confirmed_and_live(b_ind)
        if len(b_closed) < rs_lb + 1:
            return False, []
        b_close = float(b_closed.iloc[-1]["close"])
        b_ema20 = float(b_closed.iloc[-1]["ema_mid"])
        bench_bull = b_close > b_ema20
        bench_ret20 = float(b_closed.iloc[-1]["close"] / b_closed.iloc[-1 - rs_lb]["close"] - 1.0)
        print(f"[A股防守门控] 基准 {bench_code} 收盘 {b_close:.3f} vs EMA20 {b_ema20:.3f}（20日涨跌 {bench_ret20*100:+.2f}%）")

    fetched: List[Tuple[Dict[str, str], pd.DataFrame, pd.DataFrame, bool, Optional[float]]] = []
    for item in a_targets:
        try:
            df_daily, df_ltf = fetch_a_share_klines(item["code"], item["asset_type"])
            if df_daily is not None and df_ltf is not None and len(df_daily) >= max(25, rs_lb + 2):
                d_ind = compute_indicators(df_daily, cfg)
                d_closed, _ = split_confirmed_and_live(d_ind)
                if len(d_closed) >= rs_lb + 1:
                    above_ema20 = float(d_closed.iloc[-1]["close"]) > float(d_closed.iloc[-1]["ema_mid"])
                    ret20 = float(d_closed.iloc[-1]["close"] / d_closed.iloc[-1 - rs_lb]["close"] - 1.0)
                    exc = (ret20 - bench_ret20) if bench_ret20 is not None else None
                    fetched.append((item, df_daily, df_ltf, above_ema20, exc))
        except Exception as exc_e:
            print(f"[A股扫描异常跳过] {item['code']}: {exc_e}")
        time.sleep(0.2)

    if not fetched:
        return False, []

    breadth = sum(1 for x in fetched if x[3]) / len(fetched)
    print(f"[A股防守门控] 池内有效 {len(fetched)} 只｜站上日线EMA20宽度 {breadth*100:.1f}%（阈值 {min_breadth*100:.0f}%）")
    if enable_gate and ((not bench_bull) or (breadth < min_breadth)):
        print("[A股防守门控] 大盘趋势或市场宽度未达标，本轮空仓防守，跳过所有 A 股新开仓。")
        return False, []

    if enable_rs:
        valid_rs = [x for x in fetched if x[4] is not None]
        valid_rs.sort(key=lambda x: float(x[4]), reverse=True)
        keep_n = max(1, int(math.ceil(len(valid_rs) * rs_top_pct)))
        selected = [(x[0], x[1], x[2]) for x in valid_rs[:keep_n] if float(x[4]) > 0.0]
        print(f"[A股RS筛选] 20日跑赢基准且排名前 {rs_top_pct*100:.0f}% 入选 {len(selected)}/{len(valid_rs)} 只。")
        return True, selected

    return True, [(x[0], x[1], x[2]) for x in fetched]


# ==================== v6 新增：A 股双桶日线动量轮动（50%核心ETF双周 + 50%卫星龙头月度·同行业限1） ====================
A_ROT_CORE_SOURCE = "A-Core-ETF-Rot"
A_ROT_CORE_ENTRY = "A-核心ETF双周轮动"
A_ROT_SAT_SOURCE = "A-Sat-Stock-Rot"
A_ROT_SAT_ENTRY = "A-卫星龙头月度轮动"


def is_a_share_rotation_position(pos: Dict[str, Any]) -> bool:
    src = str(pos.get("source_tag") or "")
    etag = str(pos.get("entry_tag") or "")
    return src in (A_ROT_CORE_SOURCE, A_ROT_SAT_SOURCE) or etag in (A_ROT_CORE_ENTRY, A_ROT_SAT_ENTRY)


def _fetch_a_share_daily_for_rotation(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[float]]:
    """
    获取 A 股已收盘前复权日线序列（严格剔除盘中未收盘当日 K 线防未来函数）及当前最新成交价。
    返回 (df_daily_closed, live_price)。
    """
    df_daily, df_60m = fetch_a_share_klines(code, asset_type)
    if df_daily is None or len(df_daily) < 2:
        return None, None
    d_closed, daily_live = split_confirmed_and_live(df_daily)
    live_px = float(df_60m.iloc[-1]["close"]) if (df_60m is not None and len(df_60m) > 0) else float(daily_live)
    return d_closed, live_px


def _select_a_share_bucket_top_k(
    scored_items: List[Tuple[Dict[str, str], float, float]],
    top_k: int,
    max_per_sector: Optional[int] = None,
) -> List[Tuple[Dict[str, str], float, float]]:
    """按动量得分降序选取 Top K，支持卫星桶同行业大类限额（max_per_sector=1）。"""
    ordered = sorted(scored_items, key=lambda x: x[2], reverse=True)
    selected: List[Tuple[Dict[str, str], float, float]] = []
    sec_counts: Dict[str, int] = {}
    for item, live_px, score in ordered:
        if len(selected) >= top_k:
            break
        if max_per_sector is not None and max_per_sector > 0:
            sec = str(item.get("sector") or item.get("code") or "")
            if sec_counts.get(sec, 0) >= max_per_sector:
                continue
            sec_counts[sec] = sec_counts.get(sec, 0) + 1
        selected.append((item, live_px, score))
    return selected


def _close_a_share_rotation_position(
    portfolio: Dict[str, Any],
    symbol: str,
    exit_price: float,
    reason: str,
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> bool:
    """
    平掉单笔 A 股日线轮动持仓：
    - 严格遵守 A 股 T+1（非 T+0 ETF 买入当日不可卖出，标记 pending_rot_exit 顺延至次交易日执行）；
    - 精确扣除买入万2.5 + 个股卖出万7.5 / ETF卖出万2.5，落盘 trades_history.csv（exit_category="动量轮动换仓"）并微信推送。
    返回 True 表示已实际平仓，False 表示被 T+1 拦截或无效跳过。
    """
    acc = portfolio["a_share"]
    pos = acc["positions"].get(symbol)
    if not pos or exit_price <= 0:
        return False

    now_dt = now_bj()
    entry_dt = datetime.fromisoformat(pos["entry_time"])
    is_t0_etf = is_a_share_t0_etf(symbol, str(pos.get("name", "")))
    if (not is_t0_etf) and entry_dt.date() >= now_dt.date():
        pos["pending_rot_exit"] = reason
        save_portfolio(portfolio)
        print(f"[A股动量轮动T+1拦截] {pos.get('name', symbol)} ({symbol}) 买入当日不可卖出，原因「{reason}」已标记顺延至次交易日执行。")
        return False

    entry_price = float(pos["entry_price"])
    notional = float(pos["notional"])
    margin_used = float(pos["margin_used"])
    pnl_ratio = (exit_price - entry_price) / entry_price
    gross, fee, net, rom, unit = _calc_trade_pnl_and_fee("a_share", symbol, pos, notional, margin_used, pnl_ratio, cfg)
    hours_held = max((now_dt - entry_dt).total_seconds() / 3600.0, 0.0)
    row = {
        "trade_id": f"{symbol}|{entry_dt.strftime('%Y-%m-%d %H:%M')}|{now_dt.strftime('%Y-%m-%d %H:%M')}|arot",
        "close_time": now_dt.strftime("%Y-%m-%d %H:%M"),
        "market": "a_share",
        "symbol": symbol,
        "name": pos["name"],
        "side": "long",
        "entry_tag": pos.get("entry_tag", A_ROT_CORE_ENTRY),
        "entry_time": entry_dt.strftime("%Y-%m-%d %H:%M"),
        "entry_price": round(entry_price, 6),
        "exit_price": round(exit_price, 6),
        "leverage": 1.0,
        "notional": notional,
        "margin_used": margin_used,
        "hold_hours": round(hours_held, 1),
        "exit_category": "动量轮动换仓",
        "exit_reason": reason,
        "gross_pnl": round(gross, 2),
        "fee": round(fee, 2),
        "net_pnl": net,
        "return_on_margin_pct": rom,
        "entry_rr": "",
    }
    acc["cash"] = round(float(acc["cash"]) + margin_used + net, 2)
    acc["realized_pnl"] = round(float(acc["realized_pnl"]) + net, 2)
    del acc["positions"][symbol]
    closed_this_run.add(symbol)
    portfolio.setdefault("pending_trades", []).append(row)
    save_portfolio(portfolio)
    flush_pending_trades(portfolio)
    send_wechat_push(
        f"【A股动量轮动平仓】{pos['name']} ({symbol})",
        [
            f"- **桶别**：{pos.get('entry_tag', 'A股日线动量轮动')}",
            f"- **原因**：{reason}",
            f"- **入场 / 平仓价**：`{fmt_price(entry_price)}` → `{fmt_price(exit_price)}`",
            f"- **净盈亏**：**`{'+' if net >= 0 else ''}{net:.2f} {unit}`**（收益率 `{rom:+.2f}%`，已扣真实税费）",
        ],
        portfolio=portfolio,
    )
    return True


def run_a_share_dual_daily_rotation(
    portfolio: Dict[str, Any],
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> None:
    """
    v6 A 股双桶日线动量轮动（50% 核心 ETF 双周轮动 + 50% 卫星龙头月度轮动·同行业限 1 只）：
    - 始终刷新现有 A 股轮动持仓盯市浮盈浮亏（不走旧 60m 短线止损逻辑）；
    - 仅在 A 股开仓窗口（09:45–14:45）执行 T+1 顺延平仓与双桶独立调仓检查；
    - 两桶独立记录调仓日期（a_rot_etf_last_rebalance_date / a_rot_stock_last_rebalance_date）；
    - 共用 510300 > EMA60 大盘防守门控，跌破则全仓退出两桶轮动持仓（严格 T+1，买入当日顺延次日清仓）。
    """
    acc = portfolio["a_share"]
    s = cfg["strategy"]
    pools = cfg.get("a_share_rotation_pools") or {}
    core_pool: List[Dict[str, str]] = list(pools.get("core_etfs") or [])
    sat_pool: List[Dict[str, str]] = list(pools.get("sat_stocks") or [])

    bench_code = str(s.get("a_rot_benchmark_code", "510300"))
    bench_ema_len = int(s.get("a_rot_bench_ema_len", 60))
    lb_days = int(s.get("a_rot_lookback_days", 60))
    vol_days = int(s.get("a_rot_vol_days", 20))

    core_weight = float(s.get("a_rot_core_weight", 0.50))
    core_top_k = int(s.get("a_rot_core_top_k", 3))
    core_rebal_td = int(s.get("a_rot_core_rebalance_trading_days", 10))

    sat_weight = float(s.get("a_rot_sat_weight", 0.50))
    sat_top_k = int(s.get("a_rot_sat_top_k", 2))
    sat_rebal_td = int(s.get("a_rot_sat_rebalance_trading_days", 20))
    sat_max_per_sector = int(s.get("a_rot_sat_max_per_sector", 1))

    # 1) 刷新所有 A 股轮动持仓的盯市浮盈浮亏（保留本轮 K 线缓存避免重复请求）
    kline_cache: Dict[str, Tuple[Optional[pd.DataFrame], Optional[float]]] = {}

    def _get_daily_and_px(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[float]]:
        if code not in kline_cache:
            try:
                kline_cache[code] = _fetch_a_share_daily_for_rotation(code, asset_type)
            except Exception as exc:
                print(f"[A股轮动拉取跳过] {code}: {exc}")
                kline_cache[code] = (None, None)
            time.sleep(0.15)
        return kline_cache[code]

    rot_open_syms = [sym for sym, p in acc["positions"].items() if is_a_share_rotation_position(p)]
    for sym in rot_open_syms:
        pos = acc["positions"][sym]
        atype = str(pos.get("asset_type") or ("etf" if sym.startswith(("5", "1")) else "stock"))
        _, px = _get_daily_and_px(sym, atype)
        if px is not None and px > 0:
            pos["last_price"] = round(px, 6)
            ep = float(pos["entry_price"])
            if ep > 0:
                pnl_r = (px - ep) / ep
                pos["unrealized_pnl"] = round(max(float(pos["notional"]) * pnl_r, -float(pos["margin_used"])), 2)

    if not is_a_share_entry_time():
        return

    # 2) 优先清算上一交易日因 T+1 拦截顺延的待平仓轮动持仓
    for sym in list(rot_open_syms):
        pos = acc["positions"].get(sym)
        if not pos or not pos.get("pending_rot_exit"):
            continue
        atype = str(pos.get("asset_type") or ("etf" if sym.startswith(("5", "1")) else "stock"))
        _, px = _get_daily_and_px(sym, atype)
        exit_px = px if (px is not None and px > 0) else float(pos.get("last_price", 0.0))
        _close_a_share_rotation_position(portfolio, sym, exit_px, str(pos["pending_rot_exit"]), cfg, closed_this_run)

    # 3) 检查核心桶（10d）与卫星桶（20d）各自的独立调仓周期
    dt_bj_now = now_bj()
    today_bj_str = dt_bj_now.date().isoformat()

    def _is_bucket_due(date_key: str, rebal_td: int, label: str) -> bool:
        last_str = portfolio.get(date_key)
        if not last_str:
            return True
        try:
            last_dt = datetime.fromisoformat(str(last_str)).replace(tzinfo=BJ_TZ)
            td_since = count_trading_days(last_dt, dt_bj_now, market="a_share")
            if td_since < rebal_td:
                print(f"[A股双桶轮动] {label}距上次调仓({last_str})仅 {td_since}/{rebal_td} 个交易日，维持当前持仓。")
                return False
            return True
        except Exception:
            return True

    core_due = _is_bucket_due("a_rot_etf_last_rebalance_date", core_rebal_td, "核心ETF桶")
    sat_due = _is_bucket_due("a_rot_stock_last_rebalance_date", sat_rebal_td, "卫星龙头桶")
    if not core_due and not sat_due:
        return

    # 4) 共用大盘防守门控：510300 > EMA60
    print(f"[A股双桶轮动] 触发调仓评估（核心ETF到期={core_due}｜卫星龙头到期={sat_due}）...")
    df_bench, _ = _get_daily_and_px(bench_code, "etf")
    if df_bench is None or len(df_bench) < bench_ema_len + 2:
        print(f"[A股双桶轮动告警] 无法获取完整基准 {bench_code} 日线（需 >= {bench_ema_len + 2} 根），本轮跳过调仓（Fail-Safe）。")
        return

    bench_ema = float(df_bench["close"].astype(float).ewm(span=bench_ema_len, adjust=False).mean().iloc[-1])
    bench_close = float(df_bench["close"].astype(float).iloc[-1])
    bench_healthy = bench_close > bench_ema
    print(f"[A股双桶轮动] 基准 {bench_code} 收盘 {bench_close:.3f} vs EMA{bench_ema_len} {bench_ema:.3f} -> {'多头开启' if bench_healthy else '全仓空仓防守'}")

    def _score_pool(pool_items: List[Dict[str, str]]) -> List[Tuple[Dict[str, str], float, float]]:
        scored: List[Tuple[Dict[str, str], float, float]] = []
        for item in pool_items:
            code = str(item["code"])
            atype = str(item.get("asset_type") or ("etf" if code.startswith(("5", "1")) else "stock"))
            df_d, live_px = _get_daily_and_px(code, atype)
            if df_d is None or live_px is None or live_px <= 0 or len(df_d) < lb_days + 2:
                continue
            c = df_d["close"].astype(float)
            ret60 = float(c.iloc[-1] / c.iloc[-1 - lb_days] - 1.0)
            vol20 = float(c.pct_change().tail(vol_days).std())
            ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
            if ret60 > 0.0 and float(c.iloc[-1]) > ema20 and vol20 > 1e-9:
                scored.append((item, float(live_px), ret60 / vol20))
        return scored

    core_targets: List[Tuple[Dict[str, str], float, float]] = []
    sat_targets: List[Tuple[Dict[str, str], float, float]] = []
    if bench_healthy:
        if core_due:
            core_targets = _select_a_share_bucket_top_k(_score_pool(core_pool), core_top_k, max_per_sector=None)
        if sat_due:
            sat_targets = _select_a_share_bucket_top_k(_score_pool(sat_pool), sat_top_k, max_per_sector=sat_max_per_sector)

    # 5) 先统一执行卖出（释放现金）：若 510300 <= EMA60，两桶全部退出防守（严格 T+1）
    core_open_now = [sym for sym, p in acc["positions"].items() if str(p.get("source_tag") or "") == A_ROT_CORE_SOURCE]
    sat_open_now = [sym for sym, p in acc["positions"].items() if str(p.get("source_tag") or "") == A_ROT_SAT_SOURCE]

    if not bench_healthy:
        def_reason = f"510300跌破EMA{bench_ema_len}触发空仓防守"
        for sym in list(core_open_now) + list(sat_open_now):
            pos = acc["positions"].get(sym)
            if not pos:
                continue
            atype = str(pos.get("asset_type") or ("etf" if sym.startswith(("5", "1")) else "stock"))
            _, px = _get_daily_and_px(sym, atype)
            exit_px = px if (px is not None and px > 0) else float(pos.get("last_price", 0.0))
            _close_a_share_rotation_position(portfolio, sym, exit_px, def_reason, cfg, closed_this_run)
    else:
        if core_due:
            core_target_codes = {str(x[0]["code"]) for x in core_targets}
            for sym in list(core_open_now):
                if sym not in core_target_codes:
                    pos = acc["positions"].get(sym)
                    if not pos:
                        continue
                    _, px = _get_daily_and_px(sym, "etf")
                    exit_px = px if (px is not None and px > 0) else float(pos.get("last_price", 0.0))
                    _close_a_share_rotation_position(portfolio, sym, exit_px, f"核心ETF双周轮动跌出Top{core_top_k}", cfg, closed_this_run)
        if sat_due:
            sat_target_codes = {str(x[0]["code"]) for x in sat_targets}
            for sym in list(sat_open_now):
                if sym not in sat_target_codes:
                    pos = acc["positions"].get(sym)
                    if not pos:
                        continue
                    _, px = _get_daily_and_px(sym, "stock")
                    exit_px = px if (px is not None and px > 0) else float(pos.get("last_price", 0.0))
                    _close_a_share_rotation_position(portfolio, sym, exit_px, f"卫星龙头月度轮动跌出Top{sat_top_k}", cfg, closed_this_run)

    # 6) 建仓新入选标的（按 50% 核心桶 + 50% 卫星桶各自预算等权分配）
    def _open_bucket_targets(
        targets: List[Tuple[Dict[str, str], float, float]],
        bucket_weight: float,
        top_k: int,
        source_tag: str,
        entry_tag: str,
    ) -> None:
        to_buy = [t for t in targets if str(t[0]["code"]) not in acc["positions"] and str(t[0]["code"]) not in closed_this_run]
        if not to_buy:
            return
        total_eq = calc_account_equity(acc)
        bucket_target_cap = total_eq * bucket_weight
        curr_bucket_val = sum(
            float(p["margin_used"]) + float(p.get("unrealized_pnl", 0.0))
            for p in acc["positions"].values()
            if str(p.get("source_tag") or "") == source_tag
        )
        bucket_room = max(0.0, bucket_target_cap - curr_bucket_val)
        slot_cap = bucket_target_cap / float(max(top_k, 1))

        rem = len(to_buy)
        for item, live_px, score in to_buy:
            code = str(item["code"])
            name = str(item.get("name") or code)
            atype = str(item.get("asset_type") or ("etf" if code.startswith(("5", "1")) else "stock"))
            sector = str(item.get("sector") or "")
            notional = round(min(slot_cap, bucket_room / float(max(rem, 1)), float(acc["cash"]) * 0.99), 2)
            if notional < 3000.0:
                print(f"[A股双桶轮动] 可用资金/桶预算不足（notional={notional:.0f}），跳过 {name}({code})")
                rem = max(rem - 1, 1)
                continue
            acc["cash"] = round(float(acc["cash"]) - notional, 2)
            bucket_room = max(0.0, bucket_room - notional)
            now_iso = now_bj().isoformat(timespec="seconds")
            acc["positions"][code] = {
                "market": "a_share",
                "symbol": code,
                "name": name,
                "asset_type": atype,
                "sector": sector,
                "side": "long",
                "entry_tag": entry_tag,
                "source_tag": source_tag,
                "entry_time": now_iso,
                "entry_price": round(live_px, 6),
                "last_price": round(live_px, 6),
                "init_stop": round(live_px * 0.85, 6),
                "trail_stop": round(live_px * 0.85, 6),
                "init_risk": round(live_px * 0.15, 6),
                "extreme_price": round(live_px, 6),
                "adverse_price": round(live_px, 6),
                "be_moved": False,
                "partial_tp_done": False,
                "step_lock_level": 0,
                "leverage": 1.0,
                "notional": notional,
                "margin_used": notional,
                "unrealized_pnl": 0.0,
                "entry_rr": f"Score:{score:.1f}",
                "last_checked_ts": int(time.time() * 1000),
            }
            send_wechat_push(
                f"【A股动量轮动建仓】{name} ({code})",
                [
                    f"- **策略桶**：{entry_tag}（行业 `{sector or '宽基'}`，动量得分 `{score:.2f}`，510300 > EMA{bench_ema_len}）",
                    f"- **成交参考价**：`{fmt_price(live_px)}`｜**买入金额**：`{notional:,.0f} 元`（占比 `{notional / max(total_eq, 1e-9) * 100:.1f}%`）",
                ],
                portfolio=portfolio,
            )
            rem = max(rem - 1, 1)

    if bench_healthy:
        if core_due:
            _open_bucket_targets(core_targets, core_weight, core_top_k, A_ROT_CORE_SOURCE, A_ROT_CORE_ENTRY)
        if sat_due:
            _open_bucket_targets(sat_targets, sat_weight, sat_top_k, A_ROT_SAT_SOURCE, A_ROT_SAT_ENTRY)

    if core_due:
        portfolio["a_rot_etf_last_rebalance_date"] = today_bj_str
    if sat_due:
        portfolio["a_rot_stock_last_rebalance_date"] = today_bj_str
    save_portfolio(portfolio)
    sat_labels = [f"{x[0]['name']}({x[0].get('sector', '')})" for x in sat_targets]
    print(
        f"[A股双桶轮动] 本轮调仓完成｜核心ETF目标：{[x[0]['name'] for x in core_targets]}｜"
        f"卫星龙头目标：{sat_labels}"
    )


def main() -> None:
    cfg = load_config()
    portfolio = init_or_load_portfolio(cfg)
    flush_pending_trades(portfolio)
    closed_this_run: Set[str] = set()

    if os.environ.get("TEST_PUSH", "false").lower() == "true":
        send_wechat_push(
            "【v6 双桶轮动版部署成功】交易雷达已就绪",
            [
                "- **A股双桶轮动**：50% 核心 ETF 双周轮动 + 50% 卫星龙头月度轮动（同行业限 1 只，510300 > EMA60 防守）",
                "- **美股/币圈 v5**：美股双周日线动量轮动（1x）+ 币圈 4H/1D EMA60 顺排过滤",
                "- **风控与账本**：严格 T+1 顺延、真实税费、原子写盘与实时看板同步",
            ],
            portfolio=portfolio,
        )
        save_portfolio(portfolio)
        return

    print("[1/2] 正在扫描 OKX 美股全量 & 币圈 Top40...")
    us_targets, crypto_targets = discover_okx_targets(cfg)
    spy_bull, btc_bull = get_macro_bull_flags(cfg, us_targets)

    crypto_ltf_bar = str(cfg["strategy"].get("crypto_ltf_bar", "2H"))
    crypto_htf_bar = str(cfg["strategy"].get("crypto_htf_bar", "1Dutc"))
    crypto_min_stop = float(cfg["strategy"].get("min_stop_pct_okx_crypto", 2.0))
    crypto_ema_align = bool(cfg["strategy"].get("enable_crypto_htf_ema_align", True))
    us_max_ema_dist = cfg["strategy"].get("max_entry_ema10_atr_dist_okx_us_stock", 1.5)
    a_max_ema_dist = cfg["strategy"].get("max_entry_ema10_atr_dist_a_share", 1.2)

    us_mode = str(cfg["strategy"].get("us_stock_strategy_mode", "daily_momentum_rotation"))
    for sym in list(portfolio["okx"]["positions"].keys()):
        try:
            pos_market = str(portfolio["okx"]["positions"][sym].get("market") or "okx_crypto")
            if pos_market == "okx_us_stock" and us_mode == "daily_momentum_rotation":
                continue  # 由双周日线动量轮动模块统一盯市与调仓，避免 1H 噪声止损
            pos_bar = crypto_ltf_bar if pos_market == "okx_crypto" else "1H"
            df_pos_ltf = fetch_okx_candles(sym, bar=pos_bar, limit=100)
            if df_pos_ltf is not None:
                manage_open_position(portfolio, "okx", sym, df_pos_ltf, cfg, closed_this_run)
        except Exception as exc:
            print(f"[OKX持仓异常跳过] {sym}: {exc}")
            traceback.print_exc()
        time.sleep(0.15)

    if us_mode == "daily_momentum_rotation":
        try:
            run_us_stock_daily_rotation(portfolio, us_targets, cfg, closed_this_run)
        except Exception as exc:
            print(f"[美股动量轮动异常跳过] {exc}")
            traceback.print_exc()

    us_entry_open = is_us_stock_entry_time(cfg)
    us_win = cfg["strategy"].get("us_stock_entry_window_ny", ["10:15", "15:30"])
    if not us_entry_open:
        print(f"[OKX美股] 当前美东时间 {now_ny().strftime('%a %H:%M')}，非美股常规盘开仓窗口（{us_win[0]}–{us_win[1]}），仅盯已有持仓。")

    us_min_stop = float(cfg["strategy"].get("min_stop_pct_okx_us_stock", 1.8))
    base_allow_short = bool(cfg["accounts"]["okx"]["allow_short"])
    max_new_per_run = int(cfg["accounts"]["okx"].get("max_new_entries_per_run_per_market", 2))

    scan_pairs = [("okx_crypto", crypto_targets)] if us_mode == "daily_momentum_rotation" else [("okx_us_stock", us_targets), ("okx_crypto", crypto_targets)]
    for market, target_list in scan_pairs:
        if market == "okx_us_stock" and not us_entry_open:
            continue
        new_entries_this_run = 0
        for inst_id, src_tag in target_list:
            if max_new_per_run > 0 and new_entries_this_run >= max_new_per_run:
                print(f"[{market}] 本轮已达单轮新开仓上限（{max_new_per_run} 笔），跳过剩余扫描防同向集中拥挤。")
                break
            if inst_id in portfolio["okx"]["positions"] or inst_id in closed_this_run:
                continue
            if market == "okx_us_stock" and not is_us_stock_entry_time(cfg):
                break
            try:
                base_sym = extract_okx_base(inst_id)
                allow_short_here = base_allow_short
                if market == "okx_us_stock":
                    if spy_bull or (base_sym in CRYPTO_LINKED_US_STOCKS and btc_bull):
                        allow_short_here = False
                    df_ltf = fetch_okx_candles(inst_id, bar="1H", limit=100)
                    df_htf = fetch_okx_candles(inst_id, bar="4H", limit=80)
                    min_sp = us_min_stop
                    max_ema_dist = float(us_max_ema_dist) if us_max_ema_dist is not None else None
                    req_ema_align = False
                else:
                    if btc_bull:
                        allow_short_here = False
                    df_ltf = fetch_okx_candles(inst_id, bar=crypto_ltf_bar, limit=100)
                    df_htf = fetch_okx_candles(inst_id, bar=crypto_htf_bar, limit=100)
                    min_sp = crypto_min_stop
                    max_ema_dist = None
                    req_ema_align = crypto_ema_align

                if df_ltf is not None and df_htf is not None:
                    sig = evaluate_entry_signal(
                        df_ltf,
                        df_htf,
                        allow_short_here,
                        cfg,
                        min_stop_pct=min_sp,
                        max_ema10_atr_dist=max_ema_dist,
                        require_htf_ema_align=req_ema_align,
                    )
                    if sig:
                        if open_paper_position(portfolio, "okx", market, inst_id, base_sym, src_tag, sig, cfg, asset_type="perp"):
                            new_entries_this_run += 1
            except Exception as exc:
                print(f"[OKX扫描异常跳过] {inst_id}: {exc}")
            time.sleep(0.15)

    if is_a_share_trading_time():
        a_mode = str(cfg["strategy"].get("a_share_strategy_mode", "intraday_60m"))
        if a_mode == "dual_daily_rotation":
            print("[2/2] 正在执行 A 股双桶日线动量轮动（50% 核心ETF双周 + 50% 卫星龙头月度）...")
            # 兼容旧版 60m 手动/历史持仓：非轮动持仓仍按原 60m 止损逻辑管理，绝不误删
            for code_sym in list(portfolio["a_share"]["positions"].keys()):
                pos = portfolio["a_share"]["positions"].get(code_sym)
                if not pos or is_a_share_rotation_position(pos):
                    continue  # 轮动持仓由 run_a_share_dual_daily_rotation 统一盯市与调仓
                try:
                    asset_type = str(pos.get("asset_type") or ("etf" if code_sym.startswith(("5", "1")) else "stock"))
                    _, df_ltf = fetch_a_share_klines(code_sym, asset_type)
                    if df_ltf is not None:
                        manage_open_position(portfolio, "a_share", code_sym, df_ltf, cfg, closed_this_run)
                except Exception as exc:
                    print(f"[A股旧持仓管理异常跳过] {code_sym}: {exc}")
                    traceback.print_exc()
                time.sleep(0.2)
            try:
                run_a_share_dual_daily_rotation(portfolio, cfg, closed_this_run)
            except Exception as exc:
                print(f"[A股双桶动量轮动异常跳过] {exc}")
                traceback.print_exc()
        else:
            print("[2/2] 正在扫描 A 股核心自选 & 沪深300活跃龙头 & 全市场热点 ETF...")
            a_targets = discover_a_share_targets(cfg)
            a_target_map = {t["code"]: t for t in a_targets}

            for code_sym in list(portfolio["a_share"]["positions"].keys()):
                try:
                    asset_type = a_target_map.get(code_sym, {}).get("asset_type", "etf" if code_sym.startswith(("5", "1")) else "stock")
                    _, df_ltf = fetch_a_share_klines(code_sym, asset_type)
                    if df_ltf is not None:
                        manage_open_position(portfolio, "a_share", code_sym, df_ltf, cfg, closed_this_run)
                except Exception as exc:
                    print(f"[A股持仓异常跳过] {code_sym}: {exc}")
                    traceback.print_exc()
                time.sleep(0.2)

            a_ok_cnt = 0
            a_sig_cnt = 0
            a_max_dist_val = float(a_max_ema_dist) if a_max_ema_dist is not None else None
            if is_a_share_entry_time():
                gate_ok, qualified_a = evaluate_a_share_market_gate_and_rs(a_targets, cfg)
                a_ok_cnt = len(qualified_a)
                if gate_ok:
                    for item, df_daily, df_ltf in qualified_a:
                        if not is_a_share_entry_time():
                            print("[A股开仓窗口已关闭] 跳过剩余新开仓扫描。")
                            break
                        code_sym = item["code"]
                        if code_sym in portfolio["a_share"]["positions"] or code_sym in closed_this_run:
                            continue
                        try:
                            sig = evaluate_entry_signal(
                                df_ltf,
                                df_daily,
                                False,
                                cfg,
                                same_slot_vol=True,
                                max_ema10_atr_dist=a_max_dist_val,
                            )
                            if sig:
                                a_sig_cnt += 1
                                open_paper_position(
                                    portfolio, "a_share", "a_share", code_sym, item["name"],
                                    item["source_tag"], sig, cfg, asset_type=item["asset_type"]
                                )
                        except Exception as exc:
                            print(f"[A股扫描异常跳过] {code_sym}: {exc}")
            else:
                print("[A股开仓窗口已关闭] 跳过新开仓扫描。")
            print(f"[A股扫描汇总] 目标 {len(a_targets)} 只｜通过门控与RS筛选 {a_ok_cnt} 只｜触发信号 {a_sig_cnt} 只")
    else:
        print("[2/2] 当前非 A 股交易时段，跳过 A 股扫描。")

    # 周报按 ISO 周去重，周日 >= 20:00 且本周未发过即发送，不再因 cron 延迟漏发
    dt = now_bj()
    iso_week = f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}"
    force_weekly = os.environ.get("WEEKLY_REPORT", "false").lower() == "true"
    is_sunday_window = (dt.weekday() == 6 and dt.hour >= 20)
    if force_weekly or (is_sunday_window and portfolio.get("last_weekly_report_week") != iso_week):
        generate_weekly_report(portfolio)
        if is_sunday_window:
            portfolio["last_weekly_report_week"] = iso_week

    save_portfolio(portfolio)
    try:
        import dashboard
        dashboard.refresh_dashboard(portfolio, BASE_DIR)
    except Exception as exc:
        print(f"[Dashboard Refresh Warning] {exc}")
    print("本轮扫描与模拟盘记账完成。")


if __name__ == "__main__":
    main()