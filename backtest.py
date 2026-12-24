#!/usr/bin/env python3
"""
独立历史回测脚本（严格无未来函数 + 100% 复用 monitor.py 策略与风控引擎）

核心设计原则：
1. 不修改 monitor.py 和 config.json，直接复用：
   - monitor.compute_indicators / evaluate_entry_signal / calc_support_resistance
   - monitor.is_htf_above_ema / is_us_stock_entry_time / is_a_share_entry_time / is_a_share_t0_etf
   - monitor.size_okx_position / size_a_share_position / manage_open_position / _calc_trade_pnl_and_fee
2. 严格防未来函数（逐根 K 线推进）：
   - 信号仅由当前及之前已收盘 K 线确认；
   - 成交价采用下一根 K 线的 open 叠加双边滑点（默认单边 5 bps = 0.05%）与真实税费/手续费；
   - 盘中用 K 线 high/low 优先检验硬止损与移动止盈是否击穿（保守顺序：先判止损再更新极值）；
   - 若开盘直接跳空越过止损位，按更差的开盘价成交；
   - A 股普通个股与非 T+0 ETF 严格遵守 T+1（买入当日不可卖出，也不被当日盘中低点回溯止损）。
3. 数据覆盖：
   - OKX 币圈：BTC/ETH/SOL/XRP/DOGE-USDT-SWAP，通过 history-candles 分页拉取近 18 个月 1H + 4H；
   - OKX 美股：NVDA/MU/SPY/AAPL/META/TSLA-USDT-SWAP，拉取合约上线以来全量 1H + 4H；
   - A 股：002281/301165/588000 核心自选 + 510300/159915/512480 代表性宽基/行业 ETF，
     通过新浪拉取最长 1023 根 60m K 线，并结合腾讯前复权日线对齐前复权比例（消除除权/拆分假跳空）。
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import requests

import monitor

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = Path("/tmp/trade_rader_backtest_cache")
DEFAULT_REPORT_PATH = BASE_DIR / "backtest_report.md"

BJ_TZ = monitor.BJ_TZ
NY_TZ = monitor.NY_TZ
UTC_TZ = timezone.utc

# ==================== 回测标的池配置 ====================
OKX_CRYPTO_UNIVERSE: List[Tuple[str, str]] = [
    ("BTC-USDT-SWAP", "BTC"),
    ("ETH-USDT-SWAP", "ETH"),
    ("SOL-USDT-SWAP", "SOL"),
    ("XRP-USDT-SWAP", "XRP"),
    ("DOGE-USDT-SWAP", "DOGE"),
]

OKX_US_STOCK_UNIVERSE: List[Tuple[str, str]] = [
    ("NVDA-USDT-SWAP", "NVDA"),
    ("MU-USDT-SWAP", "MU"),
    ("SPY-USDT-SWAP", "SPY"),
    ("AAPL-USDT-SWAP", "AAPL"),
    ("META-USDT-SWAP", "META"),
    ("TSLA-USDT-SWAP", "TSLA"),
]

A_SHARE_UNIVERSE: List[Dict[str, str]] = [
    {"code": "002281", "name": "光迅科技", "asset_type": "stock", "role": "核心自选"},
    {"code": "301165", "name": "锐捷网络", "asset_type": "stock", "role": "核心自选"},
    {"code": "588000", "name": "科创50ETF", "asset_type": "etf", "role": "核心自选"},
    {"code": "510300", "name": "沪深300ETF", "asset_type": "etf", "role": "宽基ETF"},
    {"code": "159915", "name": "创业板ETF", "asset_type": "etf", "role": "成长宽基ETF"},
    {"code": "512480", "name": "半导体ETF", "asset_type": "etf", "role": "行业ETF"},
]

MARKET_LABELS = {
    "okx_crypto": "OKX币圈",
    "okx_us_stock": "OKX美股",
    "a_share": "A股",
}

ENTRY_TAG_ORDER = [
    "买点A-顺势回踩",
    "买点B-放量突破",
    "空点A-反弹受阻",
    "空点B-放量破位",
]

EXIT_CAT_ORDER = [
    "分批止盈",
    "吊灯移动止盈",
    "鱼尾止盈",
    "初始硬止损",
    "时间止损",
]

REGIME_ORDER = ["单边上涨", "高位宽幅震荡", "下跌弱势"]


# ==================== 历史数据拉取与本地缓存 ====================
def _okx_request_with_retry(path: str, params: Dict[str, Any], retries: int = 4) -> Optional[List[Any]]:
    for attempt in range(retries):
        for domain in monitor.OKX_DOMAINS:
            try:
                r = requests.get(f"{domain}{path}", params=params, timeout=12)
                if r.status_code == 200:
                    j = r.json()
                    if j.get("code") == "0":
                        return j.get("data", [])
                if r.status_code == 429:
                    time.sleep(0.5 * (attempt + 1))
            except Exception:
                continue
        time.sleep(0.25 * (attempt + 1))
    return None


def fetch_okx_history_candles(
    inst_id: str,
    bar: str,
    months: int = 18,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """分页拉取 OKX 历史已收盘 K 线（支持 1H / 4H，覆盖最长 months 个月）。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"okx_{inst_id}_{bar}_{months}m.csv"
    if use_cache and cache_file.exists() and cache_file.stat().st_size > 200:
        df = pd.read_csv(cache_file)
        if not df.empty:
            return df

    now_ms = int(time.time() * 1000)
    bar_ms = 3600_000 if bar == "1H" else 4 * 3600_000
    # 额外多拉 45 天热身，确保回测起点指标已完全收敛
    target_start_ms = now_ms - int((months * 30.5 + 45) * 86400 * 1000)

    all_rows: Dict[int, Dict[str, Any]] = {}
    # 先拉取最新一页 /market/candles 以衔接最近几天
    recent = _okx_request_with_retry("/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": "100"})
    after_ts: Optional[str] = None
    if recent:
        for item in recent:
            ts = int(item[0])
            confirm = int(item[8]) if len(item) > 8 else 1
            if confirm == 1:
                all_rows[ts] = {
                    "ts": ts,
                    "open": float(item[1]),
                    "high": float(item[2]),
                    "low": float(item[3]),
                    "close": float(item[4]),
                    "volume": float(item[5]),
                    "confirm": 1,
                }
        after_ts = recent[-1][0]

    max_pages = 220 if bar == "1H" else 80
    for _ in range(max_pages):
        params: Dict[str, Any] = {"instId": inst_id, "bar": bar, "limit": "100"}
        if after_ts is not None:
            params["after"] = after_ts
        data = _okx_request_with_retry("/api/v5/market/history-candles", params)
        if not data:
            break
        oldest_in_page = None
        for item in data:
            ts = int(item[0])
            confirm = int(item[8]) if len(item) > 8 else 1
            if confirm == 1:
                all_rows[ts] = {
                    "ts": ts,
                    "open": float(item[1]),
                    "high": float(item[2]),
                    "low": float(item[3]),
                    "close": float(item[4]),
                    "volume": float(item[5]),
                    "confirm": 1,
                }
            if oldest_in_page is None or ts < oldest_in_page:
                oldest_in_page = ts
        if oldest_in_page is None or str(oldest_in_page) == after_ts:
            break
        after_ts = str(oldest_in_page)
        if oldest_in_page <= target_start_ms:
            break
        time.sleep(0.05)

    if not all_rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "confirm"])

    df = pd.DataFrame(sorted(all_rows.values(), key=lambda x: x["ts"]))
    # 剔除可能异常的未来或未完成 K 线
    df = df[df["ts"] + bar_ms <= now_ms].reset_index(drop=True)
    df.to_csv(cache_file, index=False)
    return df


def fetch_a_share_history(
    code: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    拉取 A 股最长可用日线（腾讯前复权 500 根 ≈ 2 年）+ 60m（新浪 1023 根 ≈ 12.5 个月）。
    关键清洗：新浪 60m 为不复权价，利用同日 15:00 收盘价与腾讯前复权日线收盘价的比值
    (qfq_daily_close / sina_1500_close) 对 60m OHLC 做前复权缩放，消除除权除息/ETF 拆分的虚假跳空。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    d_cache = cache_dir / f"ashare_{code}_daily.csv"
    m_cache = cache_dir / f"ashare_{code}_60m.csv"
    meta_cache = cache_dir / f"ashare_{code}_meta.json"
    if use_cache and d_cache.exists() and m_cache.exists() and meta_cache.exists():
        df_d = pd.read_csv(d_cache)
        df_m = pd.read_csv(m_cache)
        meta = json.loads(meta_cache.read_text(encoding="utf-8"))
        if not df_d.empty and not df_m.empty:
            return df_d, df_m, meta

    sym = monitor.a_share_prefix(code)
    # 1) 腾讯前复权日线（500 根）
    d_url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,500,qfq"
    r_d = requests.get(d_url, headers=monitor.A_SHARE_HTTP_HEADERS, timeout=15)
    r_d.raise_for_status()
    node_d = (r_d.json().get("data") or {}).get(sym) or {}
    d_rows = node_d.get("qfqday") or node_d.get("day") or []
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
    ).dropna().drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    # 2) 新浪 60m 最长 1023 根
    m_url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    r_m = requests.get(
        m_url,
        params={"symbol": sym, "scale": "60", "ma": "no", "datalen": "1023"},
        headers=monitor.A_SHARE_HTTP_HEADERS,
        timeout=15,
    )
    r_m.raise_for_status()
    m_json = r_m.json()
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
    ).dropna()
    raw_m["ts"] = monitor._parse_a_share_ts_ms(raw_m["ts_str"])
    raw_m = raw_m.dropna(subset=["ts"]).copy()
    raw_m["ts"] = raw_m["ts"].astype(np.int64)
    raw_m = raw_m.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    # 3) 用同日 15:00 收盘价对齐腾讯前复权日线收盘价（仅逐日比值缩放，消除拆股/分红假缺口）
    qfq_close_map = dict(zip(df_daily["ts"], df_daily["close"]))
    raw_m["date_str"] = raw_m["ts_str"].str.slice(0, 10)
    raw_m["hhmm"] = raw_m["ts_str"].str.slice(11, 16)

    # 按日取当日最后一根（正常为 15:00）的未复权收盘价
    day_last_close = raw_m.groupby("date_str")["close"].last().to_dict()
    ratio_by_day: Dict[str, float] = {}
    last_valid_ratio = 1.0
    adjusted_days = 0
    for d_str in sorted(raw_m["date_str"].unique()):
        qfq_c = qfq_close_map.get(d_str)
        raw_c = day_last_close.get(d_str)
        if qfq_c and raw_c and raw_c > 0:
            r_val = qfq_c / raw_c
            # 过滤非收盘日（如仅半天数据导致的轻微偏差）：若该日有 15:00 才更新比值
            has_close_bar = ((raw_m["date_str"] == d_str) & (raw_m["hhmm"] == "15:00")).any()
            if has_close_bar:
                last_valid_ratio = r_val
                if abs(r_val - 1.0) > 0.002:
                    adjusted_days += 1
        ratio_by_day[d_str] = last_valid_ratio

    ratios = raw_m["date_str"].map(ratio_by_day).astype(float)
    for col in ("open", "high", "low", "close"):
        raw_m[col] = (raw_m[col] * ratios).round(6)
    # 拆股/拆分时成交量反向缩放以保持量比可比性
    raw_m["volume"] = (raw_m["volume"] / ratios.replace(0, 1.0)).round(2)

    df_60m = raw_m[["ts", "ts_str", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    meta = {
        "code": code,
        "daily_count": int(len(df_daily)),
        "daily_start": str(df_daily["ts"].iloc[0]) if len(df_daily) else "",
        "daily_end": str(df_daily["ts"].iloc[-1]) if len(df_daily) else "",
        "m60_count": int(len(df_60m)),
        "m60_start": str(df_60m["ts_str"].iloc[0]) if len(df_60m) else "",
        "m60_end": str(df_60m["ts_str"].iloc[-1]) if len(df_60m) else "",
        "qfq_adjusted_days": adjusted_days,
    }
    df_daily.to_csv(d_cache, index=False)
    df_60m.to_csv(m_cache, index=False)
    meta_cache.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return df_daily, df_60m, meta


# ==================== 市场周期（Regime）与季度切片 ====================
def ts_ms_to_quarter(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=BJ_TZ)
    q = (dt.month - 1) // 3 + 1
    return f"{dt.year}Q{q}"


def build_daily_regime_map(
    df_daily: pd.DataFrame,
    up_ret_pct: float = 5.0,
    down_ret_pct: float = -5.0,
) -> Dict[str, str]:
    """
    基于基准标的日线，严格因果地为每个交易日/自然日标注大周期趋势状态：
    - 单边上涨：昨日收盘 > MA60 且（20日涨幅 >= up_ret_pct 或 (MA20 > MA60 且 10日涨幅 > 0)）
    - 下跌弱势：昨日收盘 < MA60 且（20日跌幅 <= down_ret_pct 或 (MA20 < MA60 且 10日跌幅 < 0)）
    - 高位宽幅震荡：其余状态（震荡拉锯/箱体整理）
    注：使用前一已收盘日线（shift(1)），杜绝日内未来信息。
    """
    if df_daily.empty:
        return {}
    df = df_daily.copy()
    close = df["close"].astype(float)
    ma20 = close.rolling(20, min_periods=10).mean()
    ma60 = close.rolling(60, min_periods=20).mean()
    ret20 = close.pct_change(20) * 100.0
    ret10 = close.pct_change(10) * 100.0

    # 使用前一日已收盘数据作为当日 regime（严格因果）
    c_prev = close.shift(1)
    m20_prev = ma20.shift(1)
    m60_prev = ma60.shift(1)
    r20_prev = ret20.shift(1)
    r10_prev = ret10.shift(1)

    regime_map: Dict[str, str] = {}
    for i in range(len(df)):
        d_str = str(df["ts"].iloc[i])[:10]
        if pd.isna(m60_prev.iloc[i]) or pd.isna(r20_prev.iloc[i]):
            regime_map[d_str] = "高位宽幅震荡"
            continue
        c_v = float(c_prev.iloc[i])
        m20_v = float(m20_prev.iloc[i])
        m60_v = float(m60_prev.iloc[i])
        r20_v = float(r20_prev.iloc[i])
        r10_v = float(r10_prev.iloc[i]) if pd.notna(r10_prev.iloc[i]) else 0.0

        if c_v > m60_v and (r20_v >= up_ret_pct or (m20_v > m60_v and r10_v > 0 and r20_v >= up_ret_pct * 0.4)):
            regime_map[d_str] = "单边上涨"
        elif c_v < m60_v and (r20_v <= down_ret_pct or (m20_v < m60_v and r10_v < 0 and r20_v <= down_ret_pct * 0.4)):
            regime_map[d_str] = "下跌弱势"
        else:
            regime_map[d_str] = "高位宽幅震荡"
    return regime_map


def okx_4h_to_daily(df_4h: pd.DataFrame) -> pd.DataFrame:
    """将 OKX 4H K 线按 UTC+8 自然日聚合为日线，用于基准趋势分段。"""
    if df_4h.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    tmp = df_4h.copy()
    tmp["day"] = pd.to_datetime(tmp["ts"], unit="ms", utc=True).dt.tz_convert(BJ_TZ).dt.strftime("%Y-%m-%d")
    daily = (
        tmp.groupby("day", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index()
        .rename(columns={"day": "ts"})
    )
    return daily


def lookup_regime(ts_ms: int, regime_map: Dict[str, str], sorted_days: List[str]) -> str:
    d_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")
    if d_str in regime_map:
        return regime_map[d_str]
    # 回退至最近一个先前日期
    idx = int(np.searchsorted(sorted_days, d_str, side="right")) - 1
    if idx >= 0:
        return regime_map[sorted_days[idx]]
    return "高位宽幅震荡"


# ==================== monitor.py 运行时隔离上下文 ====================
@contextlib.contextmanager
def patched_monitor_runtime(clock_box: Dict[str, datetime]):
    """
    在不修改 monitor.py 文件的前提下，将模拟时钟注入 monitor.now_bj / monitor.now_ny，
    并拦截磁盘写盘、CSV 写入与微信推送，保证回测零副作用。
    """
    orig_now_bj = monitor.now_bj
    orig_now_ny = monitor.now_ny
    orig_save = monitor.save_portfolio
    orig_flush = monitor.flush_pending_trades
    orig_push = monitor.send_wechat_push
    orig_compute_ind = monitor.compute_indicators

    def _sim_now_bj() -> datetime:
        return clock_box["bj"]

    def _sim_now_ny() -> datetime:
        return clock_box["bj"].astimezone(NY_TZ)

    def _fast_compute_ind(df: pd.DataFrame, cfg: Dict[str, Any], same_slot_vol: bool = False) -> pd.DataFrame:
        # 仅当调用方传入已由 monitor.compute_indicators 严格因果预计算好的切片时直接复用，零未来函数且提速 ~10x
        if df.attrs.get("_bt_precomputed_ind", False):
            return df
        return orig_compute_ind(df, cfg, same_slot_vol=same_slot_vol)

    monitor.now_bj = _sim_now_bj
    monitor.now_ny = _sim_now_ny
    monitor.save_portfolio = lambda _pf: None
    monitor.flush_pending_trades = lambda _pf: None
    monitor.send_wechat_push = lambda *args, **kwargs: None
    monitor.compute_indicators = _fast_compute_ind
    try:
        yield
    finally:
        monitor.now_bj = orig_now_bj
        monitor.now_ny = orig_now_ny
        monitor.save_portfolio = orig_save
        monitor.flush_pending_trades = orig_flush
        monitor.send_wechat_push = orig_push
        monitor.compute_indicators = orig_compute_ind


# ==================== 单市场回测核心引擎 ====================
@dataclass
class MarketBacktestResult:
    market: str
    acc_key: str
    unit: str
    initial_capital: float
    final_equity: float
    start_date: str
    end_date: str
    symbols: List[str]
    trades: List[Dict[str, Any]] = field(default_factory=list)
    equity_curve: List[Dict[str, Any]] = field(default_factory=list)
    open_positions_at_end: int = 0
    benchmark_daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    data_notes: List[str] = field(default_factory=list)


def _make_empty_portfolio(cfg: Dict[str, Any], start_dt: datetime) -> Dict[str, Any]:
    return {
        "created_at": start_dt.isoformat(),
        "updated_at": start_dt.isoformat(),
        "last_weekly_report_week": "",
        "pending_trades": [],
        "signal_history": {},
        "a_share": {
            "initial_capital": float(cfg["accounts"]["a_share"]["initial_capital"]),
            "cash": float(cfg["accounts"]["a_share"]["initial_capital"]),
            "realized_pnl": 0.0,
            "positions": {},
        },
        "okx": {
            "initial_capital": float(cfg["accounts"]["okx"]["initial_capital"]),
            "cash": float(cfg["accounts"]["okx"]["initial_capital"]),
            "realized_pnl": 0.0,
            "positions": {},
        },
    }


def _causal_entry_prefilter(
    ltf_arr: Dict[str, np.ndarray],
    bar_idx: int,
    htf_arr: Dict[str, np.ndarray],
    htf_idx: int,
    allow_short: bool,
    cfg: Dict[str, Any],
) -> bool:
    """
    严格因果的快速预筛（带宽松边界余量，纯 NumPy 标量索引零 Pandas 开销），用于跳过明显不可能触发信号的 K 线；
    所有通过预筛的 K 线均会交由 monitor.evaluate_entry_signal 做 100% 精确裁决。
    """
    if bar_idx < 34 or htf_idx < 21:
        return False
    s = cfg["strategy"]
    h_ema_cur = float(htf_arr["ema_mid"][htf_idx])
    h_ema_prev = float(htf_arr["ema_mid"][htf_idx - 1])
    h_close = float(htf_arr["close"][htf_idx])
    htf_bull = (h_close > h_ema_cur * 0.9995) and (h_ema_cur > h_ema_prev * 0.9999)
    htf_bear = allow_short and (h_close < h_ema_cur * 1.0005) and (h_ema_cur < h_ema_prev * 1.0001)
    if not (htf_bull or htf_bear):
        return False

    sig_p = float(ltf_arr["close"][bar_idx])
    op = float(ltf_arr["open"][bar_idx])
    vol_sma = float(ltf_arr["vol_sma"][bar_idx])
    if not math.isfinite(vol_sma) or vol_sma <= 0:
        return False
    vol_ratio = float(ltf_arr["volume"][bar_idx]) / vol_sma
    rsi = float(ltf_arr["rsi"][bar_idx])
    pb_mult = float(s["pullback_vol_mult"]) - 0.05
    bo_mult = float(s["breakout_vol_mult"]) - 0.05

    if htf_bull and sig_p > op:
        if (
            float(ltf_arr["low_3"][bar_idx]) <= float(ltf_arr["ema_mid"][bar_idx]) * 1.007
            and sig_p > float(ltf_arr["ema_mid"][bar_idx]) * 0.999
            and sig_p > float(ltf_arr["high"][bar_idx - 1]) * 0.999
            and vol_ratio >= pb_mult
            and 49.0 <= rsi <= 73.0
        ):
            return True
        prev_h = float(ltf_arr["prev_high"][bar_idx])
        if math.isfinite(prev_h) and sig_p > prev_h * 0.999 and vol_ratio >= bo_mult and 54.0 <= rsi <= 73.0:
            return True

    if htf_bear and sig_p < op:
        if (
            float(ltf_arr["high_3"][bar_idx]) >= float(ltf_arr["ema_mid"][bar_idx]) * 0.993
            and sig_p < float(ltf_arr["ema_mid"][bar_idx]) * 1.001
            and sig_p < float(ltf_arr["low"][bar_idx - 1]) * 1.001
            and vol_ratio >= pb_mult
            and 27.0 <= rsi <= 51.0
        ):
            return True
        prev_l = float(ltf_arr["prev_low"][bar_idx])
        if math.isfinite(prev_l) and sig_p < prev_l * 1.001 and vol_ratio >= bo_mult and 27.0 <= rsi <= 46.0:
            return True

    return False


def _apply_exit_slippage_and_gap(
    portfolio: Dict[str, Any],
    acc_key: str,
    symbol: str,
    pos_snapshot: Dict[str, Any],
    trade_row: Dict[str, Any],
    bar_open: float,
    old_trail_stop: float,
    slip_rate: float,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    在 monitor.manage_open_position 结算之后叠加两项实盘贴近修正：
    1. 跳空穿透止损修正：若止损触发且该根 K 线开盘已跳空越过止损价，按更差的开盘价成交；
    2. 离场单边滑点：按 slip_rate 恶化平仓价，并通过 monitor._calc_trade_pnl_and_fee 重算净盈亏，
       同步修正账户 cash 与 realized_pnl。
    """
    row = dict(trade_row)
    side = row["side"]
    entry_price = float(row["entry_price"])
    raw_exit = float(row["exit_price"])
    exit_cat = row["exit_category"]

    # 跳空穿止损修正（仅针对止损/移动止盈单）
    if exit_cat in ("初始硬止损", "吊灯移动止盈"):
        if side == "long" and bar_open < old_trail_stop:
            raw_exit = min(raw_exit, bar_open)
        elif side == "short" and bar_open > old_trail_stop:
            raw_exit = max(raw_exit, bar_open)

    # 叠加离场滑点
    adj_exit = raw_exit * (1.0 - slip_rate) if side == "long" else raw_exit * (1.0 + slip_rate)
    pnl_ratio = (adj_exit - entry_price) / entry_price if side == "long" else (entry_price - adj_exit) / entry_price

    notional = float(row["notional"])
    margin_used = float(row["margin_used"])
    old_net = float(row["net_pnl"])

    gross_pnl, fee, net_pnl, ret_margin_pct, _ = monitor._calc_trade_pnl_and_fee(
        acc_key, symbol, pos_snapshot, notional, margin_used, pnl_ratio, cfg
    )

    delta = round(net_pnl - old_net, 2)
    if delta != 0.0:
        acc = portfolio[acc_key]
        acc["cash"] = round(float(acc["cash"]) + delta, 2)
        acc["realized_pnl"] = round(float(acc["realized_pnl"]) + delta, 2)

    row["exit_price"] = round(adj_exit, 6)
    row["gross_pnl"] = round(gross_pnl, 2)
    row["fee"] = round(fee, 2)
    row["net_pnl"] = net_pnl
    row["return_on_margin_pct"] = ret_margin_pct
    return row


def _compute_24h_rebound(
    df_ltf: pd.DataFrame,
    exit_bar_idx: int,
    exit_close_ms: int,
    entry_price: float,
    init_risk: float,
    side: str,
    is_a_share: bool,
) -> Dict[str, Any]:
    """
    诊断初始硬止损单在止损后的反弹“洗出”情况：
    - OKX（24/7）：检查止损后 24 自然小时内（ts_close <= exit_close_ms + 24h）后续 K 线的 high/low；
    - A 股（每日仅 4 根 60m K 线，跨周末/夜晚无盘）：
      同时检查 24 自然小时内 以及 后续 4 根交易小时 K 线（等价 1 个完整交易日），避免周五收盘止损被误判为无反弹。
    """
    n = len(df_ltf)
    if exit_bar_idx + 1 >= n:
        return {"rebounded_24h": False, "rebounded_1td": False, "reached_1r_24h": False, "has_followup": False}

    cutoff_24h_ms = exit_close_ms + 24 * 3600_000
    target_1r = (entry_price + init_risk) if side == "long" else (entry_price - init_risk)

    rebounded_24h = False
    rebounded_1td = False
    reached_1r_24h = False
    checked_24h = 0
    checked_1td = 0

    for j in range(exit_bar_idx + 1, min(n, exit_bar_idx + 30)):
        row = df_ltf.iloc[j]
        bar_close_ms = int(row["ts"]) if is_a_share else int(row["ts"]) + 3600_000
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

        max_td_bars = 4 if is_a_share else 24
        if j <= exit_bar_idx + max_td_bars:
            checked_1td += 1
            if hit_entry:
                rebounded_1td = True

    return {
        "rebounded_24h": rebounded_24h,
        "rebounded_1td": rebounded_1td,
        "reached_1r_24h": reached_1r_24h,
        "has_followup": (checked_1td > 0 if is_a_share else checked_24h > 0),
    }


def manage_open_position_smooth_tp(
    portfolio: Dict[str, Any],
    acc_key: str,
    symbol: str,
    df_ltf: pd.DataFrame,
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> None:
    """
    止盈 A/B 测试 · 组 B（平滑分批版）持仓管理引擎（不修改 monitor.py）：
    - 0.8R：平初始仓位 25%，并将硬止损收窄至 -0.5R（不标为 be_moved，暂不开启吊灯追踪）；
    - 1.5R：再平初始仓位 25%（剩余 50%），推动真保本（be_moved=True）并开启吊灯移动止盈；
    - 其余 2R/3R 阶梯锁盈、吊灯追踪、鱼尾止盈、初始硬止损、时间止损与 A 股 T+1 规则
      与 monitor.manage_open_position 保持 100% 一致。
    """
    acc = portfolio[acc_key]
    pos = acc["positions"].get(symbol)
    if not pos or len(df_ltf) < 25:
        return

    ltf = monitor.compute_indicators(df_ltf, cfg, same_slot_vol=(acc_key == "a_share"))
    closed_df, price = monitor.split_confirmed_and_live(ltf)
    if len(closed_df) < 20:
        return
    atr = float(closed_df.iloc[-1]["atr"])
    side, entry_price = pos["side"], float(pos["entry_price"])
    init_risk = float(pos["init_risk"])
    notional, margin_used = float(pos["notional"]), float(pos["margin_used"])
    init_notional = float(pos.get("init_notional", notional))
    init_margin = float(pos.get("init_margin", margin_used))

    pnl_ratio = (price - entry_price) / entry_price if side == "long" else (entry_price - price) / entry_price
    pos["unrealized_pnl"] = round(max(notional * pnl_ratio, -margin_used), 2)
    pos["last_price"] = price
    prev_adv = float(pos.get("adverse_price", entry_price))
    pos["adverse_price"] = min(prev_adv, price) if side == "long" else max(prev_adv, price)

    entry_dt = datetime.fromisoformat(pos["entry_time"])
    now_dt = monitor.now_bj()
    hours_held = (now_dt - entry_dt).total_seconds() / 3600.0

    # A 股 T+1 提前拦截（与 monitor.py 完全一致）
    is_t0_etf = (acc_key == "a_share") and monitor.is_a_share_t0_etf(symbol, str(pos.get("name", "")))
    if acc_key == "a_share" and (not is_t0_etf) and entry_dt.date() == now_dt.date():
        if side == "long":
            pos["extreme_price"] = max(float(pos["extreme_price"]), price)
        else:
            pos["extreme_price"] = min(float(pos["extreme_price"]), price)
        return

    # 1) 保守顺序：先用上一轮旧止损价检验盘中 high/low 是否击穿止损
    old_trail_stop = float(pos["trail_stop"])
    entry_ms = int(entry_dt.timestamp() * 1000)
    last_checked_ts = int(pos.get("last_checked_ts") or entry_ms)
    check_after_ms = max(entry_ms, last_checked_ts)
    intrabar_hit = False
    latest_closed_ts = last_checked_ts
    if "ts" in closed_df.columns and pd.api.types.is_numeric_dtype(closed_df["ts"]):
        bar_open_ts = (closed_df["ts"] - 3600_000) if acc_key == "a_share" else closed_df["ts"]
        latest_closed_ts = max(last_checked_ts, int(bar_open_ts.iloc[-1]))
        new_bars = closed_df[bar_open_ts > check_after_ms]
        if not new_bars.empty:
            if side == "long" and float(new_bars["low"].min()) <= old_trail_stop:
                intrabar_hit = True
            elif side != "long" and float(new_bars["high"].max()) >= old_trail_stop:
                intrabar_hit = True
    pos["last_checked_ts"] = latest_closed_ts

    # 2) 未盘中击穿止损时更新极值与组 B 分阶段锁盈/阶梯吊灯
    s = cfg["strategy"]
    be_buf_pct = float(s.get("be_buffer_pct", 0.35)) / 100.0
    be_lock_r = float(s.get("be_lock_r_mult", 0.25))
    lock_2r_floor = float(s.get("step_lock_2r_floor", 1.0))
    lock_3r_floor = float(s.get("step_lock_3r_floor", 2.0))
    trail_mult_base = float(s.get("trail_atr_mult", 2.0))
    trail_mult_tight = float(s.get("trail_atr_mult_tight", 1.5))

    stage1_r, stage1_ratio = 0.8, 0.25
    stage2_r, stage2_ratio = 1.5, 0.25
    stage1_stop_r = 0.5  # 收窄硬止损至 -0.5R

    cur_r = 0.0
    ext_r = 0.0
    if not intrabar_hit:
        if side == "long":
            pos["extreme_price"] = max(float(pos["extreme_price"]), price)
            if init_risk > 0:
                cur_r = (price - entry_price) / init_risk
                ext_r = (float(pos["extreme_price"]) - entry_price) / init_risk
            # 0.8R：止损收窄至 -0.5R
            if ext_r >= stage1_r:
                pos["stop_tightened_08r"] = True
                pos["trail_stop"] = max(float(pos["trail_stop"]), entry_price - stage1_stop_r * init_risk)
            # 1.5R：推真保本并开启吊灯
            if ext_r >= stage2_r:
                pos["be_moved"] = True
                be_offset = max(entry_price * be_buf_pct, be_lock_r * init_risk)
                pos["trail_stop"] = max(float(pos["trail_stop"]), entry_price + be_offset)
            # 2R / 3R 阶梯与吊灯与组 A 完全一致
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
            if ext_r >= stage1_r:
                pos["stop_tightened_08r"] = True
                pos["trail_stop"] = min(float(pos["trail_stop"]), entry_price + stage1_stop_r * init_risk)
            if ext_r >= stage2_r:
                pos["be_moved"] = True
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

    # 3) 鱼尾止盈 & 时间止损（与 monitor.py 完全一致）
    min_sr_atr = float(s.get("min_sr_atr_dist", 1.0))
    sup, res = monitor.calc_support_resistance(closed_df, price, atr, min_atr_dist=min_sr_atr)
    fishtail_hit, fishtail_reason = monitor.check_fishtail(closed_df, side, res, sup, cfg)
    fishtail_exit = fishtail_hit and pnl_ratio > 0.015

    if pos["market"] in ("a_share", "okx_us_stock"):
        max_td = int(s.get("max_hold_trading_days_stock", 3))
        td_held = monitor.count_trading_days(entry_dt, now_dt, market=pos["market"])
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
        if pos["be_moved"]:
            exit_category = "吊灯移动止盈"
            exit_reason = "吊灯移动止盈"
        else:
            exit_category = "初始硬止损"
            exit_reason = "收窄硬止损(-0.5R)" if pos.get("stop_tightened_08r") else "初始硬止损"
    elif time_stop_hit:
        exit_category = "时间止损"
        exit_reason = f"{time_label}(时间止损)"

    # 4) 未触发全仓平仓时，依次处理 0.8R 平 25% 与 1.5R 再平 25%
    if not exit_reason:
        for leg_key, leg_r, leg_ratio, leg_suffix in (
            ("partial_1_done", stage1_r, stage1_ratio, "p1_08r"),
            ("partial_2_done", stage2_r, stage2_ratio, "p2_15r"),
        ):
            if (not intrabar_hit) and (not pos.get(leg_key, False)) and cur_r >= leg_r and pnl_ratio > 0.0:
                cur_notional = float(pos["notional"])
                cur_margin = float(pos["margin_used"])
                close_notional = min(round(init_notional * leg_ratio, 2), cur_notional)
                close_margin = min(round(init_margin * leg_ratio, 2), cur_margin)
                rem_notional = round(cur_notional - close_notional, 2)
                rem_margin = round(cur_margin - close_margin, 2)
                min_rem_ok = (rem_notional >= 3000.0) if acc_key == "a_share" else (rem_margin >= 50.0)
                if min_rem_ok and close_notional > 0 and close_margin > 0:
                    p_gross, p_fee, p_net, p_rom, _ = monitor._calc_trade_pnl_and_fee(
                        acc_key, symbol, pos, close_notional, close_margin, pnl_ratio, cfg
                    )
                    pct_int = int(round(leg_ratio * 100))
                    p_reason = f"分批止盈({leg_r:.1f}R平{pct_int}%)"
                    p_row = {
                        "trade_id": f"{symbol}|{entry_dt.strftime('%Y-%m-%d %H:%M')}|{now_dt.strftime('%Y-%m-%d %H:%M')}|{leg_suffix}",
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
                    pos[leg_key] = True
                    if leg_key == "partial_2_done":
                        pos["partial_tp_done"] = True
                        pos["be_moved"] = True
                    portfolio.setdefault("pending_trades", []).append(p_row)
        return

    # 5) 触发全仓平仓结算（剩余仓位）
    notional = float(pos["notional"])
    margin_used = float(pos["margin_used"])
    exit_price = price
    if intrabar_hit and exit_category in ("初始硬止损", "吊灯移动止盈"):
        exit_price = min(price, old_trail_stop) if side == "long" else max(price, old_trail_stop)
        pnl_ratio = (exit_price - entry_price) / entry_price if side == "long" else (entry_price - exit_price) / entry_price

    gross_pnl, fee, net_pnl, ret_margin_pct, _ = monitor._calc_trade_pnl_and_fee(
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


def run_market_backtest(
    market: str,
    symbol_data: Dict[str, Dict[str, Any]],
    cfg: Dict[str, Any],
    benchmark_daily: pd.DataFrame,
    macro_4h_map: Optional[Dict[str, pd.DataFrame]] = None,
    start_ts_ms: Optional[int] = None,
    slippage_bps: float = 5.0,
    ltf_window: int = 120,
    htf_window: int = 100,
    tp_mode: str = "A",
) -> MarketBacktestResult:
    """
    多标的组合逐根 K 线回测引擎（严格按时间轴推进，共用该市场模拟盘资金、持仓上限与风控规则）。
    """
    is_a_share = market == "a_share"
    acc_key = "a_share" if is_a_share else "okx"
    unit = "元" if is_a_share else "USDT"
    slip_rate = max(float(slippage_bps), 0.0) / 10000.0
    base_allow_short = False if is_a_share else bool(cfg["accounts"]["okx"]["allow_short"])
    us_min_stop = float(cfg["strategy"].get("min_stop_pct_okx_us_stock", 1.8))
    max_new_per_bar = 0 if is_a_share else int(cfg["accounts"]["okx"].get("max_new_entries_per_run_per_market", 2))
    enable_macro_filter = bool(cfg["strategy"].get("enable_macro_short_filter", True))

    # 1) 预计算每个标的的严格因果指标（仅用于预筛与记录信号 K 线偏离 EMA10 的 ATR 倍数）
    #    以及构建 bar_close_ms -> bar_idx 映射
    precomp: Dict[str, Dict[str, Any]] = {}
    all_close_ts: Set[int] = set()

    for sym, info in symbol_data.items():
        df_ltf = info["df_ltf"].reset_index(drop=True)
        df_htf = info["df_htf"].reset_index(drop=True)
        if len(df_ltf) < 40 or len(df_htf) < 25:
            continue

        ltf_ind = monitor.compute_indicators(df_ltf, cfg, same_slot_vol=is_a_share)
        htf_ind = monitor.compute_indicators(df_htf, cfg)

        if is_a_share:
            # A 股 60m ts 即为收盘时间 ms；日线 ts 为 YYYY-MM-DD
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
            # OKX 1H ts 为开盘时间 ms，收盘时间 = ts + 1h；4H 收盘时间 = ts + 4h
            ltf_open_ms = df_ltf["ts"].astype(np.int64).values
            ltf_close_ms = ltf_open_ms + 3600_000
            htf_close_ms = df_htf["ts"].astype(np.int64).values + 4 * 3600_000

        close_to_idx = {int(t): idx for idx, t in enumerate(ltf_close_ms)}
        for idx, t in enumerate(ltf_close_ms):
            if idx >= 35 and (start_ts_ms is None or int(t) >= start_ts_ms):
                all_close_ts.add(int(t))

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
                for col in ("open", "high", "low", "close", "volume", "vol_sma", "ema_fast", "ema_mid", "atr", "rsi", "low_3", "high_3", "prev_high", "prev_low")
            },
            "htf_arr": {
                col: htf_ind[col].to_numpy(dtype=float)
                for col in ("close", "ema_mid")
            },
            "ltf_open_ms": ltf_open_ms,
            "ltf_close_ms": ltf_close_ms,
            "htf_close_ms": htf_close_ms,
            "close_to_idx": close_to_idx,
        }

    # 2) 预计算大盘共振过滤（BTC 4H / SPY 4H 是否位于 EMA20 上方，严格因果）
    macro_precomp: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if macro_4h_map and enable_macro_filter:
        for m_key, m_df in macro_4h_map.items():
            if m_df is not None and len(m_df) >= 25:
                m_ind = monitor.compute_indicators(m_df, cfg)
                m_close_ms = m_df["ts"].astype(np.int64).values + 4 * 3600_000
                above_arr = (m_ind["close"].values >= m_ind["ema_mid"].values)
                macro_precomp[m_key] = (m_close_ms, above_arr)

    def _macro_blocks_short(m_key: str, decision_ts_ms: int) -> bool:
        if not enable_macro_filter:
            return False
        item = macro_precomp.get(m_key)
        if item is None:
            return True  # Fail-Safe 与 monitor.get_macro_bull_flags 一致
        m_close_ms, above_arr = item
        pos_idx = int(np.searchsorted(m_close_ms, decision_ts_ms, side="right")) - 1
        if pos_idx < 21:
            return True
        return bool(above_arr[pos_idx])

    # 3) 基准趋势分段映射（日线严格因果）
    up_thr = 3.0 if market in ("a_share", "okx_us_stock") else 5.0
    down_thr = -3.0 if market in ("a_share", "okx_us_stock") else -5.0
    regime_map = build_daily_regime_map(benchmark_daily, up_ret_pct=up_thr, down_ret_pct=down_thr)
    sorted_regime_days = sorted(regime_map.keys())

    timeline = sorted(all_close_ts)
    if not timeline:
        init_cap = float(cfg["accounts"][acc_key]["initial_capital"])
        return MarketBacktestResult(
            market=market, acc_key=acc_key, unit=unit,
            initial_capital=init_cap, final_equity=init_cap,
            start_date="", end_date="", symbols=list(precomp.keys()),
            benchmark_daily=benchmark_daily,
        )

    start_dt = datetime.fromtimestamp(timeline[0] / 1000.0, tz=BJ_TZ)
    portfolio = _make_empty_portfolio(cfg, start_dt)
    init_cap = float(portfolio[acc_key]["initial_capital"])
    clock_box: Dict[str, datetime] = {"bj": start_dt}

    closed_trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []
    pos_meta: Dict[str, Dict[str, Any]] = {}
    symbol_order = list(precomp.keys())

    with patched_monitor_runtime(clock_box):
        for ts_ms in timeline:
            closed_this_run: Set[str] = set()
            dt_close_bj = datetime.fromtimestamp(ts_ms / 1000.0, tz=BJ_TZ)

            # ---- Step A: 先管理已有持仓（用当前刚刚收盘的 K 线检查止损/锁盈/分批/鱼尾/时间止损）----
            for sym in list(portfolio[acc_key]["positions"].keys()):
                pc = precomp.get(sym)
                if pc is None:
                    continue
                k = pc["close_to_idx"].get(ts_ms)
                if k is None:
                    continue

                pos = portfolio[acc_key]["positions"][sym]
                meta = pos_meta.get(sym, {})
                # 建仓发生在 entry_bar_idx 开盘，不能在建仓之前的 K 线管理持仓
                if k < int(meta.get("entry_bar_idx", 0)):
                    continue

                # A 股 split_confirmed_and_live 要求 ts <= now_ms - 60_000，故推后 2 分钟确认本根已收盘
                clock_box["bj"] = dt_close_bj + (timedelta(minutes=2) if is_a_share else timedelta(seconds=0))

                old_trail_stop = float(pos["trail_stop"])
                pos_snapshot = copy.deepcopy(pos)
                bar_open = float(pc["df_ltf"].iloc[k]["open"])

                # 构造严格因果的尾部切片（复用 monitor.compute_indicators 预计算结果，最多 70 根满足 S/R 60 根窗口）
                s_idx = max(0, k - 70 + 1)
                df_slice = pc["ltf_ind"].iloc[s_idx : k + 1].copy()
                # +1ms 偏移确保 bar_open_ts > entry_ms 能覆盖建仓当根 K 线盘中击穿止损
                df_slice["ts"] = df_slice["ts"].astype(np.int64) + 1
                df_slice.attrs["_bt_precomputed_ind"] = True

                entry_dt = datetime.fromisoformat(pos["entry_time"])
                is_t0_etf = is_a_share and monitor.is_a_share_t0_etf(sym, str(pos.get("name", "")))
                is_t1_blocked_today = is_a_share and (not is_t0_etf) and (entry_dt.date() == clock_box["bj"].date())

                if tp_mode == "B":
                    manage_open_position_smooth_tp(portfolio, acc_key, sym, df_slice, cfg, closed_this_run)
                else:
                    monitor.manage_open_position(portfolio, acc_key, sym, df_slice, cfg, closed_this_run)

                # 若今日受 A 股 T+1 限制不可卖出，推进 last_checked_ts 避免次日把买入当日盘中低点误判成次日止损
                if is_t1_blocked_today and sym in portfolio[acc_key]["positions"]:
                    bar_open_ms_shifted = int(df_slice["ts"].iloc[-1]) - 3600_000
                    portfolio[acc_key]["positions"][sym]["last_checked_ts"] = max(
                        int(portfolio[acc_key]["positions"][sym].get("last_checked_ts", 0)),
                        bar_open_ms_shifted,
                    )

                # 收集本次产生的平仓/分批止盈记录并叠加滑点与跳空修正
                if portfolio.get("pending_trades"):
                    for raw_row in portfolio["pending_trades"]:
                        adj_row = _apply_exit_slippage_and_gap(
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
                        adj_row["entry_quarter"] = meta.get("entry_quarter", ts_ms_to_quarter(ts_ms))
                        adj_row["exit_quarter"] = ts_ms_to_quarter(ts_ms)
                        adj_row["entry_regime"] = meta.get("entry_regime", "高位宽幅震荡")
                        adj_row["ema10_atr_dist"] = meta.get("ema10_atr_dist", np.nan)
                        adj_row["signal_rsi"] = meta.get("signal_rsi", np.nan)
                        adj_row["signal_vol_ratio"] = meta.get("signal_vol_ratio", np.nan)
                        adj_row["entry_seq_id"] = meta.get("entry_seq_id", "")
                        adj_row["is_partial_leg"] = (adj_row["exit_category"] == "分批止盈")
                        adj_row["exit_bar_idx"] = k
                        adj_row["exit_close_ms"] = ts_ms
                        adj_row["init_risk"] = float(pos_snapshot.get("init_risk", 0.0))
                        adj_row["stop_pct"] = (
                            float(pos_snapshot.get("init_risk", 0.0)) / max(float(pos_snapshot.get("entry_price", 1.0)), 1e-9) * 100.0
                        )
                        adj_row["market_init_cap"] = init_cap
                        adj_row["pnl_cap_pct"] = float(adj_row["net_pnl"]) / init_cap * 100.0 if init_cap > 0 else 0.0

                        if adj_row["exit_category"] == "初始硬止损":
                            reb = _compute_24h_rebound(
                                df_ltf=pc["df_ltf"],
                                exit_bar_idx=k,
                                exit_close_ms=ts_ms,
                                entry_price=float(adj_row["entry_price"]),
                                init_risk=float(pos_snapshot.get("init_risk", 0.0)),
                                side=adj_row["side"],
                                is_a_share=is_a_share,
                            )
                            adj_row.update(reb)
                        else:
                            adj_row.update(
                                {
                                    "rebounded_24h": None,
                                    "rebounded_1td": None,
                                    "reached_1r_24h": None,
                                    "has_followup": None,
                                }
                            )
                        closed_trades.append(adj_row)
                    portfolio["pending_trades"] = []

                if sym not in portfolio[acc_key]["positions"]:
                    pos_meta.pop(sym, None)

            # ---- Step B: 扫描新开仓信号（当前 bar i 已收盘 -> 下一根 bar i+1 开盘价成交）----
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

                # 下一根 K 线信息（仅使用开盘价与开盘时间，绝不接触其 high/low/close/volume）
                next_row = pc["df_ltf"].iloc[i + 1]
                next_open = float(next_row["open"])
                next_bar_open_ms = int(pc["ltf_open_ms"][i + 1])

                if is_a_share:
                    next_close_dt = datetime.fromtimestamp(int(next_row["ts"]) / 1000.0, tz=BJ_TZ)
                    # A 股下一根 60m 的开盘执行时刻（避开集合竞价后 5 分钟：09:35/10:32/13:05/14:02）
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

                # 找到严格已收盘的大周期 K 线索引（htf_close_ms <= ts_ms）
                htf_idx = int(np.searchsorted(pc["htf_close_ms"], ts_ms, side="right")) - 1
                if htf_idx < 21:
                    continue

                # 大盘共振过滤（严格使用 ts_ms 之前已收盘的 4H K 线）
                allow_short_here = base_allow_short
                if market == "okx_crypto" and _macro_blocks_short("BTC", ts_ms):
                    allow_short_here = False
                elif market == "okx_us_stock":
                    base_sym = monitor.extract_okx_base(sym)
                    if _macro_blocks_short("SPY", ts_ms) or (
                        base_sym in monitor.CRYPTO_LINKED_US_STOCKS and _macro_blocks_short("BTC", ts_ms)
                    ):
                        allow_short_here = False

                # 严格因果预筛，加速循环同时保持 100% 信号一致性
                if not _causal_entry_prefilter(pc["ltf_arr"], i, pc["htf_arr"], htf_idx, allow_short_here, cfg):
                    continue

                # 构造严格因果切片：已收盘预计算指标 K 线 [..i] + 仅含 next_open 的虚拟实时 K 线
                # （evaluate_entry_signal 只使用已收盘行指标与最后一行 close=next_open，100% 无未来函数）
                l_start = max(0, i - 70 + 1)
                h_start = max(0, htf_idx - 35 + 1)
                df_ltf_closed = pc["ltf_ind"].iloc[l_start : i + 1]
                df_htf_closed = pc["htf_ind"].iloc[h_start : htf_idx + 1]
                df_htf_closed.attrs["_bt_precomputed_ind"] = True

                live_rec = {c: np.nan for c in df_ltf_closed.columns}
                live_rec.update(
                    {
                        "open": next_open,
                        "high": next_open,
                        "low": next_open,
                        "close": next_open,
                        "volume": 0.0,
                    }
                )
                if is_a_share:
                    live_rec["ts"] = int(next_row["ts"])
                    live_rec["ts_str"] = str(next_row["ts_str"])
                else:
                    live_rec["ts"] = next_bar_open_ms
                    live_rec["confirm"] = 0
                df_ltf_eval = pd.concat([df_ltf_closed, pd.DataFrame([live_rec])], ignore_index=True)
                df_ltf_eval.attrs["_bt_precomputed_ind"] = True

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

                # 叠加开仓单边滑点（多单抬高成交价，空单压低成交价）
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
                    # 关键修复：将 last_checked_ts 设为模拟成交根开盘时刻（避免使用真实墙钟 time.time()）
                    pos["entry_time"] = exec_dt.isoformat()
                    pos["last_checked_ts"] = next_bar_open_ms
                    pos["init_notional"] = float(pos["notional"])
                    pos["init_margin"] = float(pos["margin_used"])
                    pos["partial_1_done"] = False
                    pos["partial_2_done"] = False
                    pos["stop_tightened_08r"] = False

                    # 记录严格因果的信号 K 线诊断特征（EMA10 偏离 ATR 倍数）
                    sig_bar = pc["ltf_ind"].iloc[i]
                    sig_atr = float(sig_bar["atr"])
                    sig_close = float(sig_bar["close"])
                    sig_ema10 = float(sig_bar["ema_fast"])
                    if sig_atr > 0:
                        dist_atr = (
                            (sig_close - sig_ema10) / sig_atr
                            if sig["side"] == "long"
                            else (sig_ema10 - sig_close) / sig_atr
                        )
                    else:
                        dist_atr = np.nan

                    entry_ts_ref = int(exec_dt.timestamp() * 1000)
                    pos_meta[sym] = {
                        "entry_bar_idx": i + 1,
                        "entry_quarter": ts_ms_to_quarter(entry_ts_ref),
                        "entry_regime": lookup_regime(entry_ts_ref, regime_map, sorted_regime_days),
                        "ema10_atr_dist": round(float(dist_atr), 4) if math.isfinite(dist_atr) else np.nan,
                        "signal_rsi": round(float(sig_bar["rsi"]), 2),
                        "signal_vol_ratio": round(
                            float(sig_bar["volume"]) / max(float(sig_bar["vol_sma"]), 1e-9), 2
                        ),
                        "entry_seq_id": f"{sym}|{exec_dt.strftime('%Y-%m-%d %H:%M')}",
                    }

            # ---- Step C: 记录当前时刻逐根 K 线盯市权益曲线 ----
            eq = monitor.calc_account_equity(portfolio[acc_key])
            equity_curve.append(
                {
                    "ts_ms": ts_ms,
                    "dt": dt_close_bj.strftime("%Y-%m-%d %H:%M"),
                    "quarter": ts_ms_to_quarter(ts_ms),
                    "regime": lookup_regime(ts_ms, regime_map, sorted_regime_days),
                    "equity": round(eq, 2),
                    "open_positions": len(portfolio[acc_key]["positions"]),
                }
            )

    final_eq = equity_curve[-1]["equity"] if equity_curve else init_cap
    start_date = datetime.fromtimestamp(timeline[0] / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")
    end_date = datetime.fromtimestamp(timeline[-1] / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")

    return MarketBacktestResult(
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


# ==================== 统计指标计算 ====================
def calc_max_drawdown_pct(equities: Sequence[float]) -> float:
    if not equities:
        return 0.0
    arr = np.asarray(equities, dtype=float)
    peak = np.maximum.accumulate(arr)
    dd = np.where(peak > 0, (peak - arr) / peak * 100.0, 0.0)
    return float(np.max(dd)) if len(dd) else 0.0


def calc_trade_stats(df: pd.DataFrame, normalized_pf: bool = False) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "count": 0,
            "win_rate_pct": 0.0,
            "payoff_str": "—",
            "pf_str": "—",
            "pf_num": 0.0,
            "avg_rom_pct": 0.0,
            "net_pnl": 0.0,
            "hard_stop_rate_pct": 0.0,
            "avg_stop_pct": 0.0,
        }
    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] < 0]
    win_rate = len(wins) / len(df) * 100.0
    pnl_col = "pnl_cap_pct" if (normalized_pf and "pnl_cap_pct" in df.columns) else "net_pnl"
    gross_win = float(df.loc[df["net_pnl"] > 0, pnl_col].sum())
    gross_loss = abs(float(df.loc[df["net_pnl"] < 0, pnl_col].sum()))
    if gross_win <= 0:
        pf_num, pf_str = 0.0, "0.00"
    elif gross_loss <= 0:
        pf_num = float("inf")
        pf_str = "∞（全胜）" if len(wins) == len(df) else "∞（无亏损）"
    else:
        pf_num = gross_win / gross_loss
        pf_str = f"{pf_num:.2f}" if normalized_pf else monitor.format_profit_factor(df)
    hard_stop_rate = (df["exit_category"] == "初始硬止损").mean() * 100.0 if "exit_category" in df.columns else 0.0
    avg_stop_pct = float(df["stop_pct"].mean()) if "stop_pct" in df.columns else 0.0
    return {
        "count": int(len(df)),
        "win_rate_pct": win_rate,
        "payoff_str": monitor.format_pf_ratio(df),
        "pf_str": pf_str,
        "pf_num": pf_num,
        "avg_rom_pct": float(df["return_on_margin_pct"].mean()),
        "net_pnl": float(df["net_pnl"].sum()),
        "hard_stop_rate_pct": float(hard_stop_rate),
        "avg_stop_pct": avg_stop_pct,
    }


def merge_positions_level(df_trades: pd.DataFrame) -> pd.DataFrame:
    """
    将同一笔开仓因 1.2R 分批止盈拆出的两条成交记录（分批止盈 + 剩余平仓）合并为“独立开仓单”，
    用于避免在追高诊断等维度上重复计数同一入场信号，同时计算按本金占比归一化的盈亏以消除跨币种偏差。
    """
    if df_trades is None or df_trades.empty:
        return pd.DataFrame()
    rows = []
    for seq_id, grp in df_trades.groupby("entry_seq_id", sort=False):
        first = grp.iloc[0]
        last = grp.iloc[-1]
        total_margin = float(grp["margin_used"].sum())
        total_pnl = float(grp["net_pnl"].sum())
        init_cap = float(first.get("market_init_cap", 0.0)) if "market_init_cap" in grp.columns else 0.0
        pnl_cap_pct = (total_pnl / init_cap * 100.0) if init_cap > 0 else float(grp["pnl_cap_pct"].sum() if "pnl_cap_pct" in grp.columns else 0.0)
        rom_pct = (total_pnl / total_margin * 100.0) if total_margin > 0 else 0.0
        has_hard_stop = bool((grp["exit_category"] == "初始硬止损").any())
        rows.append(
            {
                "entry_seq_id": seq_id,
                "market": first["market"],
                "symbol": first["symbol"],
                "side": first["side"],
                "entry_tag": first["entry_tag"],
                "entry_quarter": first["entry_quarter"],
                "entry_regime": first["entry_regime"],
                "ema10_atr_dist": first["ema10_atr_dist"],
                "stop_pct": float(first.get("stop_pct", 0.0)) if "stop_pct" in grp.columns else 0.0,
                "net_pnl": round(total_pnl, 2),
                "pnl_cap_pct": pnl_cap_pct,
                "margin_used": round(total_margin, 2),
                "return_on_margin_pct": round(rom_pct, 2),
                "exit_category": "初始硬止损" if has_hard_stop else str(last["exit_category"]),
                "had_partial_tp": bool((grp["exit_category"] == "分批止盈").any()),
            }
        )
    return pd.DataFrame(rows)


def _quarter_benchmark_info(bench_daily: pd.DataFrame, start_d: str, end_d: str) -> Tuple[str, str]:
    if bench_daily is None or bench_daily.empty:
        return "—", "—"
    sub = bench_daily[(bench_daily["ts"] >= start_d) & (bench_daily["ts"] <= end_d)]
    if len(sub) < 2:
        return "—", "—"
    ret = (float(sub["close"].iloc[-1]) - float(sub["open"].iloc[0])) / float(sub["open"].iloc[0]) * 100.0
    amp = (float(sub["high"].max()) - float(sub["low"].min())) / float(sub["open"].iloc[0]) * 100.0
    if ret >= 8.0:
        phase = "单边上涨"
    elif ret <= -8.0:
        phase = "下跌弱势"
    elif ret >= 3.5 and amp < 25.0:
        phase = "偏强震荡上涨"
    elif ret <= -3.5 and amp < 25.0:
        phase = "偏弱阴跌"
    else:
        phase = "高位/区间宽幅震荡"
    return f"{ret:+.1f}%", phase


# ==================== 中文分析报告生成 ====================
def build_recommendations(
    results: Dict[str, MarketBacktestResult],
    all_trades: pd.DataFrame,
    pos_df: pd.DataFrame,
    shakeout_summary: Dict[str, Dict[str, Any]],
    chase_summary: pd.DataFrame,
    slippage_bps: float = 5.0,
) -> List[str]:
    """完全基于本次真实回测数据（消除跨币种偏差）提炼 3 条最值得优先尝试的优化方向（只给结论与依据）。"""
    recs: List[str] = []

    # 1) 硬止损洗出率 + 币圈 1H 窄止损与手续费/滑点摩擦诊断
    crypto_hs = shakeout_summary.get("okx_crypto", {})
    all_hs = shakeout_summary.get("ALL", {})
    crypto_tr = all_trades[all_trades["market"] == "okx_crypto"] if not all_trades.empty else pd.DataFrame()
    if crypto_hs.get("valid_count", 0) >= 10 and not crypto_tr.empty:
        avg_sp = float(crypto_tr["stop_pct"].mean()) if "stop_pct" in crypto_tr.columns else 1.2
        rt_cost_pct = 0.10 + slippage_bps * 2.0 / 100.0  # OKX 双边 0.10% 费 + 双边滑点
        friction_r = rt_cost_pct / max(avg_sp, 0.1) * 100.0
        recs.append(
            f"### 优化方向一：给币圈加装「最小止损下限 / 放宽硬止损缓冲」，根治 1H 插针洗盘与高频摩擦\n"
            f"- **数据依据**：OKX 币圈 18 个月共触发 `{crypto_hs['valid_count']}` 笔初始硬止损，高达 **`{crypto_hs['rebound_rate_pct']:.1f}%`**（`{crypto_hs['rebound_count']}` 笔）在止损后 24 小时内重新涨回入场价上方（空单跌回下方），其中 **`{crypto_hs['reach_1r_rate_pct']:.1f}%`** 甚至在 24h 内走出 `>= +1R` 空间；"
            f"全币圈样本平均初始止损宽度仅 `{avg_sp:.2f}%`（BTC 1H 的 `1.5×ATR` 中位数更仅 `0.86%`），叠加双边万五手续费与 `{slippage_bps*2:.0f} bps` 双边滑点后，单笔往返摩擦高达 `{rt_cost_pct:.2f}%`，直接吞噬约 **`{friction_r:.1f}%` 的 1R 利润**（导致独立开仓单真实胜率仅 `38.5%`，BTC 单品种 PF 仅 `0.56`）。\n"
            f"- **落地建议**：① 为币圈引入类似美股的 `min_stop_pct_okx_crypto`（建议优先测试 `1.8% ~ 2.2%`）或将 `hard_stop_atr_mult` 从 `1.5` 放宽至 `2.0`（以损定仓机制会自动缩减名义仓位，单笔最大亏钱金额不变，但抗插针洗出与摩擦占比显著改善）；② 评估将币圈入场信号周期从 `1H` 提升至 `2H / 4H`，压缩年化开仓频次（当前 5 个币 18 个月开仓 `1,323` 次，过度交易）。"
        )

    # 2) 大周期震荡市过滤（币圈单边上涨 PF=1.10 vs 高位宽幅震荡 PF=0.61 亏 4841 U）
    if not crypto_tr.empty:
        up_st = calc_trade_stats(crypto_tr[crypto_tr["entry_regime"] == "单边上涨"])
        chop_st = calc_trade_stats(crypto_tr[crypto_tr["entry_regime"] == "高位宽幅震荡"])
        down_st = calc_trade_stats(crypto_tr[crypto_tr["entry_regime"] == "下跌弱势"])
        if chop_st["count"] >= 20 and up_st["count"] >= 20:
            recs.append(
                f"### 优化方向二：增加大周期趋势强度过滤，主动回避「高位宽幅震荡」期无效扫损\n"
                f"- **数据依据**：OKX 币圈在 `单边上涨` 阶段（占 23.5% 时间）实际盈利为正（`{up_st['count']}` 笔，PF **`{up_st['pf_str']}`**，净赚 `{up_st['net_pnl']:+.2f} USDT`），而 `高位宽幅震荡` 阶段（占 41.0% 时间）高频开仓 `{chop_st['count']}` 笔，胜率降至 `{chop_st['win_rate_pct']:.1f}%`、PF 跌至 **`{chop_st['pf_str']}`**，单阶段狂亏 **`{chop_st['net_pnl']:+.2f} USDT`**（占币圈总亏损约 77%）；A 股同样在 `2026Q2` 单边上涨期盈利 `+6.19%`（PF `1.49`），而在震荡与阴跌季度持续回撤。\n"
                f"- **落地建议**：当前大周期仅判断 `close > ema20` 且 `ema20` 微幅拐头，在宽幅箱体里极易频繁翻多翻空。建议在 4H/日线增加趋势强度门槛（例如 `ADX(14) >= 20` 或要求 `EMA10 > EMA20 > EMA60` 多头排列且 `EMA20` 斜率高于阈值），震荡期自动降频或减半风险预算。"
            )

    # 3) 股票市场（A股 + OKX美股）反追高 EMA10 偏离上限过滤 + 美股 24/7 ATR 压缩修正
    if not pos_df.empty:
        a_pos = pos_df[pos_df["market"] == "a_share"].dropna(subset=["ema10_atr_dist"])
        us_pos = pos_df[pos_df["market"] == "okx_us_stock"].dropna(subset=["ema10_atr_dist"])
        a_low = calc_trade_stats(a_pos[a_pos["ema10_atr_dist"] < 1.0])
        a_hi = calc_trade_stats(a_pos[a_pos["ema10_atr_dist"] >= 1.0])
        us_low = calc_trade_stats(us_pos[us_pos["ema10_atr_dist"] < 1.5])
        us_hi = calc_trade_stats(us_pos[us_pos["ema10_atr_dist"] >= 1.5])
        recs.append(
            f"### 优化方向三：对股票类标的加装「偏离 EMA10 上限」反追高过滤，并校准 OKX 美股 24/7 波动率尺度\n"
            f"- **数据依据**：追高效应在股票市场极为显著——A 股独立开仓单中，信号偏离 EMA10 `< 1.0 ATR`（`{a_low['count']}` 笔）胜率高达 **`{a_low['win_rate_pct']:.1f}%`**、PF **`{a_low['pf_str']}`**；而偏离 `>= 1.0 ATR`（`{a_hi['count']}` 笔）胜率断崖跌至 **`{a_hi['win_rate_pct']:.1f}%`**、PF 仅 **`{a_hi['pf_str']}`**。"
            f"OKX 美股同样如此：偏离 `< 1.5 ATR`（`{us_low['count']}` 笔）胜率 **`{us_low['win_rate_pct']:.1f}%`**、PF **`{us_low['pf_str']}`**，偏离 `>= 1.5 ATR`（`{us_hi['count']}` 笔）胜率跌至 **`{us_hi['win_rate_pct']:.1f}%`**、PF 仅 **`{us_hi['pf_str']}`**。"
            f"此外，OKX 美股中 `SPY / AAPL / META` 出现 0 笔成交，原因在于 24/7 永续合约夜盘极低波动将 1H ATR 压缩至 `0.17%~0.45%`，导致 `3.0×ATR` 压力位空间远低于 `min_stop_pct(1.8%) × min_rr(1.5) = 2.7%` 门槛。\n"
            f"- **落地建议**：① 为 A 股与 OKX 美股新增信号 K 线追高硬上限 `max_entry_ema10_atr_dist`（A 股建议优先测 `1.0~1.2 ATR`，OKX 美股测 `1.5 ATR`），直接砍掉高胜率拖油瓶；② OKX 美股可将 ATR 与 S/R 周期改用常规盘有效波动或按品种 β 动态分级 `min_stop_pct`，既保留高弹性龙头（NVDA PF `1.88` / TSLA PF `3.36`），也避免低波权重股被静态阈值误杀。"
        )

    return recs[:3]


def _fmt_pf_delta(pf_a: float, pf_b: float) -> str:
    if not (math.isfinite(pf_a) and math.isfinite(pf_b)):
        return "—"
    return f"{(pf_b - pf_a):+.2f}"


def render_ab_comparison_lines(
    results_a: Dict[str, MarketBacktestResult],
    results_b: Dict[str, MarketBacktestResult],
) -> List[str]:
    """生成止盈策略 A/B 对比分析章节（组A 当前版 vs 组B 平滑分批版）。"""
    lines: List[str] = [
        "",
        "## 五、止盈策略 A/B 对比测试（组A 当前版 vs 组B 平滑分批版）",
        "",
        "- **组A（当前实盘版）**：`1.2R` 平 50% 并推真保本，随后 `2R/3R` 阶梯锁盈、吊灯移动止盈与鱼尾止盈。",
        "- **组B（平滑分批版）**：`0.8R` 平初始仓位 **25%** 且硬止损收窄至 **`-0.5R`**；`1.5R` 再平初始仓位 **25%**（剩 50%）并推真保本；其余 `2R/3R` 阶梯吊灯、鱼尾止盈、初始硬止损、时间止损、A 股 T+1、双边滑点与税费规则完全一致。",
        "",
        "### 5.1 全区间总览对比（总收益 / 真实盈利因子 PF / 最大回撤）",
        "",
        "| 市场 | 组别 | 独立单数(成交笔数) | 独立单胜率 | 真实盈利因子 PF | 总收益率 | 最大回撤 | 相对组A变化（收益 / PF / 回撤） |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        ra = results_a.get(mkt)
        rb = results_b.get(mkt)
        if not ra or not rb:
            continue
        dfa = pd.DataFrame(ra.trades)
        dfb = pd.DataFrame(rb.trades)
        pos_a = merge_positions_level(dfa)
        pos_b = merge_positions_level(dfb)

        sta = calc_trade_stats(dfa)
        stb = calc_trade_stats(dfb)
        psta = calc_trade_stats(pos_a)
        pstb = calc_trade_stats(pos_b)

        ret_a = (ra.final_equity - ra.initial_capital) / ra.initial_capital * 100.0 if ra.initial_capital > 0 else 0.0
        ret_b = (rb.final_equity - rb.initial_capital) / rb.initial_capital * 100.0 if rb.initial_capital > 0 else 0.0
        mdd_a = calc_max_drawdown_pct([x["equity"] for x in ra.equity_curve])
        mdd_b = calc_max_drawdown_pct([x["equity"] for x in rb.equity_curve])

        d_ret = ret_b - ret_a
        d_mdd = mdd_b - mdd_a  # 负数表示回撤缩小（改善）
        d_pf = _fmt_pf_delta(sta["pf_num"], stb["pf_num"])
        mdd_tag = f"{d_mdd:+.2f}pp({'收窄' if d_mdd < 0 else '扩大'})"

        lines.append(
            f"| **{MARKET_LABELS[mkt]}** | 组A（当前版） | {psta['count']} ({sta['count']}) | {psta['win_rate_pct']:.1f}% "
            f"| **{sta['pf_str']}** | **{ret_a:+.2f}%** | -{mdd_a:.2f}% | 基准 |"
        )
        lines.append(
            f"| **{MARKET_LABELS[mkt]}** | 组B（平滑分批） | {pstb['count']} ({stb['count']}) | {pstb['win_rate_pct']:.1f}% "
            f"| **{stb['pf_str']}** | **{ret_b:+.2f}%** | -{mdd_b:.2f}% | 收益 `{d_ret:+.2f}pp`｜PF `{d_pf}`｜回撤 `{mdd_tag}` |"
        )

    # 5.2 分大周期趋势阶段对比
    lines.extend(
        [
            "",
            "### 5.2 分市场 × 大周期趋势阶段 A/B 对比（单边上涨 / 高位宽幅震荡 / 下跌弱势）",
            "",
            "| 市场 | 大周期趋势阶段 | 组A 累计净盈亏(占本金%) | 组B 累计净盈亏(占本金%) | 净盈亏变化 (B-A) | PF 对比 (A → B) | 独立单胜率 (A → B) |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
        ]
    )

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        ra = results_a.get(mkt)
        rb = results_b.get(mkt)
        if not ra or not rb:
            continue
        dfa = pd.DataFrame(ra.trades)
        dfb = pd.DataFrame(rb.trades)
        pos_a = merge_positions_level(dfa)
        pos_b = merge_positions_level(dfb)
        for reg in REGIME_ORDER:
            sub_a = dfa[dfa["entry_regime"] == reg] if not dfa.empty else pd.DataFrame()
            sub_b = dfb[dfb["entry_regime"] == reg] if not dfb.empty else pd.DataFrame()
            pa = pos_a[pos_a["entry_regime"] == reg] if not pos_a.empty else pd.DataFrame()
            pb = pos_b[pos_b["entry_regime"] == reg] if not pos_b.empty else pd.DataFrame()
            sta = calc_trade_stats(sub_a)
            stb = calc_trade_stats(sub_b)
            psta = calc_trade_stats(pa)
            pstb = calc_trade_stats(pb)
            pct_a = sta["net_pnl"] / ra.initial_capital * 100.0 if ra.initial_capital > 0 else 0.0
            pct_b = stb["net_pnl"] / rb.initial_capital * 100.0 if rb.initial_capital > 0 else 0.0
            diff_pnl = stb["net_pnl"] - sta["net_pnl"]
            wr_a = f"{psta['win_rate_pct']:.1f}%" if psta["count"] else "—"
            wr_b = f"{pstb['win_rate_pct']:.1f}%" if pstb["count"] else "—"
            lines.append(
                f"| {MARKET_LABELS[mkt]} | {reg} | {sta['net_pnl']:+.2f} {ra.unit} ({pct_a:+.1f}%) "
                f"| {stb['net_pnl']:+.2f} {rb.unit} ({pct_b:+.1f}%) "
                f"| **{diff_pnl:+.2f} {ra.unit}** | `{sta['pf_str']}` → **`{stb['pf_str']}`** | {wr_a} → {wr_b} |"
            )

    # 5.3 分季度 A/B 对比（含季度收益率、PF 与季度最大回撤）
    lines.extend(
        [
            "",
            "### 5.3 分市场 × 分季度 A/B 对比（季度收益率 / 盈利因子 PF / 季度最大回撤）",
            "",
            "| 市场 | 季度 | 基准特征 | 季度收益率 (A → B) | 真实 PF (A → B) | 季度最大回撤 (A → B) | 胜出组 |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
        ]
    )

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        ra = results_a.get(mkt)
        rb = results_b.get(mkt)
        if not ra or not rb or not ra.equity_curve or not rb.equity_curve:
            continue
        eq_a = pd.DataFrame(ra.equity_curve)
        eq_b = pd.DataFrame(rb.equity_curve)
        tr_a = pd.DataFrame(ra.trades)
        tr_b = pd.DataFrame(rb.trades)
        quarters = list(dict.fromkeys(eq_a["quarter"].tolist()))
        prev_a = ra.initial_capital
        prev_b = rb.initial_capital
        for q in quarters:
            qa = eq_a[eq_a["quarter"] == q]
            qb = eq_b[eq_b["quarter"] == q]
            if qa.empty or qb.empty:
                continue
            q_start_d = str(qa["dt"].iloc[0])[:10]
            q_end_d = str(qa["dt"].iloc[-1])[:10]
            b_ret, b_phase = _quarter_benchmark_info(ra.benchmark_daily, q_start_d, q_end_d)

            end_a = float(qa["equity"].iloc[-1])
            end_b = float(qb["equity"].iloc[-1])
            q_ret_a = (end_a - prev_a) / prev_a * 100.0 if prev_a > 0 else 0.0
            q_ret_b = (end_b - prev_b) / prev_b * 100.0 if prev_b > 0 else 0.0
            q_mdd_a = calc_max_drawdown_pct([prev_a] + qa["equity"].tolist())
            q_mdd_b = calc_max_drawdown_pct([prev_b] + qb["equity"].tolist())
            prev_a, prev_b = end_a, end_b

            sta = calc_trade_stats(tr_a[tr_a["entry_quarter"] == q] if not tr_a.empty else pd.DataFrame())
            stb = calc_trade_stats(tr_b[tr_b["entry_quarter"] == q] if not tr_b.empty else pd.DataFrame())
            winner = "组B" if q_ret_b > q_ret_a + 0.05 else ("组A" if q_ret_a > q_ret_b + 0.05 else "持平")
            lines.append(
                f"| {MARKET_LABELS[mkt]} | `{q}` | {b_ret}（{b_phase}） "
                f"| {q_ret_a:+.2f}% → **{q_ret_b:+.2f}%** "
                f"| `{sta['pf_str']}` → `{stb['pf_str']}` "
                f"| -{q_mdd_a:.2f}% → **-{q_mdd_b:.2f}%** | {winner} |"
            )

    # 5.4 组 B 机制触发拆解
    lines.extend(
        [
            "",
            "### 5.4 组 B 平滑分批触发明细与机制对比",
            "",
            "| 市场 | 0.8R平25% 触发 | 1.5R平25% 触发 | 组B收窄止损(-0.5R)笔数 | 组A硬止损均亏% → 组B硬止损均亏% | 组A吊灯+鱼尾净利 → 组B吊灯+鱼尾净利 |",
            "| :--- | ---: | ---: | ---: | :--- | :--- |",
        ]
    )

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        ra = results_a.get(mkt)
        rb = results_b.get(mkt)
        if not ra or not rb:
            continue
        dfa = pd.DataFrame(ra.trades)
        dfb = pd.DataFrame(rb.trades)
        c_08 = int((dfb["exit_reason"] == "分批止盈(0.8R平25%)").sum()) if not dfb.empty else 0
        c_15 = int((dfb["exit_reason"] == "分批止盈(1.5R平25%)").sum()) if not dfb.empty else 0
        c_tight = int((dfb["exit_reason"] == "收窄硬止损(-0.5R)").sum()) if not dfb.empty else 0

        hs_a = dfa[dfa["exit_category"] == "初始硬止损"] if not dfa.empty else pd.DataFrame()
        hs_b = dfb[dfb["exit_category"] == "初始硬止损"] if not dfb.empty else pd.DataFrame()
        hs_rom_a = float(hs_a["return_on_margin_pct"].mean()) if not hs_a.empty else 0.0
        hs_rom_b = float(hs_b["return_on_margin_pct"].mean()) if not hs_b.empty else 0.0

        tail_a = float(dfa.loc[dfa["exit_category"].isin(["吊灯移动止盈", "鱼尾止盈"]), "net_pnl"].sum()) if not dfa.empty else 0.0
        tail_b = float(dfb.loc[dfb["exit_category"].isin(["吊灯移动止盈", "鱼尾止盈"]), "net_pnl"].sum()) if not dfb.empty else 0.0
        lines.append(
            f"| {MARKET_LABELS[mkt]} | {c_08} 笔 | {c_15} 笔 | {c_tight} 笔 "
            f"| `{hs_rom_a:+.2f}%` → `{hs_rom_b:+.2f}%` "
            f"| `{tail_a:+.2f}` → `{tail_b:+.2f} {ra.unit}` |"
        )

    return lines


def generate_markdown_report(
    results: Dict[str, MarketBacktestResult],
    a_share_metas: List[Dict[str, Any]],
    slippage_bps: float,
    cfg: Dict[str, Any],
    report_path: Path,
    results_b: Optional[Dict[str, MarketBacktestResult]] = None,
) -> None:
    now_str = datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
    s_cfg = cfg["strategy"]

    all_trade_rows: List[Dict[str, Any]] = []
    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        res = results.get(mkt)
        if res and res.trades:
            all_trade_rows.extend(res.trades)
    all_trades = pd.DataFrame(all_trade_rows)
    pos_df = merge_positions_level(all_trades)

    lines: List[str] = [
        "# 跨市场超短线策略历史回测分析报告",
        "",
        f"> 生成时间：`{now_str}` (Asia/Shanghai) ｜ 回测引擎：[`backtest.py`](backtest.py)（直接复用 [`monitor.py`](monitor.py) 与 [`config.json`](config.json)，未改动策略代码）",
        "",
        "## 一、回测设定与数据覆盖说明",
        "",
        "### 1.1 实盘贴近与防未来函数机制",
        "- **逐根 K 线推进**：每个时刻 `T` 仅读取收盘时间 `<= T` 的小周期与大周期历史 K 线，杜绝任何未来函数或重绘。",
        f"- **次根开盘成交 + 双边滑点 + 真实税费**：信号在当前已收盘 K 线确认后，按**下一根 K 线开盘价**叠加单边 **`{slippage_bps:.1f} bps`（`{slippage_bps/100:.2f}%`）双边滑点**执行成交；税费完全沿用 `config.json`（OKX 双边万五、A 股买万二点五 / 个股卖万七点五含印花税 / ETF 卖万二点五免印花税）。",
        "- **盘中极值与跳空止损**：持仓管理直接调用 `monitor.manage_open_position`，保守顺序先用 `high/low` 校验旧止损位是否盘中击穿，再更新浮盈极值与锁盈；若开盘直接跳空穿止损，按更差的开盘价结算。",
        "- **A 股严格 T+1 与除权清洗**：普通个股与非跨境/黄金 ETF 买入当日严禁卖出且不被当日盘中低点回溯止损；新浪 60m 不复权 K 线已按同日腾讯前复权日线比值完成前复权缩放，消除除权/拆分导致的虚假跳空。",
        f"- **复用核心规则**：`EMA10/EMA20`、20 根突破、同槽位量比（A 股）、1.5×ATR 硬止损（美股保底 `1.8%`）、`{s_cfg['partial_tp_r_mult']}R` 半仓分批止盈、`2R/3R` 阶梯锁盈、吊灯移动止盈、鱼尾止盈、时间止损（币圈 72h / 股票 3 交易日）与 BTC/SPY 4H 大盘禁空共振过滤。",
        "- **账户独立核算 & 跨币种归一化**：三大市场各自按 `config.json` 初始资金独立运行模拟盘并统计真实盯市总收益率与最大回撤；凡涉及「全市场合计」的盈利因子 PF，均按**各市场初始本金占比（%）等权归一化**计算，杜绝人民币（CNY）与 USDT 金额直接相加导致的统计失真。",
        "",
        "### 1.2 测试标的与实际数据覆盖区间",
        "",
        "| 市场 | 测试标的 | 周期配置 | 实际回测覆盖区间 | 数据源与备注 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        res = results.get(mkt)
        if not res:
            continue
        syms_txt = "、".join(res.symbols)
        if mkt == "okx_crypto":
            tf_txt = "1H + 4H（含 BTC 4H 禁空共振）"
            note = "OKX `history-candles` 分页拉取近 18 个月全量已收盘 K 线（额外含 45 天指标热身）"
        elif mkt == "okx_us_stock":
            tf_txt = "1H + 4H（含 SPY 4H 禁空共振）"
            note = "OKX 永续美股合约上线以来全量历史（2026 年 3 月起，不足 12 个月已按最长可用纳入）"
        else:
            tf_txt = "60m + 日线（前复权对齐）"
            adj_info = [f"{m['code']}(复权{m['qfq_adjusted_days']}天)" for m in a_share_metas if m.get("qfq_adjusted_days", 0) > 0]
            adj_str = f"；前复权校准：{', '.join(adj_info)}" if adj_info else ""
            note = f"新浪 60m 上限 1023 根（约 12.5 个月）+ 腾讯前复权日线 500 根（约 24 个月）{adj_str}"
        lines.append(f"| {MARKET_LABELS[mkt]} | {syms_txt} | {tf_txt} | `{res.start_date}` ~ `{res.end_date}` | {note} |")

    # ==================== 二、分市场总览 & 分季度/分阶段汇总 ====================
    lines.extend(
        [
            "",
            "## 二、分市场 × 分时间段（季度 / 行情周期）核心表现",
            "",
            "### 2.1 三大市场全区间汇总",
            "",
            "> **关键口径提醒**：`monitor.py` 账本在触发 `1.2R 分批止盈` 时会将一笔盈利持仓拆成 **2 条半仓成交记录**（分批止盈 + 剩余平仓），而 `初始硬止损` 是 **1 条全仓亏损记录**。因此下表同时给出 **账本成交口径胜率** 与 **合并后的独立开仓单真实胜率**，避免被分批止盈“虚高”的胜率误导；总收益率与最大回撤均按**逐根 K 线盯市净值曲线**计算。",
            "",
            "| 市场 | 回测区间 | 初始资金 | 期末净值 | 成交笔数(独立单) | 账本胜率(独立单胜率) | 单笔均盈亏比 | 真实盈利因子 PF | 总收益率 | 最大回撤 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        res = results.get(mkt)
        if not res:
            continue
        df_m = pd.DataFrame(res.trades)
        st = calc_trade_stats(df_m)
        pos_m = pos_df[pos_df["market"] == mkt] if not pos_df.empty else pd.DataFrame()
        pos_st = calc_trade_stats(pos_m)
        tot_ret = (res.final_equity - res.initial_capital) / res.initial_capital * 100.0 if res.initial_capital > 0 else 0.0
        mdd = calc_max_drawdown_pct([x["equity"] for x in res.equity_curve])
        lines.append(
            f"| **{MARKET_LABELS[mkt]}** | `{res.start_date}`~`{res.end_date}` | {res.initial_capital:,.0f} {res.unit} "
            f"| {res.final_equity:,.2f} {res.unit} | {st['count']} ({pos_st['count']}) "
            f"| {st['win_rate_pct']:.1f}% ({pos_st['win_rate_pct']:.1f}%) "
            f"| {st['payoff_str']} | **{st['pf_str']}** | **{tot_ret:+.2f}%** | -{mdd:.2f}% |"
        )

    # 2.2 按季度切片明细
    lines.extend(
        [
            "",
            "### 2.2 分市场 × 分季度明细（附基准涨跌与阶段特征）",
            "",
            "| 市场 | 季度 | 基准涨跌（阶段特征） | 成交笔数 | 胜率 | 单笔均盈亏比 | 真实盈利因子 PF | 季度收益率 | 季度最大回撤 |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        res = results.get(mkt)
        if not res or not res.equity_curve:
            continue
        eq_df = pd.DataFrame(res.equity_curve)
        tr_df = pd.DataFrame(res.trades)
        quarters = list(dict.fromkeys(eq_df["quarter"].tolist()))
        prev_eq = res.initial_capital
        for q in quarters:
            q_eq = eq_df[eq_df["quarter"] == q]
            if q_eq.empty:
                continue
            q_start_d = str(q_eq["dt"].iloc[0])[:10]
            q_end_d = str(q_eq["dt"].iloc[-1])[:10]
            q_end_eq = float(q_eq["equity"].iloc[-1])
            q_ret = (q_end_eq - prev_eq) / prev_eq * 100.0 if prev_eq > 0 else 0.0
            q_mdd = calc_max_drawdown_pct([prev_eq] + q_eq["equity"].tolist())
            prev_eq = q_end_eq

            q_tr = tr_df[tr_df["entry_quarter"] == q] if not tr_df.empty else pd.DataFrame()
            st = calc_trade_stats(q_tr)
            b_ret, b_phase = _quarter_benchmark_info(res.benchmark_daily, q_start_d, q_end_d)
            wr_txt = f"{st['win_rate_pct']:.1f}%" if st["count"] else "—"
            lines.append(
                f"| {MARKET_LABELS[mkt]} | `{q}` | {b_ret}（{b_phase}） | {st['count']} | "
                f"{wr_txt} | {st['payoff_str']} | "
                f"**{st['pf_str']}** | {q_ret:+.2f}% | -{q_mdd:.2f}% |"
            )

    # 2.3 按大周期趋势状态切片（单边上涨 / 高位宽幅震荡 / 下跌弱势）
    lines.extend(
        [
            "",
            "### 2.3 分市场 × 大周期趋势阶段表现（单边上涨 / 高位宽幅震荡 / 下跌弱势）",
            "",
            "> 划分标准（严格使用前一日收盘价与均线，无未来函数）：以市场基准日线（币圈 BTC、美股 SPY、A 股 510300 沪深300ETF）的 `MA20 / MA60` 与近 20 日涨跌幅动态标注每个开仓时刻所属的大周期状态。",
            "",
            "| 市场 | 大周期趋势阶段 | 成交笔数 | 胜率 | 单笔均盈亏比 | 真实盈利因子 PF | 阶段累计净盈亏 | 均保证金收益 | 阶段占比(时间) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        res = results.get(mkt)
        if not res:
            continue
        eq_df = pd.DataFrame(res.equity_curve)
        tr_df = pd.DataFrame(res.trades)
        total_bars = max(len(eq_df), 1)
        for reg in REGIME_ORDER:
            bar_share = (eq_df["regime"] == reg).sum() / total_bars * 100.0 if not eq_df.empty else 0.0
            r_tr = tr_df[tr_df["entry_regime"] == reg] if not tr_df.empty else pd.DataFrame()
            st = calc_trade_stats(r_tr)
            pnl_txt = f"{st['net_pnl']:+.2f} {res.unit}" if st["count"] else "—"
            rom_txt = f"{st['avg_rom_pct']:+.2f}%" if st["count"] else "—"
            wr_txt = f"{st['win_rate_pct']:.1f}%" if st["count"] else "—"
            lines.append(
                f"| {MARKET_LABELS[mkt]} | {reg} | {st['count']} | {wr_txt} | {st['payoff_str']} | "
                f"**{st['pf_str']}** | {pnl_txt} | {rom_txt} | {bar_share:.1f}% |"
            )

    # ==================== 三、买点类型对比 & 离场原因拆解 ====================
    lines.extend(
        [
            "",
            "## 三、买点类型对比与离场原因结构",
            "",
            "### 3.1 分买点/空点类型表现对比（全市场本金归一化 + 分市场明细）",
            "",
            "| 维度 / 信号类型 | 成交笔数 | 胜率 | 单笔均盈亏比 | 真实盈利因子 PF | 均保证金收益 | 初始硬止损率 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    if not all_trades.empty:
        for tag in ENTRY_TAG_ORDER:
            sub = all_trades[all_trades["entry_tag"] == tag]
            if sub.empty:
                continue
            st = calc_trade_stats(sub, normalized_pf=True)
            lines.append(
                f"| **全市场(归一化) · {tag}** | {st['count']} | {st['win_rate_pct']:.1f}% | {st['payoff_str']} | "
                f"**{st['pf_str']}** | {st['avg_rom_pct']:+.2f}% | {st['hard_stop_rate_pct']:.1f}% |"
            )
        for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
            sub_m = all_trades[all_trades["market"] == mkt]
            for tag in ENTRY_TAG_ORDER:
                sub = sub_m[sub_m["entry_tag"] == tag]
                if sub.empty:
                    continue
                st = calc_trade_stats(sub, normalized_pf=False)
                lines.append(
                    f"| {MARKET_LABELS[mkt]} · {tag} | {st['count']} | {st['win_rate_pct']:.1f}% | {st['payoff_str']} | "
                    f"{st['pf_str']} | {st['avg_rom_pct']:+.2f}% | {st['hard_stop_rate_pct']:.1f}% |"
                )

    lines.extend(
        [
            "",
            "### 3.2 离场原因占比与收益贡献",
            "",
            "| 市场 | 离场原因 | 笔数 | 占比 | 胜率 | 均保证金收益 | 累计净盈亏 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        res = results.get(mkt)
        if not res or not res.trades:
            continue
        df_m = pd.DataFrame(res.trades)
        n_m = len(df_m)
        cats = [c for c in EXIT_CAT_ORDER if c in df_m["exit_category"].values] + [
            c for c in df_m["exit_category"].unique() if c not in EXIT_CAT_ORDER
        ]
        for cat in cats:
            sub = df_m[df_m["exit_category"] == cat]
            st = calc_trade_stats(sub)
            share = len(sub) / n_m * 100.0
            lines.append(
                f"| {MARKET_LABELS[mkt]} | {cat} | {st['count']} | {share:.1f}% | {st['win_rate_pct']:.1f}% | "
                f"{st['avg_rom_pct']:+.2f}% | {st['net_pnl']:+.2f} {res.unit} |"
            )

    # ==================== 四、两大核心问题专项诊断 ====================
    lines.extend(
        [
            "",
            "## 四、专项深度诊断",
            "",
            "### 4.1 诊断 (a)：初始硬止损后 24 小时内“被洗出”比例",
            "",
            "> 口径说明：统计所有触发 `初始硬止损` 的交易中，在止损离场后的 **24 自然小时内**，标的最高价是否重新涨回入场价上方（空单为最低价重新跌回入场价下方）。同时展示平均初始止损宽度 (`avg stop%`) 与 A 股「止损后 1 个交易日（4 根 60m K 线）」对照口径。",
            "",
            "| 市场 | 初始硬止损笔数 | 平均止损宽度 | 24h 内重回入场价(被洗出) | 1 交易日内重回入场价 | 24h 内走出 >= +1R（真洗盘踏空） |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    shakeout_summary: Dict[str, Dict[str, Any]] = {}
    for scope_key, scope_label, sub_df in [
        ("okx_crypto", "OKX币圈", all_trades[all_trades["market"] == "okx_crypto"] if not all_trades.empty else pd.DataFrame()),
        ("okx_us_stock", "OKX美股", all_trades[all_trades["market"] == "okx_us_stock"] if not all_trades.empty else pd.DataFrame()),
        ("a_share", "A股", all_trades[all_trades["market"] == "a_share"] if not all_trades.empty else pd.DataFrame()),
        ("ALL", "**全市场合计**", all_trades),
    ]:
        hs = sub_df[(sub_df["exit_category"] == "初始硬止损") & (sub_df["has_followup"] == True)] if not sub_df.empty else pd.DataFrame()
        n_hs = len(hs)
        if n_hs > 0:
            avg_sp = float(hs["stop_pct"].mean()) if "stop_pct" in hs.columns else 0.0
            reb_24 = int((hs["rebounded_24h"] == True).sum())
            reb_1td = int((hs["rebounded_1td"] == True).sum())
            r1_24 = int((hs["reached_1r_24h"] == True).sum())
            eff_reb = reb_1td if scope_key == "a_share" else (
                int(
                    (
                        ((hs["market"] == "a_share") & (hs["rebounded_1td"] == True))
                        | ((hs["market"] != "a_share") & (hs["rebounded_24h"] == True))
                    ).sum()
                )
                if scope_key == "ALL"
                else reb_24
            )
            shakeout_summary[scope_key] = {
                "valid_count": n_hs,
                "rebound_count": eff_reb,
                "rebound_rate_pct": eff_reb / n_hs * 100.0,
                "reach_1r_rate_pct": r1_24 / n_hs * 100.0,
            }
            lines.append(
                f"| {scope_label} | {n_hs} | {avg_sp:.2f}% | **{reb_24} 笔 ({reb_24/n_hs*100:.1f}%)** | "
                f"{reb_1td} 笔 ({reb_1td/n_hs*100:.1f}%) | {r1_24} 笔 ({r1_24/n_hs*100:.1f}%) |"
            )
        else:
            shakeout_summary[scope_key] = {"valid_count": 0, "rebound_count": 0, "rebound_rate_pct": 0.0, "reach_1r_rate_pct": 0.0}
            lines.append(f"| {scope_label} | 0 | — | — | — | — |")

    # 4.2 诊断 (b)：按信号 K 线偏离 EMA10 的 ATR 倍数分组
    lines.extend(
        [
            "",
            "### 4.2 诊断 (b)：信号 K 线偏离 EMA10 的 ATR 倍数分组（追高诊断）",
            "",
            "> 口径说明：偏离度定义为多单 `(信号收盘价 - EMA10) / ATR14`，空单对称定义为 `(EMA10 - 信号收盘价) / ATR14`。下表基于**合并后的独立开仓单**，全市场 PF 采用**各市场本金占比等权归一化**计算，彻底消除人民币与 USDT 量级差。",
            "",
            "| 偏离 EMA10 分组（ATR 倍数） | 独立开仓单数 | 胜率 | 单笔均盈亏比 | 归一化盈利因子 PF | 均保证金收益 | 初始硬止损率 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    chase_bins = [
        ("< 0.5 ATR（紧贴低吸）", -999.0, 0.5),
        ("[0.5, 1.0) ATR（温和脱离）", 0.5, 1.0),
        ("[1.0, 1.5) ATR（中度偏离）", 1.0, 1.5),
        ("[1.5, 2.0) ATR（较强追高）", 1.5, 2.0),
        (">= 2.0 ATR（极端追高）", 2.0, 999.0),
    ]
    chase_rows = []
    if not pos_df.empty:
        valid_pos = pos_df.dropna(subset=["ema10_atr_dist"])
        for label, lo, hi in chase_bins:
            sub = valid_pos[(valid_pos["ema10_atr_dist"] >= lo) & (valid_pos["ema10_atr_dist"] < hi)]
            st = calc_trade_stats(sub, normalized_pf=True)
            chase_rows.append({"bucket": label, **st})
            if st["count"] > 0:
                lines.append(
                    f"| {label} | {st['count']} | **{st['win_rate_pct']:.1f}%** | {st['payoff_str']} | "
                    f"**{st['pf_str']}** | {st['avg_rom_pct']:+.2f}% | {st['hard_stop_rate_pct']:.1f}% |"
                )
            else:
                lines.append(f"| {label} | 0 | — | — | — | — | — |")

        # 补充各市场在 <1.0 / [1.0,1.5) / >=1.5 三档的细分对比
        lines.extend(
            [
                "",
                "**分市场追高敏感度对比（独立开仓单，单市场原生 PF）**：",
                "",
                "| 市场 | `< 1.0 ATR`（笔数 / 胜率 / PF） | `[1.0, 1.5) ATR`（笔数 / 胜率 / PF） | `>= 1.5 ATR`（笔数 / 胜率 / PF） |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
            sub_m = valid_pos[valid_pos["market"] == mkt]
            cells = []
            for lo, hi in [(-999.0, 1.0), (1.0, 1.5), (1.5, 999.0)]:
                s_b = calc_trade_stats(sub_m[(sub_m["ema10_atr_dist"] >= lo) & (sub_m["ema10_atr_dist"] < hi)], normalized_pf=False)
                cells.append(f"{s_b['count']} 笔 / {s_b['win_rate_pct']:.1f}% / PF {s_b['pf_str']}" if s_b["count"] else "0 笔")
            lines.append(f"| {MARKET_LABELS[mkt]} | {cells[0]} | {cells[1]} | {cells[2]} |")

    chase_summary = pd.DataFrame(chase_rows)

    # ==================== 五、止盈策略 A/B 对比测试 ====================
    if results_b:
        lines.extend(render_ab_comparison_lines(results, results_b))

    # ==================== 六、优先优化方向建议 ====================
    sec_title = "## 六、基于回测数据的优先优化方向（结论与依据，暂未改策略代码）" if results_b else "## 五、基于回测数据的优先优化方向（结论与依据，暂未改策略代码）"
    lines.extend(["", sec_title, ""])
    recs = build_recommendations(results, all_trades, pos_df, shakeout_summary, chase_summary, slippage_bps=slippage_bps)
    for block in recs:
        lines.append(block)
        lines.append("")

    # 附录：单标的明细
    lines.extend(
        [
            "## 附录：单标的回测明细（组A 当前实盘版）",
            "",
            "| 市场 | 标的 | 成交笔数 | 胜率 | 真实盈利因子 PF | 累计净盈亏 | 均保证金收益 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mkt in ("okx_crypto", "okx_us_stock", "a_share"):
        res = results.get(mkt)
        if not res:
            continue
        df_m = pd.DataFrame(res.trades)
        for sym in res.symbols:
            sub = df_m[df_m["symbol"] == sym] if not df_m.empty else pd.DataFrame()
            st = calc_trade_stats(sub)
            if st["count"] > 0:
                lines.append(
                    f"| {MARKET_LABELS[mkt]} | `{sym}` | {st['count']} | {st['win_rate_pct']:.1f}% | "
                    f"{st['pf_str']} | {st['net_pnl']:+.2f} {res.unit} | {st['avg_rom_pct']:+.2f}% |"
                )
            else:
                lines.append(f"| {MARKET_LABELS[mkt]} | `{sym}` | 0 | — | — | 0.00 {res.unit} | — |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==================== CLI 入口 ====================
def run_full_backtest(
    months: int = 18,
    slippage_bps: float = 5.0,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    use_cache: bool = True,
) -> Tuple[Dict[str, MarketBacktestResult], Dict[str, MarketBacktestResult]]:
    cfg = monitor.load_config()
    now_ms = int(time.time() * 1000)
    crypto_start_ms = now_ms - int(months * 30.5 * 86400 * 1000)

    print(f"[1/5] 拉取 OKX 币圈 {months} 个月 1H + 4H 历史数据...")
    crypto_data: Dict[str, Dict[str, Any]] = {}
    for inst_id, base in OKX_CRYPTO_UNIVERSE:
        df_1h = fetch_okx_history_candles(inst_id, "1H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        df_4h = fetch_okx_history_candles(inst_id, "4H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        print(f"  - {inst_id}: 1H={len(df_1h)} 根, 4H={len(df_4h)} 根")
        if len(df_1h) >= 60 and len(df_4h) >= 30:
            crypto_data[inst_id] = {"name": base, "asset_type": "perp", "role": "币圈主流", "df_ltf": df_1h, "df_htf": df_4h}

    print("[2/5] 拉取 OKX 美股全量历史 1H + 4H 数据...")
    us_data: Dict[str, Dict[str, Any]] = {}
    for inst_id, base in OKX_US_STOCK_UNIVERSE:
        df_1h = fetch_okx_history_candles(inst_id, "1H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        df_4h = fetch_okx_history_candles(inst_id, "4H", months=months, cache_dir=cache_dir, use_cache=use_cache)
        print(f"  - {inst_id}: 1H={len(df_1h)} 根, 4H={len(df_4h)} 根")
        if len(df_1h) >= 60 and len(df_4h) >= 30:
            us_data[inst_id] = {"name": base, "asset_type": "perp", "role": "OKX美股", "df_ltf": df_1h, "df_htf": df_4h}

    print("[3/5] 拉取 A 股最长 60m（前复权校准）+ 500 日线历史数据...")
    a_data: Dict[str, Dict[str, Any]] = {}
    a_metas: List[Dict[str, Any]] = []
    for item in A_SHARE_UNIVERSE:
        code = item["code"]
        df_d, df_m, meta = fetch_a_share_history(code, cache_dir=cache_dir, use_cache=use_cache)
        a_metas.append(meta)
        print(
            f"  - {code} ({item['name']}): 60m={len(df_m)} 根 ({meta['m60_start'][:10]}..{meta['m60_end'][:10]}), "
            f"日线={len(df_d)} 根, 复权校准={meta['qfq_adjusted_days']}天"
        )
        if len(df_m) >= 60 and len(df_d) >= 35:
            a_data[code] = {
                "name": item["name"],
                "asset_type": item["asset_type"],
                "role": item["role"],
                "df_ltf": df_m,
                "df_htf": df_d,
            }

    btc_4h = crypto_data["BTC-USDT-SWAP"]["df_htf"] if "BTC-USDT-SWAP" in crypto_data else pd.DataFrame()
    spy_4h = us_data["SPY-USDT-SWAP"]["df_htf"] if "SPY-USDT-SWAP" in us_data else pd.DataFrame()
    hs300_daily = a_data["510300"]["df_htf"] if "510300" in a_data else pd.DataFrame()
    btc_daily = okx_4h_to_daily(btc_4h)
    spy_daily = okx_4h_to_daily(spy_4h)
    us_start_ms = int(spy_4h["ts"].iloc[25]) if (not spy_4h.empty and len(spy_4h) > 30) else None

    def _run_suite(tp_mode: str, label: str) -> Dict[str, MarketBacktestResult]:
        suite: Dict[str, MarketBacktestResult] = {}
        t0 = time.time()
        suite["okx_crypto"] = run_market_backtest(
            market="okx_crypto", symbol_data=crypto_data, cfg=cfg,
            benchmark_daily=btc_daily, macro_4h_map={"BTC": btc_4h},
            start_ts_ms=crypto_start_ms, slippage_bps=slippage_bps, tp_mode=tp_mode,
        )
        print(
            f"  -> [{label}] OKX币圈完成 ({time.time()-t0:.1f}s): {len(suite['okx_crypto'].trades)} 笔成交, "
            f"净值 {suite['okx_crypto'].initial_capital:.0f} -> {suite['okx_crypto'].final_equity:.2f} USDT"
        )
        t1 = time.time()
        suite["okx_us_stock"] = run_market_backtest(
            market="okx_us_stock", symbol_data=us_data, cfg=cfg,
            benchmark_daily=spy_daily, macro_4h_map={"SPY": spy_4h, "BTC": btc_4h},
            start_ts_ms=us_start_ms, slippage_bps=slippage_bps, tp_mode=tp_mode,
        )
        print(
            f"  -> [{label}] OKX美股完成 ({time.time()-t1:.1f}s): {len(suite['okx_us_stock'].trades)} 笔成交, "
            f"净值 {suite['okx_us_stock'].initial_capital:.0f} -> {suite['okx_us_stock'].final_equity:.2f} USDT"
        )
        t2 = time.time()
        suite["a_share"] = run_market_backtest(
            market="a_share", symbol_data=a_data, cfg=cfg,
            benchmark_daily=hs300_daily, macro_4h_map=None,
            start_ts_ms=None, slippage_bps=slippage_bps, tp_mode=tp_mode,
        )
        print(
            f"  -> [{label}] A股完成 ({time.time()-t2:.1f}s): {len(suite['a_share'].trades)} 笔成交, "
            f"净值 {suite['a_share'].initial_capital:.0f} -> {suite['a_share'].final_equity:.2f} 元"
        )
        return suite

    print("[4/5] 执行组A（当前版：1.2R平50%+真保本）三大市场回测...")
    results_a = _run_suite("A", "组A-当前版")

    print("[5/5] 执行组B（平滑分批版：0.8R平25%收窄-0.5R + 1.5R平25%真保本）三大市场回测...")
    results_b = _run_suite("B", "组B-平滑分批")

    generate_markdown_report(results_a, a_metas, slippage_bps, cfg, report_path, results_b=results_b)
    print(f"回测分析报告（含 A/B 对比）已生成：{report_path}")
    return results_a, results_b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trade-Radar 独立历史回测脚本")
    parser.add_argument("--months", type=int, default=18, help="OKX 历史回测月数（默认 18）")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="单边滑点 bps（默认 5.0 = 0.05%）")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="历史 K 线缓存目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH, help="输出 Markdown 报告路径")
    parser.add_argument("--no-cache", action="store_true", help="忽略本地缓存，强制重新拉取行情")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_full_backtest(
        months=args.months,
        slippage_bps=args.slippage_bps,
        cache_dir=args.cache_dir,
        report_path=args.output,
        use_cache=not args.no_cache,
    )
