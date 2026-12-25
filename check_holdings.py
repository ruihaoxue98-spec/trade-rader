#!/usr/bin/env python3
"""
A 股 / ETF 实盘持仓技术面体检工具（纯增量独立脚本）

功能：
1. 读取本地 holdings.json（支持 --file 指定路径，包含 cash 及 holdings 列表：code/name/shares/cost）。
2. 复用仓库现有 A 股免费前复权日线拉取方式（腾讯财经 -> 新浪财经 -> 东方财富 akshare 三源容灾），
   拉取全部持仓及基准 510300（沪深300ETF）最新日线数据。
3. 计算并展示每只标的的现价、市值、仓位占比、浮盈亏额与比例、EMA10/EMA20/EMA60、ATR14、
   20 日与 60 日低点、偏离 EMA20/EMA60 百分比，以及 510300 大盘趋势状态。
4. 基于规则生成单票与组合级风险提示标签，支持默认终端文本和适合手机阅读的 --markdown 摘要。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

import monitor

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_HOLDINGS_FILE = "holdings.json"
DEFAULT_BENCHMARK_CODE = "510300"
DEFAULT_BENCHMARK_NAME = "沪深300ETF"
DEFAULT_BARS = 140
MIN_INDICATOR_BARS = 20
PUSHPLUS_URL = "https://www.pushplus.plus/send"
PUSHPLUS_TIMEOUT = 10

# ==================== 风险规则阈值常量 ====================
MAX_SINGLE_WEIGHT_PCT = 25.0
NEAR_LOW20_PCT = 2.0
NEAR_LOW60_PCT = 3.0
DEEP_LOSS_PCT = -10.0
OVEREXTENDED_EMA20_PCT = 12.0
HIGH_TOTAL_POSITION_PCT = 90.0
BEAR_HIGH_POSITION_PCT = 50.0

_CODE_PATTERN = re.compile(
    r"^(?:(?:sh|sz|bj)?(?P<pref>\d{6})|(?P<suff>\d{6})\.(?:sh|sz|bj))$",
    re.IGNORECASE,
)

KlineFetcher = Callable[[str, str, int], Tuple[Optional[pd.DataFrame], str]]


# ==================== 数据结构 ====================
@dataclass
class HoldingInput:
    code: str
    name: str
    shares: float
    cost: float
    asset_type: str = "stock"


@dataclass
class HoldingsBook:
    cash: float
    holdings: List[HoldingInput]
    source_path: str = ""


@dataclass
class DailyIndicators:
    as_of_date: str
    bars_count: int
    price: float
    ema10: float
    ema20: float
    ema60: float
    atr14: float
    atr14_pct: float
    low_20: float
    low_60: Optional[float]
    dev_ema20_pct: float
    dev_ema60_pct: float
    dist_low20_pct: float
    dist_low60_pct: Optional[float]


@dataclass
class BenchmarkStatus:
    code: str
    name: str
    source: str
    indicators: Optional[DailyIndicators]
    trend_code: str
    trend_label: str
    trend_emoji: str
    error: str = ""


@dataclass
class HoldingAnalysis:
    holding: HoldingInput
    data_ok: bool
    source: str = ""
    error: str = ""
    indicators: Optional[DailyIndicators] = None
    price: Optional[float] = None
    market_value: Optional[float] = None
    cost_value: float = 0.0
    weight_pct: Optional[float] = None
    pnl_amount: Optional[float] = None
    pnl_pct: Optional[float] = None
    risk_tags: List[str] = field(default_factory=list)


@dataclass
class PortfolioHealthReport:
    generated_at: str
    source_path: str
    cash: float
    total_market_value: float
    total_cost_value: float
    total_equity: float
    cash_weight_pct: float
    equity_position_pct: float
    total_pnl_amount: float
    total_pnl_pct: float
    benchmark: BenchmarkStatus
    holdings: List[HoldingAnalysis]
    portfolio_risk_tags: List[str] = field(default_factory=list)
    is_mock: bool = False


# ==================== 输入解析与校验 ====================
def normalize_a_share_code(raw_code: Any) -> str:
    """校验并标准化 6 位 A 股/ETF 代码（兼容 sh/sz/bj 前缀或 .SH/.SZ/.BJ 后缀）。"""
    if not isinstance(raw_code, str):
        raise ValueError(f"标的代码必须为 6 位字符串（如 '510300'），收到: {raw_code!r}")
    cleaned = raw_code.strip()
    match = _CODE_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"无效的 A 股/ETF 代码: {raw_code!r}（需为 6 位数字代码）")
    return match.group("pref") or match.group("suff")


def infer_asset_type(code: str) -> str:
    """根据 6 位代码规则推断资产类型（etf / stock）。"""
    if code.startswith(("51", "56", "58", "159")):
        return "etf"
    return "stock"


def _parse_number(val: Any, field_name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"字段 '{field_name}' 必须为有效数值，收到: {val!r}")
    num = float(val)
    if math.isnan(num) or math.isinf(num):
        raise ValueError(f"字段 '{field_name}' 不能为 NaN 或 Inf")
    if allow_zero:
        if num < 0.0:
            raise ValueError(f"字段 '{field_name}' 不能为负数: {num}")
    else:
        if num <= 0.0:
            raise ValueError(f"字段 '{field_name}' 必须大于 0: {num}")
    return num


def parse_holdings_data(data: Any, source_path: str = "") -> HoldingsBook:
    """校验内存中的持仓字典并自动合并同代码多笔持仓（加权平均成本）。"""
    if not isinstance(data, dict):
        raise ValueError("持仓配置根节点必须为 JSON 对象（dict）")
    if "cash" not in data:
        raise ValueError("持仓配置缺少必填字段 'cash'（现金余额）")
    if "holdings" not in data:
        raise ValueError("持仓配置缺少必填字段 'holdings'（持仓列表）")

    cash = _parse_number(data["cash"], "cash", allow_zero=True)
    raw_holdings = data["holdings"]
    if not isinstance(raw_holdings, list):
        raise ValueError("字段 'holdings' 必须为列表（list）")

    merged: Dict[str, HoldingInput] = {}
    order: List[str] = []

    for idx, item in enumerate(raw_holdings):
        if not isinstance(item, dict):
            raise ValueError(f"holdings[{idx}] 必须为对象（dict）")
        for req_key in ("code", "shares", "cost"):
            if req_key not in item:
                raise ValueError(f"holdings[{idx}] 缺少必填字段 '{req_key}'")

        code = normalize_a_share_code(item["code"])
        shares = _parse_number(item["shares"], f"holdings[{idx}].shares", allow_zero=False)
        cost = _parse_number(item["cost"], f"holdings[{idx}].cost", allow_zero=False)

        raw_name = item.get("name", "")
        if raw_name is None:
            raw_name = ""
        if not isinstance(raw_name, str):
            raise ValueError(f"holdings[{idx}].name 必须为字符串，收到: {raw_name!r}")
        name = raw_name.strip() or code

        raw_type = item.get("asset_type")
        if raw_type is not None:
            if not isinstance(raw_type, str) or raw_type.strip().lower() not in ("stock", "etf"):
                raise ValueError(
                    f"holdings[{idx}].asset_type 仅支持 'stock' 或 'etf'，收到: {raw_type!r}"
                )
            asset_type = raw_type.strip().lower()
        else:
            asset_type = infer_asset_type(code)

        if code in merged:
            prev = merged[code]
            total_shares = prev.shares + shares
            weighted_cost = (prev.shares * prev.cost + shares * cost) / total_shares
            merged[code] = HoldingInput(
                code=code,
                name=prev.name if prev.name != code else name,
                shares=total_shares,
                cost=weighted_cost,
                asset_type=prev.asset_type,
            )
        else:
            merged[code] = HoldingInput(
                code=code,
                name=name,
                shares=shares,
                cost=cost,
                asset_type=asset_type,
            )
            order.append(code)

    return HoldingsBook(
        cash=cash,
        holdings=[merged[c] for c in order],
        source_path=source_path,
    )


def load_holdings(file_path: str | Path) -> HoldingsBook:
    """从本地 JSON 文件加载并校验持仓数据。"""
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(
            f"未找到持仓文件: {p}（可复制 holdings.example.json 为 holdings.json 后填写，或使用 --file 指定路径）"
        )
    if p.is_dir():
        raise ValueError(f"指定的持仓路径是目录而非文件: {p}")
    try:
        text = p.read_text(encoding="utf-8")
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"持仓文件 JSON 解析失败 ({p}): {exc}") from exc
    return parse_holdings_data(raw, source_path=str(p))


# ==================== 日线行情拉取（复用 monitor.py 三源机制） ====================
def normalize_daily_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """统一清洗日线 DataFrame：ts 升序去重、OHLC 为正数值、volume 非负。"""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    required_cols = {"open", "high", "low", "close"}
    if not required_cols.issubset(set(df.columns)):
        return None

    out = df.copy()
    if "ts" in out.columns:
        out["ts"] = out["ts"].astype(str).str[:10]
    elif "date" in out.columns:
        out["ts"] = out["date"].astype(str).str[:10]
    else:
        out["ts"] = [f"BAR-{i + 1:04d}" for i in range(len(out))]

    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "volume" in out.columns:
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0)
    else:
        out["volume"] = 0.0

    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[
        np.isfinite(out["open"])
        & np.isfinite(out["high"])
        & np.isfinite(out["low"])
        & np.isfinite(out["close"])
        & (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
    ]
    out["volume"] = out["volume"].where(np.isfinite(out["volume"]) & (out["volume"] >= 0), 0.0)
    out = out.drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)
    if out.empty:
        return None
    return out[["ts", "open", "high", "low", "close", "volume"]]


def _fetch_daily_tencent(code: str, bars: int = DEFAULT_BARS) -> Optional[pd.DataFrame]:
    """主数据源：复用 monitor.py 腾讯财经前复权日线接口（ifzq.gtimg.cn）。"""
    sym = monitor.a_share_prefix(code)
    d_rows: List[Any] = []
    for host in ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn"):
        try:
            url = f"{host}/appstock/app/fqkline/get?param={sym},day,,,{bars},qfq"
            resp = requests.get(url, headers=monitor.A_SHARE_HTTP_HEADERS, timeout=12)
            resp.raise_for_status()
            payload = resp.json()
            data_obj = payload.get("data") if isinstance(payload, dict) else None
            node = data_obj.get(sym) if isinstance(data_obj, dict) else None
            if isinstance(node, dict):
                d_rows = node.get("qfqday") or node.get("day") or []
            if isinstance(d_rows, list) and len(d_rows) >= MIN_INDICATOR_BARS:
                break
        except Exception:
            continue
    if not isinstance(d_rows, list) or len(d_rows) < MIN_INDICATOR_BARS:
        return None

    rows = []
    for row in d_rows:
        if not isinstance(row, list) or len(row) < 6:
            continue
        try:
            rows.append(
                {
                    "ts": str(row[0])[:10],
                    "open": float(row[1]),
                    "close": float(row[2]),
                    "high": float(row[3]),
                    "low": float(row[4]),
                    "volume": float(row[5]),
                }
            )
        except (TypeError, ValueError):
            continue
    return normalize_daily_df(pd.DataFrame(rows))


def _fetch_daily_sina(code: str, bars: int = DEFAULT_BARS) -> Optional[pd.DataFrame]:
    """备用数据源 #1：复用 monitor.py 新浪财经公开日线接口（scale=240）。"""
    sym = monitor.a_share_prefix(code)
    base_url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    resp = requests.get(
        base_url,
        params={"symbol": sym, "scale": "240", "ma": "no", "datalen": str(bars)},
        headers=monitor.A_SHARE_HTTP_HEADERS,
        timeout=12,
    )
    resp.raise_for_status()
    d_json = resp.json()
    if not isinstance(d_json, list) or len(d_json) < MIN_INDICATOR_BARS:
        return None

    rows = []
    for item in d_json:
        if not isinstance(item, dict):
            continue
        try:
            rows.append(
                {
                    "ts": str(item["day"])[:10],
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                    "volume": float(item["volume"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return normalize_daily_df(pd.DataFrame(rows))


def _fetch_daily_eastmoney(
    code: str, asset_type: str = "stock", bars: int = DEFAULT_BARS
) -> Optional[pd.DataFrame]:
    """备用数据源 #2：复用 monitor.py 东方财富 akshare 前复权日线接口。"""
    import akshare as ak

    lookback_cal_days = max(240, int(bars * 1.8))
    start_date = (monitor.now_bj() - timedelta(days=lookback_cal_days)).strftime("%Y%m%d")
    end_date = monitor.now_bj().strftime("%Y%m%d")

    if asset_type == "etf":
        d_raw = monitor.run_with_timeout(
            ak.fund_etf_hist_em,
            symbol=code,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
            timeout=15,
        )
    else:
        hist_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist")
        d_raw = monitor.run_with_timeout(
            hist_fn,
            symbol=code,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
            timeout=15,
        )

    if d_raw is None or len(d_raw) < MIN_INDICATOR_BARS:
        return None

    df = pd.DataFrame(
        {
            "ts": d_raw["日期"].astype(str).str[:10],
            "open": pd.to_numeric(d_raw["开盘"], errors="coerce"),
            "high": pd.to_numeric(d_raw["最高"], errors="coerce"),
            "low": pd.to_numeric(d_raw["最低"], errors="coerce"),
            "close": pd.to_numeric(d_raw["收盘"], errors="coerce"),
            "volume": pd.to_numeric(d_raw["成交量"], errors="coerce"),
        }
    )
    return normalize_daily_df(df.tail(bars))


def fetch_a_share_daily_klines(
    code: str,
    asset_type: str = "stock",
    bars: int = DEFAULT_BARS,
) -> Tuple[Optional[pd.DataFrame], str]:
    """
    多源容灾拉取 A 股/ETF 免费前复权日线（优先级：腾讯 -> 新浪 -> 东方财富）。
    成功返回 (df_daily, source_name)，失败返回 (None, error_message)。
    """
    errors: List[str] = []
    sources: Tuple[Tuple[str, Callable[[], Optional[pd.DataFrame]]], ...] = (
        ("腾讯", lambda: _fetch_daily_tencent(code, bars=bars)),
        ("新浪", lambda: _fetch_daily_sina(code, bars=bars)),
        ("东财", lambda: _fetch_daily_eastmoney(code, asset_type=asset_type, bars=bars)),
    )
    for src_name, fn in sources:
        try:
            df = fn()
            if df is not None and len(df) >= MIN_INDICATOR_BARS:
                return df, src_name
            errors.append(f"{src_name}:数据不足")
        except Exception as exc:
            errors.append(f"{src_name}:{exc}")
    return None, " | ".join(errors)


def make_offline_mock_fetcher(book: HoldingsBook) -> KlineFetcher:
    """生成确定性的离线模拟日线拉取器（仅用于 --offline-mock 离线 dry-run 演示）。"""
    cost_map = {h.code: h.cost for h in book.holdings}

    def _fetcher(code: str, asset_type: str = "stock", bars: int = DEFAULT_BARS) -> Tuple[Optional[pd.DataFrame], str]:
        n = max(80, bars)
        seed = int(hashlib.sha256(code.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        base_price = cost_map.get(code, 4.00 if code == DEFAULT_BENCHMARK_CODE else 20.0)
        # 制造略有不同的走势，便于演示多头/回调/跌破风险标签
        drift = 0.0008 if (seed % 3 != 0) else -0.0012
        vol = 0.012 if asset_type == "etf" else 0.020
        returns = rng.normal(drift, vol, size=n)
        prices = base_price * np.exp(np.cumsum(returns) - np.cumsum(returns)[int(n * 0.65)])

        end_day = monitor.now_bj().date()
        dates: List[str] = []
        cur = end_day
        while len(dates) < n:
            if cur.weekday() < 5:
                dates.append(cur.isoformat())
            cur -= timedelta(days=1)
        dates.reverse()

        rows = []
        for dt_str, c in zip(dates, prices):
            c_val = max(0.01, float(c))
            spread = c_val * float(rng.uniform(0.005, 0.022))
            o_val = max(0.01, c_val + float(rng.uniform(-spread * 0.5, spread * 0.5)))
            h_val = max(o_val, c_val) + spread * 0.5
            l_val = max(0.01, min(o_val, c_val) - spread * 0.5)
            rows.append(
                {
                    "ts": dt_str,
                    "open": round(o_val, 4),
                    "high": round(h_val, 4),
                    "low": round(l_val, 4),
                    "close": round(c_val, 4),
                    "volume": round(float(rng.uniform(1e6, 8e6)), 2),
                }
            )
        return normalize_daily_df(pd.DataFrame(rows)), "离线模拟"

    return _fetcher


# ==================== 技术指标与趋势计算 ====================
def compute_daily_indicators(df: pd.DataFrame) -> DailyIndicators:
    """
    计算单只标的日线技术指标（与 monitor.py 口径一致）：
    - EMA10 / EMA20 / EMA60 (ewm adjust=False)
    - ATR14 (Wilder RMA: alpha=1/14, adjust=False)
    - 20 日低点 / 60 日低点（不足 60 根时 low_60 为 None）
    - 偏离 EMA20 / EMA60 百分比，距 20 日 / 60 日低点百分比
    """
    clean = normalize_daily_df(df)
    if clean is None or len(clean) < MIN_INDICATOR_BARS:
        count = 0 if clean is None else len(clean)
        raise ValueError(f"有效日线 K 线数量不足（至少需要 {MIN_INDICATOR_BARS} 根，当前 {count} 根）")

    close = clean["close"].astype(float)
    high = clean["high"].astype(float)
    low = clean["low"].astype(float)

    ema10_ser = close.ewm(span=10, adjust=False).mean()
    ema20_ser = close.ewm(span=20, adjust=False).mean()
    ema60_ser = close.ewm(span=60, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14_ser = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    price = float(close.iloc[-1])
    ema10 = float(ema10_ser.iloc[-1])
    ema20 = float(ema20_ser.iloc[-1])
    ema60 = float(ema60_ser.iloc[-1])
    atr14 = float(atr14_ser.iloc[-1])
    atr14_pct = (atr14 / price * 100.0) if price > 0 else 0.0

    low_20 = float(low.tail(20).min())
    low_60: Optional[float] = float(low.tail(60).min()) if len(clean) >= 60 else None

    dev_ema20_pct = (price - ema20) / ema20 * 100.0 if ema20 > 0 else 0.0
    dev_ema60_pct = (price - ema60) / ema60 * 100.0 if ema60 > 0 else 0.0
    dist_low20_pct = (price - low_20) / low_20 * 100.0 if low_20 > 0 else 0.0
    dist_low60_pct: Optional[float] = (
        (price - low_60) / low_60 * 100.0 if (low_60 is not None and low_60 > 0) else None
    )

    return DailyIndicators(
        as_of_date=str(clean["ts"].iloc[-1]),
        bars_count=len(clean),
        price=price,
        ema10=ema10,
        ema20=ema20,
        ema60=ema60,
        atr14=atr14,
        atr14_pct=atr14_pct,
        low_20=low_20,
        low_60=low_60,
        dev_ema20_pct=dev_ema20_pct,
        dev_ema60_pct=dev_ema60_pct,
        dist_low20_pct=dist_low20_pct,
        dist_low60_pct=dist_low60_pct,
    )


def evaluate_benchmark_trend(
    indicators: Optional[DailyIndicators],
    code: str = DEFAULT_BENCHMARK_CODE,
    name: str = DEFAULT_BENCHMARK_NAME,
    source: str = "",
    error: str = "",
) -> BenchmarkStatus:
    """判定 510300（沪深300ETF）大盘趋势状态。"""
    if indicators is None:
        return BenchmarkStatus(
            code=code,
            name=name,
            source=source,
            indicators=None,
            trend_code="UNKNOWN",
            trend_label="行情缺失（无法判定）",
            trend_emoji="⚪",
            error=error or "基准日线拉取失败",
        )

    p = indicators.price
    e10, e20, e60 = indicators.ema10, indicators.ema20, indicators.ema60

    if p > e20 and p > e60:
        if e10 >= e20 >= e60:
            trend_code, trend_label, emoji = "BULL_STRONG", "多头强势（均线多头排列）", "🟢"
        else:
            trend_code, trend_label, emoji = "BULL", "多头偏强（站上EMA20与EMA60）", "🟢"
    elif p <= e20 and p > e60:
        trend_code, trend_label, emoji = "PULLBACK", "中期多头·短线回调（破EMA20守EMA60）", "🟡"
    elif p > e20 and p <= e60:
        trend_code, trend_label, emoji = "REBOUND", "中期弱势·短线反弹（站EMA20压EMA60）", "🟡"
    else:
        trend_code, trend_label, emoji = "BEAR", "空头防守（跌破EMA20与EMA60）", "🔴"

    return BenchmarkStatus(
        code=code,
        name=name,
        source=source,
        indicators=indicators,
        trend_code=trend_code,
        trend_label=trend_label,
        trend_emoji=emoji,
    )


# ==================== 规则化风险提示引擎 ====================
def evaluate_holding_risk_tags(
    indicators: DailyIndicators,
    weight_pct: float,
    pnl_pct: float,
    *,
    stale_trading_days: int = 0,
) -> List[str]:
    """根据仓位、均线、支撑位、停牌滞后与浮盈亏生成单票风险提示标签。"""
    tags: List[str] = []

    if stale_trading_days >= 2:
        tags.append(f"疑似停牌(行情滞后{stale_trading_days}交易日)")

    if weight_pct > MAX_SINGLE_WEIGHT_PCT:
        tags.append(f"单票仓位>{int(MAX_SINGLE_WEIGHT_PCT)}%")

    if indicators.price < indicators.ema60:
        tags.append("跌破EMA60")

    if indicators.price < indicators.ema20:
        tags.append("跌破EMA20")

    if indicators.dist_low20_pct < NEAR_LOW20_PCT:
        tags.append(f"距20日低点<{int(NEAR_LOW20_PCT)}%")

    if indicators.dist_low60_pct is not None and indicators.dist_low60_pct < NEAR_LOW60_PCT:
        tags.append(f"距60日低点<{int(NEAR_LOW60_PCT)}%")

    if indicators.ema10 < indicators.ema20 < indicators.ema60:
        tags.append("均线空头排列")

    if pnl_pct <= DEEP_LOSS_PCT:
        tags.append(f"浮亏>{int(abs(DEEP_LOSS_PCT))}%")

    if indicators.dev_ema20_pct >= OVEREXTENDED_EMA20_PCT:
        tags.append(f"偏离EMA20>+{int(OVEREXTENDED_EMA20_PCT)}%(短线乖离)")

    if indicators.bars_count < 60:
        tags.append("历史K线不足60日")

    return tags


def evaluate_portfolio_risk_tags(
    benchmark: BenchmarkStatus,
    equity_position_pct: float,
    failed_count: int,
) -> List[str]:
    """生成组合与大盘共振级风险提示标签。"""
    tags: List[str] = []
    if benchmark.indicators is None:
        tags.append(f"大盘基准({benchmark.code})行情拉取失败")
    if benchmark.indicators is not None and benchmark.indicators.price < benchmark.indicators.ema60:
        tags.append("大盘跌破EMA60")
    if benchmark.trend_code == "BEAR" and equity_position_pct > BEAR_HIGH_POSITION_PCT:
        tags.append(f"大盘空头且总仓位>{int(BEAR_HIGH_POSITION_PCT)}%")
    if equity_position_pct > HIGH_TOTAL_POSITION_PCT:
        tags.append(f"总仓位>{int(HIGH_TOTAL_POSITION_PCT)}%(现金缓冲偏低)")
    if failed_count > 0:
        tags.append(f"{failed_count}只持仓行情拉取失败")
    return tags


# ==================== 核心体检分析编排 ====================
def _parse_as_of_date(date_str: str) -> Optional[Any]:
    try:
        from datetime import datetime as _dt
        return _dt.strptime(str(date_str).strip()[:10], "%Y-%m-%d").replace(tzinfo=monitor.BJ_TZ)
    except Exception:
        return None


def analyze_holdings_report(
    book: HoldingsBook,
    *,
    benchmark_code: str = DEFAULT_BENCHMARK_CODE,
    benchmark_name: str = DEFAULT_BENCHMARK_NAME,
    fetcher: Optional[KlineFetcher] = None,
    bars: int = DEFAULT_BARS,
    sleep_sec: float = 0.15,
    is_mock: bool = False,
) -> PortfolioHealthReport:
    """拉取日线并汇总生成完整持仓体检报告。"""
    fetch_fn = fetcher or fetch_a_share_daily_klines
    norm_bench = normalize_a_share_code(benchmark_code)

    kline_cache: Dict[str, Tuple[Optional[pd.DataFrame], str]] = {}

    def _get_klines(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], str]:
        if code not in kline_cache:
            if kline_cache and sleep_sec > 0:
                time.sleep(sleep_sec)
            try:
                kline_cache[code] = fetch_fn(code, asset_type, bars)
            except Exception as exc:
                kline_cache[code] = (None, str(exc) or exc.__class__.__name__)
        return kline_cache[code]

    # 1. 拉取基准 510300（沪深300ETF）
    df_bench, bench_src = _get_klines(norm_bench, infer_asset_type(norm_bench))
    if df_bench is not None:
        try:
            bench_ind = compute_daily_indicators(df_bench)
            benchmark = evaluate_benchmark_trend(
                bench_ind, code=norm_bench, name=benchmark_name, source=bench_src
            )
        except Exception as exc:
            benchmark = evaluate_benchmark_trend(
                None, code=norm_bench, name=benchmark_name, source=bench_src, error=str(exc)
            )
    else:
        benchmark = evaluate_benchmark_trend(
            None, code=norm_bench, name=benchmark_name, error=bench_src
        )

    # 2. 拉取各持仓日线并计算单票指标与市值
    analyses: List[HoldingAnalysis] = []
    total_market_value = 0.0
    total_cost_value = 0.0
    failed_count = 0

    for h in book.holdings:
        cost_val = h.shares * h.cost
        df_h, src_or_err = _get_klines(h.code, h.asset_type)
        if df_h is None:
            failed_count += 1
            analyses.append(
                HoldingAnalysis(
                    holding=h,
                    data_ok=False,
                    error=src_or_err or "日线拉取失败",
                    cost_value=cost_val,
                    risk_tags=["行情拉取失败"],
                )
            )
            continue

        try:
            ind = compute_daily_indicators(df_h)
        except Exception as exc:
            failed_count += 1
            analyses.append(
                HoldingAnalysis(
                    holding=h,
                    data_ok=False,
                    source=src_or_err,
                    error=str(exc),
                    cost_value=cost_val,
                    risk_tags=["行情数据异常"],
                )
            )
            continue

        mv = h.shares * ind.price
        pnl_amt = mv - cost_val
        pnl_pct = ((ind.price - h.cost) / h.cost * 100.0) if (h.shares > 0 and h.cost > 0) else 0.0
        total_market_value += mv
        total_cost_value += cost_val

        analyses.append(
            HoldingAnalysis(
                holding=h,
                data_ok=True,
                source=src_or_err,
                indicators=ind,
                price=ind.price,
                market_value=mv,
                cost_value=cost_val,
                pnl_amount=pnl_amt,
                pnl_pct=pnl_pct,
            )
        )

    # 3. 汇总总资产与仓位占比，评估风险标签（含停牌/行情滞后检测）
    total_equity = book.cash + total_market_value
    cash_weight_pct = (book.cash / total_equity * 100.0) if total_equity > 0 else 0.0
    equity_position_pct = (total_market_value / total_equity * 100.0) if total_equity > 0 else 0.0
    total_pnl_amount = total_market_value - total_cost_value
    total_pnl_pct = (total_pnl_amount / total_cost_value * 100.0) if total_cost_value > 0 else 0.0

    ref_dt = _parse_as_of_date(benchmark.indicators.as_of_date) if benchmark.indicators is not None else None
    if ref_dt is None:
        holding_dts = [
            dt for x in analyses if x.data_ok and x.indicators is not None
            for dt in (_parse_as_of_date(x.indicators.as_of_date),) if dt is not None
        ]
        if holding_dts:
            ref_dt = max(holding_dts)

    for item in analyses:
        if item.data_ok and item.indicators is not None and item.market_value is not None and item.pnl_pct is not None:
            weight_pct = (item.market_value / total_equity * 100.0) if total_equity > 0 else 0.0
            item.weight_pct = weight_pct
            stale_td = 0
            if ref_dt is not None:
                item_dt = _parse_as_of_date(item.indicators.as_of_date)
                if item_dt is not None:
                    stale_td = monitor.count_trading_days(item_dt, ref_dt, market="a_share")
            item.risk_tags = evaluate_holding_risk_tags(
                item.indicators, weight_pct, item.pnl_pct, stale_trading_days=stale_td
            )

    # 按仓位占比降序排列（行情失败条目排在末尾）
    analyses.sort(
        key=lambda x: (1 if x.data_ok else 0, x.weight_pct if x.weight_pct is not None else -1.0),
        reverse=True,
    )

    portfolio_risk_tags = evaluate_portfolio_risk_tags(benchmark, equity_position_pct, failed_count)

    return PortfolioHealthReport(
        generated_at=monitor.now_bj().strftime("%Y-%m-%d %H:%M:%S CST"),
        source_path=book.source_path,
        cash=book.cash,
        total_market_value=total_market_value,
        total_cost_value=total_cost_value,
        total_equity=total_equity,
        cash_weight_pct=cash_weight_pct,
        equity_position_pct=equity_position_pct,
        total_pnl_amount=total_pnl_amount,
        total_pnl_pct=total_pnl_pct,
        benchmark=benchmark,
        holdings=analyses,
        portfolio_risk_tags=portfolio_risk_tags,
        is_mock=is_mock,
    )


# ==================== 报告渲染（终端文本 & 手机友好 Markdown） ====================
def _fmt_opt_price(val: Optional[float]) -> str:
    return monitor.fmt_price(val) if val is not None else "N/A"


def _fmt_opt_pct(val: Optional[float], signed: bool = True) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.2f}%" if signed else f"{val:.2f}%"


def format_text_report(report: PortfolioHealthReport) -> str:
    """生成清晰易读的终端纯文本持仓体检报告。"""
    lines: List[str] = []
    mock_banner = " [离线模拟行情]" if report.is_mock else ""
    lines.append("=" * 72)
    lines.append(f"A股/ETF 实盘持仓技术面体检报告{mock_banner}")
    lines.append(f"生成时间: {report.generated_at} | 持仓文件: {report.source_path or '<memory>'}")
    lines.append("=" * 72)

    # 1. 大盘状态
    b = report.benchmark
    lines.append(f"[大盘趋势] {b.name} ({b.code}): {b.trend_emoji} {b.trend_label}")
    if b.indicators is not None:
        bi = b.indicators
        lines.append(
            f"  现价: {monitor.fmt_price(bi.price)} (日期: {bi.as_of_date}, 源: {b.source}) | "
            f"EMA10/20/60: {monitor.fmt_price(bi.ema10)} / {monitor.fmt_price(bi.ema20)} / {monitor.fmt_price(bi.ema60)}"
        )
        lines.append(
            f"  偏离EMA20: {bi.dev_ema20_pct:+.2f}% | 偏离EMA60: {bi.dev_ema60_pct:+.2f}% | "
            f"ATR14: {monitor.fmt_price(bi.atr14)} ({bi.atr14_pct:.2f}%) | "
            f"20日低: {monitor.fmt_price(bi.low_20)} ({bi.dist_low20_pct:+.2f}%) | "
            f"60日低: {_fmt_opt_price(bi.low_60)} ({_fmt_opt_pct(bi.dist_low60_pct)})"
        )
    else:
        lines.append(f"  拉取失败: {b.error}")

    lines.append("-" * 72)

    # 2. 账户总览
    lines.append(
        f"[账户总览] 总资产: {report.total_equity:,.2f} 元 | "
        f"持仓市值: {report.total_market_value:,.2f} 元 ({report.equity_position_pct:.1f}%) | "
        f"现金余额: {report.cash:,.2f} 元 ({report.cash_weight_pct:.1f}%)"
    )
    lines.append(
        f"  持仓总浮盈亏: {report.total_pnl_amount:+,.2f} 元 ({report.total_pnl_pct:+.2f}%) | "
        f"持仓数量: {len(report.holdings)} 只"
    )
    if report.portfolio_risk_tags:
        lines.append(f"  组合风险提示: {' | '.join(report.portfolio_risk_tags)}")
    else:
        lines.append("  组合风险提示: 无显著组合级告警")

    lines.append("-" * 72)

    # 3. 持仓逐只明细
    lines.append("[持仓技术面明细]")
    if not report.holdings:
        lines.append("  当前空仓（无持仓标的）。")
    else:
        for idx, item in enumerate(report.holdings, start=1):
            h = item.holding
            if not item.data_ok or item.indicators is None:
                lines.append(
                    f"{idx}. {h.name} ({h.code}) | 股数: {h.shares:g} | 成本: {monitor.fmt_price(h.cost)} | "
                    f"状态: 行情拉取失败 ({item.error})"
                )
                continue

            ind = item.indicators
            tags_str = " / ".join(item.risk_tags) if item.risk_tags else "正常"
            lines.append(
                f"{idx}. {h.name} ({h.code}) [{h.asset_type.upper()}] | "
                f"仓位: {item.weight_pct:.2f}% | 市值: {item.market_value:,.2f} 元"
            )
            lines.append(
                f"   现价: {monitor.fmt_price(ind.price)} (成本 {monitor.fmt_price(h.cost)}, {h.shares:g}股) | "
                f"浮盈亏: {item.pnl_amount:+,.2f} 元 ({item.pnl_pct:+.2f}%)"
            )
            lines.append(
                f"   EMA10/20/60: {monitor.fmt_price(ind.ema10)} / {monitor.fmt_price(ind.ema20)} / {monitor.fmt_price(ind.ema60)} | "
                f"偏离EMA20: {ind.dev_ema20_pct:+.2f}% | 偏离EMA60: {ind.dev_ema60_pct:+.2f}%"
            )
            lines.append(
                f"   ATR14: {monitor.fmt_price(ind.atr14)} ({ind.atr14_pct:.2f}%) | "
                f"20日低点: {monitor.fmt_price(ind.low_20)} (距{ind.dist_low20_pct:+.2f}%) | "
                f"60日低点: {_fmt_opt_price(ind.low_60)} (距{_fmt_opt_pct(ind.dist_low60_pct)})"
            )
            lines.append(f"   风险标签: {tags_str} (日线截止 {ind.as_of_date}, 源: {item.source})")

    lines.append("=" * 72)
    return "\n".join(lines)


def format_markdown_report(report: PortfolioHealthReport) -> str:
    """
    生成适合手机竖屏阅读的 Markdown 摘要（卡片式排版，无需横向滑动宽表）。
    """
    lines: List[str] = []
    mock_note = " `离线模拟`" if report.is_mock else ""
    lines.append(f"### A股/ETF 持仓体检摘要{mock_note}")
    lines.append(f"> {report.generated_at}")
    lines.append("")

    # 1. 大盘趋势状态
    b = report.benchmark
    lines.append(f"#### 大盘状态 · {b.name} (`{b.code}`)")
    if b.indicators is not None:
        bi = b.indicators
        lines.append(f"- 趋势：{b.trend_emoji} **{b.trend_label}**（截止 `{bi.as_of_date}`）")
        lines.append(
            f"- 现价 `{monitor.fmt_price(bi.price)}`｜偏离 EMA20 `{bi.dev_ema20_pct:+.2f}%`｜偏离 EMA60 `{bi.dev_ema60_pct:+.2f}%`"
        )
        lines.append(
            f"- 均线：EMA10 `{monitor.fmt_price(bi.ema10)}`｜EMA20 `{monitor.fmt_price(bi.ema20)}`｜EMA60 `{monitor.fmt_price(bi.ema60)}`"
        )
        lines.append(
            f"- 波动/支撑：ATR14 `{monitor.fmt_price(bi.atr14)}` (`{bi.atr14_pct:.2f}%`)｜20日低 `{monitor.fmt_price(bi.low_20)}`｜60日低 `{_fmt_opt_price(bi.low_60)}`"
        )
    else:
        lines.append(f"- 趋势：{b.trend_emoji} **{b.trend_label}**（{b.error}）")
    lines.append("")

    # 2. 账户总览
    lines.append("#### 账户总览")
    lines.append(
        f"- 总资产：**`{report.total_equity:,.2f}` 元**｜仓位 **`{report.equity_position_pct:.1f}%`**｜现金 `{report.cash:,.2f}` 元 (`{report.cash_weight_pct:.1f}%`)"
    )
    lines.append(
        f"- 持仓市值：`{report.total_market_value:,.2f}` 元｜总浮盈亏：**`{report.total_pnl_amount:+,.2f}` 元 (`{report.total_pnl_pct:+.2f}%`)**"
    )
    if report.portfolio_risk_tags:
        tags_md = " ".join(f"`⚠️ {t}`" for t in report.portfolio_risk_tags)
        lines.append(f"- 组合提醒：{tags_md}")
    lines.append("")

    # 3. 风险预警汇总（手机首屏快速扫一眼）
    flagged = [x for x in report.holdings if x.risk_tags]
    lines.append("#### 风险预警速览")
    if flagged:
        for item in flagged:
            h = item.holding
            tags_md = " / ".join(f"`{t}`" for t in item.risk_tags)
            lines.append(f"- **{h.name}** (`{h.code}`): {tags_md}")
    else:
        lines.append("- ✅ 全部持仓未触发单票风险预警标签")
    lines.append("")

    # 4. 持仓明细卡片
    lines.append("#### 持仓明细")
    if not report.holdings:
        lines.append("- 当前空仓（无持仓标的）")
    else:
        for idx, item in enumerate(report.holdings, start=1):
            h = item.holding
            if not item.data_ok or item.indicators is None:
                lines.append(f"**{idx}. {h.name} (`{h.code}`)** · ⚠️ 行情拉取失败")
                lines.append(f"- 持股 `{h.shares:g}`｜成本 `{monitor.fmt_price(h.cost)}`｜原因：{item.error}")
                lines.append("")
                continue

            ind = item.indicators
            pnl_icon = "📈" if (item.pnl_amount or 0.0) >= 0 else "📉"
            lines.append(
                f"**{idx}. {h.name} (`{h.code}`)** · 仓位 `{item.weight_pct:.1f}%` · {pnl_icon} `{item.pnl_pct:+.2f}%`"
            )
            lines.append(
                f"- 现价 `{monitor.fmt_price(ind.price)}`｜成本 `{monitor.fmt_price(h.cost)}`｜市值 `{item.market_value:,.2f}` 元｜浮盈亏 `{item.pnl_amount:+,.2f}` 元"
            )
            lines.append(
                f"- 均线：EMA10 `{monitor.fmt_price(ind.ema10)}`｜EMA20 `{monitor.fmt_price(ind.ema20)}` (`{ind.dev_ema20_pct:+.2f}%`)｜EMA60 `{monitor.fmt_price(ind.ema60)}` (`{ind.dev_ema60_pct:+.2f}%`)"
            )
            lines.append(
                f"- 波动/低点：ATR14 `{monitor.fmt_price(ind.atr14)}` (`{ind.atr14_pct:.2f}%`)｜20日低 `{monitor.fmt_price(ind.low_20)}` (`{ind.dist_low20_pct:+.2f}%`)｜60日低 `{_fmt_opt_price(ind.low_60)}` (`{_fmt_opt_pct(ind.dist_low60_pct)}`)"
            )
            if item.risk_tags:
                tags_md = " ".join(f"`⚠️ {t}`" for t in item.risk_tags)
                lines.append(f"- 风险标签：{tags_md}")
            else:
                lines.append("- 风险标签：`✅ 正常`")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ==================== 微信推送（PushPlus） ====================
def build_push_title(report: PortfolioHealthReport) -> str:
    """构造微信推送标题：包含日期、大盘状态与总浮盈亏简报。"""
    date_str = str(report.generated_at or "").strip()[:10]
    if not date_str and report.benchmark.indicators is not None:
        date_str = report.benchmark.indicators.as_of_date
    b = report.benchmark
    return (
        f"【持仓体检 {date_str}】{b.name}:{b.trend_label}｜"
        f"浮盈亏 {report.total_pnl_amount:+,.0f}元({report.total_pnl_pct:+.2f}%)"
    )


def push_holdings_report_to_wechat(
    report: PortfolioHealthReport,
    push_token: Optional[str] = None,
    is_offline_mock: bool = False,
) -> bool:
    """
    通过 PushPlus 将 Markdown 格式持仓体检摘要推送至微信。
    - 优先使用 --push-token，未提供时回退环境变量 PUSHPLUS_TOKEN；
    - 离线演练（--offline-mock）或未配置 token 时严禁发起真实网络请求，仅在终端打印模拟推送提示；
    - HTTP 非 200、接口错误或网络异常时打印清晰告警而不崩溃。
    """
    title = build_push_title(report)
    md_content = format_markdown_report(report)
    token = (push_token or "").strip() or os.environ.get("PUSHPLUS_TOKEN", "").strip()

    if is_offline_mock:
        print(
            f"\n[微信推送模拟提示] 当前为 --offline-mock 离线模式，已拦截真实网络请求（未发送 PushPlus）。\n"
            f"  推送标题: {title}\n"
            f"  模板类型: markdown｜正文长度: {len(md_content)} 字符\n"
        )
        return False

    if not token:
        print(
            f"\n[微信推送模拟提示] 未提供 --push-token 且未配置环境变量 PUSHPLUS_TOKEN，已跳过真实网络推送。\n"
            f"  推送标题: {title}\n"
            f"  模板类型: markdown｜正文长度: {len(md_content)} 字符\n"
        )
        return False

    payload = {
        "token": token,
        "title": title,
        "content": md_content,
        "template": "markdown",
    }
    try:
        resp = requests.post(PUSHPLUS_URL, json=payload, timeout=PUSHPLUS_TIMEOUT)
        if resp.status_code != 200:
            print(
                f"[PushPlus 告警] 微信推送失败，HTTP 状态码 {resp.status_code}: {resp.text[:200]}",
                file=sys.stderr,
            )
            return False
        try:
            res = resp.json()
        except ValueError:
            print(
                f"[PushPlus 告警] 微信推送响应非合法 JSON: {resp.text[:200]}",
                file=sys.stderr,
            )
            return False
        if not isinstance(res, dict) or res.get("code") != 200:
            print(f"[PushPlus 告警] 微信推送接口返回异常: {res}", file=sys.stderr)
            return False
        print(f"[微信推送成功] {title}")
        return True
    except Exception as exc:
        print(f"[PushPlus 告警] 微信推送网络异常: {exc}", file=sys.stderr)
        return False


# ==================== CLI 入口 ====================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="A股/ETF 实盘持仓技术面体检工具（纯本地只读，不修改仓库配置与账本）"
    )
    parser.add_argument(
        "--file",
        default=DEFAULT_HOLDINGS_FILE,
        help=f"持仓 JSON 文件路径（默认: {DEFAULT_HOLDINGS_FILE}）",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="输出适合手机阅读的 Markdown 摘要",
    )
    parser.add_argument(
        "--benchmark",
        default=DEFAULT_BENCHMARK_CODE,
        help=f"大盘趋势基准代码（默认: {DEFAULT_BENCHMARK_CODE} 沪深300ETF）",
    )
    parser.add_argument(
        "--bars",
        type=int,
        default=DEFAULT_BARS,
        help=f"拉取日线根数（默认: {DEFAULT_BARS}，至少 60 根以计算 60 日低点与 EMA60）",
    )
    parser.add_argument(
        "--offline-mock",
        action="store_true",
        help="使用离线确定性模拟 K 线进行 dry-run 演练（不访问外网）",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="通过 PushPlus 将 Markdown 持仓体检摘要推送至微信（离线或无 token 时仅打印模拟提示）",
    )
    parser.add_argument(
        "--push-token",
        default="",
        help="PushPlus 推送 Token（优先使用；未提供时读取环境变量 PUSHPLUS_TOKEN）",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.bars < MIN_INDICATOR_BARS:
        print(f"错误: --bars 至少需要 {MIN_INDICATOR_BARS}，收到: {args.bars}", file=sys.stderr)
        return 2

    try:
        norm_benchmark = normalize_a_share_code(args.benchmark)
        book = load_holdings(args.file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"输入错误: {exc}", file=sys.stderr)
        return 2

    fetcher = make_offline_mock_fetcher(book) if args.offline_mock else fetch_a_share_daily_klines
    sleep_sec = 0.0 if args.offline_mock else 0.15

    report = analyze_holdings_report(
        book,
        benchmark_code=norm_benchmark,
        fetcher=fetcher,
        bars=args.bars,
        sleep_sec=sleep_sec,
        is_mock=args.offline_mock,
    )

    output = format_markdown_report(report) if args.markdown else format_text_report(report)
    print(output, end="" if output.endswith("\n") else "\n")

    if args.push:
        push_holdings_report_to_wechat(
            report,
            push_token=args.push_token,
            is_offline_mock=args.offline_mock,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
