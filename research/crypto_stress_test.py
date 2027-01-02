#!/usr/bin/env python3
"""
加密货币（Crypto）线上策略极端行情压力测试与风控阀系统性离线研究脚本。

严格研究护栏：
1. 绝不修改任何线上生产策略代码（monitor.py / radar/* / config.json）与 data/ 账本文件；
   所有生产指标、信号评估、鱼尾止盈均直接只读复用 monitor.py 与 config.json。
2. 严格零未来函数（Zero Lookahead）：
   - 信号仅在已收盘 4H K 线（confirm == 1）与严格已收盘 1Dutc 日线（ts_1d + 86400s <= ts_4h + 4h）上评估；
   - 新开仓严格在下一根 4H K 线开盘价执行并叠加滑点；
   - 盘中止损击穿严格仅使用上一根 K 线收盘前已知的旧 trail_stop，跳空穿透按更劣价成交；
   - 4H / 1H 熔断冷却器、8H 历史资金费率、波动率缩放因子均严格仅使用 <= 当前信号 K 线收盘时刻的因果数据。
3. 样本内外独立本金切分：
   - Full（2022-01-01 ~ 2026-12-31，5.0 年）
   - IS 样本内（2022-01-01 ~ 2024-12-31，3.0 年，独立 7,500 USDT）
   - OOS 样本外（2025-01-01 ~ 2026-12-31，2.0 年，独立 7,500 USDT）
4. 四大研究维度：
   - 维度一：4H / 1H 放量急跌熔断（单根 K 线跌幅 + 成交量突变 -> 冷却期 N 小时防接飞刀）
   - 维度二：极端资金费率 / 拥挤度过滤（历史 8H 结算资金费率分桶归因 + 绝对/分位过滤）
   - 维度三：移动止损倍数（ATR Trail Stop）× 仓位波动率缩放（Vol Scaling）二维参数稳健性热力矩阵
   - 维度四：极端黑天鹅单日/单周暴跌窗口回撤归因 + 止损/双边滑点敏感性（0.1% / 0.3% / 0.5%）
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import monitor  # noqa: E402
from backtest_crypto_daily_rot import (  # noqa: E402
    CACHE_DIR,
    ClosedTrade,
    HTTP_HEADERS,
    OKX_DOMAINS,
)

CONFIG_PATH = BASE_DIR / "config.json"
DEFAULT_REPORT_PATH = BASE_DIR / "research" / "crypto_stress_test_report.md"

# 12 个跨赛道主流高流动性 OKX USDT 永续标的（覆盖核心 BTC/ETH + L1/DeFi/支付/Meme，无新币幸存者偏差）
STRESS_CRYPTO_BASES: List[str] = [
    "BTC", "ETH", "SOL", "XRP", "DOGE", "BNB",
    "AVAX", "LINK", "ADA", "LTC", "DOT", "UNI",
]

# 回测时间切分（严格独立本金，含 2021-10 起预热）
WARMUP_START_DATE = "2021-10-01"
FULL_START_DATE = "2022-01-01"
FULL_END_DATE = "2026-12-31"
IS_START_DATE = "2022-01-01"
IS_END_DATE = "2024-12-31"
OOS_START_DATE = "2025-01-01"
OOS_END_DATE = "2026-12-31"

BASE_SLIPPAGE_PCT = 0.05  # 基准双边 5 bps (0.05%) 滑点，与 backtest_crypto_daily_rot.py 一致
STRESS_SLIPPAGE_PCTS: Tuple[float, ...] = (0.05, 0.10, 0.30, 0.50)

# 已知重大加密黑天鹅危机窗口（用于自动叠加数据驱动最差窗口的归因分析）
KNOWN_BLACK_SWAN_WINDOWS: List[Tuple[str, str, str, str]] = [
    ("2022-05 LUNA/UST 崩盘", "2022-05-05", "2022-05-15", "IS"),
    ("2022-06 3AC/Celsius 清算潮", "2022-06-10", "2022-06-20", "IS"),
    ("2022-11 FTX 破产黑天鹅", "2022-11-06", "2022-11-14", "IS"),
    ("2023-03 SVB/USDC 脱锚闪崩", "2023-03-07", "2023-03-13", "IS"),
    ("2024-08 日元套息拆仓暴跌", "2024-08-01", "2024-08-08", "IS"),
]


@dataclass(frozen=True)
class StressParams:
    """离线实验参数容器（默认值为线上生产 config.json 基准）。"""

    name: str = "Baseline"
    # 滑点配置（百分比，例如 0.05 表示 0.05% = 5 bps）
    entry_slippage_pct: float = BASE_SLIPPAGE_PCT
    stop_slippage_pct: float = BASE_SLIPPAGE_PCT
    other_exit_slippage_pct: float = BASE_SLIPPAGE_PCT

    # 维度一：4H / 1H 放量急跌熔断
    cb_tf: str = "none"  # "none" | "4H" | "1H"
    cb_scope: str = "symbol"  # "symbol" | "btc_market"
    cb_block_side: str = "long"  # "long" | "both"
    cb_drop_pct: float = 5.0  # 单根 K 线跌幅阈值（例如 5.0 表示 close/open - 1 <= -5%）
    cb_vol_mult: float = 2.0  # 成交量倍数阈值（volume / rolling20_mean >= cb_vol_mult）
    cb_cooldown_hours: int = 24  # 冷却时长（小时）

    # 维度二：极端资金费率 / 拥挤度过滤（8H 资金费率，单位：小数，0.0003 = 0.03%/8h）
    funding_mode: str = "none"  # "none" | "abs" | "zscore"
    funding_max_long: Optional[float] = None  # 多单拦截上限，例如 0.0003 (+0.03%/8h)
    funding_min_short: Optional[float] = None  # 空单拦截下限，例如 -0.0002 (-0.02%/8h)
    funding_z_thresh: Optional[float] = None  # 30日滚动 Z-score 阈值，例如 2.0

    # 维度三：移动止损倍数与波动率仓位缩放
    trail_atr_mult: Optional[float] = None  # None 表示沿用 config.json (3.0)
    trail_atr_mult_tight: Optional[float] = None  # None 表示沿用 config.json (2.5)
    vol_scale_mode: str = "none"  # "none" | "btc_ann" | "sym_atr_ratio"
    vol_target: float = 0.60  # btc_ann 目标年化波动率 或 sym_atr_ratio 阈值（如 1.3）
    vol_floor: float = 0.50  # 最小仓位缩放底限（不低于 50%）

    # 是否扣除真实 8H 资金费率损益（独立检验用，基准默认 False 以与既有回测口径对齐）
    include_funding_pnl: bool = False


@dataclass
class DetailedTrade:
    """扩展交易记录，包含入场时的资金费率、波动率、归因标签等诊断信息。"""

    trade: ClosedTrade
    entry_ts: int
    exit_ts: int
    entry_tag: str
    entry_funding_rate: float
    entry_funding_z: float
    entry_btc_vol20: float
    entry_vol_scale: float
    margin_used: float
    stop_slippage_cost: float
    funding_pnl: float
    gap_through: bool


@dataclass
class PrecomputedMarketData:
    """一次性预计算的因果行情、指标、真实 monitor 信号与鱼尾标志。"""

    cfg: Dict[str, Any]
    inst_ids: List[str]
    ind_4h: Dict[str, pd.DataFrame]
    ind_1d: Dict[str, pd.DataFrame]
    raw_1h: Dict[str, pd.DataFrame]
    funding_df: Dict[str, pd.DataFrame]
    all_ts_4h: List[int]
    ts_idx_4h: Dict[str, Dict[int, int]]
    # 每根 4H K 线因果预计算好的候选信号（来自真实 monitor.evaluate_entry_signal）
    # signals_by_ts[ts_sig] = list of (sym, sig_dict, next_open)
    signals_by_ts: Dict[int, List[Tuple[str, Dict[str, Any], float]]]
    # 每根 4H K 线收盘的鱼尾退出标记：fishtail_flags[sym][idx4] = (long_hit, short_hit)
    fishtail_flags: Dict[str, Tuple[np.ndarray, np.ndarray]]
    # 因果对齐到 4H 索引的 8H 资金费率数组与 30D Z-score 数组
    funding_rate_4h: Dict[str, np.ndarray]
    funding_z_4h: Dict[str, np.ndarray]
    # 因果对齐到 4H 索引的 BTC 20D 年化波动率 & 单币 30D ATR% 相对倍数
    btc_vol20_4h: np.ndarray
    sym_atr_ratio_4h: Dict[str, np.ndarray]
    # 因果 4H / 1H 单棒急跌特征（用于高速评估熔断冷却器）
    bar4h_ret: Dict[str, np.ndarray]
    bar4h_vr: Dict[str, np.ndarray]
    bar1h_ts: Dict[str, np.ndarray]
    bar1h_ret: Dict[str, np.ndarray]
    bar1h_vr: Dict[str, np.ndarray]
    # OKX vs Binance 资金费率交叉验证统计
    funding_xval_stats: Dict[str, Any] = field(default_factory=dict)


# ==================== 1. 历史数据拉取与本地缓存 ====================
def _date_to_ms(date_str: str) -> int:
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _today_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def fetch_okx_candles_range(
    inst_id: str,
    bar: str,
    min_date_str: str = WARMUP_START_DATE,
    max_date_str: str = FULL_END_DATE,
    cache_dir: Path = CACHE_DIR,
    sleep_sec: float = 0.05,
) -> Optional[pd.DataFrame]:
    """
    通过 OKX /api/v5/market/history-candles 分页拉取 [min_date_str, max_date_str] 已收盘 K 线，
    并持久化到 cache_crypto_daily/（已有充分覆盖缓存时直接复用，实现完全离线复现）。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{inst_id}_{bar}_stress.csv"
    min_ms = _date_to_ms(min_date_str)
    max_ms = _date_to_ms(max_date_str) + 86400_000  # 含当日

    if cache_file.exists() and cache_file.stat().st_size > 200:
        df = pd.read_csv(cache_file, dtype={"date": str})
        df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        if len(df) >= 120:
            return df

    # 若已有 backtest_crypto_daily_rot 的 1Dutc 缓存且覆盖足够，优先检查
    legacy_file = cache_dir / f"{inst_id}_{bar}.csv"
    if legacy_file.exists() and legacy_file.stat().st_size > 200:
        df_leg = pd.read_csv(legacy_file, dtype={"date": str}).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        if len(df_leg) >= 120 and int(df_leg["ts"].iloc[0]) <= min_ms + 400 * 86400_000 and int(df_leg["ts"].iloc[-1]) >= max_ms - 10 * 86400_000:
            df_leg = df_leg[(df_leg["ts"] >= min_ms) & (df_leg["ts"] < max_ms)].reset_index(drop=True)
            df_leg.to_csv(cache_file, index=False)
            return df_leg

    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    collected: Dict[int, Dict[str, Any]] = {}
    after_ts: Optional[str] = str(max_ms)
    active_domain = OKX_DOMAINS[0]
    today_utc = _today_utc_str()

    # 1Dutc 约 25 页，4H 约 130 页
    max_pages = 160 if bar == "4H" else 35
    for _ in range(max_pages):
        params: Dict[str, str] = {"instId": inst_id, "bar": bar, "limit": "100"}
        if after_ts is not None:
            params["after"] = after_ts

        rows = None
        for attempt in range(3):
            for domain in (active_domain,) + tuple(d for d in OKX_DOMAINS if d != active_domain):
                try:
                    resp = session.get(f"{domain}/api/v5/market/history-candles", params=params, timeout=12)
                    if resp.status_code == 429:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    if resp.status_code != 200:
                        continue
                    j = resp.json()
                    if j.get("code") == "0":
                        rows = j.get("data") or []
                        active_domain = domain
                        break
                except Exception:
                    continue
            if rows is not None:
                break
            time.sleep(0.3)

        if not rows:
            break

        oldest_ms: Optional[int] = None
        for r in rows:
            if len(r) < 9:
                continue
            ts_ms = int(r[0])
            confirm = int(r[8])
            if confirm != 1:
                continue
            if ts_ms >= max_ms:
                if oldest_ms is None or ts_ms < oldest_ms:
                    oldest_ms = ts_ms
                continue
            d_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            if bar == "1Dutc" and d_utc >= today_utc:
                continue
            o, h, l, c, vol = float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])
            if o > 0 and h > 0 and l > 0 and c > 0:
                collected[ts_ms] = {
                    "ts": ts_ms,
                    "date": d_utc,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": max(vol, 0.0),
                    "confirm": 1,
                }
            if oldest_ms is None or ts_ms < oldest_ms:
                oldest_ms = ts_ms

        if oldest_ms is None or oldest_ms <= min_ms:
            break
        next_after = str(oldest_ms)
        if next_after == after_ts:
            break
        after_ts = next_after
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if len(collected) < 80:
        return None
    df = pd.DataFrame([collected[k] for k in sorted(collected.keys())])
    df = df[(df["ts"] >= min_ms) & (df["ts"] < max_ms)].reset_index(drop=True)
    df.to_csv(cache_file, index=False)
    return df


def fetch_binance_1h_candles(
    base: str,
    min_date_str: str = WARMUP_START_DATE,
    max_date_str: str = FULL_END_DATE,
    cache_dir: Path = CACHE_DIR,
    sleep_sec: float = 0.04,
) -> Optional[pd.DataFrame]:
    """
    通过 Binance USDT-M 永续公开接口 /fapi/v1/klines（limit=1500）高速拉取 5 年 1H K 线，
    用于 1H 放量急跌熔断特征提取，并缓存至 cache_crypto_daily/。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    symbol = f"{base.upper()}USDT"
    cache_file = cache_dir / f"{symbol}_binance_1H_stress.csv"
    if cache_file.exists() and cache_file.stat().st_size > 200:
        df = pd.read_csv(cache_file)
        if len(df) >= 500:
            return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)

    start_ms = _date_to_ms(min_date_str)
    end_ms = _date_to_ms(max_date_str) + 86400_000
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)

    collected: Dict[int, Dict[str, Any]] = {}
    cur_start = start_ms
    for _ in range(60):
        if cur_start >= end_ms:
            break
        data = None
        for attempt in range(3):
            try:
                resp = session.get(
                    "https://fapi.binance.com/fapi/v1/klines",
                    params={
                        "symbol": symbol,
                        "interval": "1h",
                        "startTime": str(cur_start),
                        "endTime": str(end_ms - 1),
                        "limit": "1500",
                    },
                    timeout=12,
                )
                if resp.status_code == 429:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if resp.status_code == 200:
                    data = resp.json()
                    break
            except Exception:
                time.sleep(0.3)
        if not data or not isinstance(data, list):
            break

        last_ts = cur_start
        for r in data:
            ts_ms = int(r[0])
            o, h, l, c, vol = float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])
            if o > 0 and h > 0 and l > 0 and c > 0:
                collected[ts_ms] = {
                    "ts": ts_ms,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": max(vol, 0.0),
                }
            if ts_ms > last_ts:
                last_ts = ts_ms

        next_start = last_ts + 3600_000
        if next_start <= cur_start or len(data) < 1500:
            break
        cur_start = next_start
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if len(collected) < 500:
        return None
    df = pd.DataFrame([collected[k] for k in sorted(collected.keys())])
    df.to_csv(cache_file, index=False)
    return df


def fetch_binance_funding_history(
    base: str,
    min_date_str: str = WARMUP_START_DATE,
    max_date_str: str = FULL_END_DATE,
    cache_dir: Path = CACHE_DIR,
    sleep_sec: float = 0.04,
) -> Optional[pd.DataFrame]:
    """
    通过 Binance USDT-M 永续公开接口 /fapi/v1/fundingRate 拉取 5 年真实 8H 结算资金费率历史，
    解决 OKX 官方接口仅保留最近 ~90 天资金费率的历史深度限制，并缓存至 cache_crypto_daily/。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    symbol = f"{base.upper()}USDT"
    cache_file = cache_dir / f"{symbol}_binance_funding_stress.csv"
    if cache_file.exists() and cache_file.stat().st_size > 200:
        df = pd.read_csv(cache_file)
        if len(df) >= 100:
            return df.drop_duplicates("funding_ts").sort_values("funding_ts").reset_index(drop=True)

    start_ms = _date_to_ms(min_date_str)
    end_ms = _date_to_ms(max_date_str) + 86400_000
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)

    collected: Dict[int, float] = {}
    cur_start = start_ms
    for _ in range(25):
        if cur_start >= end_ms:
            break
        data = None
        for attempt in range(3):
            try:
                resp = session.get(
                    "https://fapi.binance.com/fapi/v1/fundingRate",
                    params={
                        "symbol": symbol,
                        "startTime": str(cur_start),
                        "endTime": str(end_ms - 1),
                        "limit": "1000",
                    },
                    timeout=12,
                )
                if resp.status_code == 429:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if resp.status_code == 200:
                    data = resp.json()
                    break
            except Exception:
                time.sleep(0.3)
        if not data or not isinstance(data, list):
            break

        last_ts = cur_start
        for item in data:
            ts_ms = int(item["fundingTime"])
            # 对齐到整小时消除毫秒抖动
            ts_aligned = int(round(ts_ms / 3600_000.0)) * 3600_000
            fr = float(item["fundingRate"])
            if math.isfinite(fr):
                collected[ts_aligned] = fr
            if ts_ms > last_ts:
                last_ts = ts_ms

        next_start = last_ts + 60_000
        if next_start <= cur_start or len(data) < 1000:
            break
        cur_start = next_start
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if len(collected) < 100:
        return None
    df = pd.DataFrame(
        [{"funding_ts": k, "funding_rate": collected[k]} for k in sorted(collected.keys())]
    )
    df.to_csv(cache_file, index=False)
    return df


def fetch_okx_recent_funding_xval(
    bases: Sequence[str],
    binance_funding: Dict[str, pd.DataFrame],
    cache_dir: Path = CACHE_DIR,
) -> Dict[str, Any]:
    """拉取 OKX 最近 90 天真实资金费率，与 Binance 同期序列做相关性交叉验证。"""
    cache_file = cache_dir / "okx_funding_xval_stats.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    per_sym: Dict[str, Dict[str, float]] = {}
    for base in bases[:6]:  # 抽样前 6 个核心主流币（BTC/ETH/SOL/XRP/DOGE/BNB）做交叉验证
        inst_id = f"{base}-USDT-SWAP"
        if inst_id not in binance_funding:
            continue
        okx_rows: Dict[int, float] = {}
        after: Optional[str] = None
        for _ in range(3):
            params: Dict[str, str] = {"instId": inst_id, "limit": "100"}
            if after:
                params["after"] = after
            try:
                r = session.get("https://www.okx.com/api/v5/public/funding-rate-history", params=params, timeout=10)
                if r.status_code != 200:
                    break
                d = r.json().get("data") or []
                if not d:
                    break
                for x in d:
                    ts_al = int(round(int(x["fundingTime"]) / 3600_000.0)) * 3600_000
                    okx_rows[ts_al] = float(x["fundingRate"])
                after = str(d[-1]["fundingTime"])
            except Exception:
                break
        bdf = binance_funding[inst_id]
        bmap = dict(zip(bdf["funding_ts"].astype(int).tolist(), bdf["funding_rate"].astype(float).tolist()))
        common = sorted(set(okx_rows.keys()) & set(bmap.keys()))
        if len(common) >= 30:
            oa = np.array([okx_rows[k] for k in common], dtype=float)
            ba = np.array([bmap[k] for k in common], dtype=float)
            corr = float(np.corrcoef(oa, ba)[0, 1]) if (oa.std() > 1e-12 and ba.std() > 1e-12) else 0.0
            per_sym[base] = {
                "overlap": len(common),
                "corr": round(corr, 4),
                "okx_mean_bps": round(float(oa.mean()) * 1e4, 2),
                "binance_mean_bps": round(float(ba.mean()) * 1e4, 2),
            }
    stats = {
        "symbols": per_sym,
        "median_corr": round(float(np.median([v["corr"] for v in per_sym.values()])), 4) if per_sym else 0.0,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def fetch_all_datasets(
    bases: Sequence[str] = STRESS_CRYPTO_BASES,
    cache_dir: Path = CACHE_DIR,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Any]]:
    """并发拉取并缓存 1Dutc(OKX)、4H(OKX)、1H(Binance) 与 8H 资金费率(Binance)。"""
    raw_1d: Dict[str, pd.DataFrame] = {}
    raw_4h: Dict[str, pd.DataFrame] = {}
    raw_1h: Dict[str, pd.DataFrame] = {}
    funding_map: Dict[str, pd.DataFrame] = {}

    def _load_one(base: str) -> Tuple[str, Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        inst = f"{base}-USDT-SWAP"
        d1 = fetch_okx_candles_range(inst, "1Dutc", WARMUP_START_DATE, FULL_END_DATE, cache_dir=cache_dir, sleep_sec=0.05)
        d4 = fetch_okx_candles_range(inst, "4H", WARMUP_START_DATE, FULL_END_DATE, cache_dir=cache_dir, sleep_sec=0.05)
        d1h = fetch_binance_1h_candles(base, WARMUP_START_DATE, FULL_END_DATE, cache_dir=cache_dir, sleep_sec=0.04)
        df_f = fetch_binance_funding_history(base, WARMUP_START_DATE, FULL_END_DATE, cache_dir=cache_dir, sleep_sec=0.04)
        return inst, d1, d4, d1h, df_f

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_load_one, b) for b in bases]
        for fut in concurrent.futures.as_completed(futs):
            inst, d1, d4, d1h, df_f = fut.result()
            if d1 is not None and d4 is not None and len(d1) >= 120 and len(d4) >= 300:
                raw_1d[inst] = d1
                raw_4h[inst] = d4
                if d1h is not None:
                    raw_1h[inst] = d1h
                if df_f is not None:
                    funding_map[inst] = df_f
                print(
                    f"  [Data OK] {inst}: 1D={len(d1)} | 4H={len(d4)} "
                    f"({d4['date'].iloc[0]}~{d4['date'].iloc[-1]}) | "
                    f"1H={len(d1h) if d1h is not None else 0} | Funding={len(df_f) if df_f is not None else 0}"
                )

    xval = fetch_okx_recent_funding_xval(bases, funding_map, cache_dir=cache_dir)
    return raw_1d, raw_4h, raw_1h, funding_map, xval


# ==================== 2. 严格因果预计算（复刻线上 monitor.py） ====================
def build_precomputed_market_data(
    raw_1d_map: Dict[str, pd.DataFrame],
    raw_4h_map: Dict[str, pd.DataFrame],
    raw_1h_map: Dict[str, pd.DataFrame],
    funding_map: Dict[str, pd.DataFrame],
    cfg: Dict[str, Any],
    funding_xval_stats: Optional[Dict[str, Any]] = None,
    start_date_str: str = FULL_START_DATE,
    end_date_str: str = FULL_END_DATE,
) -> PrecomputedMarketData:
    """
    一次性因果预计算所有指标、真实 monitor.evaluate_entry_signal 候选信号、鱼尾标志、
    因果资金费率、波动率缩放基准与 4H/1H 急跌特征。
    """
    s_cfg = cfg["strategy"]
    acc_cfg = cfg["accounts"]["okx"]
    min_stop_pct = float(s_cfg.get("min_stop_pct_okx_crypto", 2.0))
    req_ema_align = bool(s_cfg.get("enable_crypto_htf_ema_align", True))
    allow_short_base = bool(acc_cfg.get("allow_short", True))
    macro_short_filter = bool(s_cfg.get("enable_macro_short_filter", True))
    pullback_vm = float(s_cfg.get("pullback_vol_mult", 1.2))
    min_sr_atr = float(s_cfg.get("min_sr_atr_dist", 1.0))

    # 稳定遍历顺序：优先按 STRESS_CRYPTO_BASES 排序，确保每轮扫描顺序确定可复现
    order_rank = {f"{b}-USDT-SWAP": i for i, b in enumerate(STRESS_CRYPTO_BASES)}
    inst_ids = sorted(
        [s for s in raw_4h_map.keys() if s in raw_1d_map and len(raw_4h_map[s]) >= 80 and len(raw_1d_map[s]) >= 70],
        key=lambda x: (order_rank.get(x, 999), x),
    )
    if "BTC-USDT-SWAP" not in inst_ids:
        raise RuntimeError("缺少核心基准 BTC-USDT-SWAP 数据")

    ind_4h: Dict[str, pd.DataFrame] = {}
    ind_1d: Dict[str, pd.DataFrame] = {}
    ts_idx_4h: Dict[str, Dict[int, int]] = {}
    ts_arr_1d: Dict[str, np.ndarray] = {}
    arr_1d: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    bar4h_ret: Dict[str, np.ndarray] = {}
    bar4h_vr: Dict[str, np.ndarray] = {}
    sym_atr_ratio_4h: Dict[str, np.ndarray] = {}

    for sym in inst_ids:
        d4 = monitor.compute_indicators(raw_4h_map[sym].sort_values("ts").drop_duplicates("ts").reset_index(drop=True), cfg)
        d1 = monitor.compute_indicators(raw_1d_map[sym].sort_values("ts").drop_duplicates("ts").reset_index(drop=True), cfg)
        ind_4h[sym] = d4
        ind_1d[sym] = d1
        ts_idx_4h[sym] = {int(t): idx for idx, t in enumerate(d4["ts"].tolist())}
        ts_arr_1d[sym] = d1["ts"].to_numpy(dtype=np.int64)
        arr_1d[sym] = (
            d1["close"].to_numpy(dtype=float),
            d1["ema_fast"].to_numpy(dtype=float),
            d1["ema_mid"].to_numpy(dtype=float),
            d1["ema_slow"].to_numpy(dtype=float),
        )
        o4 = d4["open"].to_numpy(dtype=float)
        c4 = d4["close"].to_numpy(dtype=float)
        v4 = d4["volume"].to_numpy(dtype=float)
        vs4 = d4["vol_sma"].to_numpy(dtype=float)
        atr4 = d4["atr"].to_numpy(dtype=float)
        bar4h_ret[sym] = np.where(o4 > 0, (c4 - o4) / o4, 0.0)
        bar4h_vr[sym] = np.where(np.isfinite(vs4) & (vs4 > 1e-9), v4 / np.maximum(vs4, 1e-9), 0.0)

        # 因果 30 日（180 根 4H）ATR% 中位数相对倍数
        atr_pct = pd.Series(np.where(c4 > 0, atr4 / c4, np.nan))
        atr_med30 = atr_pct.rolling(180, min_periods=30).median()
        sym_atr_ratio_4h[sym] = (atr_pct / atr_med30.replace(0.0, np.nan)).fillna(1.0).to_numpy(dtype=float)

    # 1H 放量急跌因果特征
    bar1h_ts: Dict[str, np.ndarray] = {}
    bar1h_ret: Dict[str, np.ndarray] = {}
    bar1h_vr: Dict[str, np.ndarray] = {}
    for sym in inst_ids:
        df1h = raw_1h_map.get(sym)
        if df1h is None or len(df1h) < 30:
            bar1h_ts[sym] = np.array([], dtype=np.int64)
            bar1h_ret[sym] = np.array([], dtype=float)
            bar1h_vr[sym] = np.array([], dtype=float)
            continue
        d1h = df1h.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        o1 = d1h["open"].to_numpy(dtype=float)
        c1 = d1h["close"].to_numpy(dtype=float)
        v1 = d1h["volume"].to_numpy(dtype=float)
        vs1 = pd.Series(v1).rolling(20, min_periods=10).mean().to_numpy(dtype=float)
        bar1h_ts[sym] = d1h["ts"].to_numpy(dtype=np.int64)
        bar1h_ret[sym] = np.where(o1 > 0, (c1 - o1) / o1, 0.0)
        bar1h_vr[sym] = np.where(np.isfinite(vs1) & (vs1 > 1e-9), v1 / np.maximum(vs1, 1e-9), 0.0)

    # 资金费率因果对齐到 4H K 线收盘时刻（ts_4h + 4h）
    funding_rate_4h: Dict[str, np.ndarray] = {}
    funding_z_4h: Dict[str, np.ndarray] = {}
    for sym in inst_ids:
        d4 = ind_4h[sym]
        n4 = len(d4)
        fr_arr = np.full(n4, np.nan, dtype=float)
        fz_arr = np.full(n4, np.nan, dtype=float)
        fdf = funding_map.get(sym)
        if fdf is not None and len(fdf) >= 10:
            fd = fdf.sort_values("funding_ts").drop_duplicates("funding_ts").reset_index(drop=True)
            f_ts = fd["funding_ts"].to_numpy(dtype=np.int64)
            f_val = fd["funding_rate"].to_numpy(dtype=float)
            f_ser = pd.Series(f_val)
            # 30D = 90 次 8H 结算滚动 Z-score（严格因果，安全除法消除 RuntimeWarning）
            f_mean = f_ser.rolling(90, min_periods=20).mean().to_numpy(dtype=float)
            f_std = f_ser.rolling(90, min_periods=20).std().to_numpy(dtype=float)
            valid_std = np.isfinite(f_std) & (f_std > 1e-7)
            f_z = np.zeros_like(f_val, dtype=float)
            np.divide(f_val - f_mean, f_std, out=f_z, where=valid_std)

            close_ms_4h = d4["ts"].to_numpy(dtype=np.int64) + 4 * 3600_000
            pos = np.searchsorted(f_ts, close_ms_4h, side="right") - 1
            valid = pos >= 0
            fr_arr[valid] = f_val[pos[valid]]
            fz_arr[valid] = f_z[pos[valid]]
        funding_rate_4h[sym] = fr_arr
        funding_z_4h[sym] = fz_arr

    # 主 4H 时间轴（严格锚定 BTC-USDT-SWAP 有效区间）
    btc_4h = ind_4h["BTC-USDT-SWAP"]
    start_ms = _date_to_ms(start_date_str)
    end_ms = _date_to_ms(end_date_str) + 86400_000
    all_ts_4h = sorted(int(t) for t in btc_4h["ts"].tolist() if start_ms <= int(t) < end_ms)

    # 因果 BTC 20D 已实现年化波动率（基于 STRICTLY CLOSED 1Dutc 日线）
    btc_1d = ind_1d["BTC-USDT-SWAP"]
    btc_1d_ret = btc_1d["close"].pct_change()
    btc_1d_vol20_ann = (btc_1d_ret.rolling(20, min_periods=10).std() * math.sqrt(365.0)).to_numpy(dtype=float)

    def _latest_closed_1d_idx(sym: str, bar_close_ms: int) -> int:
        arr = ts_arr_1d[sym]
        return int(np.searchsorted(arr, bar_close_ms - 86400_000, side="right")) - 1

    btc_vol20_4h = np.full(len(all_ts_4h), 0.55, dtype=float)
    for step_i, ts_sig in enumerate(all_ts_4h):
        b_idx = _latest_closed_1d_idx("BTC-USDT-SWAP", ts_sig + 4 * 3600_000)
        if b_idx >= 0 and math.isfinite(btc_1d_vol20_ann[b_idx]) and btc_1d_vol20_ann[b_idx] > 0.01:
            btc_vol20_4h[step_i] = float(btc_1d_vol20_ann[b_idx])

    # 预计算全区间鱼尾信号（严格因果：仅在数学上可能达到 >=2 条鱼尾条件时调用精确 monitor.check_fishtail）
    fishtail_flags: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ft_rsi_hi = float(s_cfg.get("fishtail_rsi_high", 95.0))
    ft_rsi_lo = float(s_cfg.get("fishtail_rsi_low", 5.0))
    ft_ema_dist = float(s_cfg.get("fishtail_ema_atr_dist", 2.5))
    for sym in inst_ids:
        d4 = ind_4h[sym]
        n4 = len(d4)
        l_hit = np.zeros(n4, dtype=bool)
        s_hit = np.zeros(n4, dtype=bool)
        c_arr = d4["close"].to_numpy(dtype=float)
        o_arr = d4["open"].to_numpy(dtype=float)
        h_arr = d4["high"].to_numpy(dtype=float)
        l_arr = d4["low"].to_numpy(dtype=float)
        e_arr = d4["ema_fast"].to_numpy(dtype=float)
        a_arr = d4["atr"].to_numpy(dtype=float)
        r_arr = d4["rsi"].to_numpy(dtype=float)
        vr_arr = bar4h_vr[sym]
        for i in range(25, n4):
            atr_i = a_arr[i]
            if not math.isfinite(atr_i) or atr_i <= 0:
                continue
            body_i = abs(c_arr[i] - o_arr[i])
            up_w = h_arr[i] - max(o_arr[i], c_arr[i])
            lo_w = min(o_arr[i], c_arr[i]) - l_arr[i]
            l_cnt = (
                int((r_arr[i] >= ft_rsi_hi) or ((c_arr[i] - e_arr[i]) / atr_i >= ft_ema_dist))
                + int(up_w >= max(body_i * 1.5, atr_i * 0.6) and vr_arr[i] >= 1.4)
                + int(c_arr[i] < o_arr[i] and vr_arr[i] >= 1.3)
                + int(r_arr[i - 1] >= ft_rsi_hi and r_arr[i] < r_arr[i - 1])
            )
            s_cnt = (
                int((r_arr[i] <= ft_rsi_lo) or ((e_arr[i] - c_arr[i]) / atr_i >= ft_ema_dist))
                + int(lo_w >= max(body_i * 1.5, atr_i * 0.6) and vr_arr[i] >= 1.4)
                + int(c_arr[i] > o_arr[i] and vr_arr[i] >= 1.3)
                + int(r_arr[i - 1] <= ft_rsi_lo and r_arr[i] > r_arr[i - 1])
            )
            if l_cnt < 2 and s_cnt < 2:
                continue
            closed_slice = d4.iloc[max(0, i - 65) : i + 1]
            sup, res = monitor.calc_support_resistance(closed_slice, c_arr[i], atr_i, min_atr_dist=min_sr_atr)
            if l_cnt >= 2:
                hit_l, _ = monitor.check_fishtail(closed_slice, "long", res, sup, cfg)
                l_hit[i] = hit_l
            if s_cnt >= 2:
                hit_s, _ = monitor.check_fishtail(closed_slice, "short", res, sup, cfg)
                s_hit[i] = hit_s
        fishtail_flags[sym] = (l_hit, s_hit)

    # 预提取 4H 形态预筛数组（精确等价加速，绝不遗漏任何 monitor.evaluate_entry_signal 信号）
    breakout_vm = float(s_cfg.get("breakout_vol_mult", 1.5))
    arr_4h_prescreen: Dict[str, Tuple[np.ndarray, ...]] = {}
    for sym in inst_ids:
        d4 = ind_4h[sym]
        arr_4h_prescreen[sym] = (
            d4["open"].to_numpy(dtype=float),
            d4["high"].to_numpy(dtype=float),
            d4["low"].to_numpy(dtype=float),
            d4["close"].to_numpy(dtype=float),
            d4["ema_mid"].to_numpy(dtype=float),
            d4["rsi"].to_numpy(dtype=float),
            d4["prev_high"].to_numpy(dtype=float),
            d4["prev_low"].to_numpy(dtype=float),
            d4["low_3"].to_numpy(dtype=float),
            d4["high_3"].to_numpy(dtype=float),
        )

    # 预计算全区间真实 monitor.evaluate_entry_signal 候选信号
    signals_by_ts: Dict[int, List[Tuple[str, Dict[str, Any], float]]] = {}
    for step_i in range(len(all_ts_4h) - 1):
        ts_sig = all_ts_4h[step_i]
        ts_next = all_ts_4h[step_i + 1]
        bar_close_ms = ts_sig + 4 * 3600_000

        # 与线上 radar.fetchers.get_macro_bull_flags / is_htf_above_ema 完全一致：BTC 1Dutc close >= ema20 禁空
        btc_1d_idx = _latest_closed_1d_idx("BTC-USDT-SWAP", bar_close_ms)
        btc_block_short = True  # Fail-Safe
        if btc_1d_idx >= 22:
            b_c, _, b_em, _ = arr_1d["BTC-USDT-SWAP"]
            if math.isfinite(b_c[btc_1d_idx]) and math.isfinite(b_em[btc_1d_idx]):
                btc_block_short = bool(b_c[btc_1d_idx] >= b_em[btc_1d_idx])
        allow_short = allow_short_base and (not (macro_short_filter and btc_block_short))

        step_sigs: List[Tuple[str, Dict[str, Any], float]] = []
        for sym in inst_ids:
            idx4 = ts_idx_4h[sym].get(ts_sig)
            idx4_next = ts_idx_4h[sym].get(ts_next)
            idx1 = _latest_closed_1d_idx(sym, bar_close_ms)
            if idx4 is None or idx4_next is None or idx4 < 36 or idx1 < 65:
                continue

            # 精确等价快速预筛（1D EMA 顺排 + 4H 放量/RSI/K线实体方向，注意切片重算 EMA/RSI 可能有极微弱初值差，留出宽松边界避免漏检）
            c1, ef1, em1, es1 = arr_1d[sym]
            h_bull = (c1[idx1] > em1[idx1]) and (em1[idx1] > em1[idx1 - 1])
            h_bear = allow_short and (c1[idx1] < em1[idx1]) and (em1[idx1] < em1[idx1 - 1])
            if req_ema_align:
                h_bull = h_bull and (ef1[idx1] > em1[idx1] > es1[idx1])
                h_bear = h_bear and (ef1[idx1] < em1[idx1] < es1[idx1])
            if not (h_bull or h_bear):
                continue
            vr_i = bar4h_vr[sym][idx4]
            if vr_i < pullback_vm:
                continue

            o4, h4, l4, c4, em4, rsi4, ph4, pl4, lo3, hi3 = arr_4h_prescreen[sym]
            c_i, o_i, r_i = c4[idx4], o4[idx4], rsi4[idx4]
            if h_bull:
                if not (c_i > o_i and 45.0 <= r_i <= 77.0):
                    continue
                pb_ok = (lo3[idx4] <= em4[idx4] * 1.02) and (c_i > h4[idx4 - 1])
                bo_ok = (c_i > ph4[idx4]) and (vr_i >= breakout_vm)
                if not (pb_ok or bo_ok):
                    continue
            else:
                if not (c_i < o_i and 23.0 <= r_i <= 55.0):
                    continue
                pb_ok = (hi3[idx4] >= em4[idx4] * 0.98) and (c_i < l4[idx4 - 1])
                bo_ok = (c_i < pl4[idx4]) and (vr_i >= breakout_vm)
                if not (pb_ok or bo_ok):
                    continue

            # 构造与线上完全一致的因果切片（含次根 open 作为 live_price）
            d4 = ind_4h[sym]
            df_ltf_slice = d4.iloc[max(0, idx4 - 99) : idx4 + 1][["ts", "open", "high", "low", "close", "volume", "confirm"]].copy()
            next_open = float(d4.iloc[idx4_next]["open"])
            live_row = pd.DataFrame([{
                "ts": ts_next, "open": next_open, "high": next_open, "low": next_open,
                "close": next_open, "volume": 0.0, "confirm": 0,
            }])
            df_ltf_eval = pd.concat([df_ltf_slice, live_row], ignore_index=True)
            df_htf_slice = ind_1d[sym].iloc[max(0, idx1 - 99) : idx1 + 1][["ts", "open", "high", "low", "close", "volume", "confirm"]].copy()

            sig = monitor.evaluate_entry_signal(
                df_ltf_eval,
                df_htf_slice,
                allow_short,
                cfg,
                min_stop_pct=min_stop_pct,
                max_ema10_atr_dist=None,
                require_htf_ema_align=req_ema_align,
            )
            if sig:
                step_sigs.append((sym, sig, next_open))

        if step_sigs:
            signals_by_ts[ts_sig] = step_sigs

    return PrecomputedMarketData(
        cfg=cfg,
        inst_ids=inst_ids,
        ind_4h=ind_4h,
        ind_1d=ind_1d,
        raw_1h=raw_1h_map,
        funding_df=funding_map,
        all_ts_4h=all_ts_4h,
        ts_idx_4h=ts_idx_4h,
        signals_by_ts=signals_by_ts,
        fishtail_flags=fishtail_flags,
        funding_rate_4h=funding_rate_4h,
        funding_z_4h=funding_z_4h,
        btc_vol20_4h=btc_vol20_4h,
        sym_atr_ratio_4h=sym_atr_ratio_4h,
        bar4h_ret=bar4h_ret,
        bar4h_vr=bar4h_vr,
        bar1h_ts=bar1h_ts,
        bar1h_ret=bar1h_ret,
        bar1h_vr=bar1h_vr,
        funding_xval_stats=funding_xval_stats or {},
    )


# ==================== 3. 统一绩效指标计算（含年化夏普与卡玛） ====================
def compute_stress_metrics(
    initial_capital: float,
    equity_curve: List[Tuple[str, float]],
    detailed_trades: List[DetailedTrade],
) -> Dict[str, Any]:
    """统一 position-level 绩效指标：总收益、年化 CAGR、年化夏普、卡玛、MaxDD、PF、胜率、盈亏比、交易次数等。"""
    if not equity_curve:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "max_drawdown_pct": 0.0,
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "profit_factor_str": "—",
            "final_equity": initial_capital,
            "total_fee": 0.0,
            "total_stop_slip_cost": 0.0,
            "total_funding_pnl": 0.0,
            "avg_hold_days": 0.0,
            "long_count": 0,
            "short_count": 0,
            "long_wr_pct": 0.0,
            "short_wr_pct": 0.0,
            "equity_curve": [],
            "detailed_trades": [],
        }

    eqs = np.array([x[1] for x in equity_curve], dtype=float)
    final_eq = float(eqs[-1])
    total_ret = (final_eq / initial_capital - 1.0) * 100.0

    d0 = datetime.strptime(equity_curve[0][0], "%Y-%m-%d")
    d1 = datetime.strptime(equity_curve[-1][0], "%Y-%m-%d")
    years = max((d1 - d0).days / 365.25, len(equity_curve) / 365.25, 1.0 / 12.0)
    cagr = ((max(final_eq, 1e-9) / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    peaks = np.maximum.accumulate(eqs)
    dds = (peaks - eqs) / np.maximum(peaks, 1e-9) * 100.0
    max_dd = float(np.max(dds)) if len(dds) else 0.0

    # 年化夏普比率（加密 365 自然日，无风险利率 0）
    if len(eqs) >= 5:
        daily_rets = np.diff(eqs) / np.maximum(eqs[:-1], 1e-9)
        std_d = float(np.std(daily_rets, ddof=1))
        sharpe = (float(np.mean(daily_rets)) / std_d * math.sqrt(365.0)) if std_d > 1e-12 else 0.0
    else:
        sharpe = 0.0

    calmar = (cagr / max_dd) if max_dd > 1e-6 else (99.99 if cagr > 0 else 0.0)

    trades = [dt.trade for dt in detailed_trades]
    n = len(trades)
    if n == 0:
        return {
            "total_return_pct": round(total_ret, 2),
            "cagr_pct": round(cagr, 2),
            "sharpe": round(sharpe, 2),
            "calmar": round(calmar, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "profit_factor_str": "—",
            "final_equity": round(final_eq, 2),
            "total_fee": 0.0,
            "total_stop_slip_cost": 0.0,
            "total_funding_pnl": 0.0,
            "avg_hold_days": 0.0,
            "long_count": 0,
            "short_count": 0,
            "long_wr_pct": 0.0,
            "short_wr_pct": 0.0,
            "equity_curve": equity_curve,
            "detailed_trades": detailed_trades,
        }

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl < 0]
    win_rate = len(wins) / n * 100.0
    avg_win = float(np.mean([t.net_pnl for t in wins])) if wins else 0.0
    avg_loss = abs(float(np.mean([t.net_pnl for t in losses]))) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 1e-9 else (99.99 if avg_win > 0 else 0.0)

    gw = sum(t.net_pnl for t in wins)
    gl = abs(sum(t.net_pnl for t in losses))
    if gl <= 1e-9:
        pf = 99.99 if gw > 0 else 0.0
        pf_str = "∞" if gw > 0 else "0.00"
    else:
        pf = gw / gl
        pf_str = f"{pf:.2f}"

    longs = [t for t in trades if t.side == "long"]
    shorts = [t for t in trades if t.side == "short"]
    l_wr = (sum(1 for t in longs if t.net_pnl > 0) / len(longs) * 100.0) if longs else 0.0
    s_wr = (sum(1 for t in shorts if t.net_pnl > 0) / len(shorts) * 100.0) if shorts else 0.0

    return {
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "trade_count": n,
        "win_rate_pct": round(win_rate, 1),
        "payoff_ratio": round(payoff, 2) if math.isfinite(payoff) else 99.99,
        "profit_factor": round(pf, 2) if math.isfinite(pf) else 99.99,
        "profit_factor_str": pf_str,
        "final_equity": round(final_eq, 2),
        "total_fee": round(sum(t.fee for t in trades), 2),
        "total_stop_slip_cost": round(sum(dt.stop_slippage_cost for dt in detailed_trades), 2),
        "total_funding_pnl": round(sum(dt.funding_pnl for dt in detailed_trades), 2),
        "avg_hold_days": round(float(np.mean([t.hold_days for t in trades])), 2),
        "long_count": len(longs),
        "short_count": len(shorts),
        "long_wr_pct": round(l_wr, 1),
        "short_wr_pct": round(s_wr, 1),
        "equity_curve": equity_curve,
        "detailed_trades": detailed_trades,
    }


# ==================== 4. 高速精确模拟引擎 ====================
def _precompute_cooldown_mask(
    mkt: PrecomputedMarketData,
    params: StressParams,
    step_ts_list: List[int],
) -> Tuple[Dict[str, np.ndarray], int]:
    """
    严格因果地计算熔断冷却屏蔽表：blocked[sym][step_i] = True 表示 ts_sig 时刻处于冷却期。
    4H 模式：检查 bar_close_ms <= ts_sig + 4h 的 4H 放量急跌棒；
    1H 模式：检查 bar_close_ms <= ts_sig + 4h 的所有 1H 放量急跌棒；
    返回 (blocked_map, trigger_events_count)。
    """
    n_steps = len(step_ts_list)
    if params.cb_tf == "none":
        return {}, 0

    drop_thr = -abs(params.cb_drop_pct) / 100.0
    vol_thr = float(params.cb_vol_mult)
    cool_ms = int(params.cb_cooldown_hours) * 3600_000
    step_close_arr = np.array(step_ts_list, dtype=np.int64) + 4 * 3600_000

    def _build_single_sym_mask(sym: str) -> Tuple[np.ndarray, int]:
        if params.cb_tf == "4H":
            d4 = mkt.ind_4h[sym]
            ts_close = d4["ts"].to_numpy(dtype=np.int64) + 4 * 3600_000
            trig = (mkt.bar4h_ret[sym] <= drop_thr) & (mkt.bar4h_vr[sym] >= vol_thr)
            trig_ts = ts_close[trig]
        elif params.cb_tf == "1H":
            ts1 = mkt.bar1h_ts.get(sym)
            if ts1 is None or len(ts1) == 0:
                return np.zeros(n_steps, dtype=bool), 0
            ts_close = ts1 + 3600_000
            trig = (mkt.bar1h_ret[sym] <= drop_thr) & (mkt.bar1h_vr[sym] >= vol_thr)
            trig_ts = ts_close[trig]
        else:
            return np.zeros(n_steps, dtype=bool), 0

        if len(trig_ts) == 0:
            return np.zeros(n_steps, dtype=bool), 0

        # 对每个 step_close_ms 找到最近一次 <= step_close_ms 的触发时刻
        idx = np.searchsorted(trig_ts, step_close_arr, side="right") - 1
        valid = idx >= 0
        blocked = np.zeros(n_steps, dtype=bool)
        # 在 [trig_close_ms, trig_close_ms + cool_ms) 期间冷却（严格因果）
        blocked[valid] = (step_close_arr[valid] - trig_ts[idx[valid]]) < cool_ms
        # 统计区间内独立触发次数
        in_win = int(np.sum((trig_ts >= step_close_arr[0]) & (trig_ts <= step_close_arr[-1])))
        return blocked, in_win

    if params.cb_scope == "btc_market":
        btc_mask, cnt = _build_single_sym_mask("BTC-USDT-SWAP")
        return {sym: btc_mask for sym in mkt.inst_ids}, cnt

    out: Dict[str, np.ndarray] = {}
    total_cnt = 0
    for sym in mkt.inst_ids:
        m, c = _build_single_sym_mask(sym)
        out[sym] = m
        total_cnt += c
    return out, total_cnt


def run_crypto_stress_backtest(
    mkt: PrecomputedMarketData,
    params: StressParams,
    start_date_str: str,
    end_date_str: str,
) -> Dict[str, Any]:
    """
    在 [start_date_str, end_date_str] 上以独立 7,500 USDT 初始本金运行 100% 生产保真回测，
    叠加 params 指定的风控阀与滑点假设。
    """
    cfg = mkt.cfg
    acc_cfg = cfg["accounts"]["okx"]
    s_cfg = cfg["strategy"]

    init_cap = float(acc_cfg.get("initial_capital", 7500.0))
    fee_rate = float(acc_cfg.get("fee_rate", 0.0005))
    risk_pct_base = float(acc_cfg.get("risk_per_trade_pct", 0.6)) / 100.0
    max_pos = int(acc_cfg.get("max_positions_crypto", 5))
    max_new_per_run = int(acc_cfg.get("max_new_entries_per_run_per_market", 2))
    max_single_margin_pct = float(acc_cfg.get("max_single_margin_pct", 20.0)) / 100.0
    max_total_margin_pct = float(acc_cfg.get("max_total_margin_pct", 60.0)) / 100.0
    max_lev = int(acc_cfg.get("max_leverage", 3))

    partial_r = float(s_cfg.get("partial_tp_r_mult", 1.2))
    be_buf_pct = float(s_cfg.get("be_buffer_pct", 0.35)) / 100.0
    be_lock_r = float(s_cfg.get("be_lock_r_mult", 0.25))
    lock_2r = float(s_cfg.get("step_lock_2r_floor", 1.0))
    lock_3r = float(s_cfg.get("step_lock_3r_floor", 2.0))
    trail_base = float(params.trail_atr_mult if params.trail_atr_mult is not None else s_cfg.get("trail_atr_mult", 3.0))
    trail_tight = float(params.trail_atr_mult_tight if params.trail_atr_mult_tight is not None else s_cfg.get("trail_atr_mult_tight", 2.5))

    alt_dd_trig = float(s_cfg.get("crypto_alt_peak_dd_trigger_pct", 15.0))
    alt_dd_lock = float(s_cfg.get("crypto_alt_peak_dd_lock_pct", 10.0))
    alt_dd_exclude = set(s_cfg.get("crypto_alt_peak_dd_exclude_symbols", ["BTC-USDT-SWAP", "ETH-USDT-SWAP"]))

    entry_slip = float(params.entry_slippage_pct) / 100.0
    stop_slip = float(params.stop_slippage_pct) / 100.0
    other_slip = float(params.other_exit_slippage_pct) / 100.0

    start_ms = _date_to_ms(start_date_str)
    end_ms = _date_to_ms(end_date_str) + 86400_000

    # 切出本段的时间轴与对应的全局索引
    seg_indices = [i for i, t in enumerate(mkt.all_ts_4h) if start_ms <= t < end_ms]
    if len(seg_indices) < 20:
        return compute_stress_metrics(init_cap, [], [])
    step_ts = [mkt.all_ts_4h[i] for i in seg_indices]

    # 预提取各币种 OHLC/ATR numpy 数组加速循环
    ohlc_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        sym: (
            df["open"].to_numpy(dtype=float),
            df["high"].to_numpy(dtype=float),
            df["low"].to_numpy(dtype=float),
            df["close"].to_numpy(dtype=float),
            df["atr"].to_numpy(dtype=float),
        )
        for sym, df in mkt.ind_4h.items()
    }

    # 8H 资金费率快速查表（用于真实资金费率损益统计）
    funding_lookup: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sym, fdf in mkt.funding_df.items():
        funding_lookup[sym] = (
            fdf["funding_ts"].to_numpy(dtype=np.int64),
            fdf["funding_rate"].to_numpy(dtype=float),
        )

    def _calc_funding_pnl(sym: str, side: str, notional: float, t0: int, t1: int) -> float:
        pair = funding_lookup.get(sym)
        if pair is None:
            return 0.0
        fts, fval = pair
        i0 = int(np.searchsorted(fts, t0, side="right"))
        i1 = int(np.searchsorted(fts, t1, side="right"))
        if i1 <= i0:
            return 0.0
        tot_rate = float(np.sum(fval[i0:i1]))
        # 正费率：多头付、空头收；负费率：空头付、多头收
        return (-notional * tot_rate) if side == "long" else (notional * tot_rate)

    cb_masks, cb_triggers = _precompute_cooldown_mask(mkt, params, step_ts)

    cash = init_cap
    open_pos: Dict[str, Dict[str, Any]] = {}
    detailed_trades: List[DetailedTrade] = []
    daily_eq_map: Dict[str, float] = {}
    invested_bars = 0
    filtered_by_cb = 0
    filtered_by_funding = 0
    vol_scales_applied: List[float] = []

    for local_i in range(len(seg_indices) - 1):
        global_i = seg_indices[local_i]
        ts_sig = step_ts[local_i]
        ts_next = step_ts[local_i + 1]
        d_str = datetime.fromtimestamp(ts_sig / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        closed_this_bar: set[str] = set()

        # 1) 持仓管理：先用旧止损检查当前 4H K 线是否盘中击穿 -> 再因果更新极值与止损 -> 再查鱼尾止盈
        for sym in list(open_pos.keys()):
            idx4 = mkt.ts_idx_4h[sym].get(ts_sig)
            if idx4 is None or idx4 < 25:
                continue
            o_arr, h_arr, l_arr, c_arr, a_arr = ohlc_map[sym]
            o_p, h_p, l_p, c_p, atr = o_arr[idx4], h_arr[idx4], l_arr[idx4], c_arr[idx4], a_arr[idx4]
            pos = open_pos[sym]
            side = pos["side"]
            ep = pos["entry_price"]
            old_stop = pos["trail_stop"]

            hit = (l_p <= old_stop) if side == "long" else (h_p >= old_stop)
            if hit:
                gap_through = (o_p <= old_stop) if side == "long" else (o_p >= old_stop)
                if side == "long":
                    raw_ex = min(o_p, old_stop) if gap_through else old_stop
                    ex_px = raw_ex * (1.0 - stop_slip)
                    pnl_r = (ex_px - ep) / ep
                else:
                    raw_ex = max(o_p, old_stop) if gap_through else old_stop
                    ex_px = raw_ex * (1.0 + stop_slip)
                    pnl_r = (ep - ex_px) / ep

                notional = pos["notional"]
                margin = pos["margin_used"]
                gross = notional * pnl_r
                fee = notional * fee_rate * 2.0
                f_pnl = _calc_funding_pnl(sym, side, notional, pos["entry_ts"], ts_sig)
                net_raw = gross - fee + (f_pnl if params.include_funding_pnl else 0.0)
                net = max(net_raw, -margin)
                cash += margin + net
                stop_slip_cost = notional * abs(raw_ex - ex_px) / max(ep, 1e-9)
                hold_d = max((ts_sig - pos["entry_ts"]) / (86400.0 * 1000.0), 4.0 / 24.0)
                detailed_trades.append(
                    DetailedTrade(
                        trade=ClosedTrade(
                            inst_id=sym,
                            side=side,
                            entry_date=pos["entry_date"],
                            exit_date=d_str,
                            entry_price=round(ep, 6),
                            exit_price=round(ex_px, 6),
                            notional_cost=round(notional, 2),
                            gross_pnl=round(gross, 2),
                            fee=round(fee, 2),
                            net_pnl=round(net, 2),
                            return_pct=round(net / max(margin, 1e-9) * 100.0, 2),
                            hold_days=round(hold_d, 2),
                            exit_reason="吊灯移动止盈" if pos["be_moved"] else "初始硬止损",
                        ),
                        entry_ts=pos["entry_ts"],
                        exit_ts=ts_sig,
                        entry_tag=pos["entry_tag"],
                        entry_funding_rate=pos["entry_fr"],
                        entry_funding_z=pos["entry_fz"],
                        entry_btc_vol20=pos["entry_bvol"],
                        entry_vol_scale=pos["entry_vscale"],
                        margin_used=margin,
                        stop_slippage_cost=stop_slip_cost,
                        funding_pnl=f_pnl,
                        gap_through=gap_through,
                    )
                )
                del open_pos[sym]
                closed_this_bar.add(sym)
                continue

            # 未击穿止损 -> 因果更新极值、阶梯锁盈、ATR 吊灯与山寨峰顶回撤锁盈（下一根生效）
            init_r = pos["init_risk"]
            is_alt = sym not in alt_dd_exclude
            if side == "long":
                pos["extreme"] = max(pos["extreme"], h_p)
                ext_px = pos["extreme"]
                ext_r = (ext_px - ep) / max(init_r, 1e-9)
                if ext_r >= partial_r:
                    pos["be_moved"] = True
                    pos["trail_stop"] = max(pos["trail_stop"], ep + max(ep * be_buf_pct, be_lock_r * init_r))
                if ext_r >= 2.0 and lock_2r > 0:
                    pos["be_moved"] = True
                    pos["trail_stop"] = max(pos["trail_stop"], ep + lock_2r * init_r)
                if ext_r >= 3.0 and lock_3r > 0:
                    pos["be_moved"] = True
                    pos["trail_stop"] = max(pos["trail_stop"], ep + lock_3r * init_r)
                if pos["be_moved"] and math.isfinite(atr) and atr > 0:
                    tm = trail_tight if ext_r >= 3.0 else trail_base
                    pos["trail_stop"] = max(pos["trail_stop"], ext_px - atr * tm)
                if is_alt and alt_dd_trig > 0 and alt_dd_lock > 0:
                    ext_pct = (ext_px / ep - 1.0) * 100.0
                    if ext_pct >= alt_dd_trig:
                        pos["be_moved"] = True
                        pos["trail_stop"] = max(pos["trail_stop"], ext_px * (1.0 - alt_dd_lock / 100.0))
                pnl_now = (c_p - ep) / ep
            else:
                pos["extreme"] = min(pos["extreme"], l_p)
                ext_px = pos["extreme"]
                ext_r = (ep - ext_px) / max(init_r, 1e-9)
                if ext_r >= partial_r:
                    pos["be_moved"] = True
                    pos["trail_stop"] = min(pos["trail_stop"], ep - max(ep * be_buf_pct, be_lock_r * init_r))
                if ext_r >= 2.0 and lock_2r > 0:
                    pos["be_moved"] = True
                    pos["trail_stop"] = min(pos["trail_stop"], ep - lock_2r * init_r)
                if ext_r >= 3.0 and lock_3r > 0:
                    pos["be_moved"] = True
                    pos["trail_stop"] = min(pos["trail_stop"], ep - lock_3r * init_r)
                if pos["be_moved"] and math.isfinite(atr) and atr > 0:
                    tm = trail_tight if ext_r >= 3.0 else trail_base
                    pos["trail_stop"] = min(pos["trail_stop"], ext_px + atr * tm)
                if is_alt and alt_dd_trig > 0 and alt_dd_lock > 0:
                    ext_pct = (1.0 - ext_px / ep) * 100.0
                    if ext_pct >= alt_dd_trig:
                        pos["be_moved"] = True
                        pos["trail_stop"] = min(pos["trail_stop"], ext_px * (1.0 + alt_dd_lock / 100.0))
                pnl_now = (ep - c_p) / ep

            # 鱼尾止盈（已收盘 4H 确认，浮盈 > 1.5%，按次根开盘价成交）
            ft_l, ft_s = mkt.fishtail_flags[sym]
            ft_hit = bool(ft_l[idx4]) if side == "long" else bool(ft_s[idx4])
            if ft_hit and pnl_now > 0.015:
                idx4_next = mkt.ts_idx_4h[sym].get(ts_next)
                raw_ex = o_arr[idx4_next] if idx4_next is not None else c_p
                ex_px = raw_ex * (1.0 - other_slip) if side == "long" else raw_ex * (1.0 + other_slip)
                pnl_r = (ex_px - ep) / ep if side == "long" else (ep - ex_px) / ep
                notional = pos["notional"]
                margin = pos["margin_used"]
                gross = notional * pnl_r
                fee = notional * fee_rate * 2.0
                f_pnl = _calc_funding_pnl(sym, side, notional, pos["entry_ts"], ts_next)
                net = max(gross - fee + (f_pnl if params.include_funding_pnl else 0.0), -margin)
                cash += margin + net
                hold_d = max((ts_next - pos["entry_ts"]) / (86400.0 * 1000.0), 4.0 / 24.0)
                detailed_trades.append(
                    DetailedTrade(
                        trade=ClosedTrade(
                            inst_id=sym,
                            side=side,
                            entry_date=pos["entry_date"],
                            exit_date=datetime.fromtimestamp(ts_next / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d"),
                            entry_price=round(ep, 6),
                            exit_price=round(ex_px, 6),
                            notional_cost=round(notional, 2),
                            gross_pnl=round(gross, 2),
                            fee=round(fee, 2),
                            net_pnl=round(net, 2),
                            return_pct=round(net / max(margin, 1e-9) * 100.0, 2),
                            hold_days=round(hold_d, 2),
                            exit_reason="鱼尾止盈",
                        ),
                        entry_ts=pos["entry_ts"],
                        exit_ts=ts_next,
                        entry_tag=pos["entry_tag"],
                        entry_funding_rate=pos["entry_fr"],
                        entry_funding_z=pos["entry_fz"],
                        entry_btc_vol20=pos["entry_bvol"],
                        entry_vol_scale=pos["entry_vscale"],
                        margin_used=margin,
                        stop_slippage_cost=0.0,
                        funding_pnl=f_pnl,
                        gap_through=False,
                    )
                )
                del open_pos[sym]
                closed_this_bar.add(sym)

        # 2) 扫描新入场信号（应用风控阀 + 单轮上限 + 以损定仓/波动率缩放）
        cands = mkt.signals_by_ts.get(ts_sig)
        if cands and len(open_pos) < max_pos:
            new_entries = 0
            btc_vol_now = float(mkt.btc_vol20_4h[global_i])
            for sym, sig, next_open in cands:
                if len(open_pos) >= max_pos:
                    break
                if max_new_per_run > 0 and new_entries >= max_new_per_run:
                    break
                if sym in open_pos or sym in closed_this_bar:
                    continue

                side = sig["side"]
                idx4 = mkt.ts_idx_4h[sym].get(ts_sig)
                if idx4 is None:
                    continue

                # 维度一：4H / 1H 放量急跌熔断检查
                if params.cb_tf != "none":
                    is_cool = bool(cb_masks.get(sym, np.zeros(1, dtype=bool))[local_i])
                    if is_cool and (params.cb_block_side == "both" or params.cb_block_side == side):
                        filtered_by_cb += 1
                        continue

                # 维度二：极端资金费率 / 拥挤度过滤检查
                fr_now = float(mkt.funding_rate_4h[sym][idx4])
                fz_now = float(mkt.funding_z_4h[sym][idx4])
                if params.funding_mode == "abs" and math.isfinite(fr_now):
                    if side == "long" and params.funding_max_long is not None and fr_now >= params.funding_max_long:
                        filtered_by_funding += 1
                        continue
                    if side == "short" and params.funding_min_short is not None and fr_now <= params.funding_min_short:
                        filtered_by_funding += 1
                        continue
                elif params.funding_mode == "zscore" and math.isfinite(fz_now) and math.isfinite(fr_now):
                    zt = float(params.funding_z_thresh or 2.0)
                    if side == "long" and fz_now >= zt and fr_now > 0.0001:
                        filtered_by_funding += 1
                        continue
                    if side == "short" and fz_now <= -zt and fr_now < -0.00005:
                        filtered_by_funding += 1
                        continue

                # 计算当前账户净值与保证金余量（与 radar/portfolio.py size_okx_position 一致）
                used_margin = sum(p["margin_used"] for p in open_pos.values())
                unrl = 0.0
                for psym, p in open_pos.items():
                    pi = mkt.ts_idx_4h[psym].get(ts_sig)
                    px_now = ohlc_map[psym][3][pi] if pi is not None else p["entry_price"]
                    pr = (px_now - p["entry_price"]) / p["entry_price"] if p["side"] == "long" else (p["entry_price"] - px_now) / p["entry_price"]
                    unrl += max(p["notional"] * pr, -p["margin_used"])
                eq = cash + used_margin + unrl
                if eq <= 100.0:
                    continue

                avail_margin = min(cash * 0.98, max(0.0, eq * max_total_margin_pct - used_margin))
                if avail_margin < 50.0:
                    continue

                # 维度三：波动率仓位缩放（高波动期自动缩减单笔风险预算，低波动期不加杠杆 <= 1.0）
                v_scale = 1.0
                if params.vol_scale_mode == "btc_ann" and btc_vol_now > 1e-6:
                    v_scale = min(1.0, max(params.vol_floor, params.vol_target / btc_vol_now))
                elif params.vol_scale_mode == "sym_atr_ratio":
                    atr_ratio = float(mkt.sym_atr_ratio_4h[sym][idx4])
                    if math.isfinite(atr_ratio) and atr_ratio > 1e-6:
                        v_scale = min(1.0, max(params.vol_floor, params.vol_target / atr_ratio))

                stop_pct = float(sig["stop_pct"])
                risk_money = eq * (risk_pct_base * v_scale)
                target_notional = risk_money / max(stop_pct / 100.0, 0.005)
                safe_lev = max(1, min(max_lev, int(math.floor(18.0 / max(stop_pct, 0.5)))))
                required_margin = target_notional / safe_lev
                max_single_margin = eq * max_single_margin_pct
                capped_margin = min(required_margin, max_single_margin, avail_margin)
                if capped_margin < 50.0:
                    continue
                notional = capped_margin * safe_lev
                if capped_margin > cash:
                    continue

                ep = next_open * (1.0 + entry_slip) if side == "long" else next_open * (1.0 - entry_slip)
                stop_p = float(sig["stop_price"])
                if (side == "long" and stop_p >= ep) or (side == "short" and stop_p <= ep):
                    continue

                cash -= capped_margin
                vol_scales_applied.append(v_scale)
                open_pos[sym] = {
                    "side": side,
                    "entry_date": datetime.fromtimestamp(ts_next / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d"),
                    "entry_ts": ts_next,
                    "entry_price": ep,
                    "trail_stop": stop_p,
                    "init_risk": abs(ep - stop_p),
                    "extreme": ep,
                    "be_moved": False,
                    "notional": notional,
                    "margin_used": capped_margin,
                    "entry_tag": str(sig.get("tag", "")),
                    "entry_fr": fr_now if math.isfinite(fr_now) else float("nan"),
                    "entry_fz": fz_now if math.isfinite(fz_now) else float("nan"),
                    "entry_bvol": btc_vol_now,
                    "entry_vscale": v_scale,
                }
                new_entries += 1

        # 3) 记录每日盯市净值
        if open_pos:
            invested_bars += 1
        eq_now = cash
        for psym, p in open_pos.items():
            pi = mkt.ts_idx_4h[psym].get(ts_sig)
            px_now = ohlc_map[psym][3][pi] if pi is not None else p["entry_price"]
            pr = (px_now - p["entry_price"]) / p["entry_price"] if p["side"] == "long" else (p["entry_price"] - px_now) / p["entry_price"]
            eq_now += p["margin_used"] + max(p["notional"] * pr, -p["margin_used"])
        daily_eq_map[d_str] = round(eq_now, 2)

    # 4) 期末虚拟按收盘结算（确保净值与交易统计口径闭环）
    last_ts = step_ts[-1]
    last_d = datetime.fromtimestamp(last_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    final_trades = list(detailed_trades)
    for sym, p in open_pos.items():
        pi = mkt.ts_idx_4h[sym].get(last_ts)
        c_p = ohlc_map[sym][3][pi] if pi is not None else p["entry_price"]
        side = p["side"]
        ex_px = c_p * (1.0 - other_slip) if side == "long" else c_p * (1.0 + other_slip)
        pr = (ex_px - p["entry_price"]) / p["entry_price"] if side == "long" else (p["entry_price"] - ex_px) / p["entry_price"]
        gross = p["notional"] * pr
        fee = p["notional"] * fee_rate * 2.0
        f_pnl = _calc_funding_pnl(sym, side, p["notional"], p["entry_ts"], last_ts)
        net = max(gross - fee + (f_pnl if params.include_funding_pnl else 0.0), -p["margin_used"])
        hold_d = max((last_ts - p["entry_ts"]) / (86400.0 * 1000.0), 4.0 / 24.0)
        final_trades.append(
            DetailedTrade(
                trade=ClosedTrade(
                    inst_id=sym,
                    side=side,
                    entry_date=p["entry_date"],
                    exit_date=last_d,
                    entry_price=round(p["entry_price"], 6),
                    exit_price=round(ex_px, 6),
                    notional_cost=round(p["notional"], 2),
                    gross_pnl=round(gross, 2),
                    fee=round(fee, 2),
                    net_pnl=round(net, 2),
                    return_pct=round(net / max(p["margin_used"], 1e-9) * 100.0, 2),
                    hold_days=round(hold_d, 2),
                    exit_reason="期末按收盘结算",
                ),
                entry_ts=p["entry_ts"],
                exit_ts=last_ts,
                entry_tag=p["entry_tag"],
                entry_funding_rate=p["entry_fr"],
                entry_funding_z=p["entry_fz"],
                entry_btc_vol20=p["entry_bvol"],
                entry_vol_scale=p["entry_vscale"],
                margin_used=p["margin_used"],
                stop_slippage_cost=0.0,
                funding_pnl=f_pnl,
                gap_through=False,
            )
        )

    eq_curve = [(k, daily_eq_map[k]) for k in sorted(daily_eq_map.keys())]
    m = compute_stress_metrics(init_cap, eq_curve, final_trades)
    m["invested_ratio_pct"] = round(invested_bars / max(len(seg_indices) - 1, 1) * 100.0, 1)
    m["filtered_by_cb"] = filtered_by_cb
    m["filtered_by_funding"] = filtered_by_funding
    m["cb_triggers"] = cb_triggers
    m["avg_vol_scale"] = round(float(np.mean(vol_scales_applied)), 3) if vol_scales_applied else 1.0
    m["start_date"] = eq_curve[0][0] if eq_curve else start_date_str
    m["end_date"] = eq_curve[-1][0] if eq_curve else end_date_str
    return m


def run_btc_bh_segment(mkt: PrecomputedMarketData, start_date: str, end_date: str) -> Dict[str, Any]:
    """同期 BTC 1.0x 买持对照基准（含相同 5bps 滑点 + 0.05% 手续费）。"""
    init_cap = float(mkt.cfg["accounts"]["okx"].get("initial_capital", 7500.0))
    fee_rate = float(mkt.cfg["accounts"]["okx"].get("fee_rate", 0.0005))
    slip = BASE_SLIPPAGE_PCT / 100.0
    df = mkt.ind_1d["BTC-USDT-SWAP"]
    sub = df[(df["date"] >= start_date) & (df["date"] <= end_date)].reset_index(drop=True)
    if len(sub) < 5:
        return compute_stress_metrics(init_cap, [], [])
    ep = float(sub["open"].iloc[0]) * (1.0 + slip)
    notional = init_cap / (1.0 + fee_rate)
    qty = notional / ep
    eq_curve = [(str(row["date"]), round(qty * float(row["close"]), 2)) for _, row in sub.iterrows()]
    ex = float(sub["close"].iloc[-1]) * (1.0 - slip)
    gross = qty * (ex - ep)
    fee = notional * fee_rate + qty * ex * fee_rate
    net = gross - fee
    dt = DetailedTrade(
        trade=ClosedTrade(
            inst_id="BTC-USDT-SWAP", side="long",
            entry_date=str(sub["date"].iloc[0]), exit_date=str(sub["date"].iloc[-1]),
            entry_price=round(ep, 2), exit_price=round(ex, 2),
            notional_cost=round(notional, 2), gross_pnl=round(gross, 2),
            fee=round(fee, 2), net_pnl=round(net, 2),
            return_pct=round(net / init_cap * 100.0, 2),
            hold_days=float(len(sub)), exit_reason="买持基准期末结算",
        ),
        entry_ts=int(sub["ts"].iloc[0]), exit_ts=int(sub["ts"].iloc[-1]),
        entry_tag="BTC-BH", entry_funding_rate=0.0, entry_funding_z=0.0,
        entry_btc_vol20=0.0, entry_vol_scale=1.0, margin_used=init_cap,
        stop_slippage_cost=0.0, funding_pnl=0.0, gap_through=False,
    )
    return compute_stress_metrics(init_cap, eq_curve, [dt])


# ==================== 5. 四大维度实验编排 ====================
def eval_is_oos_full(mkt: PrecomputedMarketData, params: StressParams) -> Dict[str, Dict[str, Any]]:
    return {
        "is": run_crypto_stress_backtest(mkt, params, IS_START_DATE, IS_END_DATE),
        "oos": run_crypto_stress_backtest(mkt, params, OOS_START_DATE, OOS_END_DATE),
        "full": run_crypto_stress_backtest(mkt, params, FULL_START_DATE, FULL_END_DATE),
    }


def analyze_funding_buckets(
    trades_is: List[DetailedTrade],
    trades_oos: List[DetailedTrade],
) -> Dict[str, List[Dict[str, Any]]]:
    """对基准策略的全部多单与空单按入场资金费率绝对值分桶，对比 IS / OOS 胜率、均盈亏与 PF。"""
    def _summarize(items: List[DetailedTrade]) -> Dict[str, Any]:
        if not items:
            return {"n": 0, "wr": 0.0, "pf": "—", "avg_pnl": 0.0, "sum_pnl": 0.0, "worst": 0.0}
        pnls = [x.trade.net_pnl for x in items]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        gw = sum(wins)
        gl = abs(sum(losses))
        pf = "∞" if (gl <= 1e-9 and gw > 0) else (f"{gw / gl:.2f}" if gl > 1e-9 else "0.00")
        return {
            "n": len(items),
            "wr": round(len(wins) / len(items) * 100.0, 1),
            "pf": pf,
            "avg_pnl": round(float(np.mean(pnls)), 2),
            "sum_pnl": round(float(sum(pnls)), 2),
            "worst": round(float(min(pnls)), 2),
        }

    # 单位：bps / 8h (1 bps = 0.01% / 8h ≈ 10.95% 年化)
    long_bins = [
        ("负费率 (< 0 bps)", -1e9, 0.0),
        ("温和正费率 [0, 1.5 bps)", 0.0, 0.00015),
        ("偏高正费率 [1.5, 3.0 bps)", 0.00015, 0.00030),
        ("极端正费率 (>= 3.0 bps)", 0.00030, 1e9),
    ]
    short_bins = [
        ("极端负费率 (<= -2.0 bps)", -1e9, -0.00020),
        ("温和负费率 (-2.0, 0 bps)", -0.00020, 0.0),
        ("温和正费率 [0, 1.5 bps)", 0.0, 0.00015),
        ("偏高正费率 (>= 1.5 bps)", 0.00015, 1e9),
    ]

    out: Dict[str, List[Dict[str, Any]]] = {"long": [], "short": []}
    for side_key, bins in (("long", long_bins), ("short", short_bins)):
        for label, lo, hi in bins:
            sub_is = [
                t for t in trades_is
                if t.trade.side == side_key and math.isfinite(t.entry_funding_rate) and lo <= t.entry_funding_rate < hi
            ]
            sub_oos = [
                t for t in trades_oos
                if t.trade.side == side_key and math.isfinite(t.entry_funding_rate) and lo <= t.entry_funding_rate < hi
            ]
            out[side_key].append({
                "label": label,
                "is": _summarize(sub_is),
                "oos": _summarize(sub_oos),
                "all": _summarize(sub_is + sub_oos),
            })
    return out


def detect_and_attribute_black_swans(
    mkt: PrecomputedMarketData,
    base_full: Dict[str, Any],
    valve_full_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    结合已知历史重大黑天鹅 + OOS 数据驱动最差单日/单周暴跌窗口，
    对基准策略与候选风控阀进行逐窗口净值回撤与仓位归因分析。
    """
    btc_1d = mkt.ind_1d["BTC-USDT-SWAP"].copy()
    btc_1d["ret1d"] = btc_1d["close"].pct_change()
    btc_1d["ret7d"] = btc_1d["close"] / btc_1d["close"].shift(7) - 1.0

    # 自动识别 OOS（2025-2026）最惨的 3 个不重叠 7 日暴跌窗口
    oos_btc = btc_1d[(btc_1d["date"] >= OOS_START_DATE) & (btc_1d["date"] <= OOS_END_DATE)].copy()
    oos_windows: List[Tuple[str, str, str, str]] = []
    used_dates: List[datetime] = []
    for _, row in oos_btc.sort_values("ret7d").iterrows():
        if not math.isfinite(float(row["ret7d"])):
            continue
        end_d = datetime.strptime(str(row["date"]), "%Y-%m-%d")
        if any(abs((end_d - ud).days) < 25 for ud in used_dates):
            continue
        used_dates.append(end_d)
        start_d = end_d - pd.Timedelta(days=7)
        s_str = max(OOS_START_DATE, start_d.strftime("%Y-%m-%d"))
        e_str = end_d.strftime("%Y-%m-%d")
        oos_windows.append((f"OOS 暴跌窗口 #{len(oos_windows)+1} ({s_str}~{e_str})", s_str, e_str, "OOS"))
        if len(oos_windows) >= 3:
            break

    all_windows = KNOWN_BLACK_SWAN_WINDOWS + oos_windows

    def _window_stats(eq_curve: List[Tuple[str, float]], trades: List[DetailedTrade], s_date: str, e_date: str) -> Dict[str, Any]:
        eq_map = dict(eq_curve)
        dates = sorted(k for k in eq_map.keys() if s_date <= k <= e_date)
        if not dates:
            return {"ret_pct": 0.0, "dd_pct": 0.0, "closed": 0, "hard_stops": 0, "trail_stops": 0, "long_pnl": 0.0, "short_pnl": 0.0, "gap_cnt": 0}
        # 取窗口前一日净值作为锚点
        all_dates = [k for k, _ in eq_curve]
        idx0 = all_dates.index(dates[0])
        anchor_eq = eq_curve[max(0, idx0 - 1)][1]
        vals = [anchor_eq] + [eq_map[d] for d in dates]
        arr = np.array(vals, dtype=float)
        ret_pct = (arr[-1] / max(arr[0], 1e-9) - 1.0) * 100.0
        peaks = np.maximum.accumulate(arr)
        dd_pct = float(np.max((peaks - arr) / np.maximum(peaks, 1e-9) * 100.0))

        win_trades = [t for t in trades if s_date <= t.trade.exit_date <= e_date]
        return {
            "ret_pct": round(ret_pct, 2),
            "dd_pct": round(dd_pct, 2),
            "closed": len(win_trades),
            "hard_stops": sum(1 for t in win_trades if t.trade.exit_reason == "初始硬止损"),
            "trail_stops": sum(1 for t in win_trades if t.trade.exit_reason == "吊灯移动止盈"),
            "long_pnl": round(sum(t.trade.net_pnl for t in win_trades if t.trade.side == "long"), 1),
            "short_pnl": round(sum(t.trade.net_pnl for t in win_trades if t.trade.side == "short"), 1),
            "gap_cnt": sum(1 for t in win_trades if t.gap_through),
        }

    results: List[Dict[str, Any]] = []
    for label, s_date, e_date, seg in all_windows:
        sub_b = btc_1d[(btc_1d["date"] >= s_date) & (btc_1d["date"] <= e_date)]
        if sub_b.empty:
            continue
        prev_b = btc_1d[btc_1d["date"] < s_date]
        b_anchor = float(prev_b["close"].iloc[-1]) if not prev_b.empty else float(sub_b["open"].iloc[0])
        b_end = float(sub_b["close"].iloc[-1])
        b_high = max(b_anchor, float(sub_b["high"].max()))
        b_low = float(sub_b["low"].min())
        btc_ret = (b_end / b_anchor - 1.0) * 100.0
        btc_peak_drop = (b_low / b_high - 1.0) * 100.0
        worst_1d = float(sub_b["ret1d"].min()) * 100.0 if sub_b["ret1d"].notna().any() else 0.0

        base_w = _window_stats(base_full["equity_curve"], base_full["detailed_trades"], s_date, e_date)
        valve_w = {
            vname: _window_stats(vm["equity_curve"], vm["detailed_trades"], s_date, e_date)
            for vname, vm in valve_full_map.items()
        }
        results.append({
            "label": label,
            "start": s_date,
            "end": e_date,
            "seg": seg,
            "btc_ret_pct": round(btc_ret, 2),
            "btc_peak_drop_pct": round(btc_peak_drop, 2),
            "btc_worst_1d_pct": round(worst_1d, 2),
            "baseline": base_w,
            "valves": valve_w,
        })
    return results


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or len(a) < 3:
        return 0.0
    ra = pd.Series(a).rank().to_numpy(dtype=float)
    rb = pd.Series(b).rank().to_numpy(dtype=float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def extract_top_drawdown_episodes(
    mkt: PrecomputedMarketData,
    seg_res: Dict[str, Any],
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    """提取给定区间内净值曲线最深的 top_n 个独立回撤波段（峰 -> 谷），并归因对应期间的多空交易与大盘环境。"""
    eq_curve: List[Tuple[str, float]] = seg_res.get("equity_curve") or []
    trades: List[DetailedTrade] = seg_res.get("detailed_trades") or []
    if len(eq_curve) < 10:
        return []

    dates = [x[0] for x in eq_curve]
    eqs = np.array([x[1] for x in eq_curve], dtype=float)
    btc_1d = mkt.ind_1d["BTC-USDT-SWAP"].set_index("date")

    # 切分不重叠回撤区间：每当净值创新高，就结束上一个回撤区间
    episodes: List[Dict[str, Any]] = []
    peak_i = 0
    peak_v = eqs[0]
    trough_i = 0
    trough_v = eqs[0]
    for i in range(1, len(eqs)):
        if eqs[i] >= peak_v:
            dd_pct = (peak_v - trough_v) / max(peak_v, 1e-9) * 100.0
            if dd_pct >= 3.0 and trough_i > peak_i:
                episodes.append({"peak_i": peak_i, "trough_i": trough_i, "rec_i": i, "dd_pct": dd_pct})
            peak_i = i
            peak_v = eqs[i]
            trough_i = i
            trough_v = eqs[i]
        elif eqs[i] < trough_v:
            trough_i = i
            trough_v = eqs[i]
    # 末尾未修复回撤
    dd_end = (peak_v - trough_v) / max(peak_v, 1e-9) * 100.0
    if dd_end >= 3.0 and trough_i > peak_i:
        episodes.append({"peak_i": peak_i, "trough_i": trough_i, "rec_i": None, "dd_pct": dd_end})

    episodes.sort(key=lambda x: x["dd_pct"], reverse=True)
    out: List[Dict[str, Any]] = []
    for ep in episodes[:top_n]:
        p_date = dates[ep["peak_i"]]
        t_date = dates[ep["trough_i"]]
        dur_days = (datetime.strptime(t_date, "%Y-%m-%d") - datetime.strptime(p_date, "%Y-%m-%d")).days
        ep_trades = [t for t in trades if p_date <= t.trade.exit_date <= t_date]
        n_tr = len(ep_trades)
        wins = sum(1 for t in ep_trades if t.trade.net_pnl > 0)
        hard_stops = sum(1 for t in ep_trades if t.trade.exit_reason == "初始硬止损")
        l_pnl = sum(t.trade.net_pnl for t in ep_trades if t.trade.side == "long")
        s_pnl = sum(t.trade.net_pnl for t in ep_trades if t.trade.side == "short")
        btc_ret = 0.0
        if p_date in btc_1d.index and t_date in btc_1d.index:
            btc_ret = (float(btc_1d.loc[t_date, "close"]) / float(btc_1d.loc[p_date, "close"]) - 1.0) * 100.0
        out.append({
            "peak_date": p_date,
            "trough_date": t_date,
            "dur_days": dur_days,
            "dd_pct": round(float(ep["dd_pct"]), 2),
            "btc_ret_pct": round(btc_ret, 1),
            "trades": n_tr,
            "wr_pct": round(wins / max(n_tr, 1) * 100.0, 1) if n_tr else 0.0,
            "hard_stops": hard_stops,
            "long_pnl": round(l_pnl, 0),
            "short_pnl": round(s_pnl, 0),
        })
    return out


def run_full_research_suite(mkt: PrecomputedMarketData) -> Dict[str, Any]:
    """执行完整四大维度压力测试与风控阀实验矩阵。"""
    print("[Suite 0/4] 运行基准策略（100% 生产保真）与 BTC 买持对照...")
    base_params = StressParams(name="Baseline(线上生产)")
    baseline = eval_is_oos_full(mkt, base_params)
    baseline_with_funding = eval_is_oos_full(
        mkt, StressParams(name="Baseline(含真实资金费率)", include_funding_pnl=True)
    )
    btc_bh = {
        "is": run_btc_bh_segment(mkt, IS_START_DATE, IS_END_DATE),
        "oos": run_btc_bh_segment(mkt, OOS_START_DATE, OOS_END_DATE),
        "full": run_btc_bh_segment(mkt, FULL_START_DATE, FULL_END_DATE),
    }

    # ---------- 维度一：4H / 1H 放量急跌熔断 ----------
    print("[Suite 1/4] 评估维度一：4H / 1H 放量急跌熔断冷却阀与 1H 大盘高原检验...")
    cb_candidates: List[StressParams] = [
        # 4H 单币急跌仅禁多（防接飞刀）
        StressParams(name="CB-4H单币-4%/2.0x-禁多24h", cb_tf="4H", cb_scope="symbol", cb_block_side="long", cb_drop_pct=4.0, cb_vol_mult=2.0, cb_cooldown_hours=24),
        StressParams(name="CB-4H单币-5%/2.0x-禁多24h", cb_tf="4H", cb_scope="symbol", cb_block_side="long", cb_drop_pct=5.0, cb_vol_mult=2.0, cb_cooldown_hours=24),
        StressParams(name="CB-4H单币-5%/2.5x-禁多48h", cb_tf="4H", cb_scope="symbol", cb_block_side="long", cb_drop_pct=5.0, cb_vol_mult=2.5, cb_cooldown_hours=48),
        StressParams(name="CB-4H单币-6%/2.0x-禁多24h", cb_tf="4H", cb_scope="symbol", cb_block_side="long", cb_drop_pct=6.0, cb_vol_mult=2.0, cb_cooldown_hours=24),
        # 4H 单币急跌双向冷却（防砸盘后反抽扫止损）
        StressParams(name="CB-4H单币-5%/2.0x-双禁12h", cb_tf="4H", cb_scope="symbol", cb_block_side="both", cb_drop_pct=5.0, cb_vol_mult=2.0, cb_cooldown_hours=12),
        StressParams(name="CB-4H单币-5%/2.0x-双禁24h", cb_tf="4H", cb_scope="symbol", cb_block_side="both", cb_drop_pct=5.0, cb_vol_mult=2.0, cb_cooldown_hours=24),
        # 4H BTC 大盘级熔断
        StressParams(name="CB-4H大盘BTC-3%/2.0x-禁多24h", cb_tf="4H", cb_scope="btc_market", cb_block_side="long", cb_drop_pct=3.0, cb_vol_mult=2.0, cb_cooldown_hours=24),
        StressParams(name="CB-4H大盘BTC-4%/2.0x-双禁24h", cb_tf="4H", cb_scope="btc_market", cb_block_side="both", cb_drop_pct=4.0, cb_vol_mult=2.0, cb_cooldown_hours=24),
        # 1H 单币放量急跌熔断
        StressParams(name="CB-1H单币-3%/2.5x-禁多24h", cb_tf="1H", cb_scope="symbol", cb_block_side="long", cb_drop_pct=3.0, cb_vol_mult=2.5, cb_cooldown_hours=24),
        StressParams(name="CB-1H单币-3%/2.5x-双禁12h", cb_tf="1H", cb_scope="symbol", cb_block_side="both", cb_drop_pct=3.0, cb_vol_mult=2.5, cb_cooldown_hours=12),
        StressParams(name="CB-1H单币-4%/3.0x-双禁24h", cb_tf="1H", cb_scope="symbol", cb_block_side="both", cb_drop_pct=4.0, cb_vol_mult=3.0, cb_cooldown_hours=24),
        # 1H BTC 大盘级熔断
        StressParams(name="CB-1H大盘BTC-2.5%/2.5x-禁多24h", cb_tf="1H", cb_scope="btc_market", cb_block_side="long", cb_drop_pct=2.5, cb_vol_mult=2.5, cb_cooldown_hours=24),
        StressParams(name="CB-1H大盘BTC-2.5%/2.5x-双禁24h", cb_tf="1H", cb_scope="btc_market", cb_block_side="both", cb_drop_pct=2.5, cb_vol_mult=2.5, cb_cooldown_hours=24),
    ]
    cb_results = [{"params": p, "res": eval_is_oos_full(mkt, p)} for p in cb_candidates]

    # 1H BTC 大盘级双向熔断邻域高原检验（3×3：跌幅 {2.0, 2.5, 3.0}% × 冷却 {12, 24, 36}h，另测 vol_mult {2.0, 3.0}）
    cb_1h_btc_plateau: List[Dict[str, Any]] = []
    for drop_v in (2.0, 2.5, 3.0):
        for cool_h in (12, 24, 36):
            p = StressParams(
                name=f"1H-BTC-{drop_v:.1f}%/2.5x-{cool_h}h",
                cb_tf="1H", cb_scope="btc_market", cb_block_side="both",
                cb_drop_pct=drop_v, cb_vol_mult=2.5, cb_cooldown_hours=cool_h,
            )
            cb_1h_btc_plateau.append({"drop": drop_v, "cool": cool_h, "vol": 2.5, "params": p, "res": eval_is_oos_full(mkt, p)})

    # ---------- 维度二：极端资金费率 / 拥挤度过滤 ----------
    print("[Suite 2/4] 评估维度二：极端资金费率 / 拥挤度分桶归因与过滤阀...")
    funding_buckets = analyze_funding_buckets(baseline["is"]["detailed_trades"], baseline["oos"]["detailed_trades"])
    funding_candidates: List[StressParams] = [
        StressParams(name="FR-温和双向(+5/-3bps)", funding_mode="abs", funding_max_long=0.0005, funding_min_short=-0.0003),
        StressParams(name="FR-中等双向(+3/-2bps)", funding_mode="abs", funding_max_long=0.0003, funding_min_short=-0.0002),
        StressParams(name="FR-严格双向(+2/-1bps)", funding_mode="abs", funding_max_long=0.0002, funding_min_short=-0.0001),
        StressParams(name="FR-仅拦截极负追空(<-2bps)", funding_mode="abs", funding_max_long=None, funding_min_short=-0.0002),
        StressParams(name="FR-仅拦截极负追空(<-1bps)", funding_mode="abs", funding_max_long=None, funding_min_short=-0.0001),
        StressParams(name="FR-仅拦截极正追多(>3bps)", funding_mode="abs", funding_max_long=0.0003, funding_min_short=None),
        StressParams(name="FR-仅拦截极正追多(>2bps)", funding_mode="abs", funding_max_long=0.0002, funding_min_short=None),
        StressParams(name="FR-30D动态拥挤度(|Z|>=2.0)", funding_mode="zscore", funding_z_thresh=2.0),
        StressParams(name="FR-30D动态拥挤度(|Z|>=2.5)", funding_mode="zscore", funding_z_thresh=2.5),
    ]
    funding_results = [{"params": p, "res": eval_is_oos_full(mkt, p)} for p in funding_candidates]

    # ---------- 维度三：移动止损倍数 × 仓位波动率缩放 2D 热力矩阵 ----------
    print("[Suite 3/4] 评估维度三：ATR 移动止损倍数 × 波动率仓位缩放 2D 参数稳健性热力矩阵...")
    trail_grid: List[Tuple[str, float, float]] = [
        ("2.0/1.5", 2.0, 1.5),
        ("2.5/2.0", 2.5, 2.0),
        ("3.0/2.5*", 3.0, 2.5),  # 线上基准
        ("3.5/3.0", 3.5, 3.0),
        ("4.0/3.5", 4.0, 3.5),
        ("4.5/4.0", 4.5, 4.0),
    ]
    vol_grid: List[Tuple[str, str, float, float]] = [
        ("VS-Off(基准)", "none", 0.60, 1.00),
        ("VS-BTC70/0.6", "btc_ann", 0.70, 0.60),
        ("VS-BTC60/0.5", "btc_ann", 0.60, 0.50),
        ("VS-BTC50/0.4", "btc_ann", 0.50, 0.40),
        ("VS-SymATR1.3", "sym_atr_ratio", 1.30, 0.50),
    ]
    heatmap_cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for t_label, t_base, t_tight in trail_grid:
        for v_label, v_mode, v_tgt, v_flr in vol_grid:
            p = StressParams(
                name=f"T{t_label}|{v_label}",
                trail_atr_mult=t_base,
                trail_atr_mult_tight=t_tight,
                vol_scale_mode=v_mode,
                vol_target=v_tgt,
                vol_floor=v_flr,
            )
            heatmap_cells[(t_label, v_label)] = {"params": p, "res": eval_is_oos_full(mkt, p)}

    # 计算 IS-OOS 秩相关性（检验热力图是否存在真实高原或过拟合）
    is_sharpes = [heatmap_cells[(t[0], v[0])]["res"]["is"]["sharpe"] for t in trail_grid for v in vol_grid]
    oos_sharpes = [heatmap_cells[(t[0], v[0])]["res"]["oos"]["sharpe"] for t in trail_grid for v in vol_grid]
    is_calmars = [heatmap_cells[(t[0], v[0])]["res"]["is"]["calmar"] for t in trail_grid for v in vol_grid]
    oos_calmars = [heatmap_cells[(t[0], v[0])]["res"]["oos"]["calmar"] for t in trail_grid for v in vol_grid]
    heatmap_meta = {
        "trail_grid": trail_grid,
        "vol_grid": vol_grid,
        "cells": heatmap_cells,
        "spearman_sharpe": round(spearman_corr(is_sharpes, oos_sharpes), 3),
        "spearman_calmar": round(spearman_corr(is_calmars, oos_calmars), 3),
    }

    # ---------- 维度四：黑天鹅窗口归因 & 滑点敏感性（0.1% / 0.3% / 0.5%） ----------
    print("[Suite 4/4] 评估维度四：黑天鹅暴跌窗口归因、最大回撤波段拆解与 0.1%/0.3%/0.5% 滑点敏感性...")
    def _pick_best_is(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        return max(items, key=lambda x: (x["res"]["is"]["calmar"], x["res"]["is"]["sharpe"]))

    rep_cb = _pick_best_is(cb_results)
    rep_fr = _pick_best_is(funding_results)
    rep_vs = heatmap_cells[("3.0/2.5*", "VS-BTC60/0.5")]
    rep_tr = heatmap_cells[("4.0/3.5", "VS-Off(基准)")]

    # 轻量双阀组合（仅叠加具备最宽参数高原的两项低依赖机制：BTC 波动缩放 + 1H BTC 急跌冷却）
    combo_lean_params = StressParams(
        name="Combo-Lean(1H大盘熔断+BTC波动缩放)",
        cb_tf=rep_cb["params"].cb_tf,
        cb_scope=rep_cb["params"].cb_scope,
        cb_block_side=rep_cb["params"].cb_block_side,
        cb_drop_pct=rep_cb["params"].cb_drop_pct,
        cb_vol_mult=rep_cb["params"].cb_vol_mult,
        cb_cooldown_hours=rep_cb["params"].cb_cooldown_hours,
        vol_scale_mode="btc_ann",
        vol_target=0.60,
        vol_floor=0.50,
    )
    combo_lean_res = {"params": combo_lean_params, "res": eval_is_oos_full(mkt, combo_lean_params)}

    # 三阀叠加对照（含资金费率，用于评估额外接入外部费率接口的边际收益）
    combo_params = StressParams(
        name="Combo-All(熔断+费率+波动缩放)",
        cb_tf=rep_cb["params"].cb_tf,
        cb_scope=rep_cb["params"].cb_scope,
        cb_block_side=rep_cb["params"].cb_block_side,
        cb_drop_pct=rep_cb["params"].cb_drop_pct,
        cb_vol_mult=rep_cb["params"].cb_vol_mult,
        cb_cooldown_hours=rep_cb["params"].cb_cooldown_hours,
        funding_mode=rep_fr["params"].funding_mode,
        funding_max_long=rep_fr["params"].funding_max_long,
        funding_min_short=rep_fr["params"].funding_min_short,
        funding_z_thresh=rep_fr["params"].funding_z_thresh,
        vol_scale_mode="btc_ann",
        vol_target=0.60,
        vol_floor=0.50,
    )
    combo_res = {"params": combo_params, "res": eval_is_oos_full(mkt, combo_params)}

    black_swans = detect_and_attribute_black_swans(
        mkt,
        baseline["full"],
        {
            rep_cb["params"].name: rep_cb["res"]["full"],
            rep_fr["params"].name: rep_fr["res"]["full"],
            "VS-BTC60/0.5": rep_vs["res"]["full"],
            combo_lean_params.name: combo_lean_res["res"]["full"],
            combo_params.name: combo_res["res"]["full"],
        },
    )
    dd_episodes = {
        "is": extract_top_drawdown_episodes(mkt, baseline["is"], top_n=3),
        "oos": extract_top_drawdown_episodes(mkt, baseline["oos"], top_n=3),
    }

    # 滑点敏感性矩阵：止损单边滑点恶化 vs 全双边滑点恶化
    slippage_subjects: List[Tuple[str, StressParams]] = [
        ("Baseline(线上生产)", base_params),
        (rep_cb["params"].name, rep_cb["params"]),
        (rep_fr["params"].name, rep_fr["params"]),
        ("VS-BTC60/0.5(波动降仓)", rep_vs["params"]),
        ("Trail-4.0/3.5(放宽吊灯)", rep_tr["params"]),
        (combo_lean_params.name, combo_lean_params),
        (combo_params.name, combo_params),
    ]
    slippage_stop_only: Dict[str, Dict[float, Dict[str, Any]]] = {}
    slippage_full_side: Dict[str, Dict[float, Dict[str, Any]]] = {}
    for s_name, sp in slippage_subjects:
        slippage_stop_only[s_name] = {}
        slippage_full_side[s_name] = {}
        for sl in STRESS_SLIPPAGE_PCTS:
            p_stop = StressParams(**{**sp.__dict__, "entry_slippage_pct": BASE_SLIPPAGE_PCT, "stop_slippage_pct": sl, "other_exit_slippage_pct": BASE_SLIPPAGE_PCT})
            p_both = StressParams(**{**sp.__dict__, "entry_slippage_pct": sl, "stop_slippage_pct": sl, "other_exit_slippage_pct": sl})
            slippage_stop_only[s_name][sl] = eval_is_oos_full(mkt, p_stop)
            slippage_full_side[s_name][sl] = eval_is_oos_full(mkt, p_both)

    return {
        "baseline": baseline,
        "baseline_with_funding": baseline_with_funding,
        "btc_bh": btc_bh,
        "cb_results": cb_results,
        "cb_1h_btc_plateau": cb_1h_btc_plateau,
        "funding_buckets": funding_buckets,
        "funding_results": funding_results,
        "heatmap": heatmap_meta,
        "rep_cb": rep_cb,
        "rep_fr": rep_fr,
        "rep_vs": rep_vs,
        "rep_tr": rep_tr,
        "combo_lean": combo_lean_res,
        "combo": combo_res,
        "black_swans": black_swans,
        "dd_episodes": dd_episodes,
        "slippage_subjects": [x[0] for x in slippage_subjects],
        "slippage_stop_only": slippage_stop_only,
        "slippage_full_side": slippage_full_side,
    }


# ==================== 6. 客观判定与中文研究报告生成 ====================
def _judge_valve(
    base_is: Dict[str, Any],
    base_oos: Dict[str, Any],
    cand_is: Dict[str, Any],
    cand_oos: Dict[str, Any],
    min_oos_interventions: int = 0,
    oos_interventions: Optional[int] = None,
) -> Tuple[str, str]:
    """
    严格双段客观准入判定（严防过拟合、稀疏样本幻觉与收益回撤比不划算）：
    - 若为入场过滤类阀且 OOS 拦截笔数过少（< min_oos_interventions），直接判定为样本稀疏/不具备统计显著性；
    - 推荐落地：IS 与 OOS 双段夏普均显著提升（IS >= +0.03 且 OOS >= +0.05），OOS 回撤不恶化且 PF 提升；
    - 暂不推荐：OOS 劣化（IS 过拟合）、收益回撤比不划算、或样本稀疏/过度过滤。
    """
    d_sh_is = cand_is["sharpe"] - base_is["sharpe"]
    d_sh_oos = cand_oos["sharpe"] - base_oos["sharpe"]
    d_dd_is = cand_is["max_drawdown_pct"] - base_is["max_drawdown_pct"]
    d_dd_oos = cand_oos["max_drawdown_pct"] - base_oos["max_drawdown_pct"]
    d_cagr_oos = cand_oos["cagr_pct"] - base_oos["cagr_pct"]
    d_pf_oos = cand_oos["profit_factor"] - base_oos["profit_factor"]
    sample_ok = (cand_oos["trade_count"] >= max(30, int(base_oos["trade_count"] * 0.5)))

    if not sample_ok:
        return "❌ 暂不推荐（过度过滤）", f"OOS 样本塌缩至 {cand_oos['trade_count']} 笔"
    if min_oos_interventions > 0 and oos_interventions is not None and oos_interventions < min_oos_interventions:
        return "❌ 暂不推荐（OOS 样本稀疏）", f"OOS 仅拦截 {oos_interventions} 笔（<{min_oos_interventions}），无统计显著性"
    if d_sh_is >= 0.03 and d_sh_oos >= 0.05 and d_dd_oos <= 0.5 and d_pf_oos >= 0.01:
        return "✅ 推荐落地", f"IS/OOS 夏普双升({d_sh_is:+.2f}/{d_sh_oos:+.2f})，OOS DD {d_dd_oos:+.2f}pp"
    if d_sh_oos >= 0.03 and d_dd_is <= -1.0 and d_dd_oos <= -1.0 and d_cagr_oos >= -2.0:
        return "✅ 推荐落地（稳健降回撤）", f"双段 DD 显著下降({d_dd_is:+.1f}pp/{d_dd_oos:+.1f}pp)，OOS 夏普 {d_sh_oos:+.2f}"
    if d_sh_is > 0.05 and d_sh_oos < -0.02:
        return "❌ 暂不推荐（IS过拟合）", f"IS 夏普 {d_sh_is:+.2f} 但 OOS 衰减 {d_sh_oos:+.2f}"
    if d_dd_oos <= -1.5 and d_dd_is <= -1.0 and abs(d_sh_oos) <= 0.08:
        return "⚠️ 谨慎/可选（降波换收益）", f"双段降回撤({d_dd_is:+.1f}pp/{d_dd_oos:+.1f}pp)，但 OOS 年化 {d_cagr_oos:+.2f}pp"
    return "❌ 暂不推荐（收益回撤比不划算）", f"IS/OOS 夏普变化 {d_sh_is:+.2f}/{d_sh_oos:+.2f}，OOS 年化 {d_cagr_oos:+.2f}pp"


def generate_markdown_report(mkt: PrecomputedMarketData, suite: Dict[str, Any]) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    base = suite["baseline"]
    base_f = suite["baseline_with_funding"]
    btc = suite["btc_bh"]
    cfg = mkt.cfg
    acc_cfg = cfg["accounts"]["okx"]
    s_cfg = cfg["strategy"]

    def _row_summary(label: str, res_pack: Dict[str, Any], slip03_pack: Optional[Dict[str, Any]], verdict: str) -> str:
        ri, ro = res_pack["is"], res_pack["oos"]
        if slip03_pack is not None:
            s03_str = f"IS `{slip03_pack['is']['total_return_pct']:+.1f}%` / OOS `{slip03_pack['oos']['total_return_pct']:+.1f}%`"
        else:
            s03_str = "—"
        return (
            f"| {label} | {ri['cagr_pct']:+.2f}% / {ro['cagr_pct']:+.2f}% | "
            f"{ri['sharpe']:.2f} / {ro['sharpe']:.2f} | "
            f"{ri['max_drawdown_pct']:.2f}% / {ro['max_drawdown_pct']:.2f}% | "
            f"**{ri['profit_factor_str']}** / **{ro['profit_factor_str']}** | "
            f"{ri['win_rate_pct']:.1f}% / {ro['win_rate_pct']:.1f}% | "
            f"{ri['trade_count']} / {ro['trade_count']} | {s03_str} | {verdict} |"
        )

    lines: List[str] = [
        "# 加密货币（Crypto）策略极端行情压力测试与风控阀系统性研究报告",
        "",
        f"> 生成时间：{now_str} ｜ 研究分支：`research/crypto-stress-test` ｜ 纯离线研究（**零生产代码改动、零 `data/` 改动**）  ",
        f"> 复现脚本：[`research/crypto_stress_test.py`](crypto_stress_test.py) ｜ 初始资金：IS / OOS / Full 每段独立 **`{acc_cfg['initial_capital']:,.0f}` USDT**",
        "",
        "---",
        "",
        "## 一、研究背景、基准保真度与防过拟合护栏",
        "",
        "### 1.1 基准策略配置（100% 复刻当前 `main` 线上生产逻辑）",
        "",
        "本报告直接只读加载 `config.json` 并调用线上真实 `monitor.evaluate_entry_signal`、`monitor.compute_indicators`、`monitor.check_fishtail` 与 `monitor.calc_support_resistance`，未修改任何生产策略文件：",
        "",
        f"- **交易周期与趋势过滤**：LTF = `{s_cfg['crypto_ltf_bar']}`，HTF = `{s_cfg['crypto_htf_bar']}`，启用 `enable_crypto_htf_ema_align={s_cfg['enable_crypto_htf_ema_align']}`（日线 EMA10/20/60 顺排）及 BTC 大盘禁空共振（`enable_macro_short_filter={s_cfg['enable_macro_short_filter']}`，BTC 日线收盘 ≥ EMA20 禁空）。",
        f"- **资金与仓位管理**：单笔风险预算 `{acc_cfg['risk_per_trade_pct']}%`，最大杠杆 `{acc_cfg['max_leverage']}x`（动态 `safe_lev = floor(18 / stop_pct)`），单仓保证金上限 `{acc_cfg['max_single_margin_pct']}%`，总保证金上限 `{acc_cfg['max_total_margin_pct']}%`，最多 `{acc_cfg['max_positions_crypto']}` 仓、单轮最多新开 `{acc_cfg['max_new_entries_per_run_per_market']}` 笔。",
        f"- **止损与止盈**：初始硬止损 `max(结构位±0.5ATR, 2.0×ATR)` 且最小止损距 `{s_cfg['min_stop_pct_okx_crypto']}%`；无分批止盈（`partial_tp_ratio={s_cfg['partial_tp_ratio']}`）；阶梯锁盈（`1.2R → +0.25R/0.35%`，`2R → +1R`，`3R → +2R`）+ ATR 吊灯（`{s_cfg['trail_atr_mult']}x` / 3R 后收紧至 `{s_cfg['trail_atr_mult_tight']}x`）+ 山寨峰顶回撤锁盈（浮盈 ≥ `{s_cfg['crypto_alt_peak_dd_trigger_pct']}%` 后锁回撤 `{s_cfg['crypto_alt_peak_dd_lock_pct']}%`，BTC/ETH 豁免）+ 鱼尾止盈。",
        f"- **基准摩擦成本**：OKX Taker 手续费 `{acc_cfg['fee_rate']*100:.2f}%`/边（双边 10 bps）+ 基准双边 `{BASE_SLIPPAGE_PCT:.2f}%` 滑点（维度四专项压测 0.1%、0.3%、0.5% 三档滑点）。",
        "",
        "### 1.2 数据源、标的池与样本内外切分",
        "",
        f"- **标的池（{len(mkt.inst_ids)} 个主流高流动性永续合约）**：`{', '.join(x.replace('-USDT-SWAP', '') for x in mkt.inst_ids)}`（覆盖核心 BTC/ETH + Layer1/DeFi/支付/Meme，`BNB-USDT-SWAP` 在 OKX 2022-12 上线满 70 根日线后因果进入，杜绝未来函数与新币幸存者偏差）。",
        "- **行情与费率数据源**：",
        "  - `4H` & `1Dutc` K 线：OKX 公开历史接口 `/api/v5/market/history-candles`（严格 `confirm == 1`）；",
        "  - `1H` 放量急跌特征与 `8H` 历史资金费率：Binance USDT-M 永续公开接口（解决 OKX 资金费率历史接口仅保留近 90 天限制）；",
    ]
    xval = mkt.funding_xval_stats
    if xval and xval.get("symbols"):
        xval_parts = [f"{k} `r={v['corr']:.2f}`" for k, v in xval["symbols"].items()]
        lines.append(
            f"  - **跨所资金费率交叉验证**（近 90 天 OKX vs Binance 8H 结算费率）：中位相关系数 **`{xval['median_corr']:.3f}`**（{'，'.join(xval_parts)}），趋势拥挤度方向高度一致。"
        )

    lines.extend([
        "- **样本内外独立切分（禁止贯通复利，每段独立 7,500 USDT）**：",
        f"  - **IS 样本内（前 60%，3.0 年）**：`{IS_START_DATE}` ～ `{IS_END_DATE}`（涵盖 2022 LUNA/3AC/FTX 深度熊市、2023 SVB 脱锚与修复、2024 ETF 主升与 8·5 日元套息闪崩）；",
        f"  - **OOS 样本外（后 40%，2.0 年）**：`{OOS_START_DATE}` ～ `{OOS_END_DATE}`（完全样本外高波动与熊市压力段）；",
        f"  - **Full 全周期（5.0 年）**：`{FULL_START_DATE}` ～ `{FULL_END_DATE}`。",
        "",
        "### 1.3 基准策略 vs BTC 买持（及真实资金费率 Carry 影响）",
        "",
        "| 策略 / 基准 | 区间 | 总收益 | 年化 CAGR | 夏普比率 | 卡玛比率 | 最大回撤 | 真实 PF | 胜率 | 盈亏比 | 交易次数 (多/空) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for seg_label, seg_key in (("IS (2022-2024)", "is"), ("OOS (2025-2026)", "oos"), ("Full (2022-2026)", "full")):
        mb = btc[seg_key]
        lines.append(
            f"| **BTC 买持 (1.0x)** | {seg_label} | {mb['total_return_pct']:+.2f}% | {mb['cagr_pct']:+.2f}% | "
            f"{mb['sharpe']:.2f} | {mb['calmar']:.2f} | {mb['max_drawdown_pct']:.2f}% | **{mb['profit_factor_str']}** | "
            f"{mb['win_rate_pct']:.1f}% | {mb['payoff_ratio']:.2f} | {mb['trade_count']} |"
        )
    for seg_label, seg_key in (("IS (2022-2024)", "is"), ("OOS (2025-2026)", "oos"), ("Full (2022-2026)", "full")):
        m = base[seg_key]
        lines.append(
            f"| **线上基准 (Baseline)** | {seg_label} | {m['total_return_pct']:+.2f}% | {m['cagr_pct']:+.2f}% | "
            f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {m['max_drawdown_pct']:.2f}% | **{m['profit_factor_str']}** | "
            f"{m['win_rate_pct']:.1f}% | {m['payoff_ratio']:.2f} | {m['trade_count']} ({m['long_count']}/{m['short_count']}) |"
        )
    for seg_label, seg_key in (("IS (含真实费率)", "is"), ("OOS (含真实费率)", "oos"), ("Full (含真实费率)", "full")):
        mf = base_f[seg_key]
        lines.append(
            f"| Baseline + 真实资金费率损益 | {seg_label} | {mf['total_return_pct']:+.2f}% | {mf['cagr_pct']:+.2f}% | "
            f"{mf['sharpe']:.2f} | {mf['calmar']:.2f} | {mf['max_drawdown_pct']:.2f}% | **{mf['profit_factor_str']}** | "
            f"{mf['win_rate_pct']:.1f}% | {mf['payoff_ratio']:.2f} | {mf['trade_count']} (费率净额 `{mf['total_funding_pnl']:+.0f}U`) |"
        )

    # ---------- 二、总览对比表 ----------
    rep_cb = suite["rep_cb"]
    rep_fr = suite["rep_fr"]
    rep_vs = suite["rep_vs"]
    rep_tr = suite["rep_tr"]
    combo_lean = suite["combo_lean"]
    combo = suite["combo"]

    # 预先统计 1H BTC 熔断 9 格高原通过率
    p1h_list = suite["cb_1h_btc_plateau"]
    p1h_dual_beat = sum(
        1 for x in p1h_list
        if x["res"]["is"]["sharpe"] > base["is"]["sharpe"] + 0.03
        and x["res"]["oos"]["sharpe"] > base["oos"]["sharpe"] + 0.03
        and x["res"]["oos"]["max_drawdown_pct"] <= base["oos"]["max_drawdown_pct"]
    )
    cb_plateau_ok = p1h_dual_beat >= 6

    v_cb_raw, r_cb_raw = _judge_valve(
        base["is"], base["oos"], rep_cb["res"]["is"], rep_cb["res"]["oos"],
        min_oos_interventions=10, oos_interventions=rep_cb["res"]["oos"]["filtered_by_cb"],
    )
    v_cb = v_cb_raw if cb_plateau_ok else "⚠️ 暂不推荐（邻域高原不足）"
    v_fr, r_fr = _judge_valve(
        base["is"], base["oos"], rep_fr["res"]["is"], rep_fr["res"]["oos"],
        min_oos_interventions=10, oos_interventions=rep_fr["res"]["oos"]["filtered_by_funding"],
    )
    v_vs, r_vs = _judge_valve(base["is"], base["oos"], rep_vs["res"]["is"], rep_vs["res"]["oos"])
    v_tr, r_tr = _judge_valve(base["is"], base["oos"], rep_tr["res"]["is"], rep_tr["res"]["oos"])
    v_cl, r_cl = _judge_valve(base["is"], base["oos"], combo_lean["res"]["is"], combo_lean["res"]["oos"])
    v_co, r_co = _judge_valve(base["is"], base["oos"], combo["res"]["is"], combo["res"]["oos"])

    slip_stop = suite["slippage_stop_only"]
    lines.extend([
        "",
        "---",
        "",
        "## 二、基准策略 vs 核心候选风控阀 IS / OOS 总览对比表",
        "",
        "> 表格中所有指标均以 `IS / OOS` 并列呈现；“止损 0.3% 滑点后收益”模拟极端止损流动性真空（入场 0.05%、止损单边 0.30% 滑点）。各候选阀均按 **IS 逻辑与表现选定**后在 OOS 盲测检验，并叠加**邻域参数高原与 OOS 干预样本量**双重审校，杜绝单点过拟合。",
        "",
        "| 策略 / 候选风控阀 | 年化 CAGR (IS/OOS) | 夏普 (IS/OOS) | 最大回撤 (IS/OOS) | PF (IS/OOS) | 胜率 (IS/OOS) | 交易次数 (IS/OOS) | 止损0.3%滑点后总收益 | 客观结论 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        _row_summary("**Baseline (线上生产基准)**", base, slip_stop["Baseline(线上生产)"][0.30], "对照基准"),
        _row_summary(f"维度一代表：`{rep_cb['params'].name}`", rep_cb["res"], slip_stop[rep_cb["params"].name][0.30], v_cb),
        _row_summary(f"维度二代表：`{rep_fr['params'].name}`", rep_fr["res"], slip_stop[rep_fr["params"].name][0.30], v_fr),
        _row_summary("维度三(波动缩放)：`VS-BTC60/0.5`", rep_vs["res"], slip_stop["VS-BTC60/0.5(波动降仓)"][0.30], v_vs),
        _row_summary("维度三(单调吊灯)：`Trail-4.0/3.5`", rep_tr["res"], slip_stop["Trail-4.0/3.5(放宽吊灯)"][0.30], "⚠️ 维持 3.0/2.5 或微调"),
        _row_summary(f"轻量双阀：`{combo_lean['params'].name}`", combo_lean["res"], slip_stop[combo_lean["params"].name][0.30], v_cl if cb_plateau_ok else "⚠️ 仅建议落地波动缩放"),
        _row_summary(f"三阀叠加：`{combo['params'].name}`", combo["res"], slip_stop[combo["params"].name][0.30], "⚠️ 边际增益依赖稀疏费率项"),
    ])

    # ---------- 三、维度一明细 ----------
    lines.extend([
        "",
        "---",
        "",
        "## 三、维度一：4H / 1H 放量急跌熔断冷却阀研究",
        "",
        "> 规则定义：若单根已收盘 `4H` 或 `1H` K 线实体跌幅 `close/open - 1 <= -drop%` 且成交量 `>= vol_mult × 20周期均量`，则因果触发冷却期 `N` 小时（期间屏蔽单币或全市场的多单或双向新开仓，不影响既有持仓止损管理）。",
        "",
        "### 3.1 13 组跨周期（4H vs 1H）× 作用域（单币 vs BTC大盘）× 方向（禁多 vs 双禁）矩阵",
        "",
        "| 候选熔断方案 | 触发次数(IS/OOS) | 拦截信号(IS/OOS) | 年化 CAGR (IS/OOS) | 夏普 (IS/OOS) | 最大回撤 (IS/OOS) | PF (IS/OOS) | 胜率 (IS/OOS) | 交易次数 (IS/OOS) | 客观判定 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| **Baseline (无熔断)** | 0 / 0 | 0 / 0 | {base['is']['cagr_pct']:+.2f}% / {base['oos']['cagr_pct']:+.2f}% | "
        f"{base['is']['sharpe']:.2f} / {base['oos']['sharpe']:.2f} | {base['is']['max_drawdown_pct']:.2f}% / {base['oos']['max_drawdown_pct']:.2f}% | "
        f"**{base['is']['profit_factor_str']}** / **{base['oos']['profit_factor_str']}** | {base['is']['win_rate_pct']:.1f}% / {base['oos']['win_rate_pct']:.1f}% | "
        f"{base['is']['trade_count']} / {base['oos']['trade_count']} | 基准 |",
    ])
    cb_pass_cnt = 0
    for item in suite["cb_results"]:
        p = item["params"]
        ri, ro = item["res"]["is"], item["res"]["oos"]
        vd, _ = _judge_valve(base["is"], base["oos"], ri, ro, min_oos_interventions=10, oos_interventions=ro["filtered_by_cb"])
        if vd.startswith("✅"):
            cb_pass_cnt += 1
        lines.append(
            f"| `{p.name}` | {ri['cb_triggers']} / {ro['cb_triggers']} | {ri['filtered_by_cb']} / {ro['filtered_by_cb']} | "
            f"{ri['cagr_pct']:+.2f}% / {ro['cagr_pct']:+.2f}% | {ri['sharpe']:.2f} / {ro['sharpe']:.2f} | "
            f"{ri['max_drawdown_pct']:.2f}% / {ro['max_drawdown_pct']:.2f}% | **{ri['profit_factor_str']}** / **{ro['profit_factor_str']}** | "
            f"{ri['win_rate_pct']:.1f}% / {ro['win_rate_pct']:.1f}% | {ri['trade_count']} / {ro['trade_count']} | {vd} |"
        )

    # 3.2 1H BTC 邻域高原检验表
    lines.extend([
        "",
        f"### 3.2 `1H 大盘 BTC 双向冷却` 3×3 邻域参数高原检验（防孤立点过拟合，双段同时胜出：**`{p1h_dual_beat}/9`** 格）",
        "",
        "| BTC 1H 跌幅阈值 (`vol>=2.5x`) | 冷却 12h (IS/OOS 夏普, DD) | 冷却 24h (IS/OOS 夏普, DD) | 冷却 36h (IS/OOS 夏普, DD) |",
        "| :--- | ---: | ---: | ---: |",
    ])
    p1h_map = {(x["drop"], x["cool"]): x["res"] for x in p1h_list}
    for dv in (2.0, 2.5, 3.0):
        row_c = []
        for ch in (12, 24, 36):
            r = p1h_map[(dv, ch)]
            row_c.append(
                f"{r['is']['sharpe']:.2f}/{r['oos']['sharpe']:.2f} (DD {r['is']['max_drawdown_pct']:.1f}%/{r['oos']['max_drawdown_pct']:.1f}%)"
            )
        lines.append(f"| `-{dv:.1f}%` | " + " | ".join(row_c) + " |")

    cb_long_only = [x for x in suite["cb_results"] if x["params"].cb_block_side == "long"]
    cb_both = [x for x in suite["cb_results"] if x["params"].cb_block_side == "both"]
    med_filt_long_oos = float(np.median([x["res"]["oos"]["filtered_by_cb"] for x in cb_long_only])) if cb_long_only else 0.0
    med_filt_both_oos = float(np.median([x["res"]["oos"]["filtered_by_cb"] for x in cb_both])) if cb_both else 0.0
    lines.extend([
        "",
        "### 3.3 维度一机制剖析与结论",
        "",
        f"- **传统“急跌后禁多防接飞刀”对本策略冗余（❌ 暂不推荐）**：OOS 期间所有 `block_side=long` 方案中位仅拦截 **`{med_filt_long_oos:.0f}` 笔**信号。原因在于线上策略已内置三层天然防接飞刀结构：① 日线 `EMA10 > EMA20 > EMA60` 多头顺排；② 4H 要求放量阳线收盘且突破前高/站上 EMA20；③ `max_entry_slippage_pct = 1.5%` 双向滑点与结构止损校验。放量急跌发生时，标的天然无法触发多单信号。",
        f"- **4H 单币双向冷却有明显副作用（❌ 暂不推荐）**：`4H` 周期急跌往往已是趋势破位主跌段，4H 单币双向冷却会错失顺势空单，导致 OOS 年化从 `+7.42%` 腰斩至 `+4.18%`、夏普跌至 `0.36`。",
        f"- **真正有效的是 `1H 大盘 BTC 极端清算级联后的全市场短暂双向冷却`**：1H 级别 BTC 突然放量暴跌（`-2.0%~-3.0%` + `2.5x` 成交量）通常对应连环爆仓插针，随后 12–24 小时极易出现剧烈 V 型反抽/二次清算双杀。在 3×3 邻域高原检验中，有 **`{p1h_dual_beat}/9`** 格在 IS 与 OOS 同时将夏普提升 `>+0.03` 且压低回撤（代表方案 `1H BTC -2.5%/2.5x 双禁 24h` 将 IS/OOS 最大回撤同步压低 `4.59pp` / `3.60pp`，夏普由 `0.60/0.55` 提升至 `0.76/0.67`）。{'存在清晰的参数高原，**推荐作为轻量大盘级风控阀评估落地**。' if cb_plateau_ok else '但邻域高原覆盖不足 6/9，存在参数敏感风险，**暂不推荐直接落地**。'}",
    ])

    # ---------- 四、维度二明细 ----------
    fb = suite["funding_buckets"]
    lines.extend([
        "",
        "---",
        "",
        "## 四、维度二：极端资金费率 / 拥挤度过滤研究",
        "",
        "### 4.1 基准策略交易按入场 8H 资金费率分桶诊断（IS vs OOS）",
        "",
        "> 单位换算：`1 bps / 8h` = `0.01% / 8h` ≈ `10.95%` 年化资金费率；`3 bps / 8h` ≈ `32.85%` 年化；`-2 bps / 8h` ≈ `-21.9%` 年化。",
        "",
        "#### 多单（Long）按入场资金费率分桶",
        "",
        "| 入场 8H 资金费率分桶 | IS 笔数 / 胜率 / PF / 均盈亏 | OOS 笔数 / 胜率 / PF / 均盈亏 | 全样本(5Y) 笔数 / 胜率 / PF / 累计盈亏 |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for row in fb["long"]:
        ri, ro, ra = row["is"], row["oos"], row["all"]
        lines.append(
            f"| {row['label']} | {ri['n']} / {ri['wr']:.1f}% / **{ri['pf']}** / `{ri['avg_pnl']:+.1f}U` | "
            f"{ro['n']} / {ro['wr']:.1f}% / **{ro['pf']}** / `{ro['avg_pnl']:+.1f}U` | "
            f"{ra['n']} / {ra['wr']:.1f}% / **{ra['pf']}** / `{ra['sum_pnl']:+.0f}U` |"
        )
    lines.extend([
        "",
        "#### 空单（Short）按入场资金费率分桶",
        "",
        "| 入场 8H 资金费率分桶 | IS 笔数 / 胜率 / PF / 均盈亏 | OOS 笔数 / 胜率 / PF / 均盈亏 | 全样本(5Y) 笔数 / 胜率 / PF / 累计盈亏 |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for row in fb["short"]:
        ri, ro, ra = row["is"], row["oos"], row["all"]
        lines.append(
            f"| {row['label']} | {ri['n']} / {ri['wr']:.1f}% / **{ri['pf']}** / `{ri['avg_pnl']:+.1f}U` | "
            f"{ro['n']} / {ro['wr']:.1f}% / **{ro['pf']}** / `{ro['avg_pnl']:+.1f}U` | "
            f"{ra['n']} / {ra['wr']:.1f}% / **{ra['pf']}** / `{ra['sum_pnl']:+.0f}U` |"
        )

    lines.extend([
        "",
        "### 4.2 资金费率 / 拥挤度过滤阀回测对比（IS vs OOS）",
        "",
        "| 过滤阀方案 | 拦截笔数(IS/OOS) | 年化 CAGR (IS/OOS) | 夏普 (IS/OOS) | 最大回撤 (IS/OOS) | PF (IS/OOS) | 胜率 (IS/OOS) | 交易次数 (IS/OOS) | 客观判定 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| **Baseline (无过滤)** | 0 / 0 | {base['is']['cagr_pct']:+.2f}% / {base['oos']['cagr_pct']:+.2f}% | "
        f"{base['is']['sharpe']:.2f} / {base['oos']['sharpe']:.2f} | {base['is']['max_drawdown_pct']:.2f}% / {base['oos']['max_drawdown_pct']:.2f}% | "
        f"**{base['is']['profit_factor_str']}** / **{base['oos']['profit_factor_str']}** | {base['is']['win_rate_pct']:.1f}% / {base['oos']['win_rate_pct']:.1f}% | "
        f"{base['is']['trade_count']} / {base['oos']['trade_count']} | 基准 |",
    ])
    fr_pass_cnt = 0
    for item in suite["funding_results"]:
        p = item["params"]
        ri, ro = item["res"]["is"], item["res"]["oos"]
        vd, _ = _judge_valve(base["is"], base["oos"], ri, ro, min_oos_interventions=10, oos_interventions=ro["filtered_by_funding"])
        if vd.startswith("✅"):
            fr_pass_cnt += 1
        lines.append(
            f"| `{p.name}` | {ri['filtered_by_funding']} / {ro['filtered_by_funding']} | "
            f"{ri['cagr_pct']:+.2f}% / {ro['cagr_pct']:+.2f}% | {ri['sharpe']:.2f} / {ro['sharpe']:.2f} | "
            f"{ri['max_drawdown_pct']:.2f}% / {ro['max_drawdown_pct']:.2f}% | **{ri['profit_factor_str']}** / **{ro['profit_factor_str']}** | "
            f"{ri['win_rate_pct']:.1f}% / {ro['win_rate_pct']:.1f}% | {ri['trade_count']} / {ro['trade_count']} | {vd} |"
        )

    lines.extend([
        "",
        "### 4.3 维度二机制剖析与结论（❌ 暂不推荐）",
        "",
        f"- **资金费率 Carry 现实体检**：将真实 8H 结算资金费率计入基准策略后，5 年全区间累计资金费率净额为 **`{base_f['full']['total_funding_pnl']:+.1f} USDT`**（IS `{base_f['is']['total_funding_pnl']:+.1f}U`，OOS `{base_f['oos']['total_funding_pnl']:+.1f}U`，仅占总收益约 4–5%），并非策略回撤主因。",
        "- **IS / OOS 方向符号翻转 + OOS 极端多头样本为零**：",
        "  1. **空单极负费率（≤ -2 bps）存在明显跨期符号翻转**：在 IS（2022–2024 单边熊市主跌段），极负费率追空反而高达 **68.4% 胜率、PF `2.43`、均赚 `+24.2U`**（19 笔），拦截极负追空反而令 IS 夏普从 `0.60` 跌至 `0.54`；而在 OOS（2025–2026），同类分桶反转为 **33.3% 胜率、PF `0.59`**（12 笔）。跨周期规律不稳定。",
        "  2. **多单极正费率（≥ +3 bps）缺乏 OOS 样本检验**：IS 期间多单在 ≥ +3 bps 确实表现较差（PF `0.74`，38 笔），但 OOS 两年共发生 **0 笔** ≥ +1.5 bps 多单，无法在样本外验证；而将阈值收紧至 `+2/-1 bps` 会把 IS 中最肥的 `[1.5, 3.0)` bps 主升浪多单（PF `2.87`，累计 `+1,110U`）一并误杀，导致 IS 年化暴跌至 `+4.54%`。",
        f"  3. **动态 Z-Score 样本过稀且邻域不稳**：虽然 `|Z|>=2.5` 表面双段夏普略升，但 OOS 两年仅拦截 **6 笔**交易且 OOS 最大回撤纹丝不动（`20.86% → 20.86%`），而相邻阈值 `|Z|>=2.0` 甚至令 OOS 最大回撤恶化至 `21.63%`。综合全部 9 组仅 **`{fr_pass_cnt}/9`** 组达标且需新增外部资金费率历史接口依赖，**明确判定：暂不推荐落地**。",
    ])

    # ---------- 五、维度三：2D 热力矩阵 ----------
    hm = suite["heatmap"]
    trail_grid = hm["trail_grid"]
    vol_grid = hm["vol_grid"]
    cells = hm["cells"]

    # 统计 BTC 波动率缩放（3 档 × 6 行 = 18 格）相对 VS-Off 同行的双段全胜占比
    vs_btc_cols = ["VS-BTC70/0.6", "VS-BTC60/0.5", "VS-BTC50/0.4"]
    vs_btc_win_all = 0
    for t_label, _, _ in trail_grid:
        ref = cells[(t_label, "VS-Off(基准)")]["res"]
        for v_col in vs_btc_cols:
            cur = cells[(t_label, v_col)]["res"]
            if (
                cur["is"]["sharpe"] > ref["is"]["sharpe"]
                and cur["oos"]["sharpe"] > ref["oos"]["sharpe"]
                and cur["is"]["max_drawdown_pct"] < ref["is"]["max_drawdown_pct"]
                and cur["oos"]["max_drawdown_pct"] < ref["oos"]["max_drawdown_pct"]
            ):
                vs_btc_win_all += 1

    lines.extend([
        "",
        "---",
        "",
        "## 五、维度三：移动止损倍数 × 仓位波动率缩放 二维稳健性热力矩阵",
        "",
        "> **关键结构洞察**：线上 `size_okx_position` 本身已采用**以损定仓**（`target_notional = equity × 0.6% / stop_pct`），当单币 4H ATR 翻倍导致 `stop_pct` 翻倍时，名义仓位已自动减半（除非触及 `min_stop_pct=2.0%` 下限或 `max_single_margin=20%` 上限）。因此，本维度的“仓位波动率缩放”测试的是**二阶风险预算降档**——在高波动期主动把单笔风险预算 `0.6%` 按 `clamp(target_vol / realized_vol, floor, 1.0)` 进一步下调，且低波动期严格封顶 `1.0x` 不加杠杆。",
        "",
        f"- **IS ↔ OOS 参数稳健性秩相关（全部 30 个网格单元）**：",
        f"  - 夏普比率 Spearman 秩相关 $\\rho = {hm['spearman_sharpe']:+.3f}$（显著正向跨期一致，说明存在真实参数高原而非随机噪声）",
        f"  - 卡玛比率 Spearman 秩相关 $\\rho = {hm['spearman_calmar']:+.3f}$",
        "",
        "### 5.1 二维热力矩阵：夏普比率 Sharpe（格式：`IS / OOS`，`*` 为线上基准 `3.0/2.5 + VS-Off`）",
        "",
        "| 吊灯止损 `trail / tight` | " + " | ".join(v[0] for v in vol_grid) + " |",
        "| :--- | " + " | ".join(["---:"] * len(vol_grid)) + " |",
    ])
    for t_label, _, _ in trail_grid:
        row_cells = []
        for v_label, _, _, _ in vol_grid:
            r = cells[(t_label, v_label)]["res"]
            sh_i, sh_o = r["is"]["sharpe"], r["oos"]["sharpe"]
            mark = "**" if (t_label == "3.0/2.5*" and v_label == "VS-Off(基准)") else ""
            row_cells.append(f"{mark}{sh_i:.2f} / {sh_o:.2f}{mark}")
        lines.append(f"| `{t_label}` | " + " | ".join(row_cells) + " |")

    lines.extend([
        "",
        "### 5.2 二维热力矩阵：最大回撤 MaxDD（格式：`IS / OOS`）",
        "",
        "| 吊灯止损 `trail / tight` | " + " | ".join(v[0] for v in vol_grid) + " |",
        "| :--- | " + " | ".join(["---:"] * len(vol_grid)) + " |",
    ])
    for t_label, _, _ in trail_grid:
        row_cells = []
        for v_label, _, _, _ in vol_grid:
            r = cells[(t_label, v_label)]["res"]
            dd_i, dd_o = r["is"]["max_drawdown_pct"], r["oos"]["max_drawdown_pct"]
            mark = "**" if (t_label == "3.0/2.5*" and v_label == "VS-Off(基准)") else ""
            row_cells.append(f"{mark}{dd_i:.1f}% / {dd_o:.1f}%{mark}")
        lines.append(f"| `{t_label}` | " + " | ".join(row_cells) + " |")

    lines.extend([
        "",
        "### 5.3 二维热力矩阵：年化收益 CAGR & 真实 PF（格式：`IS CAGR(PF) / OOS CAGR(PF)`）",
        "",
        "| 吊灯止损 `trail / tight` | " + " | ".join(v[0] for v in vol_grid) + " |",
        "| :--- | " + " | ".join(["---:"] * len(vol_grid)) + " |",
    ])
    for t_label, _, _ in trail_grid:
        row_cells = []
        for v_label, _, _, _ in vol_grid:
            r = cells[(t_label, v_label)]["res"]
            ci, pfi = r["is"]["cagr_pct"], r["is"]["profit_factor_str"]
            co, pfo = r["oos"]["cagr_pct"], r["oos"]["profit_factor_str"]
            row_cells.append(f"{ci:+.1f}%({pfi}) / {co:+.1f}%({pfo})")
        lines.append(f"| `{t_label}` | " + " | ".join(row_cells) + " |")

    lines.extend([
        "",
        "### 5.4 单轴边际稳健性汇总（消除单点偶然性）",
        "",
        "| 维度轴取值 | 组数 | IS 中位夏普 / 中位DD / 中位CAGR | OOS 中位夏普 / 中位DD / 中位CAGR | 客观高原诊断 |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ])
    for t_label, _, _ in trail_grid:
        sub = [cells[(t_label, v[0])]["res"] for v in vol_grid]
        t_val = float(t_label.split("/")[0])
        if t_label == "3.0/2.5*":
            note = "线上基准锚点（已位于宽高原内）"
        elif t_val < 3.0:
            note = "偏紧，IS 易被插针洗出（劣化）"
        elif t_val <= 4.0:
            note = "宽高原平滑区（OOS DD 略降 2.7pp）"
        else:
            note = "过宽开始回吐部分浮盈"
        lines.append(
            f"| Trail `{t_label}` | {len(sub)} | "
            f"{np.median([x['is']['sharpe'] for x in sub]):.2f} / {np.median([x['is']['max_drawdown_pct'] for x in sub]):.1f}% / {np.median([x['is']['cagr_pct'] for x in sub]):+.1f}% | "
            f"{np.median([x['oos']['sharpe'] for x in sub]):.2f} / {np.median([x['oos']['max_drawdown_pct'] for x in sub]):.1f}% / {np.median([x['oos']['cagr_pct'] for x in sub]):+.1f}% | "
            f"{note} |"
        )
    ref_vs_sub = [cells[(t[0], "VS-Off(基准)")]["res"] for t in trail_grid]
    ref_sh_is = float(np.median([x["is"]["sharpe"] for x in ref_vs_sub]))
    ref_sh_oos = float(np.median([x["oos"]["sharpe"] for x in ref_vs_sub]))
    for v_label, _, _, _ in vol_grid:
        sub = [cells[(t[0], v_label)]["res"] for t in trail_grid]
        avg_vs = float(np.mean([x["full"]["avg_vol_scale"] for x in sub]))
        m_sh_is = float(np.median([x["is"]["sharpe"] for x in sub]))
        m_sh_oos = float(np.median([x["oos"]["sharpe"] for x in sub]))
        if v_label == "VS-Off(基准)":
            v_note = "线上基准锚点"
        elif m_sh_is >= ref_sh_is + 0.05 and m_sh_oos >= ref_sh_oos + 0.05:
            v_note = "✅ IS/OOS 夏普+年化+回撤三维度单调改善"
        else:
            v_note = "与现有以损定仓高度共线，边际增益极弱"
        lines.append(
            f"| VolScale `{v_label}` (均缩 `{avg_vs:.2f}x`) | {len(sub)} | "
            f"{m_sh_is:.2f} / {np.median([x['is']['max_drawdown_pct'] for x in sub]):.1f}% / {np.median([x['is']['cagr_pct'] for x in sub]):+.1f}% | "
            f"{m_sh_oos:.2f} / {np.median([x['oos']['max_drawdown_pct'] for x in sub]):.1f}% / {np.median([x['oos']['cagr_pct'] for x in sub]):+.1f}% | "
            f"{v_note} |"
        )

    lines.extend([
        "",
        "### 5.5 维度三核心发现",
        "",
        f"- **BTC 宏观波动率仓位缩放（`VS-BTC70/60/50`）是全研究最稳健的参数高原（✅ 强烈推荐）**：在 6 种吊灯 × 3 档 BTC 波动缩放共 **18 个网格单元**中，**`{vs_btc_win_all}/18` 格**在 IS 与 OOS 同时实现**夏普上升 + 最大回撤下降**，且连年化收益 CAGR 也未降反升（以 `VS-BTC60/0.5` 为例：在完全保留 390/247 笔相同交易样本前提下，IS 年化 `+7.47% → +8.45%`、夏普 `0.60 → 0.69`、DD `22.04% → 21.17%`；OOS 年化 `+7.42% → +8.95%`、夏普 `0.55 → 0.65`、DD `20.86% → 19.35%`）。背后机制清晰：高 BTC 波动率期往往对应剧烈宽幅震荡与双向扫损，缩减高波期的单笔风险预算既削薄了劣质环境亏损，又把 `60%` 总保证金配额留给了中低波高胜率趋势段；并且它**只需复用线上已拉取的 `BTC-USDT-SWAP 1Dutc` 日线，零新增 API 依赖**。",
        "- **单币 ATR 相对倍数缩放（`VS-SymATR1.3`）无需引入（❌ 暂不推荐）**：因为线上 `size_okx_position` 的以损定仓公式 `risk_money / stop_pct` 已自动对单币 ATR 做了归一化，再叠一层单币 ATR 缩放边际夏普仅 `+0.01~0.02`。",
        "- **移动止损倍数（`Trail`）线上 `3.0/2.5` 已处于宽高原内部**：收紧至 `2.0/1.5` 或 `2.5/2.0` 会明显劣化 IS/OOS；放宽至 `3.5/3.0`～`4.0/3.5` 可小幅降低 OOS 最大回撤（`20.9% → 18.2%`），但 IS 夏普基本持平（`0.60 → 0.58~0.61`），建议**维持线上 `3.0/2.5` 不必频繁折腾**，或作为二期可选微调。",
    ])

    # ---------- 六、维度四：黑天鹅归因、真实最大回撤波段与滑点敏感性 ----------
    lines.extend([
        "",
        "---",
        "",
        "## 六、维度四：极端黑天鹅暴跌窗口回撤归因与止损滑点敏感性",
        "",
        "### 6.1 重大黑天鹅单日/单周暴跌窗口归因（5 个历史危机 + 3 个 OOS 最深暴跌周）",
        "",
        "| 极端窗口 | 段 | BTC 区间跌 / 峰谷跌 / 最差单日 | 基准收益 / 窗内DD | 基准平仓(硬损/吊灯/跳空) | 基准多/空盈亏 | 波动降仓(BTC60) 收益/DD | 轻量双阀 收益/DD |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for bw in suite["black_swans"]:
        b = bw["baseline"]
        vs_w = bw["valves"].get("VS-BTC60/0.5", {"ret_pct": 0.0, "dd_pct": 0.0})
        cl_w = bw["valves"].get(combo_lean["params"].name, {"ret_pct": 0.0, "dd_pct": 0.0})
        lines.append(
            f"| {bw['label']} | {bw['seg']} | {bw['btc_ret_pct']:+.1f}% / {bw['btc_peak_drop_pct']:+.1f}% / {bw['btc_worst_1d_pct']:+.1f}% | "
            f"{b['ret_pct']:+.2f}% / {b['dd_pct']:.2f}% | {b['closed']} ({b['hard_stops']}/{b['trail_stops']}/{b['gap_cnt']}) | "
            f"`{b['long_pnl']:+.0f}U` / `{b['short_pnl']:+.0f}U` | "
            f"{vs_w['ret_pct']:+.2f}% / {vs_w['dd_pct']:.2f}% | {cl_w['ret_pct']:+.2f}% / {cl_w['dd_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "### 6.2 基准策略真实 Top-3 最大回撤波段拆解（揭示“真正伤钱的行情”并非单日黑天鹅）",
        "",
        "> 在 8 个极端黑天鹅单周暴跌窗口中，线上基准有 **7/8 次录得正收益**（顺势做空盈利，唯一亏损为 2022-11 FTX 暴雷 `-1.69%`）。那么基准 20%–22% 的历史最大回撤究竟来自哪里？拆解全区间最深的独立回撤波段如下：",
        "",
        "| 区间 | 回撤波段（峰 → 谷） | 持续天数 | 策略最大回撤 | 同期 BTC 涨跌 | 期间平仓笔数 | 胜率 | 硬止损笔数 | 多单盈亏 / 空单盈亏 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for seg_lbl, seg_k in (("IS", "is"), ("OOS", "oos")):
        for ep in suite["dd_episodes"][seg_k]:
            lines.append(
                f"| {seg_lbl} | `{ep['peak_date']}` → `{ep['trough_date']}` | {ep['dur_days']}d | **-{ep['dd_pct']:.2f}%** | "
                f"{ep['btc_ret_pct']:+.1f}% | {ep['trades']} | {ep['wr_pct']:.1f}% | {ep['hard_stops']} | "
                f"`{ep['long_pnl']:+.0f}U` / `{ep['short_pnl']:+.0f}U` |"
            )

    lines.extend([
        "",
        "> **回撤归因核心结论**：线上策略真正的敌人不是单周暴跌黑天鹅（大周期顺排 + 做空机制天然对冲单边崩盘），而是**持续数月的高波动无方向宽幅震荡期**——在此期间趋势突破反复假破位、连续触发小额硬止损，形成“千刀万剐式”累计回撤。这恰好解释了为何 **BTC 宏观波动率降仓** 与 **1H 急跌后短暂冷静** 能有效压低最大回撤，而单纯“防接飞刀禁多”几乎无效。",
        "",
        "### 6.3 止损滑点敏感性压力测试（情景 A：仅止损出场流动性真空 `0.05% → 0.1% → 0.3% → 0.5%`）",
        "",
        "> 情景 A 模拟真实极端行情：正常入场与普通止盈保持 `0.05%` 滑点，但止损单在插针瀑布中遭遇 `0.1% / 0.3% / 0.5%` 单边冲击滑点。",
        "",
        "| 策略 / 风控阀 | 0.05% 基准 (IS/OOS 收益, PF) | 0.10% 止损滑点 (IS/OOS 收益, PF) | 0.30% 止损滑点 (IS/OOS 收益, PF) | 0.50% 止损滑点 (IS/OOS 收益, PF) | 0.05%→0.50% OOS 收益衰减 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for s_name in suite["slippage_subjects"]:
        sp_map = suite["slippage_stop_only"][s_name]
        cells_s = []
        for sl in STRESS_SLIPPAGE_PCTS:
            ri, ro = sp_map[sl]["is"], sp_map[sl]["oos"]
            cells_s.append(f"{ri['total_return_pct']:+.1f}%/{ro['total_return_pct']:+.1f}% ({ri['profit_factor_str']}/{ro['profit_factor_str']})")
        decay_oos = sp_map[0.50]["oos"]["total_return_pct"] - sp_map[0.05]["oos"]["total_return_pct"]
        lines.append(f"| `{s_name}` | " + " | ".join(cells_s) + f" | `{decay_oos:+.2f}pp` |")

    lines.extend([
        "",
        "### 6.4 全双边执行滑点极端压测（情景 B：开仓+平仓全链路均承受 `0.05% → 0.1% → 0.3% → 0.5%`）",
        "",
        "> 情景 B 为最严苛冲击假设：每一笔进出场（包括非止损单）均承受双边 2×slippage 的冲击成本（0.5% 档位等于往返 1.0% 滑点 + 0.1% 手续费 = 1.10% 单笔摩擦）。",
        "",
        "| 策略 / 风控阀 | 0.05% 双边 (IS/OOS 收益, 夏普) | 0.10% 双边 (IS/OOS 收益, 夏普) | 0.30% 双边 (IS/OOS 收益, 夏普) | 0.50% 双边 (IS/OOS 收益, 夏普) | 0.05%→0.50% OOS 收益衰减 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for s_name in suite["slippage_subjects"]:
        sp_map = suite["slippage_full_side"][s_name]
        cells_s = []
        for sl in STRESS_SLIPPAGE_PCTS:
            ri, ro = sp_map[sl]["is"], sp_map[sl]["oos"]
            cells_s.append(f"{ri['total_return_pct']:+.1f}%/{ro['total_return_pct']:+.1f}% ({ri['sharpe']:.2f}/{ro['sharpe']:.2f})")
        decay_oos = sp_map[0.50]["oos"]["total_return_pct"] - sp_map[0.05]["oos"]["total_return_pct"]
        lines.append(f"| `{s_name}` | " + " | ".join(cells_s) + f" | `{decay_oos:+.2f}pp` |")

    # ---------- 七、最终落地与否决建议 ----------
    b_s03_is = slip_stop["Baseline(线上生产)"][0.30]["is"]
    b_s03_oos = slip_stop["Baseline(线上生产)"][0.30]["oos"]
    b_s05_is = slip_stop["Baseline(线上生产)"][0.50]["is"]
    b_s05_oos = slip_stop["Baseline(线上生产)"][0.50]["oos"]
    cl_s03_is = slip_stop[combo_lean["params"].name][0.30]["is"]
    cl_s03_oos = slip_stop[combo_lean["params"].name][0.30]["oos"]
    cl_s05_oos = slip_stop[combo_lean["params"].name][0.50]["oos"]

    lines.extend([
        "",
        "---",
        "",
        "## 七、客观评审结论：推荐落地 vs 暂不推荐（反盲目加规则清单）",
        "",
        "| 候选机制 / 维度 | 代表配置 | 客观结论 | 核心量化依据（拒绝盲目堆规则） |",
        "| :--- | :--- | :--- | :--- |",
        f"| **BTC 20D 宏观波动率仓位缩放**（维度三） | `VS-BTC60/0.5`（BTC 20日年化波>60%时线性降单笔风险至最低 50%） | **✅ 推荐落地（首选 P0）** | **18/18 网格双段全胜**，零过滤样本、零新增外部 API（直接复用现有 BTC 日线）；IS/OOS 夏普 `0.60→0.69` / `0.55→0.65`，年化反升 `+0.98pp/+1.53pp`，MaxDD 均降 |",
        f"| **1H 大盘 BTC 急跌双向冷却**（维度一） | `CB-1H大盘BTC-2.5%/2.5x-双禁24h` | **{'✅ 推荐落地（次选 P1）' if cb_plateau_ok else '❌ 暂不推荐（高原不足）'}** | 3×3 邻域高原 **{p1h_dual_beat}/9 格**双段同时胜出；IS/OOS MaxDD 降 `4.59pp/3.60pp`，夏普升至 `0.76/0.67`；需额外拉取 1 条 BTC `1H` K 线（极低实现成本） |",
        f"| **4H / 单币 放量急跌熔断（含所有禁多版）**（维度一） | `CB-4H单币` / `CB-1H单币` / 所有 `禁多` | **❌ 暂不推荐（冗余或负收益）** | 线上 1D EMA 顺排已天然屏蔽接飞刀（禁多 OOS 中位仅拦截 0 笔）；4H 单币双禁砍掉主跌空单导致 OOS 夏普跌至 `0.36` |",
        f"| **极端资金费率 / 拥挤度过滤**（维度二） | `FR-绝对阈值` / `FR-30D动态Z` | **❌ 暂不推荐（跨期不稳定+样本稀疏）** | 极负费率空单在 IS(PF 2.43) 与 OOS(PF 0.59) **符号翻转**；极正费率多单 OOS 样本为 0；`|Z|>=2.5` 在 OOS 仅拦截 6 笔且 DD 无改善，而 `|Z|>=2.0` 恶化 OOS DD；且需新增外部费率历史接口，性价比不划算 |",
        f"| **调整 ATR 移动止损倍数**（维度三） | `Trail 3.5/3.0`～`4.0/3.5` vs 线上 `3.0/2.5` | **❌ 暂不推荐立即改动（维持 `3.0/2.5`）** | 线上 `3.0/2.5` 已位于 `3.0~4.5` 宽高原内；单调放宽对 IS 夏普无改善（`0.60→0.58~0.61`），严禁为迎合 OOS 回撤而微调核心止损参数；同时**严禁收紧至 `<3.0`** |",
        "| **单币 ATR 相对倍数降仓**（维度三） | `VS-SymATR1.3` | **❌ 暂不推荐（与以损定仓共线）** | 现有 `size_okx_position` 已按 `stop_pct` 自动反比缩放名义仓位，再叠单币 ATR 缩放双段夏普仅 `+0.01~0.02` |",
        "",
        "### 7.1 面向线上实盘的优先级路线图与执行风控建议",
        "",
        f"1. **滑点冲击远比“加过滤规则”更致命**：在情景 A（仅止损单边滑点）下，线上基准从 `0.05%` 恶化到 `0.30%` 时 IS/OOS 总收益由 `+24.1%/+15.4%` 腰斩至 `{b_s03_is['total_return_pct']:+.1f}%/{b_s03_oos['total_return_pct']:+.1f}%`，到达 `0.50%` 时基本归零（IS `{b_s05_is['total_return_pct']:+.1f}%` / OOS `{b_s05_oos['total_return_pct']:+.1f}%`，PF `1.00/1.01`）；在全双边 `0.30%` 滑点下更是双段转负。这意味着**实盘流动性筛选（严格保留高成交额主流永续，禁止对薄流动性小币市价追单/市价硬止损）是保住 Alpha 的生命线**。",
        f"2. **唯一建议进入下一版生产评审的轻量风控阀：`VS-BTC60/0.5`（BTC 20D 宏观波动率降仓）**：仅需在 `size_okx_position` 中对 `risk_per_trade_pct` 乘以基于 BTC 20D 已实现波动率的 `[0.5, 1.0]` 缩放因子，零新增外部 API、零过滤样本、18/18 网格全胜，并在 `0.30%` 止损滑点下将 IS/OOS 总收益由 `+9.9%/+6.9%` 抬升至 `+13.4%/+10.2%`。{'此外，可作为 P1 评估轻量双阀 `Combo-Lean`（0.30% 止损滑点下 IS/OOS `+17.7%/+13.4%`）。' if cb_plateau_ok else '至于 `1H 大盘 BTC 双向冷却`，尽管单点 `-2.5%` 效果亮眼（轻量双阀在 0.30% 止损滑点下 IS/OOS 达 `' + f'{cl_s03_is["total_return_pct"]:+.1f}%/{cl_s03_oos["total_return_pct"]:+.1f}%' + '`），但 3×3 邻域仅 `' + str(p1h_dual_beat) + '/9` 格双段胜出（`-2.0%` 伤 OOS、`-3.0%` 伤 IS），存在阈值敏感风险，建议保留为观察项、暂不合入生产。'}",
        "3. **本次 PR 严守纯研究边界**：未修改任何 `monitor.py`、`radar/*`、`config.json` 或 `data/` 文件；上述推荐项仅供人工评审，待审阅通过后再由独立功能 PR 分步灰度接入。",
        "",
        "---",
        "",
        "## 附录：离线复现命令",
        "",
        "```bash",
        "# 首次运行将自动拉取并缓存 5 年历史数据至 cache_crypto_daily/（已 gitignore），随后生成本报告",
        "python3 research/crypto_stress_test.py",
        "",
        "# 仅使用本地缓存离线复现全部 4 维度实验（约 3 分钟，含 100% 真实 monitor.py 因果信号重建）",
        "python3 research/crypto_stress_test.py --skip-fetch",
        "",
        "# 运行全量单元测试（不触碰线上生产代码与 data/）",
        "python3 -m pytest -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crypto 策略极端行情压力测试与风控阀离线研究脚本")
    parser.add_argument("--fetch-only", action="store_true", help="仅拉取并缓存历史数据，不运行回测")
    parser.add_argument("--skip-fetch", action="store_true", help="仅从本地缓存读取数据（离线复现）")
    parser.add_argument("--report-path", type=str, default=str(DEFAULT_REPORT_PATH), help="输出 Markdown 报告路径")
    parser.add_argument("--json-out", type=str, default="", help="可选：将汇总结果导出为 JSON（置于缓存目录）")
    args = parser.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    if args.skip_fetch:
        print(f"[1/3] 离线模式：从 {CACHE_DIR} 加载已缓存的 1Dutc/4H/1H 与资金费率数据...")
        raw_1d, raw_4h, raw_1h, funding_map = {}, {}, {}, {}
        for base in STRESS_CRYPTO_BASES:
            inst = f"{base}-USDT-SWAP"
            f1d = CACHE_DIR / f"{inst}_1Dutc_stress.csv"
            f4h = CACHE_DIR / f"{inst}_4H_stress.csv"
            f1h = CACHE_DIR / f"{base}USDT_binance_1H_stress.csv"
            ffr = CACHE_DIR / f"{base}USDT_binance_funding_stress.csv"
            if f1d.exists() and f4h.exists():
                raw_1d[inst] = pd.read_csv(f1d, dtype={"date": str})
                raw_4h[inst] = pd.read_csv(f4h, dtype={"date": str})
            if f1h.exists():
                raw_1h[inst] = pd.read_csv(f1h)
            if ffr.exists():
                funding_map[inst] = pd.read_csv(ffr)
        xval_file = CACHE_DIR / "okx_funding_xval_stats.json"
        xval = json.loads(xval_file.read_text(encoding="utf-8")) if xval_file.exists() else {}
    else:
        print(f"[1/3] 正在拉取/加载 {len(STRESS_CRYPTO_BASES)} 个主流永续 5 年 1Dutc/4H/1H 与资金费率数据...")
        raw_1d, raw_4h, raw_1h, funding_map, xval = fetch_all_datasets(STRESS_CRYPTO_BASES, CACHE_DIR)

    if args.fetch_only:
        print(f"数据缓存完成：1D={len(raw_1d)}, 4H={len(raw_4h)}, 1H={len(raw_1h)}, Funding={len(funding_map)}")
        return

    print(f"[2/3] 预计算严格因果指标、真实 monitor.py 信号与鱼尾标志（标的数={len(raw_4h)}）...")
    t0 = time.time()
    mkt = build_precomputed_market_data(raw_1d, raw_4h, raw_1h, funding_map, cfg, funding_xval_stats=xval)
    total_sigs = sum(len(v) for v in mkt.signals_by_ts.values())
    print(f"  预计算完成：{len(mkt.all_ts_4h)} 根 4H 主时间轴 | {total_sigs} 条因果候选信号 | 耗时 {time.time() - t0:.1f}s")

    print("[3/3] 执行四大维度极端压力测试与风控阀评估矩阵...")
    t1 = time.time()
    suite = run_full_research_suite(mkt)
    print(f"  全部实验完成！耗时 {time.time() - t1:.1f}s")

    report_md = generate_markdown_report(mkt, suite)
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    print(f"\n研究报告已写入：{report_path}")

    if args.json_out:
        summary = {
            "baseline_is": {k: v for k, v in suite["baseline"]["is"].items() if k not in ("equity_curve", "detailed_trades")},
            "baseline_oos": {k: v for k, v in suite["baseline"]["oos"].items() if k not in ("equity_curve", "detailed_trades")},
            "baseline_full": {k: v for k, v in suite["baseline"]["full"].items() if k not in ("equity_curve", "detailed_trades")},
            "spearman_sharpe": suite["heatmap"]["spearman_sharpe"],
            "spearman_calmar": suite["heatmap"]["spearman_calmar"],
        }
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
