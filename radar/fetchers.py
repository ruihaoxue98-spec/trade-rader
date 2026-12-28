"""OKX、Yahoo Finance、腾讯/新浪/东方财富行情拉取与标的发现模块。"""

import math
import os
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

from radar._compat import resolve
from radar.config_time import BJ_TZ, OKX_DOMAINS, _safe_float, count_trading_days, now_bj, run_with_timeout
from radar.indicators import is_htf_above_ema, split_confirmed_and_live

A_SHARE_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}


# ==================== 大盘共振过滤 ====================
def get_macro_bull_flags(cfg: Dict[str, Any], us_targets: Optional[List[Tuple[str, str]]] = None) -> Tuple[bool, bool]:
    """返回 (spy_block_short, btc_block_short)；大盘大周期仍在 EMA20 上方或数据不可用时均暂停逆势做空（Fail-Safe）。"""
    if not cfg["strategy"].get("enable_macro_short_filter", True):
        return False, False
    _extract_okx_base = resolve("extract_okx_base", extract_okx_base)
    _fetch_okx_candles = resolve("fetch_okx_candles", fetch_okx_candles)
    _is_htf_above_ema = resolve("is_htf_above_ema", is_htf_above_ema)

    spy_inst = "SPY-USDT-SWAP"
    if us_targets:
        for inst_id, _ in us_targets:
            if _extract_okx_base(inst_id) == "SPY":
                spy_inst = inst_id
                break
    crypto_htf_bar = str(cfg["strategy"].get("crypto_htf_bar", "1Dutc"))
    spy_4h = _fetch_okx_candles(spy_inst, bar="4H", limit=60)
    btc_htf = _fetch_okx_candles("BTC-USDT-SWAP", bar=crypto_htf_bar, limit=100)
    spy_above = _is_htf_above_ema(spy_4h, cfg)
    btc_above = _is_htf_above_ema(btc_htf, cfg)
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
    _requests = resolve("requests", requests)
    _domains = resolve("OKX_DOMAINS", OKX_DOMAINS)
    for domain in _domains:
        try:
            r = _requests.get(f"{domain}{path}", params=params, timeout=10)
            if r.status_code == 200:
                j = r.json()
                if isinstance(j, dict) and j.get("code") == "0":
                    data = j.get("data", [])
                    return data if isinstance(data, list) else []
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
    req_limit = max(int(limit), 100) if str(bar).strip() in ("1D", "1Dutc") else max(int(limit), 1)
    min_bars = 30 if req_limit >= 30 else 1
    data = resolve("okx_get", okx_get)("/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": str(req_limit)})
    if not data or len(data) < min_bars:
        return None
    rows = []
    for item in reversed(data):
        if not isinstance(item, (list, tuple)) or len(item) < 6:
            continue
        try:
            ts_val = int(item[0])
            o_val = float(item[1])
            h_val = float(item[2])
            l_val = float(item[3])
            c_val = float(item[4])
            v_val = float(item[5])
            conf_val = int(item[8]) if len(item) > 8 and item[8] not in (None, "") else 1
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(x) and x > 0 for x in (o_val, h_val, l_val, c_val)):
            continue
        if not math.isfinite(v_val) or v_val < 0:
            v_val = 0.0
        rows.append(
            {
                "ts": ts_val,
                "open": o_val,
                "high": h_val,
                "low": l_val,
                "close": c_val,
                "volume": v_val,
                "confirm": conf_val,
            }
        )
    if len(rows) < min_bars:
        return None
    df = pd.DataFrame(rows)
    # 行情新鲜度校验：按周期动态放宽上限（1H->3h, 2H->6h, 4H->12h, 1D/1Dutc->48h）
    max_age_ms = resolve("_okx_bar_max_age_ms", _okx_bar_max_age_ms)(bar)
    now_ms = int(resolve("time", time).time() * 1000)
    if now_ms - int(df["ts"].iloc[-1]) > max_age_ms:
        print(f"[OKX Stale Skip] {inst_id} ({bar}) 最新 K 线已过期，跳过")
        return None
    return df


def discover_okx_targets(cfg: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    tickers = resolve("okx_get", okx_get)("/api/v5/market/tickers", {"instType": "SWAP"})
    if not tickers:
        print("[OKX] 无法拉取全市场 SWAP tickers")
        return [], []

    _extract_okx_base = resolve("extract_okx_base", extract_okx_base)
    core_us = set(cfg["core_watchlist"]["okx_us_stock"])
    us_prefixes = (
        (set(cfg["hot_scan"]["okx_us_stock_known_prefixes"]) | core_us)
        if cfg["hot_scan"].get("okx_us_stock_full_scan", True)
        else core_us
    )
    default_non_crypto_exclude = {
        "SOXS", "SOXL", "SQQQ", "TQQQ", "UVXY", "VIX", "SPXS", "SPXL",
        "TSLL", "TSLQ", "NVDL", "NVDS", "CONL", "MSTU", "MSTX", "MSTZ",
        "ANTHROPIC", "OPENAI", "SPACEX", "STRIPE", "BYTEDANCE",
        "XAU", "XAG", "WTI", "BRENT", "US500", "US100", "DXY",
    }
    cfg_exclude = cfg["hot_scan"].get("okx_crypto_exclude_prefixes", []) or []
    non_crypto_exclude = default_non_crypto_exclude | {
        str(prefix).strip().upper() for prefix in cfg_exclude if str(prefix).strip()
    }
    core_crypto = set(cfg["core_watchlist"]["okx_crypto"])
    us_list: List[Tuple[str, str]] = []
    crypto_pool = []

    for t in tickers:
        if not isinstance(t, dict):
            continue
        inst_id = str(t.get("instId") or "")
        if not (inst_id.endswith("-USDT-SWAP") or "XPERP" in inst_id or "PERP" in inst_id):
            continue
        base = _extract_okx_base(inst_id)
        last = _safe_float(t.get("last"), 0.0)
        open24 = _safe_float(t.get("open24h"), 0.0) or last or 1.0
        vol_quote = _safe_float(t.get("volCcy24h"), 0.0) * last
        chg_pct = (last - open24) / open24 * 100.0 if open24 > 0 else 0.0

        if base in us_prefixes:
            tag = "核心美股" if base in core_us else "OKX美股全扫"
            us_list.append((inst_id, tag))
        elif inst_id.endswith("-USDT-SWAP") and base not in non_crypto_exclude:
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
    _requests = resolve("requests", requests)
    # 1) 前复权日线（字段顺序：[日期, 开盘, 收盘, 最高, 最低, 成交量]）
    d_rows = []
    for host in ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn"):
        try:
            d_url = f"{host}/appstock/app/fqkline/get?param={sym},day,,,140,qfq"
            r_d = _requests.get(d_url, headers=A_SHARE_HTTP_HEADERS, timeout=12)
            r_d.raise_for_status()
            j_d = r_d.json()
            data_d = j_d.get("data") if isinstance(j_d, dict) else None
            node_d = data_d.get(sym) if isinstance(data_d, dict) else None
            if isinstance(node_d, dict):
                d_rows = node_d.get("qfqday") or node_d.get("day") or []
            if isinstance(d_rows, list) and len(d_rows) >= 35:
                break
        except Exception:
            continue
    if not isinstance(d_rows, list) or len(d_rows) < 35:
        return None, None

    daily_parsed = []
    for row in d_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        try:
            o_val, c_val, h_val, l_val, v_val = (
                float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
            )
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(x) and x > 0 for x in (o_val, c_val, h_val, l_val)):
            continue
        if not math.isfinite(v_val) or v_val < 0:
            v_val = 0.0
        daily_parsed.append(
            {"ts": str(row[0])[:10], "open": o_val, "close": c_val, "high": h_val, "low": l_val, "volume": v_val}
        )
    if len(daily_parsed) < 35:
        return None, None
    df_daily = pd.DataFrame(daily_parsed).dropna().reset_index(drop=True)

    # 2) 60 分钟 K 线（字段顺序：[YYYYMMDDHHMM, 开盘, 收盘, 最高, 最低, 成交量]）
    m_rows = []
    for host in ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn"):
        try:
            m_url = f"{host}/appstock/app/kline/mkline?param={sym},m60,,120"
            r_m = _requests.get(m_url, headers=A_SHARE_HTTP_HEADERS, timeout=12)
            r_m.raise_for_status()
            j_m = r_m.json()
            data_m = j_m.get("data") if isinstance(j_m, dict) else None
            node_m = data_m.get(sym) if isinstance(data_m, dict) else None
            if isinstance(node_m, dict):
                m_rows = node_m.get("m60") or []
            if isinstance(m_rows, list) and len(m_rows) >= 35:
                break
        except Exception:
            continue

    if not isinstance(m_rows, list) or len(m_rows) < 35:
        return None, None

    m_parsed = []
    for row in m_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        try:
            o_val, c_val, h_val, l_val, v_val = (
                float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
            )
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(x) and x > 0 for x in (o_val, c_val, h_val, l_val)):
            continue
        if not math.isfinite(v_val) or v_val < 0:
            v_val = 0.0
        m_parsed.append(
            {"ts_str": str(row[0]), "open": o_val, "close": c_val, "high": h_val, "low": l_val, "volume": v_val}
        )
    if len(m_parsed) < 35:
        return None, None
    raw_m = pd.DataFrame(m_parsed)
    raw_m["ts"] = _parse_a_share_ts_ms(raw_m["ts_str"])
    df_60m = raw_m[["ts", "ts_str", "open", "high", "low", "close", "volume"]].tail(120).dropna().reset_index(drop=True)
    if len(df_daily) < 35 or len(df_60m) < 35:
        return None, None
    return df_daily, df_60m


def _fetch_a_share_sina(code: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """备用数据源 #1：新浪财经公开 JSON K 线接口（日线 scale=240 + 60m scale=60）。"""
    sym = a_share_prefix(code)
    _requests = resolve("requests", requests)
    base_url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    r_d = _requests.get(base_url, params={"symbol": sym, "scale": "240", "ma": "no", "datalen": "140"}, headers=A_SHARE_HTTP_HEADERS, timeout=12)
    r_d.raise_for_status()
    d_json = r_d.json()
    if not isinstance(d_json, list) or len(d_json) < 35:
        return None, None

    r_m = _requests.get(base_url, params={"symbol": sym, "scale": "60", "ma": "no", "datalen": "120"}, headers=A_SHARE_HTTP_HEADERS, timeout=12)
    r_m.raise_for_status()
    m_json = r_m.json()
    if not isinstance(m_json, list) or len(m_json) < 35:
        return None, None

    daily_parsed = []
    for item in d_json:
        if not isinstance(item, dict):
            continue
        try:
            o_val, h_val, l_val, c_val, v_val = (
                float(item["open"]), float(item["high"]), float(item["low"]),
                float(item["close"]), float(item["volume"]),
            )
            day_str = str(item["day"])[:10]
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(x) and x > 0 for x in (o_val, h_val, l_val, c_val)):
            continue
        if not math.isfinite(v_val) or v_val < 0:
            v_val = 0.0
        daily_parsed.append(
            {"ts": day_str, "open": o_val, "high": h_val, "low": l_val, "close": c_val, "volume": v_val}
        )
    if len(daily_parsed) < 35:
        return None, None
    df_daily = pd.DataFrame(daily_parsed).dropna().reset_index(drop=True)

    m_parsed = []
    for item in m_json:
        if not isinstance(item, dict):
            continue
        try:
            o_val, h_val, l_val, c_val, v_val = (
                float(item["open"]), float(item["high"]), float(item["low"]),
                float(item["close"]), float(item["volume"]),
            )
            day_str = str(item["day"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(x) and x > 0 for x in (o_val, h_val, l_val, c_val)):
            continue
        if not math.isfinite(v_val) or v_val < 0:
            v_val = 0.0
        m_parsed.append(
            {"ts_str": day_str, "open": o_val, "high": h_val, "low": l_val, "close": c_val, "volume": v_val}
        )
    if len(m_parsed) < 35:
        return None, None
    raw_m = pd.DataFrame(m_parsed)
    raw_m["ts"] = _parse_a_share_ts_ms(raw_m["ts_str"])
    df_60m = raw_m[["ts", "ts_str", "open", "high", "low", "close", "volume"]].tail(120).dropna().reset_index(drop=True)
    if len(df_daily) < 35 or len(df_60m) < 35:
        return None, None
    return df_daily, df_60m


def _fetch_a_share_eastmoney(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """备用数据源 #2：东方财富（兼容 akshare >= 1.20.46 的 stock_zh_a_hist_em 更名）。"""
    import akshare as ak
    _now_bj = resolve("now_bj", now_bj)
    _run_with_timeout = resolve("run_with_timeout", run_with_timeout)
    start_date = (_now_bj() - timedelta(days=140)).strftime("%Y%m%d")
    end_date = _now_bj().strftime("%Y%m%d")

    if asset_type == "etf":
        d_raw = _run_with_timeout(ak.fund_etf_hist_em, symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq", timeout=15)
        m_raw = _run_with_timeout(ak.fund_etf_hist_min_em, symbol=code, period="60", adjust="qfq", timeout=15)
    else:
        hist_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist")
        d_raw = _run_with_timeout(hist_fn, symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq", timeout=15)
        m_raw = _run_with_timeout(ak.stock_zh_a_hist_min_em, symbol=code, period="60", adjust="qfq", timeout=15)

    if d_raw is None or len(d_raw) < 35 or m_raw is None or len(m_raw) < 35:
        return None, None

    df_daily = pd.DataFrame({
        "ts": d_raw["日期"].astype(str).str[:10],
        "open": pd.to_numeric(d_raw["开盘"], errors="coerce"),
        "high": pd.to_numeric(d_raw["最高"], errors="coerce"),
        "low": pd.to_numeric(d_raw["最低"], errors="coerce"),
        "close": pd.to_numeric(d_raw["收盘"], errors="coerce"),
        "volume": pd.to_numeric(d_raw["成交量"], errors="coerce").fillna(0.0),
    }).dropna()
    df_daily = df_daily[
        np.isfinite(df_daily["open"]) & np.isfinite(df_daily["high"])
        & np.isfinite(df_daily["low"]) & np.isfinite(df_daily["close"])
        & (df_daily["open"] > 0) & (df_daily["high"] > 0)
        & (df_daily["low"] > 0) & (df_daily["close"] > 0)
    ].reset_index(drop=True)
    df_daily["volume"] = df_daily["volume"].where(np.isfinite(df_daily["volume"]) & (df_daily["volume"] >= 0), 0.0)

    df_60m = pd.DataFrame({
        "ts": _parse_a_share_ts_ms(m_raw["时间"]),
        "ts_str": m_raw["时间"].astype(str),
        "open": pd.to_numeric(m_raw["开盘"], errors="coerce"),
        "high": pd.to_numeric(m_raw["最高"], errors="coerce"),
        "low": pd.to_numeric(m_raw["最低"], errors="coerce"),
        "close": pd.to_numeric(m_raw["收盘"], errors="coerce"),
        "volume": pd.to_numeric(m_raw["成交量"], errors="coerce").fillna(0.0),
    }).tail(120).dropna()
    df_60m = df_60m[
        np.isfinite(df_60m["open"]) & np.isfinite(df_60m["high"])
        & np.isfinite(df_60m["low"]) & np.isfinite(df_60m["close"])
        & (df_60m["open"] > 0) & (df_60m["high"] > 0)
        & (df_60m["low"] > 0) & (df_60m["close"] > 0)
    ].reset_index(drop=True)
    df_60m["volume"] = df_60m["volume"].where(np.isfinite(df_60m["volume"]) & (df_60m["volume"] >= 0), 0.0)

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


def _fetch_hs300_spot_sina(limit: int = 100) -> List[Dict[str, Any]]:
    """拉取新浪财经沪深 300 成分股实时行情（按成交额降序，海外节点稳定且含总市值与 PE）。"""
    url = (
        "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"Market_Center.getHQNodeData?page=1&num={int(limit)}&sort=amount&asc=0&node=hs300&_s_r_a=page"
    )
    resp = resolve("requests", requests).get(url, headers=A_SHARE_HTTP_HEADERS, timeout=15)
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
            hs300_rows = resolve("_fetch_hs300_spot_sina", _fetch_hs300_spot_sina)(limit=100)
            added_stocks = resolve("_filter_hot_stocks", _filter_hot_stocks)(hs300_rows, cfg, targets)
            print(f"[A股沪深300龙头扫描] 新浪财经成功，新增优质活跃个股 {added_stocks} 只")
        except Exception as exc:
            print(f"[A-Share HS300 Scan Sina Warning] {exc}")

    # 2) 主源：新浪财经全市场 ETF（GitHub Actions 海外节点稳定）；备用：东方财富
    _run_with_timeout = resolve("run_with_timeout", run_with_timeout)
    _filter_etfs = resolve("_filter_hot_etfs", _filter_hot_etfs)
    scan_ok = False
    try:
        import akshare as ak
        etf_df = _run_with_timeout(ak.fund_etf_category_sina, symbol="ETF基金", timeout=20)
        if etf_df is not None and not etf_df.empty:
            added = _filter_etfs(etf_df, cfg, targets)
            print(f"[A股热点ETF扫描] 新浪财经成功，新增热点 ETF {added} 只")
            scan_ok = True
    except Exception as exc:
        print(f"[A-Share ETF Scan Sina Warning] {exc}")

    if not scan_ok:
        try:
            import akshare as ak
            etf_df = _run_with_timeout(ak.fund_etf_spot_em, timeout=15)
            if etf_df is not None and not etf_df.empty:
                added = _filter_etfs(etf_df, cfg, targets)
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

    _tencent = resolve("_fetch_a_share_tencent", _fetch_a_share_tencent)
    _sina = resolve("_fetch_a_share_sina", _fetch_a_share_sina)
    _em = resolve("_fetch_a_share_eastmoney", _fetch_a_share_eastmoney)

    for src_name, fetcher in (
        ("腾讯", lambda: _tencent(code)),
        ("新浪", lambda: _sina(code)),
        ("东财", lambda: _em(code, asset_type)),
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

    # 停牌/过期校验：按 A 股真实交易日计数（扣除周末与法定长假），防止春节/国庆/五一首日盘中误判停牌
    latest_date = str(df_daily["ts"].iloc[-1])[:10]
    now_dt = resolve("now_bj", now_bj)()
    try:
        latest_dt = datetime.strptime(latest_date, "%Y-%m-%d").replace(tzinfo=BJ_TZ)
        gap_td = resolve("count_trading_days", count_trading_days)(latest_dt, now_dt, market="a_share")
        gap_days = (now_dt.date() - latest_dt.date()).days
    except Exception:
        gap_td = 0
        gap_days = 0
    if os.environ.get("FORCE_ASHARE", "false").lower() != "true" and gap_td > 3:
        print(
            f"[A-Share Stale/Halted Skip] {code} 最新日线为 {latest_date}"
            f"（距今 {gap_td} 个交易日 / {gap_days} 天），疑似停牌，跳过"
        )
        return None, None

    return df_daily, df_60m


# ==================== 轮动日线数据辅助 ====================
def _fetch_yahoo_daily_fallback(ticker: str, days: int = 160) -> Optional[pd.DataFrame]:
    """当 OKX 美股永续日线历史不足 65 根时，回退 Yahoo Finance 获取日线收盘序列用于动量/均线计算。"""
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        r = resolve("requests", requests).get(
            url,
            params={"range": "1y", "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12,
        )
        if r.status_code != 200:
            return None
        body = r.json()
        if not isinstance(body, dict):
            return None
        res = (body.get("chart") or {}).get("result") or []
        if not res or not isinstance(res[0], dict):
            return None
        ts_list = res[0].get("timestamp") or []
        quotes = (res[0].get("indicators") or {}).get("quote") or []
        q = quotes[0] if quotes and isinstance(quotes[0], dict) else {}
        closes = q.get("close") if isinstance(q.get("close"), list) else []
        opens = q.get("open") if isinstance(q.get("open"), list) else []
        highs = q.get("high") if isinstance(q.get("high"), list) else []
        lows = q.get("low") if isinstance(q.get("low"), list) else []
        vols = q.get("volume") if isinstance(q.get("volume"), list) else []
        rows = []
        for i, t in enumerate(ts_list):
            if t is None:
                continue
            c = closes[i] if i < len(closes) else None
            o = opens[i] if i < len(opens) else None
            h = highs[i] if i < len(highs) else None
            l = lows[i] if i < len(lows) else None
            v = vols[i] if i < len(vols) else 0.0
            if c is None or o is None or h is None or l is None:
                continue
            try:
                ts_ms = int(t) * 1000
                o_val, h_val, l_val, c_val = float(o), float(h), float(l), float(c)
                v_val = float(v) if v is not None else 0.0
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) and x > 0 for x in (o_val, h_val, l_val, c_val)):
                continue
            if not math.isfinite(v_val) or v_val < 0:
                v_val = 0.0
            rows.append({
                "ts": ts_ms,
                "open": o_val, "high": h_val, "low": l_val,
                "close": c_val, "volume": v_val, "confirm": 1,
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
    df_okx = resolve("fetch_okx_candles", fetch_okx_candles)(inst_id, bar="1Dutc", limit=100)
    live_px = None
    if df_okx is not None and len(df_okx) >= 2:
        cand_px = float(df_okx.iloc[-1]["close"])
        if math.isfinite(cand_px) and cand_px > 0:
            live_px = cand_px
        df_closed, _ = resolve("split_confirmed_and_live", split_confirmed_and_live)(df_okx)
        if len(df_closed) >= 65 and live_px is not None:
            return df_closed, live_px

    df_yf = resolve("_fetch_yahoo_daily_fallback", _fetch_yahoo_daily_fallback)(ticker)
    if df_yf is not None and len(df_yf) >= 65:
        if live_px is None:
            yf_px = float(df_yf.iloc[-1]["close"])
            if math.isfinite(yf_px) and yf_px > 0:
                live_px = yf_px
        return df_yf.iloc[:-1].reset_index(drop=True), live_px
    return None, live_px


def _fetch_a_share_daily_for_rotation(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[float]]:
    """
    获取 A 股已收盘前复权日线序列（严格剔除盘中未收盘当日 K 线防未来函数）及当前最新成交价。
    返回 (df_daily_closed, live_price)。
    """
    df_daily, df_60m = resolve("fetch_a_share_klines", fetch_a_share_klines)(code, asset_type)
    if df_daily is None or len(df_daily) < 2:
        return None, None
    d_closed, daily_live = resolve("split_confirmed_and_live", split_confirmed_and_live)(df_daily)
    live_px = float(df_60m.iloc[-1]["close"]) if (df_60m is not None and len(df_60m) > 0) else float(daily_live)
    if not (math.isfinite(live_px) and live_px > 0):
        return d_closed, None
    return d_closed, live_px
