#!/usr/bin/env python3
"""
跨市场超短线雷达 + 自动模拟盘系统（A股 / OKX美股 / OKX币圈 - 微信 PushPlus 版）
"""

import csv
import json
import math
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
DATA_DIR = BASE_DIR / "data"
PORTFOLIO_PATH = DATA_DIR / "paper_portfolio.json"
TRADES_CSV_PATH = DATA_DIR / "trades_history.csv"
WEEKLY_REPORT_PATH = DATA_DIR / "weekly_report.md"

BJ_TZ = timezone(timedelta(hours=8))
OKX_DOMAINS = ["https://www.okx.com", "https://aws.okx.com"]


def now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ==================== 微信 PushPlus 推送模块 ====================
def send_wechat_push(title: str, lines: List[str]) -> None:
    """通过 PushPlus 向微信推送 Markdown 提醒消息。"""
    token = os.environ.get("PUSHPLUS_TOKEN", "").strip()
    footer = f"\n\n> 扫描时间：{now_bj().strftime('%Y-%m-%d %H:%M:%S')} (UTC+8) ｜ 模拟盘已同步"
    md_content = "\n".join(lines) + footer

    if not token:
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
def compute_indicators(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    s = cfg["strategy"]
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=s["ema_fast"], adjust=False).mean()
    out["ema_mid"] = out["close"].ewm(span=s["ema_mid"], adjust=False).mean()
    out["vol_sma"] = out["volume"].rolling(s["vol_len"]).mean()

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

    delta = out["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / s["rsi_len"], adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / s["rsi_len"], adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    out["prev_high"] = out["high"].rolling(s["breakout_len"]).max().shift(1)
    out["prev_low"] = out["low"].rolling(s["breakout_len"]).min().shift(1)
    out["low_3"] = out["low"].rolling(3).min()
    out["high_3"] = out["high"].rolling(3).max()
    out["swing_low_5"] = out["low"].rolling(5).min()
    out["swing_high_5"] = out["high"].rolling(5).max()
    return out


def calc_support_resistance(df: pd.DataFrame, price: float, atr: float) -> Tuple[float, float]:
    window = df.tail(60)
    highs = window["high"].values
    lows = window["low"].values

    pivot_highs, pivot_lows = [], []
    for i in range(2, len(window) - 2):
        if highs[i] >= max(highs[i - 2 : i + 3]):
            pivot_highs.append(float(highs[i]))
        if lows[i] <= min(lows[i - 2 : i + 3]):
            pivot_lows.append(float(lows[i]))

    ema20 = float(window["ema_mid"].iloc[-1])
    resistances = sorted([r for r in pivot_highs if r > price * 1.003])
    supports = sorted([s for s in pivot_lows if s < price * 0.997], reverse=True)

    if resistances:
        nearest_res = resistances[0]
    else:
        max60 = float(window["high"].max())
        nearest_res = max60 if max60 > price * 1.01 else price + 3.0 * atr

    if supports:
        nearest_sup = supports[0]
    else:
        nearest_sup = ema20 if ema20 < price * 0.997 else price - 1.5 * atr

    return round(nearest_sup, 6), round(nearest_res, 6)


def check_fishtail(df: pd.DataFrame, side: str, res: float, sup: float, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    s = cfg["strategy"]
    last = df.iloc[-1]
    prev = df.iloc[-2]
    atr = float(last["atr"])
    if atr <= 0:
        return False, ""

    body = abs(float(last["close"]) - float(last["open"]))
    upper_wick = float(last["high"]) - max(float(last["open"]), float(last["close"]))
    lower_wick = min(float(last["open"]), float(last["close"])) - float(last["low"])
    vol_ratio = float(last["volume"]) / max(float(last["vol_sma"]), 1e-9)

    if side == "long":
        dist_ema = (float(last["close"]) - float(last["ema_fast"])) / atr
        overheated = float(last["rsi"]) >= s["fishtail_rsi_high"] or dist_ema >= s["fishtail_ema_atr_dist"]
        stall_wick = upper_wick >= max(body * 1.5, atr * 0.6) and vol_ratio >= 1.4
        near_res_drop = float(last["high"]) >= res * 0.99 and float(last["close"]) < float(last["open"]) and vol_ratio >= 1.3
        rsi_turn = float(prev["rsi"]) >= s["fishtail_rsi_high"] and float(last["rsi"]) < float(prev["rsi"])

        reasons = []
        if overheated:
            reasons.append(f"短线过热(RSI {last['rsi']:.1f} / 偏离EMA10 {dist_ema:.1f}ATR)")
        if stall_wick:
            reasons.append(f"高位放量长上影(量比 {vol_ratio:.1f}x)")
        if near_res_drop:
            reasons.append(f"触及压力位 {res:.4g} 放量收阴")
        if rsi_turn:
            reasons.append("RSI高位钝化拐头")
        if len(reasons) >= 2:
            return True, " + ".join(reasons)
    else:
        dist_ema = (float(last["ema_fast"]) - float(last["close"])) / atr
        overheated = float(last["rsi"]) <= s["fishtail_rsi_low"] or dist_ema >= s["fishtail_ema_atr_dist"]
        stall_wick = lower_wick >= max(body * 1.5, atr * 0.6) and vol_ratio >= 1.4
        near_sup_bounce = float(last["low"]) <= sup * 1.01 and float(last["close"]) > float(last["open"]) and vol_ratio >= 1.3
        rsi_turn = float(prev["rsi"]) <= s["fishtail_rsi_low"] and float(last["rsi"]) > float(prev["rsi"])

        reasons = []
        if overheated:
            reasons.append(f"短线超卖(RSI {last['rsi']:.1f} / 偏离EMA10 {dist_ema:.1f}ATR)")
        if stall_wick:
            reasons.append(f"低位放量长下影(量比 {vol_ratio:.1f}x)")
        if near_sup_bounce:
            reasons.append(f"触及支撑位 {sup:.4g} 放量反抽")
        if rsi_turn:
            reasons.append("RSI低位拐头")
        if len(reasons) >= 2:
            return True, " + ".join(reasons)

    return False, ""


def evaluate_entry_signal(
    df_ltf: pd.DataFrame,
    df_htf: pd.DataFrame,
    allow_short: bool,
    cfg: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if len(df_ltf) < 35 or len(df_htf) < 25:
        return None

    s = cfg["strategy"]
    ltf = compute_indicators(df_ltf, cfg)
    htf = compute_indicators(df_htf, cfg)

    h_cur, h_prev = htf.iloc[-2], htf.iloc[-3]
    htf_bull = float(h_cur["close"]) > float(h_cur["ema_mid"]) and float(h_cur["ema_mid"]) > float(h_prev["ema_mid"])
    htf_bear = float(h_cur["close"]) < float(h_cur["ema_mid"]) and float(h_cur["ema_mid"]) < float(h_prev["ema_mid"])

    cur, prev = ltf.iloc[-2], ltf.iloc[-3]
    price = float(cur["close"])
    atr = float(cur["atr"])
    vol_ratio = float(cur["volume"]) / max(float(cur["vol_sma"]), 1e-9)
    rsi = float(cur["rsi"])

    if price <= 0 or atr <= 0:
        return None

    body = abs(price - float(cur["open"]))
    upper_wick = float(cur["high"]) - max(float(cur["open"]), price)
    lower_wick = min(float(cur["open"]), price) - float(cur["low"])
    sup, res = calc_support_resistance(ltf.iloc[:-1], price, atr)

    if htf_bull:
        long_pullback = (
            float(cur["low_3"]) <= float(cur["ema_mid"]) * 1.005
            and price > float(cur["open"])
            and price > float(cur["ema_mid"])
            and price > float(prev["high"])
            and vol_ratio >= s["pullback_vol_mult"]
            and 50.0 <= rsi <= 72.0
        )
        long_breakout = (
            price > float(cur["prev_high"])
            and price > float(cur["open"])
            and upper_wick <= body * 0.5
            and vol_ratio >= s["breakout_vol_mult"]
            and 55.0 <= rsi <= 72.0
        )
        if long_breakout or long_pullback:
            raw_stop = max(float(cur["swing_low_5"]) - 0.5 * atr, price - s["hard_stop_atr_mult"] * atr)
            if raw_stop >= price * 0.996:
                raw_stop = price - 1.0 * atr
            stop_pct = (price - raw_stop) / price * 100.0
            rr = max(res - price, 0.0) / max(price - raw_stop, 1e-9)
            if rr < s["min_rr_ratio"]:
                return None

            tag = "买点B-放量突破" if long_breakout else "买点A-顺势回踩"
            reason = (
                f"大周期站稳EMA20多头；{'放量突破近20根高点' if long_breakout else '缩量回踩EMA20企稳放量'}"
                f"(量比 {vol_ratio:.1f}x，RSI {rsi:.1f})"
            )
            return {
                "side": "long", "tag": tag, "price": price, "stop_price": raw_stop,
                "stop_pct": stop_pct, "atr": atr, "support": sup, "resistance": res,
                "rr": rr, "reason": reason,
            }

    if allow_short and htf_bear:
        short_pullback = (
            float(cur["high_3"]) >= float(cur["ema_mid"]) * 0.995
            and price < float(cur["open"])
            and price < float(cur["ema_mid"])
            and price < float(prev["low"])
            and vol_ratio >= s["pullback_vol_mult"]
            and 28.0 <= rsi <= 50.0
        )
        short_breakout = (
            price < float(cur["prev_low"])
            and price < float(cur["open"])
            and lower_wick <= body * 0.5
            and vol_ratio >= s["breakout_vol_mult"]
            and 28.0 <= rsi <= 45.0
        )
        if short_breakout or short_pullback:
            raw_stop = min(float(cur["swing_high_5"]) + 0.5 * atr, price + s["hard_stop_atr_mult"] * atr)
            if raw_stop <= price * 1.004:
                raw_stop = price + 1.0 * atr
            stop_pct = (raw_stop - price) / price * 100.0
            rr = max(price - sup, 0.0) / max(raw_stop - price, 1e-9)
            if rr < s["min_rr_ratio"]:
                return None

            tag = "空点B-放量破位" if short_breakout else "空点A-反弹受阻"
            reason = (
                f"大周期位于EMA20下方空头；{'放量跌破近20根低点' if short_breakout else '反弹EMA20受阻放量'}"
                f"(量比 {vol_ratio:.1f}x，RSI {rsi:.1f})"
            )
            return {
                "side": "short", "tag": tag, "price": price, "stop_price": raw_stop,
                "stop_pct": stop_pct, "atr": atr, "support": sup, "resistance": res,
                "rr": rr, "reason": reason,
            }

    return None


# ==================== OKX 公开数据获取 ====================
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


def fetch_okx_candles(inst_id: str, bar: str = "1H", limit: int = 100) -> Optional[pd.DataFrame]:
    data = okx_get("/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": str(limit)})
    if not data or len(data) < 30:
        return None
    rows = [
        {
            "ts": int(item[0]), "open": float(item[1]), "high": float(item[2]),
            "low": float(item[3]), "close": float(item[4]), "volume": float(item[5]),
        }
        for item in reversed(data)
    ]
    return pd.DataFrame(rows)


def discover_okx_targets(cfg: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    tickers = okx_get("/api/v5/market/tickers", {"instType": "SWAP"})
    if not tickers:
        print("[OKX] 无法拉取全市场 SWAP tickers")
        return [], []

    us_prefixes = set(cfg["hot_scan"]["okx_us_stock_known_prefixes"]) | set(cfg["core_watchlist"]["okx_us_stock"])
    core_crypto = set(cfg["core_watchlist"]["okx_crypto"])
    us_list: List[Tuple[str, str]] = []
    crypto_pool = []

    for t in tickers:
        inst_id = t.get("instId", "")
        if not (inst_id.endswith("-USDT-SWAP") or "XPERP" in inst_id):
            continue
        base = inst_id.split("-")[0].upper()
        last = float(t.get("last") or 0)
        open24 = float(t.get("open24h") or last or 1)
        vol_quote = float(t.get("volCcy24h") or 0) * last
        chg_pct = (last - open24) / open24 * 100.0 if open24 > 0 else 0.0

        if base in us_prefixes:
            tag = "核心美股" if base in cfg["core_watchlist"]["okx_us_stock"] else "OKX美股全扫"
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
def is_a_share_trading_time() -> bool:
    if os.environ.get("FORCE_ASHARE", "false").lower() == "true":
        return True
    dt = now_bj()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 100 + dt.minute
    return (925 <= hm <= 1135) or (1255 <= hm <= 1515)


def discover_a_share_targets(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    targets: Dict[str, Dict[str, str]] = {}
    for item in cfg["core_watchlist"]["a_share"]:
        targets[item["code"]] = {
            "code": item["code"], "name": item["name"],
            "asset_type": item["asset_type"], "source_tag": "核心自选",
        }
    try:
        import akshare as ak
        etf_df = ak.fund_etf_spot_em()
        if etf_df is not None and not etf_df.empty:
            etf_df = etf_df.copy()
            etf_df["成交额"] = pd.to_numeric(etf_df["成交额"], errors="coerce").fillna(0)
            etf_df["涨跌幅"] = pd.to_numeric(etf_df["涨跌幅"], errors="coerce").fillna(0)
            min_turn = cfg["hot_scan"]["a_share_etf_min_turnover_cny"]
            hot = etf_df[
                (etf_df["成交额"] >= min_turn)
                & (etf_df["涨跌幅"] >= 1.2)
                & (~etf_df["名称"].str.contains("债|货币|添益|日利|银华日|国债", na=False))
            ].sort_values(by="涨跌幅", ascending=False).head(cfg["hot_scan"]["a_share_etf_top_n"])
            for _, row in hot.iterrows():
                code = str(row["代码"]).zfill(6)
                if code not in targets:
                    targets[code] = {
                        "code": code, "name": str(row["名称"]), "asset_type": "etf",
                        "source_tag": f"全市场热点ETF(今日+{row['涨跌幅']:.1f}%)",
                    }
    except Exception as exc:
        print(f"[A-Share ETF Scan Warning] {exc}")
    return list(targets.values())


def fetch_a_share_klines(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    try:
        import akshare as ak
        start_date = (now_bj() - timedelta(days=140)).strftime("%Y%m%d")
        end_date = now_bj().strftime("%Y%m%d")

        if asset_type == "etf":
            d_raw = ak.fund_etf_hist_em(symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
        else:
            d_raw = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")

        if d_raw is None or len(d_raw) < 35:
            return None, None

        df_daily = pd.DataFrame({
            "open": pd.to_numeric(d_raw["开盘"]), "high": pd.to_numeric(d_raw["最高"]),
            "low": pd.to_numeric(d_raw["最低"]), "close": pd.to_numeric(d_raw["收盘"]),
            "volume": pd.to_numeric(d_raw["成交量"]),
        }).dropna().reset_index(drop=True)

        df_60m = None
        try:
            if asset_type == "etf":
                m_raw = ak.fund_etf_hist_min_em(symbol=code, period="60", adjust="qfq")
            else:
                m_raw = ak.stock_zh_a_hist_min_em(symbol=code, period="60", adjust="qfq")
            if m_raw is not None and len(m_raw) >= 35:
                df_60m = pd.DataFrame({
                    "open": pd.to_numeric(m_raw["开盘"]), "high": pd.to_numeric(m_raw["最高"]),
                    "low": pd.to_numeric(m_raw["最低"]), "close": pd.to_numeric(m_raw["收盘"]),
                    "volume": pd.to_numeric(m_raw["成交量"]),
                }).tail(120).dropna().reset_index(drop=True)
        except Exception:
            df_60m = None

        return df_daily, (df_60m if df_60m is not None else df_daily)
    except Exception as exc:
        print(f"[A-Share Kline Warning] {code}: {exc}")
        return None, None


# ==================== 模拟盘账本与仓位计算 ====================
def init_or_load_portfolio(cfg: Dict[str, Any]) -> Dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if PORTFOLIO_PATH.exists():
        with open(PORTFOLIO_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "created_at": now_bj().isoformat(),
        "updated_at": now_bj().isoformat(),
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
    portfolio["updated_at"] = now_bj().isoformat()
    with open(PORTFOLIO_PATH, "w", encoding="utf-8") as f:
        json.dump(portfolio, f, ensure_ascii=False, indent=2)


def append_trade_history(row: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "close_time", "market", "symbol", "name", "side", "entry_tag",
        "entry_time", "entry_price", "exit_price", "leverage", "notional",
        "margin_used", "hold_hours", "exit_reason", "gross_pnl", "fee",
        "net_pnl", "return_on_margin_pct", "entry_rr",
    ]
    write_header = not TRADES_CSV_PATH.exists()
    with open(TRADES_CSV_PATH, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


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

    if required_margin > avail_margin:
        required_margin = avail_margin
        target_notional = required_margin * safe_lev

    return {
        "equity": equity, "notional": round(target_notional, 2), "margin_used": round(required_margin, 2),
        "notional_pct": round(target_notional / equity * 100.0, 1), "margin_pct": round(required_margin / equity * 100.0, 1),
        "leverage": float(safe_lev), "risk_money": round(target_notional * stop_pct / 100.0, 2),
    }


def manage_open_position(portfolio: Dict[str, Any], acc_key: str, symbol: str, df_ltf: pd.DataFrame, cfg: Dict[str, Any]) -> None:
    acc = portfolio[acc_key]
    pos = acc["positions"].get(symbol)
    if not pos or len(df_ltf) < 25:
        return

    ltf = compute_indicators(df_ltf, cfg)
    last = ltf.iloc[-1]
    price, atr = float(last["close"]), float(last["atr"])
    side, entry_price = pos["side"], float(pos["entry_price"])
    init_risk, notional, margin_used = float(pos["init_risk"]), float(pos["notional"]), float(pos["margin_used"])

    pnl_ratio = (price - entry_price) / entry_price if side == "long" else (entry_price - price) / entry_price
    pos["unrealized_pnl"] = round(notional * pnl_ratio, 2)
    pos["last_price"] = price

    entry_dt = datetime.fromisoformat(pos["entry_time"])
    hours_held = (now_bj() - entry_dt).total_seconds() / 3600.0
    is_same_day_a_share = (acc_key == "a_share") and (entry_dt.date() == now_bj().date())

    if side == "long":
        pos["extreme_price"] = max(float(pos["extreme_price"]), float(last["high"]))
        if not pos["be_moved"] and price >= entry_price + init_risk:
            pos["be_moved"] = True
            pos["trail_stop"] = max(float(pos["trail_stop"]), entry_price * 1.0015)
            send_wechat_push(
                f"【1R保本提醒】{pos['name']} ({symbol})",
                [
                    f"- **当前价**：`{price:.4g}`（浮盈 `+{pnl_ratio*100:.2f}%`）",
                    f"- **动作建议**：已达 1R 利润，请立即将止损上移至保本位 `{pos['trail_stop']:.4g}`，开启移动止盈。",
                ],
            )
        if pos["be_moved"]:
            pos["trail_stop"] = max(float(pos["trail_stop"]), float(pos["extreme_price"]) - atr * cfg["strategy"]["trail_atr_mult"])
        stop_hit = price <= float(pos["trail_stop"])
    else:
        pos["extreme_price"] = min(float(pos["extreme_price"]), float(last["low"]))
        if not pos["be_moved"] and price <= entry_price - init_risk:
            pos["be_moved"] = True
            pos["trail_stop"] = min(float(pos["trail_stop"]), entry_price * 0.9985)
            send_wechat_push(
                f"【1R保本提醒】{pos['name']} ({symbol}) 空单",
                [
                    f"- **当前价**：`{price:.4g}`（浮盈 `+{pnl_ratio*100:.2f}%`）",
                    f"- **动作建议**：已达 1R 利润，请立即将止损下移至保本位 `{pos['trail_stop']:.4g}`，开启移动止盈。",
                ],
            )
        if pos["be_moved"]:
            pos["trail_stop"] = min(float(pos["trail_stop"]), float(pos["extreme_price"]) + atr * cfg["strategy"]["trail_atr_mult"])
        stop_hit = price >= float(pos["trail_stop"])

    if is_same_day_a_share:
        return

    sup, res = calc_support_resistance(ltf, price, atr)
    fishtail_hit, fishtail_reason = check_fishtail(ltf, side, res, sup, cfg)
    fishtail_exit = fishtail_hit and pnl_ratio > 0.015

    max_hours = cfg["strategy"]["max_hold_days_a_share"] * 24 if acc_key == "a_share" else cfg["strategy"]["max_hold_hours_okx"]
    time_stop_hit = (hours_held >= max_hours) and (not pos["be_moved"])

    exit_reason = None
    if fishtail_exit:
        exit_reason = f"鱼尾止盈({fishtail_reason})"
    elif stop_hit:
        exit_reason = "吊灯移动止盈" if pos["be_moved"] else "初始硬止损"
    elif time_stop_hit:
        exit_reason = f"满{max_hours}h未脱离成本(时间止损)"

    if not exit_reason:
        return

    gross_pnl = notional * pnl_ratio
    if acc_key == "a_share":
        fee = notional * cfg["accounts"]["a_share"]["buy_fee_rate"] + (notional + gross_pnl) * cfg["accounts"]["a_share"]["sell_fee_rate"]
        unit = "元"
    else:
        fee = notional * cfg["accounts"]["okx"]["fee_rate"] * 2.0
        unit = "USDT"

    net_pnl = round(gross_pnl - fee, 2)
    ret_margin_pct = round(net_pnl / max(margin_used, 1e-9) * 100.0, 2)

    acc["cash"] = round(float(acc["cash"]) + margin_used + net_pnl, 2)
    acc["realized_pnl"] = round(float(acc["realized_pnl"]) + net_pnl, 2)
    del acc["positions"][symbol]

    append_trade_history({
        "close_time": now_bj().strftime("%Y-%m-%d %H:%M"), "market": pos["market"],
        "symbol": symbol, "name": pos["name"], "side": side, "entry_tag": pos["entry_tag"],
        "entry_time": entry_dt.strftime("%Y-%m-%d %H:%M"), "entry_price": round(entry_price, 6),
        "exit_price": round(price, 6), "leverage": pos["leverage"], "notional": notional,
        "margin_used": margin_used, "hold_hours": round(hours_held, 1), "exit_reason": exit_reason,
        "gross_pnl": round(gross_pnl, 2), "fee": round(fee, 2), "net_pnl": net_pnl,
        "return_on_margin_pct": ret_margin_pct, "entry_rr": pos.get("entry_rr", ""),
    })

    side_cn = "多单" if side == "long" else "空单"
    send_wechat_push(
        f"【卖出/平仓】{pos['name']} ({symbol}) {side_cn}",
        [
            f"- **触发原因**：{exit_reason}",
            f"- **价格变化**：入场 `{entry_price:.4g}` → 现价 `{price:.4g}`（持仓 `{hours_held:.1f}` 小时）",
            f"- **模拟盘结算**：净盈亏 **`{'+' if net_pnl >= 0 else ''}{net_pnl:.2f} {unit}`**（保证金收益率 `{ret_margin_pct:+.2f}%`，已扣税费）",
            f"- **累计已实现**：`{acc['realized_pnl']:+.2f} {unit}`｜可用资金 `{acc['cash']:.2f} {unit}`",
        ],
    )


def open_paper_position(
    portfolio: Dict[str, Any], acc_key: str, market: str, symbol: str,
    name: str, source_tag: str, sig: Dict[str, Any], cfg: Dict[str, Any],
) -> None:
    acc = portfolio[acc_key]
    if symbol in acc["positions"]:
        return

    if acc_key == "a_share":
        sizing = size_a_share_position(portfolio, sig["stop_pct"], cfg)
        unit = "元"
    else:
        sizing = size_okx_position(portfolio, market, sig["stop_pct"], cfg)
        unit = "USDT"
    if not sizing:
        return

    price, stop_price = sig["price"], sig["stop_price"]
    init_risk = abs(price - stop_price)
    be_target = price + init_risk if sig["side"] == "long" else price - init_risk

    acc["cash"] = round(float(acc["cash"]) - sizing["margin_used"], 2)
    acc["positions"][symbol] = {
        "market": market, "name": name, "side": sig["side"], "entry_tag": sig["tag"],
        "entry_time": now_bj().isoformat(), "entry_price": price, "last_price": price,
        "extreme_price": price, "init_stop": stop_price, "trail_stop": stop_price,
        "init_risk": init_risk, "be_moved": False, "notional": sizing["notional"],
        "margin_used": sizing["margin_used"], "leverage": sizing["leverage"],
        "unrealized_pnl": 0.0, "entry_rr": round(sig["rr"], 2),
    }

    side_cn = "做多" if sig["side"] == "long" else "做空"
    mkt_cn = {"a_share": "A股", "okx_us_stock": "OKX美股", "okx_crypto": "OKX币圈"}[market]
    if acc_key == "a_share":
        pos_line = f"- **建议仓位**：总资金 **`{sizing['weight_pct']}%`**（约 `{sizing['notional']:.0f} 元`，现货 T+1）"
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
            f"- **支撑与压力**：支撑 `{sig['support']:.4g}`｜压力 `{sig['resistance']:.4g}`｜盈亏比 **`{sig['rr']:.2f} : 1`**",
            pos_line,
            f"- **风控执行**：现价 `{price:.4g}`｜硬止损 **`{stop_price:.4g}`**（`-{sig['stop_pct']:.2f}%`，最大亏 `{sizing['risk_money']:.1f} {unit}`）｜1R保本位 `{be_target:.4g}`",
            f"- **模拟盘回执**：已建仓｜当前持仓 `{len(acc['positions'])}` 笔｜可用 `{acc['cash']:.1f} {unit}`",
        ],
    )


def generate_weekly_report(portfolio: Dict[str, Any]) -> None:
    if not TRADES_CSV_PATH.exists():
        send_wechat_push(
            "【策略复盘周报】暂无已平仓记录",
            [
                f"- **A股账户净值**：`{calc_account_equity(portfolio['a_share']):.2f} 元`｜持仓 `{len(portfolio['a_share']['positions'])}` 笔",
                f"- **OKX账户净值**：`{calc_account_equity(portfolio['okx']):.2f} USDT`｜持仓 `{len(portfolio['okx']['positions'])}` 笔",
            ],
        )
        return

    df = pd.read_csv(TRADES_CSV_PATH)
    if df.empty:
        return

    total = len(df)
    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] <= 0]
    win_rate = len(wins) / total * 100.0
    avg_win = wins["return_on_margin_pct"].mean() if len(wins) else 0.0
    avg_loss = abs(losses["return_on_margin_pct"].mean()) if len(losses) else 0.0
    pf = (avg_win / avg_loss) if avg_loss > 0 else 0.0

    lines = [
        f"- **总平仓**：`{total}` 笔｜总胜率 **`{win_rate:.1f}%`**｜盈亏比 **`{pf:.2f} : 1`**",
        f"- **A股净值**：`{calc_account_equity(portfolio['a_share']):.2f} 元`（已实现 `{portfolio['a_share']['realized_pnl']:+.2f} 元`）",
        f"- **OKX净值**：`{calc_account_equity(portfolio['okx']):.2f} USDT`（已实现 `{portfolio['okx']['realized_pnl']:+.2f} USDT`）",
        "\n**分市场表现**：",
    ]
    for mkt, grp in df.groupby("market"):
        lines.append(f"- `{mkt}`：{len(grp)} 笔｜胜率 `{(grp['net_pnl']>0).mean()*100:.1f}%`｜净盈亏 `{grp['net_pnl'].sum():+.2f}`")

    lines.append("\n**按买点类型**：")
    for tag, grp in df.groupby("entry_tag"):
        lines.append(f"- `{tag}`：{len(grp)} 笔｜胜率 `{(grp['net_pnl']>0).mean()*100:.1f}%`｜均收益 `{grp['return_on_margin_pct'].mean():+.2f}%`")

    lines.append("\n**按离场原因**：")
    for reason, grp in df.groupby("exit_reason"):
        lines.append(f"- `{reason}`：{len(grp)} 笔｜均收益 `{grp['return_on_margin_pct'].mean():+.2f}%`")

    WEEKLY_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    send_wechat_push("【超短策略模拟盘·复盘周报】", lines)


def main() -> None:
    cfg = load_config()
    portfolio = init_or_load_portfolio(cfg)

    if os.environ.get("TEST_PUSH", "false").lower() == "true":
        send_wechat_push(
            "【微信连通测试成功】超短交易雷达已就绪",
            [
                f"- **A股模拟本金**：`{portfolio['a_share']['initial_capital']:,.0f} 元`（最大 5 笔，T+1）",
                f"- **OKX共用本金**：`{portfolio['okx']['initial_capital']:,.0f} USDT`（美股/币圈各最大 5 笔，支持做空，≤5x）",
                "- **风控规则**：单笔最大亏损 `1.5%`（按总净值），全市场热点扫描 + 支撑压力盈亏比 + 鱼尾止盈 + 72h 时间止损。",
            ],
        )
        save_portfolio(portfolio)
        return

    print("[1/2] 正在扫描 OKX 美股全量 & 币圈 Top40...")
    us_targets, crypto_targets = discover_okx_targets(cfg)

    for sym in list(portfolio["okx"]["positions"].keys()):
        df_1h = fetch_okx_candles(sym, bar="1H", limit=100)
        if df_1h is not None:
            manage_open_position(portfolio, "okx", sym, df_1h, cfg)
        time.sleep(0.15)

    for market, target_list in [("okx_us_stock", us_targets), ("okx_crypto", crypto_targets)]:
        for inst_id, src_tag in target_list:
            if inst_id in portfolio["okx"]["positions"]:
                continue
            df_1h = fetch_okx_candles(inst_id, bar="1H", limit=100)
            df_4h = fetch_okx_candles(inst_id, bar="4H", limit=80)
            if df_1h is not None and df_4h is not None:
                sig = evaluate_entry_signal(df_1h, df_4h, cfg["accounts"]["okx"]["allow_short"], cfg)
                if sig:
                    open_paper_position(portfolio, "okx", market, inst_id, inst_id.split("-")[0], src_tag, sig, cfg)
            time.sleep(0.15)

    if is_a_share_trading_time():
        print("[2/2] 正在扫描 A 股核心自选 & 全市场热点 ETF...")
        a_targets = discover_a_share_targets(cfg)
        a_target_map = {t["code"]: t for t in a_targets}

        for code in list(portfolio["a_share"]["positions"].keys()):
            asset_type = a_target_map.get(code, {}).get("asset_type", "etf" if code.startswith(("5", "1")) else "stock")
            _, df_ltf = fetch_a_share_klines(code, asset_type)
            if df_ltf is not None:
                manage_open_position(portfolio, "a_share", code, df_ltf, cfg)
            time.sleep(0.2)

        for item in a_targets:
            code = item["code"]
            if code in portfolio["a_share"]["positions"]:
                continue
            df_daily, df_ltf = fetch_a_share_klines(code, item["asset_type"])
            if df_daily is not None and df_ltf is not None:
                sig = evaluate_entry_signal(df_ltf, df_daily, False, cfg)
                if sig:
                    open_paper_position(portfolio, "a_share", "a_share", code, item["name"], item["source_tag"], sig, cfg)
            time.sleep(0.2)
    else:
        print("[2/2] 当前非 A 股交易时段，跳过 A 股扫描。")

    dt = now_bj()
    if os.environ.get("WEEKLY_REPORT", "false").lower() == "true" or (dt.weekday() == 6 and dt.hour == 20 and dt.minute < 30):
        generate_weekly_report(portfolio)

    save_portfolio(portfolio)
    print("本轮扫描与模拟盘记账完成。")


if __name__ == "__main__":
    main()