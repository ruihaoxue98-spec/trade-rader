"""技术指标与形态纯计算引擎：EMA/ATR/RSI、支撑压力位、鱼尾止盈、收盘/实时切分及大周期/行业限额筛选。"""

import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from radar._compat import resolve
from radar.config_time import BJ_TZ, fmt_price, now_bj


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
    safe_atr = max(float(atr), 0.0) if math.isfinite(float(atr)) else 0.0
    window = df.tail(60)
    if window.empty:
        return round(max(price - 3.0 * safe_atr, price * 0.5), 6), round(price + 3.0 * safe_atr, 6)
    highs = window["high"].values
    lows = window["low"].values

    pivot_highs, pivot_lows = [], []
    for i in range(2, len(window) - 2):
        h_slice = highs[i - 2 : i + 3]
        l_slice = lows[i - 2 : i + 3]
        if math.isfinite(float(highs[i])) and all(math.isfinite(float(x)) for x in h_slice) and highs[i] >= max(h_slice):
            pivot_highs.append(float(highs[i]))
        if math.isfinite(float(lows[i])) and all(math.isfinite(float(x)) for x in l_slice) and lows[i] <= min(l_slice):
            pivot_lows.append(float(lows[i]))

    min_dist = max(price * 0.003, max(float(min_atr_dist), 0.0) * safe_atr)
    fallback_dist = max(price * 0.01, min_dist)

    resistances = sorted([r for r in pivot_highs if r >= price + min_dist])
    supports = sorted([s for s in pivot_lows if s <= price - min_dist], reverse=True)

    if resistances:
        nearest_res = resistances[0]
    else:
        max60 = float(window["high"].max())
        nearest_res = max60 if (math.isfinite(max60) and max60 >= price + fallback_dist) else price + 3.0 * safe_atr

    if supports:
        nearest_sup = supports[0]
    else:
        min60 = float(window["low"].min())
        nearest_sup = min60 if (math.isfinite(min60) and min60 <= price - fallback_dist) else max(price - 3.0 * safe_atr, price * 0.5)

    return round(nearest_sup, 6), round(nearest_res, 6)


def check_fishtail(df_closed: pd.DataFrame, side: str, res: float, sup: float, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    """仅使用已收盘 K 线（df_closed = ltf.iloc[:-1]）检测鱼尾滞涨/过热，避免盘中量比失真。"""
    if len(df_closed) < 5:
        return False, ""
    s = cfg["strategy"]
    last = df_closed.iloc[-1]
    prev = df_closed.iloc[-2]
    atr = float(last["atr"])
    if not math.isfinite(atr) or atr <= 0:
        return False, ""
    last_o, last_h, last_l, last_c = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
    last_ema, last_rsi, prev_rsi = float(last["ema_fast"]), float(last["rsi"]), float(prev["rsi"])
    last_vol, last_vol_sma = float(last["volume"]), float(last["vol_sma"])
    if not all(math.isfinite(v) for v in (last_o, last_h, last_l, last_c, last_ema, last_rsi, prev_rsi, last_vol)):
        return False, ""

    body = abs(last_c - last_o)
    upper_wick = last_h - max(last_o, last_c)
    lower_wick = min(last_o, last_c) - last_l
    vol_denom = max(last_vol_sma, 1e-9) if math.isfinite(last_vol_sma) else 1e-9
    vol_ratio = last_vol / vol_denom
    _fmt_price = resolve("fmt_price", fmt_price)

    if side == "long":
        dist_ema = (last_c - last_ema) / atr
        reasons = []
        if last_rsi >= s["fishtail_rsi_high"] or dist_ema >= s["fishtail_ema_atr_dist"]:
            reasons.append(f"短线过热(RSI {last_rsi:.1f} / 偏离EMA10 {dist_ema:.1f}ATR)")
        if upper_wick >= max(body * 1.5, atr * 0.6) and vol_ratio >= 1.4:
            reasons.append(f"高位放量长上影(量比 {vol_ratio:.1f}x)")
        if last_h >= res * 0.99 and last_c < last_o and vol_ratio >= 1.3:
            reasons.append(f"触及压力位 {_fmt_price(res)} 放量收阴")
        if prev_rsi >= s["fishtail_rsi_high"] and last_rsi < prev_rsi:
            reasons.append("RSI高位钝化拐头")
        if len(reasons) >= 2:
            return True, " + ".join(reasons)
    else:
        dist_ema = (last_ema - last_c) / atr
        reasons = []
        if last_rsi <= s["fishtail_rsi_low"] or dist_ema >= s["fishtail_ema_atr_dist"]:
            reasons.append(f"短线超卖(RSI {last_rsi:.1f} / 偏离EMA10 {dist_ema:.1f}ATR)")
        if lower_wick >= max(body * 1.5, atr * 0.6) and vol_ratio >= 1.4:
            reasons.append(f"低位放量长下影(量比 {vol_ratio:.1f}x)")
        if last_l <= sup * 1.01 and last_c > last_o and vol_ratio >= 1.3:
            reasons.append(f"触及支撑位 {_fmt_price(sup)} 放量反抽")
        if prev_rsi <= s["fishtail_rsi_low"] and last_rsi > prev_rsi:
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
    if df is None or df.empty:
        return pd.DataFrame(), 0.0
    live_price = float(df.iloc[-1]["close"])
    if "confirm" in df.columns:
        confirmed = df[df["confirm"] == 1]
        if len(confirmed) >= 25:
            return confirmed.reset_index(drop=True), live_price
    elif "ts" in df.columns and pd.api.types.is_numeric_dtype(df["ts"]):
        now_ms = int(resolve("now_bj", now_bj)().timestamp() * 1000)
        confirmed = df[df["ts"] <= now_ms - 60_000]
        if len(confirmed) >= 25:
            return confirmed.reset_index(drop=True), live_price
    elif "ts" in df.columns:
        dt_now = resolve("now_bj", now_bj)()
        last_ts = str(df["ts"].iloc[-1])[:10]
        if last_ts == dt_now.strftime("%Y-%m-%d") and dt_now.hour < 15:
            return df.iloc[:-1].reset_index(drop=True), live_price
        return df.reset_index(drop=True), live_price
    return df.iloc[:-1].reset_index(drop=True), live_price


def is_htf_bull(df_4h: Optional[pd.DataFrame], cfg: Dict[str, Any]) -> Optional[bool]:
    if df_4h is None or len(df_4h) < 25:
        return None
    htf = resolve("compute_indicators", compute_indicators)(df_4h, cfg)
    htf_closed, _ = resolve("split_confirmed_and_live", split_confirmed_and_live)(htf)
    if len(htf_closed) < 22:
        return None
    h_cur, h_prev = htf_closed.iloc[-1], htf_closed.iloc[-2]
    c_val, e_cur, e_prev = float(h_cur["close"]), float(h_cur["ema_mid"]), float(h_prev["ema_mid"])
    if not (math.isfinite(c_val) and math.isfinite(e_cur) and math.isfinite(e_prev)):
        return None
    return c_val > e_cur and e_cur > e_prev


def is_htf_above_ema(df_4h: Optional[pd.DataFrame], cfg: Dict[str, Any]) -> Optional[bool]:
    """判断大盘 4H 收盘是否仍位于 EMA20 上方（站稳或高位横盘均视为偏多，不逆势做空）。"""
    if df_4h is None or len(df_4h) < 25:
        return None
    htf = resolve("compute_indicators", compute_indicators)(df_4h, cfg)
    htf_closed, _ = resolve("split_confirmed_and_live", split_confirmed_and_live)(htf)
    if len(htf_closed) < 22:
        return None
    h_cur = htf_closed.iloc[-1]
    c_val, e_cur = float(h_cur["close"]), float(h_cur["ema_mid"])
    if not (math.isfinite(c_val) and math.isfinite(e_cur)):
        return None
    return c_val >= e_cur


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
