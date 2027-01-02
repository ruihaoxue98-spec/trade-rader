"""交易信号评估、持仓止损/分批止盈管理、美股双周动量轮动、A 股大盘门控/RS 与 v6 双桶轮动及主循环。"""

import math
import os
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from radar._compat import resolve
from radar.config_time import (
    A_ROT_CORE_ENTRY,
    A_ROT_CORE_SOURCE,
    A_ROT_SAT_ENTRY,
    A_ROT_SAT_SOURCE,
    BASE_DIR,
    BJ_TZ,
    CRYPTO_LINKED_US_STOCKS,
    NY_TZ,
    US_ROT_ENTRY,
    US_ROT_SOURCE,
    count_trading_days,
    extract_a_share_code,
    extract_us_rot_symbol,
    fmt_price,
    get_a_share_sat_tranche_id,
    get_us_rot_tranche_id,
    is_a_share_entry_time,
    is_a_share_rotation_position,
    is_a_share_t0_etf,
    is_a_share_trading_time,
    is_us_stock_entry_time,
    load_config,
    make_a_share_sat_pos_key,
    make_us_rot_pos_key,
    now_bj,
    now_ny,
)
from radar.fetchers import (
    _fetch_a_share_daily_for_rotation,
    _fetch_us_daily_for_rotation,
    discover_a_share_targets,
    discover_okx_targets,
    extract_okx_base,
    fetch_a_share_klines,
    fetch_okx_candles,
    get_macro_bull_flags,
)
from radar.indicators import (
    _select_a_share_bucket_top_k,
    calc_support_resistance,
    check_fishtail,
    compute_indicators,
    split_confirmed_and_live,
)
from radar.portfolio import (
    _calc_trade_pnl_and_fee,
    calc_account_equity,
    flush_pending_trades,
    generate_weekly_report,
    init_or_load_portfolio,
    save_portfolio,
    send_wechat_push,
    size_a_share_position,
    size_okx_position,
)


def _parse_dt_in_tz(raw: Any, target_tz: Any) -> Optional[datetime]:
    """解析 ISO 时间/日期字符串并安全对齐目标时区（naive 附加目标时区，aware 做时区转换）。"""
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip())
    except ValueError:
        return None
    return dt.replace(tzinfo=target_tz) if dt.tzinfo is None else dt.astimezone(target_tz)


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
    _compute_indicators = resolve("compute_indicators", compute_indicators)
    _split_confirmed_and_live = resolve("split_confirmed_and_live", split_confirmed_and_live)
    _calc_sr = resolve("calc_support_resistance", calc_support_resistance)

    ltf = _compute_indicators(df_ltf, cfg, same_slot_vol=same_slot_vol)
    htf = _compute_indicators(df_htf, cfg)

    htf_closed, _ = _split_confirmed_and_live(htf)
    ltf_closed, live_price = _split_confirmed_and_live(ltf)
    if len(ltf_closed) < 25 or len(htf_closed) < 22:
        return None

    h_cur, h_prev = htf_closed.iloc[-1], htf_closed.iloc[-2]
    h_close, h_ema_cur, h_ema_prev = float(h_cur["close"]), float(h_cur["ema_mid"]), float(h_prev["ema_mid"])
    if not (math.isfinite(h_close) and math.isfinite(h_ema_cur) and math.isfinite(h_ema_prev)):
        return None
    htf_bull = h_close > h_ema_cur and h_ema_cur > h_ema_prev
    htf_bear = h_close < h_ema_cur and h_ema_cur < h_ema_prev
    if require_htf_ema_align:
        h_e10 = float(h_cur["ema_fast"])
        h_e20 = float(h_cur["ema_mid"])
        h_e60 = float(h_cur["ema_slow"])
        if not (math.isfinite(h_e10) and math.isfinite(h_e20) and math.isfinite(h_e60)):
            return None
        htf_bull = htf_bull and (h_e10 > h_e20 > h_e60)
        htf_bear = htf_bear and (h_e10 < h_e20 < h_e60)

    cur, prev = ltf_closed.iloc[-1], ltf_closed.iloc[-2]
    sig_price = float(cur["close"])
    atr = float(cur["atr"])
    vol_val = float(cur["volume"])
    vol_sma = float(cur["vol_sma"])
    vol_ratio = vol_val / max(vol_sma, 1e-9) if (math.isfinite(vol_val) and math.isfinite(vol_sma)) else 0.0
    rsi = float(cur["rsi"])
    signal_bar_id = str(cur["ts"]) if "ts" in cur and pd.notna(cur["ts"]) else f"idx_{len(ltf_closed)-1}_{sig_price:.4f}"

    if (
        not all(math.isfinite(x) for x in (sig_price, live_price, atr, rsi, vol_ratio))
        or sig_price <= 0
        or live_price <= 0
        or atr <= 0
    ):
        return None

    # 滑点/追高校验：现价偏离信号收盘价过大则放弃追单
    max_slip = float(s.get("max_entry_slippage_pct", 1.5))
    body = abs(sig_price - float(cur["open"]))
    upper_wick = float(cur["high"]) - max(float(cur["open"]), sig_price)
    lower_wick = min(float(cur["open"]), sig_price) - float(cur["low"])
    min_sr_atr = float(s.get("min_sr_atr_dist", 1.0))
    sup, res = _calc_sr(ltf_closed, live_price, atr, min_atr_dist=min_sr_atr)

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
                if not math.isfinite(dist_ema10_atr) or dist_ema10_atr > float(max_ema10_atr_dist):
                    return None
            # 双向滑点校验：既不追高，也不在假突破反向暴跌时硬接飞刀
            if abs(live_price - sig_price) / sig_price * 100.0 > max_slip:
                return None
            struct_stop = float(cur["swing_low_5"]) - 0.5 * atr
            # 现价已跌破信号结构止损位，说明突破失效，直接放弃
            if not math.isfinite(struct_stop) or live_price <= struct_stop:
                return None
            raw_stop = max(struct_stop, live_price - s["hard_stop_atr_mult"] * atr)
            if raw_stop >= live_price * 0.996:
                raw_stop = live_price - 1.0 * atr
            if min_stop_pct > 0 and (live_price - raw_stop) / live_price * 100.0 < min_stop_pct:
                raw_stop = live_price * (1.0 - min_stop_pct / 100.0)
            if not math.isfinite(raw_stop) or live_price <= raw_stop:
                return None
            stop_pct = (live_price - raw_stop) / live_price * 100.0
            rr = max(res - live_price, 0.0) / max(live_price - raw_stop, 1e-9)
            if not math.isfinite(rr) or rr < s["min_rr_ratio"]:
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
                if not math.isfinite(dist_ema10_atr) or dist_ema10_atr > float(max_ema10_atr_dist):
                    return None
            # 双向滑点校验：既不追空，也不在假破位反向暴拉时硬扛空单
            if abs(live_price - sig_price) / sig_price * 100.0 > max_slip:
                return None
            struct_stop = float(cur["swing_high_5"]) + 0.5 * atr
            # 现价已涨破信号结构止损位，说明破位失效，直接放弃
            if not math.isfinite(struct_stop) or live_price >= struct_stop:
                return None
            raw_stop = min(struct_stop, live_price + s["hard_stop_atr_mult"] * atr)
            if raw_stop <= live_price * 1.004:
                raw_stop = live_price + 1.0 * atr
            if min_stop_pct > 0 and (raw_stop - live_price) / live_price * 100.0 < min_stop_pct:
                raw_stop = live_price * (1.0 + min_stop_pct / 100.0)
            if not math.isfinite(raw_stop) or live_price >= raw_stop:
                return None
            stop_pct = (raw_stop - live_price) / live_price * 100.0
            rr = max(live_price - sup, 0.0) / max(raw_stop - live_price, 1e-9)
            if not math.isfinite(rr) or rr < s["min_rr_ratio"]:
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


def _resolve_bar_step_ms(acc_key: str, market: str, strategy_cfg: Dict[str, Any]) -> int:
    """根据市场与周期配置推导单根 LTF K 线跨度（毫秒）。"""
    if acc_key == "a_share":
        return 3600_000
    if market == "okx_crypto":
        bar = str(strategy_cfg.get("crypto_ltf_bar", "4H")).strip().upper()
        if bar.endswith("UTC"):
            bar = bar[:-3]
        if bar.endswith("H") and bar[:-1].isdigit():
            return int(bar[:-1]) * 3600_000
        if bar.endswith("M") and bar[:-1].isdigit():
            return int(bar[:-1]) * 60_000
        if bar.endswith("D") and bar[:-1].isdigit():
            return int(bar[:-1]) * 24 * 3600_000
        return 4 * 3600_000
    return 3600_000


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

    _compute_indicators = resolve("compute_indicators", compute_indicators)
    _split_confirmed_and_live = resolve("split_confirmed_and_live", split_confirmed_and_live)
    _now_bj = resolve("now_bj", now_bj)
    _is_a_share_t0_etf = resolve("is_a_share_t0_etf", is_a_share_t0_etf)
    _calc_sr = resolve("calc_support_resistance", calc_support_resistance)
    _check_fishtail = resolve("check_fishtail", check_fishtail)
    _count_trading_days = resolve("count_trading_days", count_trading_days)
    _calc_pnl = resolve("_calc_trade_pnl_and_fee", _calc_trade_pnl_and_fee)
    _save_portfolio = resolve("save_portfolio", save_portfolio)
    _flush_pending = resolve("flush_pending_trades", flush_pending_trades)
    _send_push = resolve("send_wechat_push", send_wechat_push)
    _fmt_price = resolve("fmt_price", fmt_price)

    ltf = _compute_indicators(df_ltf, cfg, same_slot_vol=(acc_key == "a_share"))
    closed_df, price = _split_confirmed_and_live(ltf)
    if len(closed_df) < 20:
        return
    atr = float(closed_df.iloc[-1]["atr"])
    side, entry_price = pos["side"], float(pos["entry_price"])
    init_risk, notional, margin_used = float(pos["init_risk"]), float(pos["notional"]), float(pos["margin_used"])
    if (
        not (math.isfinite(price) and price > 0 and math.isfinite(entry_price) and entry_price > 0)
        or not math.isfinite(atr)
    ):
        return

    pnl_ratio = (price - entry_price) / entry_price if side == "long" else (entry_price - price) / entry_price
    pos["unrealized_pnl"] = round(max(notional * pnl_ratio, -margin_used), 2)
    pos["last_price"] = price
    if atr > 0:
        pos["last_atr"] = float(atr)
    prev_adv = float(pos.get("adverse_price", entry_price))
    pos["adverse_price"] = min(prev_adv, price) if side == "long" else max(prev_adv, price)

    now_dt = _now_bj()
    entry_dt = _parse_dt_in_tz(pos.get("entry_time"), BJ_TZ) or now_dt
    hours_held = max((now_dt - entry_dt).total_seconds() / 3600.0, 0.0)

    # A 股 T+1 提前拦截（跨境/黄金等 T+0 ETF 放行）：买入当日只更新浮盈与极值，不发保本提示也不平仓
    is_t0_etf = (acc_key == "a_share") and _is_a_share_t0_etf(symbol, str(pos.get("name", "")))
    if acc_key == "a_share" and (not is_t0_etf) and entry_dt.date() >= now_dt.date():
        if side == "long":
            pos["extreme_price"] = max(float(pos["extreme_price"]), price)
        else:
            pos["extreme_price"] = min(float(pos["extreme_price"]), price)
        return

    # 1) 先用“上一轮旧止损价”检查上次扫描后新增的已收盘 K 线是否盘中击穿止损
    #    （避免把刚上移的新保本/吊灯止损回溯套用到同根或早期历史 K 线导致误平盈利单）
    old_trail_stop = float(pos["trail_stop"])
    entry_ms = int(entry_dt.timestamp() * 1000)
    last_checked_ts = int(pos.get("last_checked_ts") or entry_ms)
    check_after_ms = max(entry_ms, last_checked_ts)
    raw_stop_updated_ts = pos.get("stop_updated_ts")
    stop_updated_ts = int(raw_stop_updated_ts) if raw_stop_updated_ts else check_after_ms
    pos["stop_updated_ts"] = stop_updated_ts
    intrabar_check_after_ms = max(check_after_ms, stop_updated_ts)
    intrabar_hit = False
    hit_bar_open: Optional[float] = None
    new_bars = closed_df.iloc[0:0]
    latest_closed_ts = last_checked_ts
    last_closed_bar_open_ts: Optional[int] = None
    if "ts" in closed_df.columns and pd.api.types.is_numeric_dtype(closed_df["ts"]):
        # 统一以 K 线开盘时刻作为基准（东方财富 A 股 60m ts 为收盘时刻，减 1h 对齐为开盘时刻），
        # last_checked_ts 也存开盘时刻，避免相邻两根 60m K 线（如 10:30 与 11:30）因 > 比较漏检
        bar_open_ts = (closed_df["ts"] - 3600_000) if acc_key == "a_share" else closed_df["ts"]
        last_open_ts = bar_open_ts.iloc[-1]
        if pd.notna(last_open_ts) and math.isfinite(float(last_open_ts)):
            last_closed_bar_open_ts = int(last_open_ts)
            latest_closed_ts = max(last_checked_ts, last_closed_bar_open_ts)
        # 仅对严格晚于 max(check_after_ms, stop_updated_ts) 开盘的新 K 线执行盘中击穿检查，
        # 防止某根 K 线先探底后暴涨抬高止损、收盘时被早前低点回溯误平仓
        new_bars = closed_df[bar_open_ts > intrabar_check_after_ms]
        if not new_bars.empty:
            new_bars = new_bars.sort_values("ts", kind="mergesort")
        if not new_bars.empty and math.isfinite(old_trail_stop):
            if side == "long":
                hit_mask = pd.to_numeric(new_bars["low"], errors="coerce") <= old_trail_stop
            else:
                hit_mask = pd.to_numeric(new_bars["high"], errors="coerce") >= old_trail_stop
            if hit_mask.any():
                intrabar_hit = True
                hit_bar = new_bars.loc[hit_mask].iloc[0]
                if "open" in hit_bar and pd.notna(hit_bar["open"]):
                    cand_open = float(hit_bar["open"])
                    if math.isfinite(cand_open) and cand_open > 0:
                        hit_bar_open = cand_open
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
    alt_dd_trigger_pct = float(s.get("crypto_alt_peak_dd_trigger_pct", 15.0))
    alt_dd_lock_pct = float(s.get("crypto_alt_peak_dd_lock_pct", 10.0))
    alt_dd_exclude = set(s.get("crypto_alt_peak_dd_exclude_symbols", ["BTC-USDT-SWAP", "ETH-USDT-SWAP"]))
    is_crypto_alt = (pos.get("market") == "okx_crypto") and (symbol not in alt_dd_exclude)

    just_moved_be = False
    cur_r = 0.0
    ext_r = 0.0
    if not intrabar_hit:
        if side == "long":
            ext_candidates = [float(pos["extreme_price"]), price]
            if not new_bars.empty and "high" in new_bars.columns:
                nb_high = float(pd.to_numeric(new_bars["high"], errors="coerce").max())
                if math.isfinite(nb_high) and nb_high > 0:
                    ext_candidates.append(nb_high)
            pos["extreme_price"] = max(ext_candidates)
            ext_px = float(pos["extreme_price"])
            if init_risk > 0:
                cur_r = (price - entry_price) / init_risk
                ext_r = (ext_px - entry_price) / init_risk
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
                pos["trail_stop"] = max(float(pos["trail_stop"]), ext_px - atr * active_trail_mult)
            if is_crypto_alt and alt_dd_trigger_pct > 0 and alt_dd_lock_pct > 0:
                ext_pct = (ext_px / entry_price - 1.0) * 100.0
                if ext_pct >= alt_dd_trigger_pct:
                    pos["be_moved"] = True
                    cap_stop = ext_px * (1.0 - alt_dd_lock_pct / 100.0)
                    pos["trail_stop"] = max(float(pos["trail_stop"]), cap_stop)
            stop_hit = price <= float(pos["trail_stop"])
        else:
            ext_candidates = [float(pos["extreme_price"]), price]
            if not new_bars.empty and "low" in new_bars.columns:
                nb_low = float(pd.to_numeric(new_bars["low"], errors="coerce").min())
                if math.isfinite(nb_low) and nb_low > 0:
                    ext_candidates.append(nb_low)
            pos["extreme_price"] = min(ext_candidates)
            ext_px = float(pos["extreme_price"])
            if init_risk > 0:
                cur_r = (entry_price - price) / init_risk
                ext_r = (entry_price - ext_px) / init_risk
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
                pos["trail_stop"] = min(float(pos["trail_stop"]), ext_px + atr * active_trail_mult)
            if is_crypto_alt and alt_dd_trigger_pct > 0 and alt_dd_lock_pct > 0:
                ext_pct = (1.0 - ext_px / entry_price) * 100.0
                if ext_pct >= alt_dd_trigger_pct:
                    pos["be_moved"] = True
                    cap_stop = ext_px * (1.0 + alt_dd_lock_pct / 100.0)
                    pos["trail_stop"] = min(float(pos["trail_stop"]), cap_stop)
            stop_hit = price >= float(pos["trail_stop"])

        new_trail_stop = float(pos["trail_stop"])
        trail_moved = (
            math.isfinite(new_trail_stop)
            and math.isfinite(old_trail_stop)
            and ((side == "long" and new_trail_stop > old_trail_stop) or (side == "short" and new_trail_stop < old_trail_stop))
        )
        if trail_moved:
            bar_step_ms = _resolve_bar_step_ms(acc_key, str(pos.get("market", "")), s)
            if last_closed_bar_open_ts is not None:
                live_bar_open_ts: Optional[int] = None
                if "ts" in ltf.columns and pd.api.types.is_numeric_dtype(ltf["ts"]):
                    raw_live_ts = ltf["ts"].iloc[-1]
                    if pd.notna(raw_live_ts) and math.isfinite(float(raw_live_ts)):
                        cand_live_open = int(raw_live_ts) - (3600_000 if acc_key == "a_share" else 0)
                        if cand_live_open > last_closed_bar_open_ts:
                            live_bar_open_ts = cand_live_open
                cur_bar_open_ts = (
                    live_bar_open_ts
                    if live_bar_open_ts is not None
                    else (last_closed_bar_open_ts + bar_step_ms)
                )
            else:
                cur_bar_open_ts = int(now_dt.timestamp() * 1000)
            pos["stop_updated_ts"] = max(int(pos.get("stop_updated_ts") or 0), cur_bar_open_ts)
    else:
        stop_hit = True

    # 鱼尾检测改用已收盘 K 线（closed_df）
    min_sr_atr = float(s.get("min_sr_atr_dist", 1.0))
    sup, res = _calc_sr(closed_df, price, atr, min_atr_dist=min_sr_atr)
    fishtail_hit, fishtail_reason = _check_fishtail(closed_df, side, res, sup, cfg)
    fishtail_exit = fishtail_hit and pnl_ratio > 0.015

    # 时间止损：A股/OKX美股按真实工作日计算（扣除周末），币圈按 72 自然小时
    if pos["market"] in ("a_share", "okx_us_stock"):
        max_td = int(s.get("max_hold_trading_days_stock", 3))
        td_held = _count_trading_days(entry_dt, now_dt, market=pos["market"])
        time_stop_hit = (td_held >= max_td) and (not pos["be_moved"])
        time_label = f"满{max_td}个交易日未脱离成本"
    else:
        max_h = int(s.get("max_hold_hours_crypto", 72))
        time_stop_hit = (hours_held >= max_h) and (not pos["be_moved"])
        time_label = f"满{max_h}h未脱离成本"

    exit_category = None
    exit_reason = None
    if stop_hit:
        exit_category = "吊灯移动止盈" if pos["be_moved"] else "初始硬止损"
        exit_reason = exit_category
    elif fishtail_exit:
        exit_category = "鱼尾止盈"
        exit_reason = f"鱼尾止盈({fishtail_reason})"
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
                p_gross, p_fee, p_net, p_rom, unit = _calc_pnl(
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
                _save_portfolio(portfolio)
                _flush_pending(portfolio)

                side_txt = "多单" if side == "long" else "空单"
                _send_push(
                    f"【分批止盈+锁盈】{pos['name']} ({symbol}) {side_txt}",
                    [
                        f"- **触发条件**：{p_reason}（当前浮盈 `+{pnl_ratio*100:.2f}%` / `{cur_r:.2f}R`）",
                        f"- **半仓落袋**：净盈亏 **`{'+' if p_net >= 0 else ''}{p_net:.2f} {unit}`**（保证金收益 `{p_rom:+.2f}%`，已扣税费）",
                        f"- **剩余仓位**：名义 `{rem_notional:.0f} {unit}`｜止损已锁至 **`{_fmt_price(pos['trail_stop'])}`**（覆盖手续费与滑点，开启阶梯移动止盈）",
                    ],
                    portfolio=portfolio,
                )
                return

        if just_moved_be:
            _save_portfolio(portfolio)
            side_txt = "多单" if side == "long" else "空单"
            _send_push(
                f"【{partial_r:.1f}R锁盈提醒】{pos['name']} ({symbol}) {side_txt}",
                [
                    f"- **当前价**：`{_fmt_price(price)}`（浮盈 `+{pnl_ratio*100:.2f}%` / `{cur_r:.2f}R`）",
                    f"- **动作建议**：已达 {partial_r:.1f}R 利润，止损已移至 **`{_fmt_price(pos['trail_stop'])}`**（覆盖手续费），开启阶梯移动止盈。",
                ],
                portfolio=portfolio,
            )
        return

    # 若由盘中破止损触发（且后续反弹），按止损价、触发棒开盘价（跳空滑点）与现价中更差者结算
    exit_price = price
    if intrabar_hit and exit_category in ("初始硬止损", "吊灯移动止盈") and math.isfinite(old_trail_stop) and old_trail_stop > 0:
        has_valid_open = hit_bar_open is not None and math.isfinite(hit_bar_open) and hit_bar_open > 0
        if side == "long":
            gap_fill = min(old_trail_stop, hit_bar_open) if has_valid_open else old_trail_stop
            exit_price = min(price, gap_fill)
        else:
            gap_fill = max(old_trail_stop, hit_bar_open) if has_valid_open else old_trail_stop
            exit_price = max(price, gap_fill)
        pnl_ratio = (exit_price - entry_price) / entry_price if side == "long" else (entry_price - exit_price) / entry_price

    # 结算盈亏（含 ETF 免印花税 + 逐仓穿仓封底 -margin_used）
    gross_pnl, fee, net_pnl, ret_margin_pct, unit = _calc_pnl(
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
    _save_portfolio(portfolio)
    _flush_pending(portfolio)

    side_cn = "多单" if side == "long" else "空单"
    _send_push(
        f"【卖出/平仓】{pos['name']} ({symbol}) {side_cn}",
        [
            f"- **触发原因**：{exit_reason}",
            f"- **价格变化**：入场 `{_fmt_price(entry_price)}` → 结算价 `{_fmt_price(exit_price)}`（现价 `{_fmt_price(price)}`，持仓 `{hours_held:.1f}` 小时）",
            f"- **模拟盘结算**：净盈亏 **`{'+' if net_pnl >= 0 else ''}{net_pnl:.2f} {unit}`**（保证金收益率 `{ret_margin_pct:+.2f}%`，已扣税费）",
            f"- **累计已实现**：`{acc['realized_pnl']:+.2f} {unit}`｜可用资金 `{acc['cash']:.2f} {unit}`",
        ],
        portfolio=portfolio,
    )


def open_paper_position(
    portfolio: Dict[str, Any], acc_key: str, market: str, symbol: str,
    name: str, source_tag: str, sig: Dict[str, Any], cfg: Dict[str, Any],
    asset_type: str = "perp",
    pos_key: Optional[str] = None,
    tranche_id: Optional[str] = None,
) -> bool:
    acc = portfolio[acc_key]
    store_key = str(pos_key or symbol)
    if store_key in acc["positions"]:
        return False

    # 同一根信号 K 线去重（防止 30 分钟后或刚止损后按同一根旧 K 线重复建仓）
    if portfolio.get("signal_history", {}).get(store_key) == sig["signal_bar_id"]:
        return False

    if acc_key == "a_share":
        sizing = resolve("size_a_share_position", size_a_share_position)(portfolio, sig["stop_pct"], cfg)
        unit = "元"
    else:
        sizing = resolve("size_okx_position", size_okx_position)(portfolio, market, sig["stop_pct"], cfg)
        unit = "USDT"
    if not sizing:
        return False

    _now_bj = resolve("now_bj", now_bj)
    _time = resolve("time", time)
    _fmt_price = resolve("fmt_price", fmt_price)

    price, stop_price = sig["price"], sig["stop_price"]
    init_risk = abs(price - stop_price)
    raw_atr = sig.get("atr", 0.0)
    try:
        init_atr = float(raw_atr) if raw_atr is not None else 0.0
    except (TypeError, ValueError):
        init_atr = 0.0
    if not (math.isfinite(init_atr) and init_atr > 0):
        init_atr = 0.0
    partial_r = float(cfg["strategy"].get("partial_tp_r_mult", 1.2))
    tp_target = price + init_risk * partial_r if sig["side"] == "long" else price - init_risk * partial_r

    now_ms = int(_time.time() * 1000)
    acc["cash"] = round(float(acc["cash"]) - sizing["margin_used"], 2)
    pos_entry = {
        "market": market, "symbol": symbol, "name": name, "asset_type": asset_type,
        "side": sig["side"], "entry_tag": sig["tag"],
        "entry_time": _now_bj().isoformat(), "last_checked_ts": now_ms, "stop_updated_ts": now_ms,
        "entry_price": price, "last_price": price,
        "extreme_price": price, "adverse_price": price, "init_stop": stop_price, "trail_stop": stop_price,
        "init_risk": init_risk, "last_atr": init_atr, "be_moved": False, "partial_tp_done": False, "step_lock_level": 0,
        "notional": sizing["notional"], "margin_used": sizing["margin_used"], "leverage": sizing["leverage"],
        "unrealized_pnl": 0.0, "entry_rr": round(sig["rr"], 2),
    }
    if tranche_id:
        pos_entry["tranche_id"] = str(tranche_id)
    acc["positions"][store_key] = pos_entry
    portfolio.setdefault("signal_history", {})[store_key] = sig["signal_bar_id"]
    # 立即落盘，防止后半段异常导致丢账重复开仓
    resolve("save_portfolio", save_portfolio)(portfolio)

    side_cn = "做多" if sig["side"] == "long" else "做空"
    mkt_cn = {"a_share": "A股", "okx_us_stock": "OKX美股", "okx_crypto": "OKX币圈"}[market]
    if acc_key == "a_share":
        t_rule = "T+0 跨境/商品ETF，支持当日止损止盈" if resolve("is_a_share_t0_etf", is_a_share_t0_etf)(symbol, name) else "现货 T+1，当日不可卖出、硬止损需次日执行，请注意隔夜跳空风险"
        pos_line = f"- **建议仓位**：总资金 **`{sizing['weight_pct']}%`**（约 `{sizing['notional']:.0f} 元`，{t_rule}）"
    else:
        pos_line = (
            f"- **建议仓位**：名义仓位 **`{sizing['notional_pct']}%`**（`{sizing['notional']:.0f} U`）"
            f"｜建议 **逐仓 `{int(sizing['leverage'])}x`**（占用保证金 `{sizing['margin_pct']}%` / `{sizing['margin_used']:.0f} U`）"
        )

    resolve("send_wechat_push", send_wechat_push)(
        f"【{mkt_cn}·{side_cn}】{name} ({symbol})｜{sig['tag']}",
        [
            f"- **来源分类**：{source_tag}",
            f"- **触发原因**：{sig['reason']}",
            f"- **支撑与压力**：支撑 `{_fmt_price(sig['support'])}`｜压力 `{_fmt_price(sig['resistance'])}`｜盈亏比 **`{sig['rr']:.2f} : 1`**",
            pos_line,
            f"- **风控执行**：现价 `{_fmt_price(price)}`｜硬止损 **`{_fmt_price(stop_price)}`**（`-{sig['stop_pct']:.2f}%`，预计风险 `{sizing['risk_money']:.1f} {unit}`，不含跳空滑点）｜{partial_r:.1f}R分批锁盈位 `{_fmt_price(tp_target)}`",
            f"- **模拟盘回执**：已建仓｜当前持仓 `{len(acc['positions'])}` 笔｜可用 `{acc['cash']:.1f} {unit}`",
        ],
        portfolio=portfolio,
    )
    return True


# ==================== v5/v6.1 新增：美股双周日线动量轮动（支持 U0/U1 交错双槽位） & A 股大盘防守/RS 过滤 ====================
def _close_us_rotation_position(
    portfolio: Dict[str, Any],
    symbol: str,
    exit_price: float,
    reason: str,
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> None:
    acc = portfolio["okx"]
    pos_key = str(symbol)
    pos = acc["positions"].get(pos_key)
    if not pos or not math.isfinite(exit_price) or exit_price <= 0:
        return
    clean_sym = extract_us_rot_symbol(pos_key, pos)
    tranche_id = str(pos.get("tranche_id") or "").strip().upper()
    if not tranche_id and pos_key.upper().endswith((":U0", ":U1")):
        tranche_id = pos_key.upper().rsplit(":", 1)[-1]
    disp_sym = f"{clean_sym}·{tranche_id}" if tranche_id else clean_sym

    entry_price = float(pos["entry_price"])
    if not math.isfinite(entry_price) or entry_price <= 0:
        return
    notional = float(pos["notional"])
    margin_used = float(pos["margin_used"])
    side = pos.get("side", "long")
    pnl_ratio = (exit_price - entry_price) / entry_price if side == "long" else (entry_price - exit_price) / entry_price
    gross, fee, net, rom, unit = resolve("_calc_trade_pnl_and_fee", _calc_trade_pnl_and_fee)(
        "okx", clean_sym, pos, notional, margin_used, pnl_ratio, cfg
    )
    now_dt = resolve("now_bj", now_bj)()
    entry_dt = _parse_dt_in_tz(pos.get("entry_time"), BJ_TZ) or now_dt
    hours_held = max((now_dt - entry_dt).total_seconds() / 3600.0, 0.0)
    # trade_id 保留 pos_key（含 U0/U1 后缀），避免同日防守清仓同一只美股的两个槽位发生 CSV 去重碰撞
    row = {
        "trade_id": f"{pos_key}|{entry_dt.strftime('%Y-%m-%d %H:%M')}|{now_dt.strftime('%Y-%m-%d %H:%M')}|rot",
        "close_time": now_dt.strftime("%Y-%m-%d %H:%M"),
        "market": "okx_us_stock",
        "symbol": clean_sym,
        "name": pos["name"],
        "side": side,
        "entry_tag": pos.get("entry_tag", US_ROT_ENTRY),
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
    del acc["positions"][pos_key]
    closed_this_run.add(pos_key)
    portfolio.setdefault("pending_trades", []).append(row)
    resolve("save_portfolio", save_portfolio)(portfolio)
    resolve("flush_pending_trades", flush_pending_trades)(portfolio)
    _fmt_price = resolve("fmt_price", fmt_price)
    resolve("send_wechat_push", send_wechat_push)(
        f"【美股动量轮动平仓】{pos['name']} ({disp_sym})",
        [
            f"- **槽位**：{pos.get('entry_tag', US_ROT_ENTRY)}",
            f"- **原因**：{reason}",
            f"- **入场 / 平仓价**：`{_fmt_price(entry_price)}` → `{_fmt_price(exit_price)}`",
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
    v5/v6.1 美股双周日线横截面动量轮动（US-D4-MomRot, 1x 纯做多，支持 U0/U1 交错双槽位）：
    - 开启 us_rot_staggered_enabled 时，将美股 100% 目标仓位拆分为 50% U0 + 50% U1（错峰 us_rot_tranche_offset_td=5 交易日），
      使用唯一键 US:{symbol}:U0 / US:{symbol}:U1 避免同标的跨槽位覆盖；历史无后缀键自动归属 U0 平滑过渡；
    - U1 具备冷启动护栏（U0 首次激活或距 U0 不足 5 交易日时暂不激活 U1），杜绝上线首日同日满仓；
    - 关闭 us_rot_staggered_enabled 时，100% 退回原 v5 单槽位双周轮动逻辑；
    - SPY 日线收盘 > EMA60：等权持有 60 日风险调整动量（ret60 / vol20）前 K 强股（要求 ret60 > 0 且 close > EMA20）；
    - SPY 日线收盘 <= EMA60（或非调仓日连续 2 日跌破 EMA60）：统一安全清仓 U0/U1 全部美股持仓，空仓防守；
    - 非调仓日仅刷新持仓盯市浮盈浮亏，不做小时级噪声止损。
    """
    _fetch_okx = resolve("fetch_okx_candles", fetch_okx_candles)
    _is_us_entry = resolve("is_us_stock_entry_time", is_us_stock_entry_time)
    _now_ny = resolve("now_ny", now_ny)
    _now_bj = resolve("now_bj", now_bj)
    _count_td = resolve("count_trading_days", count_trading_days)
    _extract_base = resolve("extract_okx_base", extract_okx_base)
    _fetch_us_daily = resolve("_fetch_us_daily_for_rotation", _fetch_us_daily_for_rotation)
    _close_us_rot = resolve("_close_us_rotation_position", _close_us_rotation_position)
    _calc_eq = resolve("calc_account_equity", calc_account_equity)
    _send_push = resolve("send_wechat_push", send_wechat_push)
    _save_pf = resolve("save_portfolio", save_portfolio)
    _fmt_price = resolve("fmt_price", fmt_price)
    _time = resolve("time", time)

    acc = portfolio["okx"]
    s = cfg["strategy"]
    top_k = int(s.get("us_rot_top_k", 3))
    rebal_td = int(s.get("us_rot_rebalance_trading_days", 10))
    rot_lev = float(s.get("us_rot_leverage", 1.0))
    lb_days = int(s.get("us_rot_lookback_days", 60))
    vol_days = int(s.get("us_rot_vol_days", 20))
    spy_ema_len = int(s.get("us_rot_spy_ema_len", 60))
    daily_gate_confirm_days = max(1, int(s.get("us_rot_daily_gate_confirm_days", 2)))
    us_staggered = bool(s.get("us_rot_staggered_enabled", False))
    tranche_offset_td = max(1, int(s.get("us_rot_tranche_offset_td", 5)))

    # 1) 刷新现有美股持仓的盯市浮盈浮亏（按纯净 OKX 标的缓存 1H 现价，避免 U0/U1 同标重复请求）
    us_open_keys = [
        pk for pk, p in acc["positions"].items()
        if str(p.get("market") or "") == "okx_us_stock"
    ]
    live_px_cache: Dict[str, float] = {}
    fetched_1h_insts: Set[str] = set()
    for pk in us_open_keys:
        pos = acc["positions"][pk]
        inst_id = extract_us_rot_symbol(pk, pos)
        if inst_id not in fetched_1h_insts:
            fetched_1h_insts.add(inst_id)
            try:
                df_1h = _fetch_okx(inst_id, bar="1H", limit=5)
                if df_1h is not None and len(df_1h) > 0:
                    px_val = float(df_1h.iloc[-1]["close"])
                    if math.isfinite(px_val) and px_val > 0:
                        live_px_cache[inst_id] = px_val
            except Exception as exc:
                print(f"[美股轮动盯市跳过] {inst_id}: {exc}")
            _time.sleep(0.1)
        px = live_px_cache.get(inst_id)
        if px is not None:
            pos["last_price"] = px
            ep = float(pos["entry_price"])
            if math.isfinite(ep) and ep > 0:
                pnl_r = (px - ep) / ep if pos.get("side", "long") == "long" else (ep - px) / ep
                pos["unrealized_pnl"] = round(max(float(pos["notional"]) * pnl_r, -float(pos["margin_used"])), 2)

    if not _is_us_entry(cfg):
        return

    def _resolve_fresh_us_exit_px(pos_key: str, pos: Optional[Dict[str, Any]] = None) -> Optional[float]:
        inst_id = extract_us_rot_symbol(pos_key, pos)
        px = live_px_cache.get(inst_id)
        if px is not None and math.isfinite(px) and px > 0:
            return px
        try:
            df_tmp = _fetch_okx(inst_id, bar="1H", limit=2)
            if df_tmp is not None and len(df_tmp) > 0:
                cand = float(df_tmp.iloc[-1]["close"])
                if math.isfinite(cand) and cand > 0:
                    live_px_cache[inst_id] = cand
                    return cand
        except Exception as exc:
            print(f"[美股动量轮动补拉现价失败] {inst_id}: {exc}")
        return None

    def _run_non_rebalance_early_defense() -> bool:
        if not us_open_keys:
            return False
        df_spy_chk, _ = _fetch_us_daily(spy_inst, "SPY")
        if df_spy_chk is None or len(df_spy_chk) < max(spy_ema_len + 2, daily_gate_confirm_days):
            return False
        spy_closes = df_spy_chk["close"].astype(float)
        spy_ema_ser = spy_closes.ewm(span=spy_ema_len, adjust=False).mean()
        recent_closes = spy_closes.tail(daily_gate_confirm_days)
        recent_emas = spy_ema_ser.tail(daily_gate_confirm_days)
        if (
            all(math.isfinite(float(v)) and float(v) > 0 for v in recent_closes)
            and all(math.isfinite(float(v)) and float(v) > 0 for v in recent_emas)
            and all(float(c) < float(e) for c, e in zip(recent_closes, recent_emas))
        ):
            print(
                f"[美股动量轮动提前防守] SPY 连续 {daily_gate_confirm_days} 个收盘日跌破 EMA{spy_ema_len}"
                f"（最新 {float(recent_closes.iloc[-1]):.2f} < {float(recent_emas.iloc[-1]):.2f}），立即统一清仓美股持仓。"
            )
            for pk in list(us_open_keys):
                pos = acc["positions"].get(pk)
                if not pos:
                    continue
                px = _resolve_fresh_us_exit_px(pk, pos)
                if px is None:
                    print(f"[美股动量轮动提前防守告警] {pk} 无法获取新鲜现价，跳过本次平仓。")
                    continue
                _close_us_rot(
                    portfolio,
                    pk,
                    px,
                    f"SPY连续{daily_gate_confirm_days}日跌破EMA{spy_ema_len}提前防守清仓",
                    cfg,
                    closed_this_run,
                )
            _save_pf(portfolio)
            return True
        return False

    spy_inst = next((inst for inst, _ in us_targets if _extract_base(inst) == "SPY"), "SPY-USDT-SWAP")
    dt_ny_now = _now_ny()
    today_ny_str = dt_ny_now.date().isoformat()

    def _is_us_date_due(last_str: Optional[str]) -> Tuple[bool, int]:
        if not last_str:
            return True, 0
        last_dt = _parse_dt_in_tz(last_str, NY_TZ)
        if last_dt is not None:
            td_since = _count_td(last_dt, dt_ny_now, market="okx_us_stock")
            if td_since < rebal_td:
                return False, td_since
            return True, td_since
        return True, 0

    u0_due = False
    u1_due = False
    if not us_staggered:
        last_rebal_str = portfolio.get("us_rot_last_rebalance_date")
        is_due, td_since = _is_us_date_due(last_rebal_str)
        if not is_due:
            if _run_non_rebalance_early_defense():
                return
            print(f"[美股动量轮动] 距上次调仓({last_rebal_str})仅 {td_since}/{rebal_td} 个交易日，维持当前持仓。")
            return
        print(f"[美股动量轮动] 触发双周调仓评估（Top {top_k}, 杠杆 {rot_lev:.1f}x）...")
    else:
        u0_last = str(
            portfolio.get("us_rot_u0_last_rebalance_date")
            or portfolio.get("us_rot_last_rebalance_date")
            or ""
        ).strip()
        u1_last = str(portfolio.get("us_rot_u1_last_rebalance_date") or "").strip()
        u0_due, td_u0 = _is_us_date_due(u0_last or None)
        td_u1 = 0
        if u1_last:
            u1_due, td_u1 = _is_us_date_due(u1_last)
        else:
            # 冷启动护栏：U1 尚未首次激活时，若 U0 刚在本轮启动/调仓或距 U0 上次调仓不足 offset_td，本轮暂不激活 U1
            if u0_due or not u0_last:
                u1_due = False
                print(
                    f"[美股动量轮动] 槽位[U1]冷启动错峰保护：U0 本轮首次/到期调仓，"
                    f"U1 延后至满 {tranche_offset_td} 个交易日后再激活。"
                )
            else:
                u0_dt = _parse_dt_in_tz(u0_last, NY_TZ)
                td_since_u0 = _count_td(u0_dt, dt_ny_now, market="okx_us_stock") if u0_dt else 0
                if td_since_u0 < tranche_offset_td:
                    u1_due = False
                    print(
                        f"[美股动量轮动] 槽位[U1]冷启动错峰保护：距 U0 上次调仓({u0_last})仅 "
                        f"{td_since_u0}/{tranche_offset_td} 个交易日，暂不激活。"
                    )
                else:
                    u1_due = True
                    print(
                        f"[美股动量轮动] 槽位[U1]距 U0({u0_last})已满 "
                        f"{td_since_u0}/{tranche_offset_td} 个交易日，触发首次错峰激活！"
                    )

        if not u0_due and not u1_due:
            if _run_non_rebalance_early_defense():
                return
            print(
                f"[美股动量轮动] 双槽位均未到期（U0={u0_last or '待首轮'} {td_u0}/{rebal_td}d｜"
                f"U1={u1_last or '冷启动等待'} {td_u1}/{rebal_td}d），维持当前持仓。"
            )
            return
        print(
            f"[美股动量轮动] 触发双槽位错峰调仓评估（U0到期={u0_due}｜U1到期={u1_due}｜单槽 Top {top_k}, 杠杆 {rot_lev:.1f}x）..."
        )

    df_spy, _ = _fetch_us_daily(spy_inst, "SPY")
    if df_spy is None or len(df_spy) < spy_ema_len + 2:
        print("[美股动量轮动告警] 无法获取完整 SPY 日线数据，本轮跳过调仓（Fail-Safe）。")
        return

    spy_ema = float(df_spy["close"].astype(float).ewm(span=spy_ema_len, adjust=False).mean().iloc[-1])
    spy_close = float(df_spy["close"].astype(float).iloc[-1])
    if not (math.isfinite(spy_close) and math.isfinite(spy_ema) and spy_close > 0 and spy_ema > 0):
        print("[美股动量轮动告警] SPY 日线数据含非有限值，本轮跳过调仓（Fail-Safe）。")
        return
    spy_healthy = spy_close > spy_ema
    print(f"[美股动量轮动] SPY 日线收盘 {spy_close:.2f} vs EMA{spy_ema_len} {spy_ema:.2f} -> {'多头开启' if spy_healthy else '防守空仓'}")

    target_entries: List[Tuple[str, str, float, float]] = []  # (inst_id, ticker, live_px, score)
    failed_us_syms: Set[str] = set()
    if spy_healthy:
        for inst_id, _ in us_targets:
            ticker = _extract_base(inst_id)
            if ticker in ("SPY", "QQQ"):
                continue
            try:
                df_d, live_px = _fetch_us_daily(inst_id, ticker)
            except Exception as exc:
                print(f"[美股动量轮动抓数异常] {inst_id}: {exc}")
                failed_us_syms.add(inst_id)
                _time.sleep(0.1)
                continue
            if (
                df_d is None
                or live_px is None
                or not math.isfinite(float(live_px))
                or float(live_px) <= 0
                or len(df_d) < lb_days + 2
            ):
                failed_us_syms.add(inst_id)
                _time.sleep(0.1)
                continue
            c = df_d["close"].astype(float)
            c_last = float(c.iloc[-1])
            c_prev = float(c.iloc[-1 - lb_days])
            if not (math.isfinite(c_last) and math.isfinite(c_prev) and c_last > 0 and c_prev > 0):
                failed_us_syms.add(inst_id)
                _time.sleep(0.1)
                continue
            ret60 = float(c_last / c_prev - 1.0)
            vol20 = float(c.pct_change().tail(vol_days).std())
            ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
            if (
                math.isfinite(ret60)
                and math.isfinite(vol20)
                and math.isfinite(ema20)
                and ret60 > 0
                and c_last > ema20
                and vol20 > 1e-9
            ):
                score = ret60 / vol20
                if math.isfinite(score):
                    target_entries.append((inst_id, ticker, float(live_px), score))
            _time.sleep(0.1)
        target_entries.sort(key=lambda x: (-x[3], x[0]))
        target_entries = target_entries[:top_k]

    target_syms = {x[0] for x in target_entries}

    if not us_staggered:
        us_exit_incomplete = False
        # 2) 平掉不在目标清单中的美股持仓
        for pk in list(us_open_keys):
            pos = acc["positions"].get(pk)
            if not pos:
                continue
            clean_sym = extract_us_rot_symbol(pk, pos)
            if clean_sym not in target_syms:
                if spy_healthy and clean_sym in failed_us_syms:
                    print(f"[美股动量轮动只读保护] {clean_sym} 本轮日线抓数失败，SPY 健康期间保留持仓，不误杀。")
                    continue
                px = _resolve_fresh_us_exit_px(pk, pos)
                if px is None:
                    us_exit_incomplete = True
                    print(
                        f"[美股动量轮动平仓告警] {pk} 无法获取新鲜现价（live_px_cache 与 1H 补拉均失败），"
                        "跳过本次平仓（禁止使用陈旧 last_price 假平仓），待行情恢复后重试。"
                    )
                    continue
                reason = f"SPY跌破EMA{spy_ema_len}触发空仓防守" if not spy_healthy else f"双周动量排名跌出Top{top_k}"
                _close_us_rot(portfolio, pk, px, reason, cfg, closed_this_run)

        # 3) 建仓新入选的强动量美股（1x 等权，受单仓保证金上限与账户级总保证金硬上限约束）
        eq = _calc_eq(acc)
        max_single_pct = float(cfg["accounts"]["okx"].get("max_single_margin_pct", 20.0)) / 100.0
        max_total_margin_pct = float(cfg["accounts"]["okx"].get("max_total_margin_pct", 60.0))
        max_total_margin = eq * max_total_margin_pct / 100.0
        slot_margin = round(min(eq * max_single_pct, (eq * 0.60) / max(top_k, 1)), 2)

        for inst_id, ticker, live_px, score in target_entries:
            if inst_id in acc["positions"]:
                continue
            if not math.isfinite(live_px) or live_px <= 0:
                continue
            used_margin = sum(float(p.get("margin_used", 0.0)) for p in acc["positions"].values())
            if used_margin + slot_margin > max_total_margin + 1e-6:
                print(
                    f"[美股动量轮动] 触发账户级总保证金硬上限"
                    f"（used={used_margin:.1f} + slot={slot_margin:.1f} > max={max_total_margin:.1f}），跳过 {ticker}"
                )
                continue
            if float(acc["cash"]) < slot_margin or slot_margin < 50.0:
                print(f"[美股动量轮动] 可用保证金不足（cash={acc['cash']:.1f} < {slot_margin:.1f}），跳过 {ticker}")
                continue
            notional = round(slot_margin * rot_lev, 2)
            acc["cash"] = round(float(acc["cash"]) - slot_margin, 2)
            now_iso = _now_bj().isoformat(timespec="seconds")
            acc["positions"][inst_id] = {
                "market": "okx_us_stock",
                "symbol": inst_id,
                "name": ticker,
                "asset_type": "perp",
                "side": "long",
                "entry_tag": US_ROT_ENTRY,
                "source_tag": US_ROT_SOURCE,
                "entry_time": now_iso,
                "entry_price": round(live_px, 6),
                "last_price": round(live_px, 6),
                "init_stop": round(live_px * 0.85, 6),
                "stop_price": round(live_px * 0.85, 6),
                "trail_stop": round(live_px * 0.85, 6),
                "init_risk": round(live_px * 0.15, 6),
                "extreme_price": round(live_px, 6),
                "adverse_price": round(live_px, 6),
                "be_moved": False,
                "partial_tp_done": True,
                "step_lock_level": 0,
                "leverage": rot_lev,
                "notional": notional,
                "margin_used": slot_margin,
                "unrealized_pnl": 0.0,
                "entry_rr": f"Score:{score:.1f}",
                "last_checked_ts": int(_time.time() * 1000),
            }
            _save_pf(portfolio)
            _send_push(
                f"【美股动量轮动建仓】{ticker} ({inst_id}) 多单",
                [
                    f"- **策略**：v5 双周风险调整动量 Top {top_k}（夏普动量得分 `{score:.2f}`，SPY 站上 EMA{spy_ema_len}）",
                    f"- **成交参考价**：`{_fmt_price(live_px)}`｜**名义仓位**：`{notional:.0f} USDT`（`{rot_lev:.1f}x` 保证金 `{slot_margin:.0f} USDT`）",
                ],
                portfolio=portfolio,
            )

        if not us_exit_incomplete:
            portfolio["us_rot_last_rebalance_date"] = today_ny_str
        else:
            print("[美股动量轮动] 存在缺新鲜现价未完成平仓，暂不更新 us_rot_last_rebalance_date，待下轮重试。")
        _save_pf(portfolio)
        print(f"[美股动量轮动] 本轮调仓完成，目标持仓：{[x[1] for x in target_entries]}")
        return

    # ==================== v6.1 美股交错双槽位（50% U0 + 50% U1，错峰 5 交易日） ====================
    us_open_by_tranche: Dict[str, List[str]] = {"U0": [], "U1": []}
    for pk in us_open_keys:
        if pk in acc["positions"]:
            tid = get_us_rot_tranche_id(pk, acc["positions"][pk])
            us_open_by_tranche[tid].append(pk)

    bear_exit_incomplete = False
    tranche_exit_incomplete: Dict[str, bool] = {"U0": False, "U1": False}

    # 2) 先统一执行卖出（释放现金）：SPY <= EMA60 时，U0/U1 全部槽位统一安全退出防守
    if not spy_healthy:
        def_reason = f"SPY跌破EMA{spy_ema_len}触发空仓防守"
        for pk in list(us_open_keys):
            pos = acc["positions"].get(pk)
            if not pos:
                continue
            px = _resolve_fresh_us_exit_px(pk, pos)
            if px is None:
                bear_exit_incomplete = True
                print(
                    f"[美股动量轮动平仓告警] {pk} 无法获取新鲜现价（live_px_cache 与 1H 补拉均失败），"
                    "跳过本次防守平仓（禁止使用陈旧 last_price 假平仓），待行情恢复后重试。"
                )
                continue
            _close_us_rot(portfolio, pk, px, def_reason, cfg, closed_this_run)
    else:
        for tid, is_due in (("U0", u0_due), ("U1", u1_due)):
            if not is_due:
                continue
            for pk in list(us_open_by_tranche[tid]):
                pos = acc["positions"].get(pk)
                if not pos:
                    continue
                clean_sym = extract_us_rot_symbol(pk, pos)
                if clean_sym not in target_syms:
                    if clean_sym in failed_us_syms:
                        print(f"[美股动量轮动只读保护] 槽位[{tid}] {clean_sym} 本轮日线抓数失败，SPY 健康期间保留持仓，不误杀。")
                        continue
                    px = _resolve_fresh_us_exit_px(pk, pos)
                    if px is None:
                        tranche_exit_incomplete[tid] = True
                        print(
                            f"[美股动量轮动平仓告警] 槽位[{tid}] {pk} 无法获取新鲜现价（live_px_cache 与 1H 补拉均失败），"
                            "跳过本次平仓（禁止使用陈旧 last_price 假平仓），待行情恢复后重试。"
                        )
                        continue
                    _close_us_rot(portfolio, pk, px, f"双周动量轮动[{tid}]排名跌出Top{top_k}", cfg, closed_this_run)

    # 3) 建仓到期槽位的新入选标的（50% U0 + 50% U1，每槽位 Top K，兼顾冷启动过渡与 60%/20% 保证金风控）
    if spy_healthy:
        eq = _calc_eq(acc)
        max_single_pct = float(cfg["accounts"]["okx"].get("max_single_margin_pct", 20.0)) / 100.0
        max_total_margin_pct = float(cfg["accounts"]["okx"].get("max_total_margin_pct", 60.0))
        max_total_margin = eq * max_total_margin_pct / 100.0
        max_single_margin = eq * max_single_pct
        us_target_cap = eq * (min(max_total_margin_pct, 60.0) / 100.0)
        tranche_target_cap = us_target_cap * 0.5
        slot_margin = round(min(max_single_margin * 0.5, tranche_target_cap / max(top_k, 1)), 2)

        def _open_us_tranche_targets(tranche_id: str) -> List[str]:
            tranche_positions = [
                (pk, p)
                for pk, p in acc["positions"].items()
                if str(p.get("market") or "") == "okx_us_stock"
                and get_us_rot_tranche_id(pk, p) == tranche_id
            ]
            held_syms = {extract_us_rot_symbol(pk, p) for pk, p in tranche_positions}
            open_count = len(tranche_positions)
            if open_count >= top_k:
                return []

            curr_tranche_margin = sum(float(p.get("margin_used", 0.0)) for _, p in tranche_positions)
            tranche_room = max(0.0, tranche_target_cap - curr_tranche_margin)
            entry_tag = f"{US_ROT_ENTRY}[{tranche_id}]"
            opened: List[str] = []

            for inst_id, ticker, live_px, score in target_entries:
                if open_count >= top_k:
                    break
                pos_key = make_us_rot_pos_key(inst_id, tranche_id)
                if inst_id in held_syms or pos_key in acc["positions"] or pos_key in closed_this_run:
                    continue
                if not math.isfinite(live_px) or live_px <= 0:
                    continue

                used_margin = sum(float(p.get("margin_used", 0.0)) for p in acc["positions"].values())
                account_room = max(0.0, max_total_margin - used_margin)
                sym_margin = sum(
                    float(p.get("margin_used", 0.0))
                    for pk_i, p in acc["positions"].items()
                    if str(p.get("market") or "") == "okx_us_stock"
                    and extract_us_rot_symbol(pk_i, p) == inst_id
                )
                single_sym_room = max(0.0, max_single_margin - sym_margin)
                avail_cash = max(0.0, float(acc["cash"]))

                actual_margin = round(min(slot_margin, tranche_room, account_room, single_sym_room, avail_cash), 2)
                min_acceptable = max(50.0, round(slot_margin * 0.5, 2))
                if actual_margin < min_acceptable:
                    print(
                        f"[美股动量轮动·{tranche_id}跳过] {ticker} 可用槽位保证金不足"
                        f"（slot={slot_margin:.1f}, tranche_room={tranche_room:.1f}, "
                        f"acc_room={account_room:.1f}, sym_room={single_sym_room:.1f}, cash={avail_cash:.1f}）"
                    )
                    continue

                notional = round(actual_margin * rot_lev, 2)
                acc["cash"] = round(float(acc["cash"]) - actual_margin, 2)
                tranche_room = max(0.0, tranche_room - actual_margin)
                now_iso = _now_bj().isoformat(timespec="seconds")
                acc["positions"][pos_key] = {
                    "market": "okx_us_stock",
                    "symbol": inst_id,
                    "tranche_id": tranche_id,
                    "name": ticker,
                    "asset_type": "perp",
                    "side": "long",
                    "entry_tag": entry_tag,
                    "source_tag": US_ROT_SOURCE,
                    "entry_time": now_iso,
                    "entry_price": round(live_px, 6),
                    "last_price": round(live_px, 6),
                    "init_stop": round(live_px * 0.85, 6),
                    "stop_price": round(live_px * 0.85, 6),
                    "trail_stop": round(live_px * 0.85, 6),
                    "init_risk": round(live_px * 0.15, 6),
                    "extreme_price": round(live_px, 6),
                    "adverse_price": round(live_px, 6),
                    "be_moved": False,
                    "partial_tp_done": True,
                    "step_lock_level": 0,
                    "leverage": rot_lev,
                    "notional": notional,
                    "margin_used": actual_margin,
                    "unrealized_pnl": 0.0,
                    "entry_rr": f"Score:{score:.1f}",
                    "last_checked_ts": int(_time.time() * 1000),
                }
                held_syms.add(inst_id)
                open_count += 1
                opened.append(ticker)
                _save_pf(portfolio)
                _send_push(
                    f"【美股动量轮动建仓】{ticker} ({inst_id}·{tranche_id}) 多单",
                    [
                        f"- **策略槽位**：{entry_tag}（v6.1 错峰双槽位 50%×2，Top {top_k}，夏普动量得分 `{score:.2f}`，SPY 站上 EMA{spy_ema_len}）",
                        f"- **成交参考价**：`{_fmt_price(live_px)}`｜**名义仓位**：`{notional:.0f} USDT`（`{rot_lev:.1f}x` 保证金 `{actual_margin:.0f} USDT`）",
                    ],
                    portfolio=portfolio,
                )
            return opened

        if u0_due:
            _open_us_tranche_targets("U0")
        if u1_due:
            _open_us_tranche_targets("U1")

    if u0_due:
        if not bear_exit_incomplete and not tranche_exit_incomplete["U0"]:
            portfolio["us_rot_last_rebalance_date"] = today_ny_str
            portfolio["us_rot_u0_last_rebalance_date"] = today_ny_str
        else:
            print("[美股动量轮动] 槽位[U0]存在缺新鲜现价未完成平仓，暂不更新 U0 调仓日期，待下轮重试。")
    if u1_due:
        if not bear_exit_incomplete and not tranche_exit_incomplete["U1"]:
            portfolio["us_rot_u1_last_rebalance_date"] = today_ny_str
        else:
            print("[美股动量轮动] 槽位[U1]存在缺新鲜现价未完成平仓，暂不更新 U1 调仓日期，待下轮重试。")
    _save_pf(portfolio)
    print(
        f"[美股动量轮动] 本轮双槽位调仓完成（U0到期={u0_due}｜U1到期={u1_due}），"
        f"目标持仓：{[x[1] for x in target_entries]}"
    )


def evaluate_a_share_market_gate_and_rs(
    a_targets: List[Dict[str, str]],
    cfg: Dict[str, Any],
) -> Tuple[bool, List[Tuple[Dict[str, str], pd.DataFrame, pd.DataFrame]]]:
    """
    v5 A 股大盘防守门控（沪深300 > EMA20 且 池内宽度 >= 40%）与 20 日横截面 RS 前 30% 筛选。
    一次性拉取并缓存 K 线，避免重复请求外部接口。
    """
    _fetch_a_klines = resolve("fetch_a_share_klines", fetch_a_share_klines)
    _compute_indicators = resolve("compute_indicators", compute_indicators)
    _split_confirmed = resolve("split_confirmed_and_live", split_confirmed_and_live)
    _time = resolve("time", time)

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
        df_b_d, _ = _fetch_a_klines(bench_code, "etf")
        if df_b_d is None or len(df_b_d) < max(25, rs_lb + 2):
            print(f"[A股防守门控告警] 无法拉取基准 {bench_code} 日线，安全起见本轮暂停 A 股新开仓（Fail-Safe）。")
            return False, []
        b_ind = _compute_indicators(df_b_d, cfg)
        b_closed, _ = _split_confirmed(b_ind)
        if len(b_closed) < rs_lb + 1:
            return False, []
        b_close = float(b_closed.iloc[-1]["close"])
        b_ema20 = float(b_closed.iloc[-1]["ema_mid"])
        b_prev = float(b_closed.iloc[-1 - rs_lb]["close"])
        if not (math.isfinite(b_close) and math.isfinite(b_ema20) and math.isfinite(b_prev) and b_close > 0 and b_prev > 0):
            print(f"[A股防守门控告警] 基准 {bench_code} 日线含非有限值，安全起见本轮暂停 A 股新开仓（Fail-Safe）。")
            return False, []
        bench_bull = b_close > b_ema20
        bench_ret20 = float(b_close / b_prev - 1.0)
        print(f"[A股防守门控] 基准 {bench_code} 收盘 {b_close:.3f} vs EMA20 {b_ema20:.3f}（20日涨跌 {bench_ret20*100:+.2f}%）")

    fetched: List[Tuple[Dict[str, str], pd.DataFrame, pd.DataFrame, bool, Optional[float]]] = []
    for item in a_targets:
        try:
            df_daily, df_ltf = _fetch_a_klines(item["code"], item["asset_type"])
            if df_daily is not None and df_ltf is not None and len(df_daily) >= max(25, rs_lb + 2):
                d_ind = _compute_indicators(df_daily, cfg)
                d_closed, _ = _split_confirmed(d_ind)
                if len(d_closed) >= rs_lb + 1:
                    d_close = float(d_closed.iloc[-1]["close"])
                    d_ema20 = float(d_closed.iloc[-1]["ema_mid"])
                    d_prev = float(d_closed.iloc[-1 - rs_lb]["close"])
                    if not (math.isfinite(d_close) and math.isfinite(d_ema20) and math.isfinite(d_prev) and d_close > 0 and d_prev > 0):
                        continue
                    above_ema20 = d_close > d_ema20
                    ret20 = float(d_close / d_prev - 1.0)
                    exc = (ret20 - bench_ret20) if bench_ret20 is not None else None
                    fetched.append((item, df_daily, df_ltf, above_ema20, exc))
        except Exception as exc_e:
            print(f"[A股扫描异常跳过] {item['code']}: {exc_e}")
        _time.sleep(0.2)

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


# ==================== v6/v6.1 新增：A 股双桶日线动量轮动（50%核心ETF双周 + 50%卫星龙头月度·支持S0/S1双子桶错峰） ====================
def _close_a_share_rotation_position(
    portfolio: Dict[str, Any],
    symbol: str,
    exit_price: float,
    reason: str,
    cfg: Dict[str, Any],
    closed_this_run: Set[str],
) -> bool:
    """
    平掉单笔 A 股日线轮动持仓（兼容原 6 位代码键与错峰子桶键 A_SHARE:{code}:S0/S1）：
    - 严格遵守 A 股 T+1（非 T+0 ETF 买入当日不可卖出，标记 pending_rot_exit 顺延至次交易日执行）；
    - 精确扣除买入万2.5 + 个股卖出万7.5 / ETF卖出万2.5，落盘 trades_history.csv（exit_category="动量轮动换仓"）并微信推送。
    返回 True 表示已实际平仓，False 表示被 T+1 拦截或无效跳过。
    """
    acc = portfolio["a_share"]
    pos_key = str(symbol)
    pos = acc["positions"].get(pos_key)
    if not pos or not math.isfinite(exit_price) or exit_price <= 0:
        return False

    clean_code = extract_a_share_code(pos_key, pos)
    tranche_id = str(pos.get("tranche_id") or "").strip().upper()
    if not tranche_id and pos_key.upper().endswith((":S0", ":S1")):
        tranche_id = pos_key.upper().rsplit(":", 1)[-1]
    disp_code = f"{clean_code}·{tranche_id}" if tranche_id else clean_code

    now_dt = resolve("now_bj", now_bj)()
    entry_dt = _parse_dt_in_tz(pos.get("entry_time"), BJ_TZ) or now_dt
    is_t0_etf = resolve("is_a_share_t0_etf", is_a_share_t0_etf)(clean_code, str(pos.get("name", "")))
    if (not is_t0_etf) and entry_dt.date() >= now_dt.date():
        pos["pending_rot_exit"] = reason
        resolve("save_portfolio", save_portfolio)(portfolio)
        print(f"[A股动量轮动T+1拦截] {pos.get('name', clean_code)} ({disp_code}) 买入当日不可卖出，原因「{reason}」已标记顺延至次交易日执行。")
        return False

    entry_price = float(pos["entry_price"])
    if not math.isfinite(entry_price) or entry_price <= 0:
        return False
    notional = float(pos["notional"])
    margin_used = float(pos["margin_used"])
    pnl_ratio = (exit_price - entry_price) / entry_price
    gross, fee, net, rom, unit = resolve("_calc_trade_pnl_and_fee", _calc_trade_pnl_and_fee)(
        "a_share", clean_code, pos, notional, margin_used, pnl_ratio, cfg
    )
    hours_held = max((now_dt - entry_dt).total_seconds() / 3600.0, 0.0)
    # trade_id 保留 pos_key（含 S0/S1 后缀），避免同日防守清仓同一只股票的两个子桶发生 CSV 去重碰撞
    row = {
        "trade_id": f"{pos_key}|{entry_dt.strftime('%Y-%m-%d %H:%M')}|{now_dt.strftime('%Y-%m-%d %H:%M')}|arot",
        "close_time": now_dt.strftime("%Y-%m-%d %H:%M"),
        "market": "a_share",
        "symbol": clean_code,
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
    del acc["positions"][pos_key]
    closed_this_run.add(pos_key)
    portfolio.setdefault("pending_trades", []).append(row)
    resolve("save_portfolio", save_portfolio)(portfolio)
    resolve("flush_pending_trades", flush_pending_trades)(portfolio)
    _fmt_price = resolve("fmt_price", fmt_price)
    resolve("send_wechat_push", send_wechat_push)(
        f"【A股动量轮动平仓】{pos['name']} ({disp_code})",
        [
            f"- **桶别**：{pos.get('entry_tag', 'A股日线动量轮动')}",
            f"- **原因**：{reason}",
            f"- **入场 / 平仓价**：`{_fmt_price(entry_price)}` → `{_fmt_price(exit_price)}`",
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
    v6/v6.1 A 股双桶日线动量轮动（50% 核心 ETF 双周轮动 + 50% 卫星龙头月度轮动·支持仅卫星 S0/S1 双子桶错峰）：
    - 始终刷新现有 A 股轮动持仓盯市浮盈浮亏（不走旧 60m 短线止损逻辑）；
    - 仅在 A 股开仓窗口执行 T+1 顺延平仓与独立调仓检查；
    - 开启 a_rot_sat_staggered_enabled 时，将 50% 卫星桶拆为 25% S0 + 25% S1（错开 a_rot_sat_tranche_offset_td=10 交易日），
      使用唯一键 A_SHARE:{code}:S0 / A_SHARE:{code}:S1 避免同名龙头跨子桶覆盖，历史无后缀键自动归属 S0；
    - S1 具备冷启动护栏（S0 首次激活或距 S0 不足 10 交易日时暂不激活 S1），避免上线首日同日满仓；
    - 卫星子桶支持 100 股整数手下单与 1 手向上容差（a_rot_sat_lot_overrun_tolerance），超限或现金不足自动顺延下一候选龙头；
    - 关闭 a_rot_sat_staggered_enabled 时，100% 退回原 v6 单卫星桶逻辑；
    - 共用 510300 > EMA60 大盘防守门控，跌破则全仓退出核心与卫星全部子桶持仓（严格 T+1 与停牌顺延）。
    """
    _fetch_a_daily = resolve("_fetch_a_share_daily_for_rotation", _fetch_a_share_daily_for_rotation)
    _is_a_rot = resolve("is_a_share_rotation_position", is_a_share_rotation_position)
    _is_a_entry = resolve("is_a_share_entry_time", is_a_share_entry_time)
    _close_a_rot = resolve("_close_a_share_rotation_position", _close_a_share_rotation_position)
    _now_bj = resolve("now_bj", now_bj)
    _count_td = resolve("count_trading_days", count_trading_days)
    _select_top_k = resolve("_select_a_share_bucket_top_k", _select_a_share_bucket_top_k)
    _calc_eq = resolve("calc_account_equity", calc_account_equity)
    _send_push = resolve("send_wechat_push", send_wechat_push)
    _save_pf = resolve("save_portfolio", save_portfolio)
    _fmt_price = resolve("fmt_price", fmt_price)
    _time = resolve("time", time)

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

    sat_staggered = bool(s.get("a_rot_sat_staggered_enabled", False))
    sat_tranche_offset_td = max(1, int(s.get("a_rot_sat_tranche_offset_td", 10)))
    sat_lot_overrun_tol = max(1.0, float(s.get("a_rot_sat_lot_overrun_tolerance", 1.20)))

    # 1) 刷新所有 A 股轮动持仓的盯市浮盈浮亏（按纯净 6 位代码缓存 K 线，避免 S0/S1 同股重复请求）
    kline_cache: Dict[str, Tuple[Optional[pd.DataFrame], Optional[float]]] = {}

    def _get_daily_and_px(code: str, asset_type: str) -> Tuple[Optional[pd.DataFrame], Optional[float]]:
        clean = extract_a_share_code(code)
        if clean not in kline_cache:
            try:
                kline_cache[clean] = _fetch_a_daily(clean, asset_type)
            except Exception as exc:
                print(f"[A股轮动拉取跳过] {clean}: {exc}")
                kline_cache[clean] = (None, None)
            _time.sleep(0.15)
        return kline_cache[clean]

    def _try_exit_a_rot(pos_key: str, atype: str, reason: str) -> None:
        pos = acc["positions"].get(pos_key)
        if not pos:
            return
        clean_code = extract_a_share_code(pos_key, pos)
        _, px = _get_daily_and_px(clean_code, atype)
        if px is None or not math.isfinite(float(px)) or float(px) <= 0:
            # 停牌或当日行情缺失：严禁按陈旧 last_price 虚假平仓，保留 pending_rot_exit 待复牌/行情恢复后再结算
            if pos.get("pending_rot_exit") != reason:
                pos["pending_rot_exit"] = reason
                _save_pf(portfolio)
            print(
                f"[A股动量轮动平仓顺延] {pos.get('name', clean_code)} ({pos_key}) 停牌或行情缺失，"
                f"保留 pending_rot_exit=「{reason}」待复牌/行情恢复后执行。"
            )
            return
        _close_a_rot(portfolio, pos_key, float(px), reason, cfg, closed_this_run)

    rot_open_keys = [pk for pk, p in acc["positions"].items() if _is_a_rot(p)]
    for pk in rot_open_keys:
        pos = acc["positions"][pk]
        clean_code = extract_a_share_code(pk, pos)
        atype = str(pos.get("asset_type") or ("etf" if clean_code.startswith(("5", "1")) else "stock"))
        _, px = _get_daily_and_px(clean_code, atype)
        if px is not None and math.isfinite(float(px)) and float(px) > 0:
            px_val = float(px)
            pos["last_price"] = round(px_val, 6)
            ep = float(pos["entry_price"])
            if math.isfinite(ep) and ep > 0:
                pnl_r = (px_val - ep) / ep
                pos["unrealized_pnl"] = round(max(float(pos["notional"]) * pnl_r, -float(pos["margin_used"])), 2)

    if not _is_a_entry():
        return

    # 2) 优先清算上一交易日因 T+1 或停牌/行情缺失顺延的待平仓轮动持仓
    for pk in list(rot_open_keys):
        pos = acc["positions"].get(pk)
        if not pos or not pos.get("pending_rot_exit"):
            continue
        clean_code = extract_a_share_code(pk, pos)
        atype = str(pos.get("asset_type") or ("etf" if clean_code.startswith(("5", "1")) else "stock"))
        _try_exit_a_rot(pk, atype, str(pos["pending_rot_exit"]))

    # 3) 检查核心桶（10d）与卫星桶（单桶 20d 或 S0/S1 双子桶 20d 错开 10d）各自的独立调仓周期
    dt_bj_now = _now_bj()
    today_bj_str = dt_bj_now.date().isoformat()

    def _is_date_due(last_str: Optional[str], rebal_td: int, label: str) -> bool:
        if not last_str:
            return True
        last_dt = _parse_dt_in_tz(last_str, BJ_TZ)
        if last_dt is None:
            return True
        td_since = _count_td(last_dt, dt_bj_now, market="a_share")
        if td_since < rebal_td:
            print(f"[A股双桶轮动] {label}距上次调仓({last_str})仅 {td_since}/{rebal_td} 个交易日，维持当前持仓。")
            return False
        return True

    core_due = _is_date_due(portfolio.get("a_rot_etf_last_rebalance_date"), core_rebal_td, "核心ETF桶")

    sat_due = False
    sat_s0_due = False
    sat_s1_due = False

    if not sat_staggered:
        sat_due = _is_date_due(portfolio.get("a_rot_stock_last_rebalance_date"), sat_rebal_td, "卫星龙头桶")
        if not core_due and not sat_due:
            return
        print(f"[A股双桶轮动] 触发调仓评估（核心ETF到期={core_due}｜卫星龙头到期={sat_due}）...")
    else:
        s0_last = str(
            portfolio.get("a_rot_stock_s0_last_rebalance_date")
            or portfolio.get("a_rot_stock_last_rebalance_date")
            or ""
        ).strip()
        s1_last = str(portfolio.get("a_rot_stock_s1_last_rebalance_date") or "").strip()
        sat_s0_due = _is_date_due(s0_last or None, sat_rebal_td, "卫星龙头桶[S0]")

        if s1_last:
            sat_s1_due = _is_date_due(s1_last, sat_rebal_td, "卫星龙头桶[S1]")
        else:
            # 冷启动护栏：S1 尚未首次激活时，若 S0 刚在本轮启动/调仓或距 S0 上次调仓不足 offset_td，本轮暂不激活 S1
            if sat_s0_due or not s0_last:
                sat_s1_due = False
                print(
                    f"[A股双桶轮动] 卫星龙头桶[S1]冷启动错峰保护：S0 本轮首次/到期调仓，"
                    f"S1 延后至满 {sat_tranche_offset_td} 个交易日后再激活。"
                )
            else:
                s0_dt = _parse_dt_in_tz(s0_last, BJ_TZ)
                td_since_s0 = _count_td(s0_dt, dt_bj_now, market="a_share") if s0_dt else 0
                if td_since_s0 < sat_tranche_offset_td:
                    sat_s1_due = False
                    print(
                        f"[A股双桶轮动] 卫星龙头桶[S1]冷启动错峰保护：距 S0 上次调仓({s0_last})仅 "
                        f"{td_since_s0}/{sat_tranche_offset_td} 个交易日，暂不激活。"
                    )
                else:
                    sat_s1_due = True
                    print(
                        f"[A股双桶轮动] 卫星龙头桶[S1]距 S0({s0_last})已满 "
                        f"{td_since_s0}/{sat_tranche_offset_td} 个交易日，触发首次错峰激活！"
                    )

        if not core_due and not sat_s0_due and not sat_s1_due:
            return
        print(
            f"[A股双桶轮动] 触发调仓评估（核心ETF到期={core_due}｜卫星S0到期={sat_s0_due}｜卫星S1到期={sat_s1_due}）..."
        )

    # 4) 共用大盘防守门控：510300 > EMA60
    df_bench, _ = _get_daily_and_px(bench_code, "etf")
    if df_bench is None or len(df_bench) < bench_ema_len + 2:
        print(f"[A股双桶轮动告警] 无法获取完整基准 {bench_code} 日线（需 >= {bench_ema_len + 2} 根），本轮跳过调仓（Fail-Safe）。")
        return

    bench_ema = float(df_bench["close"].astype(float).ewm(span=bench_ema_len, adjust=False).mean().iloc[-1])
    bench_close = float(df_bench["close"].astype(float).iloc[-1])
    if not (math.isfinite(bench_close) and math.isfinite(bench_ema) and bench_close > 0 and bench_ema > 0):
        print(f"[A股双桶轮动告警] 基准 {bench_code} 日线含非有限值，本轮跳过调仓（Fail-Safe）。")
        return
    bench_healthy = bench_close > bench_ema
    print(f"[A股双桶轮动] 基准 {bench_code} 收盘 {bench_close:.3f} vs EMA{bench_ema_len} {bench_ema:.3f} -> {'多头开启' if bench_healthy else '全仓空仓防守'}")

    failed_a_codes: Set[str] = set()

    def _score_pool(pool_items: List[Dict[str, str]]) -> List[Tuple[Dict[str, str], float, float]]:
        scored: List[Tuple[Dict[str, str], float, float]] = []
        for item in pool_items:
            code = str(item["code"])
            atype = str(item.get("asset_type") or ("etf" if code.startswith(("5", "1")) else "stock"))
            df_d, live_px = _get_daily_and_px(code, atype)
            if (
                df_d is None
                or live_px is None
                or not math.isfinite(float(live_px))
                or float(live_px) <= 0
                or len(df_d) < lb_days + 2
            ):
                failed_a_codes.add(code)
                continue
            c = df_d["close"].astype(float)
            c_last = float(c.iloc[-1])
            c_prev = float(c.iloc[-1 - lb_days])
            if not (math.isfinite(c_last) and math.isfinite(c_prev) and c_last > 0 and c_prev > 0):
                failed_a_codes.add(code)
                continue
            ret60 = float(c_last / c_prev - 1.0)
            vol20 = float(c.pct_change().tail(vol_days).std())
            ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
            if (
                math.isfinite(ret60)
                and math.isfinite(vol20)
                and math.isfinite(ema20)
                and ret60 > 0.0
                and c_last > ema20
                and vol20 > 1e-9
            ):
                score = ret60 / vol20
                if math.isfinite(score):
                    scored.append((item, float(live_px), score))
        return scored

    def _select_sat_tranche_targets(
        ranked_scored: List[Tuple[Dict[str, str], float, float]],
        held_codes: Set[str],
        slot_cap: float,
        tranche_id: str,
    ) -> List[Tuple[Dict[str, str], float, float]]:
        """在单个卫星子桶内按动量排序选股：同行业限 1，且对未持有的高价股前置检验 1 手容差上限并自动顺延。"""
        max_lot_cost = slot_cap * sat_lot_overrun_tol
        picked: List[Tuple[Dict[str, str], float, float]] = []
        sector_counts: Dict[str, int] = {}
        for item, live_px, score in ranked_scored:
            code = str(item["code"])
            name = str(item.get("name") or code)
            sector = str(item.get("sector") or "").strip()
            if sat_max_per_sector > 0 and sector and sector_counts.get(sector, 0) >= sat_max_per_sector:
                continue
            if code not in held_codes:
                one_lot = float(live_px) * 100.0
                if one_lot > max_lot_cost:
                    print(
                        f"[A股双桶轮动·{tranche_id}高价股顺延] {name}({code}) 1手金额 {one_lot:,.0f} 元 "
                        f"超过单槽容差上限 {max_lot_cost:,.0f} 元（单槽 {slot_cap:,.0f} × {sat_lot_overrun_tol:.2f}），自动顺延下一候选。"
                    )
                    continue
            picked.append((item, live_px, score))
            if sector:
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
            if len(picked) >= sat_top_k:
                break
        return picked

    core_open_now = [pk for pk, p in acc["positions"].items() if str(p.get("source_tag") or "") == A_ROT_CORE_SOURCE]
    sat_open_now = [pk for pk, p in acc["positions"].items() if str(p.get("source_tag") or "") == A_ROT_SAT_SOURCE]
    sat_open_by_tranche: Dict[str, List[str]] = {"S0": [], "S1": []}
    for pk in sat_open_now:
        tid = get_a_share_sat_tranche_id(pk, acc["positions"][pk])
        sat_open_by_tranche[tid].append(pk)

    core_targets: List[Tuple[Dict[str, str], float, float]] = []
    sat_targets: List[Tuple[Dict[str, str], float, float]] = []
    sat_scored_sorted: List[Tuple[Dict[str, str], float, float]] = []
    sat_tranche_targets: Dict[str, List[Tuple[Dict[str, str], float, float]]] = {"S0": [], "S1": []}

    if bench_healthy:
        if core_due:
            core_targets = _select_top_k(_score_pool(core_pool), core_top_k, max_per_sector=None)
        if not sat_staggered:
            if sat_due:
                sat_targets = _select_top_k(_score_pool(sat_pool), sat_top_k, max_per_sector=sat_max_per_sector)
        elif sat_s0_due or sat_s1_due:
            sat_scored_sorted = sorted(
                _score_pool(sat_pool),
                key=lambda x: (-float(x[2]), str(x[0]["code"])),
            )
            tranche_weight = sat_weight * 0.5
            est_slot_cap = (_calc_eq(acc) * tranche_weight) / float(max(sat_top_k, 1))
            for tid, is_due in (("S0", sat_s0_due), ("S1", sat_s1_due)):
                if not is_due:
                    continue
                held_codes = {
                    extract_a_share_code(pk, acc["positions"][pk])
                    for pk in sat_open_by_tranche[tid]
                    if pk in acc["positions"]
                }
                sat_tranche_targets[tid] = _select_sat_tranche_targets(
                    sat_scored_sorted, held_codes, est_slot_cap, tid
                )

    # 5) 先统一执行卖出（释放现金）：若 510300 <= EMA60，核心与卫星全部子桶统一退出防守（严格 T+1，停牌/缺价自动顺延）
    if not bench_healthy:
        def_reason = f"510300跌破EMA{bench_ema_len}触发空仓防守"
        for pk in list(core_open_now) + list(sat_open_now):
            pos = acc["positions"].get(pk)
            if not pos:
                continue
            clean_code = extract_a_share_code(pk, pos)
            atype = str(pos.get("asset_type") or ("etf" if clean_code.startswith(("5", "1")) else "stock"))
            _try_exit_a_rot(pk, atype, def_reason)
    else:
        if core_due:
            core_target_codes = {str(x[0]["code"]) for x in core_targets}
            for pk in list(core_open_now):
                clean_code = extract_a_share_code(pk, acc["positions"].get(pk))
                if clean_code not in core_target_codes:
                    if clean_code in failed_a_codes:
                        print(f"[A股双桶轮动只读保护] 核心ETF {clean_code} 本轮抓数失败，大盘健康期间保留持仓，不写入待卖。")
                        continue
                    _try_exit_a_rot(pk, "etf", f"核心ETF双周轮动跌出Top{core_top_k}")
        if not sat_staggered:
            if sat_due:
                sat_target_codes = {str(x[0]["code"]) for x in sat_targets}
                for pk in list(sat_open_now):
                    clean_code = extract_a_share_code(pk, acc["positions"].get(pk))
                    if clean_code not in sat_target_codes:
                        if clean_code in failed_a_codes:
                            print(f"[A股双桶轮动只读保护] 卫星龙头 {clean_code} 本轮抓数失败，大盘健康期间保留持仓，不写入待卖。")
                            continue
                        _try_exit_a_rot(pk, "stock", f"卫星龙头月度轮动跌出Top{sat_top_k}")
        else:
            for tid, is_due in (("S0", sat_s0_due), ("S1", sat_s1_due)):
                if not is_due:
                    continue
                target_codes = {str(x[0]["code"]) for x in sat_tranche_targets[tid]}
                for pk in list(sat_open_by_tranche[tid]):
                    if pk not in acc["positions"]:
                        continue
                    clean_code = extract_a_share_code(pk, acc["positions"].get(pk))
                    if clean_code not in target_codes:
                        if clean_code in failed_a_codes:
                            print(f"[A股双桶轮动只读保护] 卫星龙头[{tid}] {clean_code} 本轮抓数失败，大盘健康期间保留持仓，不写入待卖。")
                            continue
                        _try_exit_a_rot(pk, "stock", f"卫星龙头月度轮动[{tid}]跌出Top{sat_top_k}")

    # 6) 建仓新入选标的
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
        total_eq = _calc_eq(acc)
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
            if not math.isfinite(live_px) or live_px <= 0:
                rem = max(rem - 1, 1)
                continue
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
            now_iso = _now_bj().isoformat(timespec="seconds")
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
                "last_checked_ts": int(_time.time() * 1000),
            }
            _save_pf(portfolio)
            _send_push(
                f"【A股动量轮动建仓】{name} ({code})",
                [
                    f"- **策略桶**：{entry_tag}（行业 `{sector or '宽基'}`，动量得分 `{score:.2f}`，510300 > EMA{bench_ema_len}）",
                    f"- **成交参考价**：`{_fmt_price(live_px)}`｜**买入金额**：`{notional:,.0f} 元`（占比 `{notional / max(total_eq, 1e-9) * 100:.1f}%`）",
                ],
                portfolio=portfolio,
            )
            rem = max(rem - 1, 1)

    def _open_sat_tranche_targets(
        tranche_id: str,
        ranked_scored: List[Tuple[Dict[str, str], float, float]],
        tranche_weight: float,
    ) -> List[str]:
        """在指定卫星子桶（S0 / S1）内建仓：100 股整数手 + 单手超容差/现金不足自动顺延下一候选龙头。"""
        tranche_positions = [
            (pk, p)
            for pk, p in acc["positions"].items()
            if str(p.get("source_tag") or "") == A_ROT_SAT_SOURCE
            and get_a_share_sat_tranche_id(pk, p) == tranche_id
        ]
        held_codes: Set[str] = {extract_a_share_code(pk, p) for pk, p in tranche_positions}
        sector_counts: Dict[str, int] = {}
        for _, p in tranche_positions:
            sec = str(p.get("sector") or "").strip()
            if sec:
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
        open_count = len(tranche_positions)
        if open_count >= sat_top_k:
            return []

        total_eq = _calc_eq(acc)
        tranche_target_cap = total_eq * tranche_weight
        curr_tranche_val = sum(
            float(p["margin_used"]) + float(p.get("unrealized_pnl", 0.0))
            for _, p in tranche_positions
        )
        bucket_room = max(0.0, tranche_target_cap - curr_tranche_val)
        slot_cap = tranche_target_cap / float(max(sat_top_k, 1))
        max_lot_cost = slot_cap * sat_lot_overrun_tol
        entry_tag = f"卫星龙头月度轮动[{tranche_id}]"
        opened_labels: List[str] = []

        for item, live_px, score in ranked_scored:
            if open_count >= sat_top_k:
                break
            if not math.isfinite(live_px) or live_px <= 0:
                continue
            code = str(item["code"])
            name = str(item.get("name") or code)
            sector = str(item.get("sector") or "").strip()
            pos_key = make_a_share_sat_pos_key(code, tranche_id)
            if code in held_codes or pos_key in acc["positions"] or pos_key in closed_this_run:
                continue
            if sat_max_per_sector > 0 and sector and sector_counts.get(sector, 0) >= sat_max_per_sector:
                continue

            one_lot = float(live_px) * 100.0
            max_cash = float(acc["cash"]) * 0.99
            if one_lot > max_lot_cost:
                print(
                    f"[A股双桶轮动·{tranche_id}跳过] {name}({code}) 1手金额 {one_lot:,.0f} 元 "
                    f"超单槽容差上限 {max_lot_cost:,.0f} 元，顺延下一候选。"
                )
                continue
            if one_lot > max_cash:
                print(
                    f"[A股双桶轮动·{tranche_id}跳过] {name}({code}) 可用现金 {max_cash:,.0f} 元 "
                    f"不足购买 1 手（{one_lot:,.0f} 元），顺延下一候选。"
                )
                continue

            rem_slots = max(sat_top_k - open_count, 1)
            slot_budget = min(slot_cap, bucket_room / float(rem_slots), max_cash)
            raw_lots = int(math.floor(slot_budget / one_lot))
            if raw_lots >= 1:
                lots = raw_lots
            elif one_lot <= max_lot_cost and one_lot <= max_cash and one_lot <= (bucket_room / float(rem_slots)) * sat_lot_overrun_tol:
                lots = 1
            else:
                print(
                    f"[A股双桶轮动·{tranche_id}跳过] {name}({code}) 子桶余量不足 1 手"
                    f"（room={bucket_room:,.0f}, 1手={one_lot:,.0f}），顺延下一候选。"
                )
                continue

            shares = lots * 100
            notional = round(shares * float(live_px), 2)
            if notional < 3000.0:
                print(f"[A股双桶轮动·{tranche_id}跳过] {name}({code}) 买入金额过小（notional={notional:.0f}），顺延下一候选。")
                continue

            acc["cash"] = round(float(acc["cash"]) - notional, 2)
            bucket_room = max(0.0, bucket_room - notional)
            now_iso = _now_bj().isoformat(timespec="seconds")
            acc["positions"][pos_key] = {
                "market": "a_share",
                "symbol": code,
                "tranche_id": tranche_id,
                "shares": shares,
                "name": name,
                "asset_type": str(item.get("asset_type") or "stock"),
                "sector": sector,
                "side": "long",
                "entry_tag": entry_tag,
                "source_tag": A_ROT_SAT_SOURCE,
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
                "last_checked_ts": int(_time.time() * 1000),
            }
            held_codes.add(code)
            if sector:
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
            open_count += 1
            opened_labels.append(f"{name}({sector})")
            _save_pf(portfolio)
            _send_push(
                f"【A股动量轮动建仓】{name} ({code}·{tranche_id})",
                [
                    f"- **策略桶**：{entry_tag}（行业 `{sector or '宽基'}`，动量得分 `{score:.2f}`，510300 > EMA{bench_ema_len}）",
                    f"- **成交参考价**：`{_fmt_price(live_px)}`｜**买入数量**：`{shares} 股`（`{lots}` 手）｜**买入金额**：`{notional:,.0f} 元`（占比 `{notional / max(total_eq, 1e-9) * 100:.1f}%`）",
                ],
                portfolio=portfolio,
            )
        return opened_labels

    if bench_healthy:
        if core_due:
            _open_bucket_targets(core_targets, core_weight, core_top_k, A_ROT_CORE_SOURCE, A_ROT_CORE_ENTRY)
        if not sat_staggered:
            if sat_due:
                _open_bucket_targets(sat_targets, sat_weight, sat_top_k, A_ROT_SAT_SOURCE, A_ROT_SAT_ENTRY)
        else:
            tranche_weight = sat_weight * 0.5
            if sat_s0_due:
                _open_sat_tranche_targets("S0", sat_scored_sorted, tranche_weight)
            if sat_s1_due:
                _open_sat_tranche_targets("S1", sat_scored_sorted, tranche_weight)

    if core_due:
        portfolio["a_rot_etf_last_rebalance_date"] = today_bj_str
    if not sat_staggered:
        if sat_due:
            portfolio["a_rot_stock_last_rebalance_date"] = today_bj_str
    else:
        if sat_s0_due:
            portfolio["a_rot_stock_last_rebalance_date"] = today_bj_str
            portfolio["a_rot_stock_s0_last_rebalance_date"] = today_bj_str
        if sat_s1_due:
            portfolio["a_rot_stock_s1_last_rebalance_date"] = today_bj_str
    _save_pf(portfolio)

    if not sat_staggered:
        sat_labels = [f"{x[0]['name']}({x[0].get('sector', '')})" for x in sat_targets]
        print(
            f"[A股双桶轮动] 本轮调仓完成｜核心ETF目标：{[x[0]['name'] for x in core_targets]}｜"
            f"卫星龙头目标：{sat_labels}"
        )
    else:
        s0_labels = [f"{x[0]['name']}({x[0].get('sector', '')})" for x in sat_tranche_targets["S0"]]
        s1_labels = [f"{x[0]['name']}({x[0].get('sector', '')})" for x in sat_tranche_targets["S1"]]
        print(
            f"[A股双桶轮动] 本轮调仓完成｜核心ETF目标：{[x[0]['name'] for x in core_targets]}｜"
            f"卫星S0目标：{s0_labels}｜卫星S1目标：{s1_labels}"
        )


def main() -> None:
    _load_config = resolve("load_config", load_config)
    _init_or_load_portfolio = resolve("init_or_load_portfolio", init_or_load_portfolio)
    _flush_pending_trades = resolve("flush_pending_trades", flush_pending_trades)
    _send_wechat_push = resolve("send_wechat_push", send_wechat_push)
    _save_portfolio = resolve("save_portfolio", save_portfolio)
    _discover_okx_targets = resolve("discover_okx_targets", discover_okx_targets)
    _get_macro_bull_flags = resolve("get_macro_bull_flags", get_macro_bull_flags)
    _fetch_okx_candles = resolve("fetch_okx_candles", fetch_okx_candles)
    _manage_open_position = resolve("manage_open_position", manage_open_position)
    _run_us_rot = resolve("run_us_stock_daily_rotation", run_us_stock_daily_rotation)
    _is_us_entry = resolve("is_us_stock_entry_time", is_us_stock_entry_time)
    _now_ny = resolve("now_ny", now_ny)
    _now_bj = resolve("now_bj", now_bj)
    _extract_okx_base = resolve("extract_okx_base", extract_okx_base)
    _evaluate_entry_signal = resolve("evaluate_entry_signal", evaluate_entry_signal)
    _open_paper_position = resolve("open_paper_position", open_paper_position)
    _is_a_trading = resolve("is_a_share_trading_time", is_a_share_trading_time)
    _is_a_rot = resolve("is_a_share_rotation_position", is_a_share_rotation_position)
    _fetch_a_klines = resolve("fetch_a_share_klines", fetch_a_share_klines)
    _run_a_dual_rot = resolve("run_a_share_dual_daily_rotation", run_a_share_dual_daily_rotation)
    _discover_a_targets = resolve("discover_a_share_targets", discover_a_share_targets)
    _is_a_entry = resolve("is_a_share_entry_time", is_a_share_entry_time)
    _eval_a_gate_rs = resolve("evaluate_a_share_market_gate_and_rs", evaluate_a_share_market_gate_and_rs)
    _generate_weekly_report = resolve("generate_weekly_report", generate_weekly_report)
    _time = resolve("time", time)
    _base_dir = resolve("BASE_DIR", BASE_DIR)

    cfg = _load_config()
    portfolio = _init_or_load_portfolio(cfg)
    _flush_pending_trades(portfolio)
    closed_this_run: Set[str] = set()

    if os.environ.get("TEST_PUSH", "false").lower() == "true":
        _send_wechat_push(
            "【v6 双桶轮动版部署成功】交易雷达已就绪",
            [
                "- **A股双桶轮动**：50% 核心 ETF 双周轮动 + 50% 卫星龙头月度轮动（同行业限 1 只，510300 > EMA60 防守）",
                "- **美股/币圈 v5**：美股双周日线动量轮动（1x）+ 币圈 4H/1D EMA60 顺排过滤",
                "- **风控与账本**：严格 T+1 顺延、真实税费、原子写盘与实时看板同步",
            ],
            portfolio=portfolio,
        )
        _save_portfolio(portfolio)
        return

    print("[1/2] 正在扫描 OKX 美股全量 & 币圈 Top40...")
    us_targets, crypto_targets = _discover_okx_targets(cfg)
    spy_bull, btc_bull = _get_macro_bull_flags(cfg, us_targets)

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
            df_pos_ltf = _fetch_okx_candles(sym, bar=pos_bar, limit=100)
            if df_pos_ltf is not None:
                _manage_open_position(portfolio, "okx", sym, df_pos_ltf, cfg, closed_this_run)
        except Exception as exc:
            print(f"[OKX持仓异常跳过] {sym}: {exc}")
            traceback.print_exc()
        _time.sleep(0.15)

    if us_mode == "daily_momentum_rotation":
        try:
            _run_us_rot(portfolio, us_targets, cfg, closed_this_run)
        except Exception as exc:
            print(f"[美股动量轮动异常跳过] {exc}")
            traceback.print_exc()

    us_entry_open = _is_us_entry(cfg)
    us_win = cfg["strategy"].get("us_stock_entry_window_ny", ["10:15", "15:30"])
    if not us_entry_open:
        print(f"[OKX美股] 当前美东时间 {_now_ny().strftime('%a %H:%M')}，非美股常规盘开仓窗口（{us_win[0]}–{us_win[1]}），仅盯已有持仓。")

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
            if market == "okx_us_stock" and not _is_us_entry(cfg):
                break
            try:
                base_sym = _extract_okx_base(inst_id)
                allow_short_here = base_allow_short
                if market == "okx_us_stock":
                    if spy_bull or (base_sym in CRYPTO_LINKED_US_STOCKS and btc_bull):
                        allow_short_here = False
                    df_ltf = _fetch_okx_candles(inst_id, bar="1H", limit=100)
                    df_htf = _fetch_okx_candles(inst_id, bar="4H", limit=80)
                    min_sp = us_min_stop
                    max_ema_dist = float(us_max_ema_dist) if us_max_ema_dist is not None else None
                    req_ema_align = False
                else:
                    if btc_bull:
                        allow_short_here = False
                    df_ltf = _fetch_okx_candles(inst_id, bar=crypto_ltf_bar, limit=100)
                    df_htf = _fetch_okx_candles(inst_id, bar=crypto_htf_bar, limit=100)
                    min_sp = crypto_min_stop
                    max_ema_dist = None
                    req_ema_align = crypto_ema_align

                if df_ltf is not None and df_htf is not None:
                    sig = _evaluate_entry_signal(
                        df_ltf,
                        df_htf,
                        allow_short_here,
                        cfg,
                        min_stop_pct=min_sp,
                        max_ema10_atr_dist=max_ema_dist,
                        require_htf_ema_align=req_ema_align,
                    )
                    if sig:
                        if _open_paper_position(portfolio, "okx", market, inst_id, base_sym, src_tag, sig, cfg, asset_type="perp"):
                            new_entries_this_run += 1
            except Exception as exc:
                print(f"[OKX扫描异常跳过] {inst_id}: {exc}")
            _time.sleep(0.15)

    if _is_a_trading():
        a_mode = str(cfg["strategy"].get("a_share_strategy_mode", "intraday_60m"))
        if a_mode == "dual_daily_rotation":
            print("[2/2] 正在执行 A 股双桶日线动量轮动（50% 核心ETF双周 + 50% 卫星龙头月度）...")
            # 兼容旧版 60m 手动/历史持仓：非轮动持仓仍按原 60m 止损逻辑管理，绝不误删
            for code_sym in list(portfolio["a_share"]["positions"].keys()):
                pos = portfolio["a_share"]["positions"].get(code_sym)
                if not pos or _is_a_rot(pos):
                    continue  # 轮动持仓由 run_a_share_dual_daily_rotation 统一盯市与调仓
                try:
                    asset_type = str(pos.get("asset_type") or ("etf" if code_sym.startswith(("5", "1")) else "stock"))
                    _, df_ltf = _fetch_a_klines(code_sym, asset_type)
                    if df_ltf is not None:
                        _manage_open_position(portfolio, "a_share", code_sym, df_ltf, cfg, closed_this_run)
                except Exception as exc:
                    print(f"[A股旧持仓管理异常跳过] {code_sym}: {exc}")
                    traceback.print_exc()
                _time.sleep(0.2)
            try:
                _run_a_dual_rot(portfolio, cfg, closed_this_run)
            except Exception as exc:
                print(f"[A股双桶动量轮动异常跳过] {exc}")
                traceback.print_exc()
        else:
            print("[2/2] 正在扫描 A 股核心自选 & 沪深300活跃龙头 & 全市场热点 ETF...")
            a_targets = _discover_a_targets(cfg)
            a_target_map = {t["code"]: t for t in a_targets}

            for code_sym in list(portfolio["a_share"]["positions"].keys()):
                try:
                    asset_type = a_target_map.get(code_sym, {}).get("asset_type", "etf" if code_sym.startswith(("5", "1")) else "stock")
                    _, df_ltf = _fetch_a_klines(code_sym, asset_type)
                    if df_ltf is not None:
                        _manage_open_position(portfolio, "a_share", code_sym, df_ltf, cfg, closed_this_run)
                except Exception as exc:
                    print(f"[A股持仓异常跳过] {code_sym}: {exc}")
                    traceback.print_exc()
                _time.sleep(0.2)

            a_ok_cnt = 0
            a_sig_cnt = 0
            a_max_dist_val = float(a_max_ema_dist) if a_max_ema_dist is not None else None
            if _is_a_entry():
                gate_ok, qualified_a = _eval_a_gate_rs(a_targets, cfg)
                a_ok_cnt = len(qualified_a)
                if gate_ok:
                    for item, df_daily, df_ltf in qualified_a:
                        if not _is_a_entry():
                            print("[A股开仓窗口已关闭] 跳过剩余新开仓扫描。")
                            break
                        code_sym = item["code"]
                        if code_sym in portfolio["a_share"]["positions"] or code_sym in closed_this_run:
                            continue
                        try:
                            sig = _evaluate_entry_signal(
                                df_ltf,
                                df_daily,
                                False,
                                cfg,
                                same_slot_vol=True,
                                max_ema10_atr_dist=a_max_dist_val,
                            )
                            if sig:
                                a_sig_cnt += 1
                                _open_paper_position(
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
    dt = _now_bj()
    iso_week = f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}"
    force_weekly = os.environ.get("WEEKLY_REPORT", "false").lower() == "true"
    is_sunday_window = (dt.weekday() == 6 and dt.hour >= 20)
    if force_weekly or (is_sunday_window and portfolio.get("last_weekly_report_week") != iso_week):
        _generate_weekly_report(portfolio)
        if is_sunday_window:
            portfolio["last_weekly_report_week"] = iso_week

    _save_portfolio(portfolio)
    try:
        import dashboard
        dashboard.refresh_dashboard(portfolio, _base_dir)
    except Exception as exc:
        print(f"[Dashboard Refresh Warning] {exc}")
    print("本轮扫描与模拟盘记账完成。")
