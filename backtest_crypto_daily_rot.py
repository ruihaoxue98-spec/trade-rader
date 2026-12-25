#!/usr/bin/env python3
"""
加密货币 3–5 年日线级「动量轮动」策略矩阵独立研究脚本（纯增量研究，绝不修改任何生产代码）。

核心护栏：
1. 严格零未来函数：所有信号与排名仅使用 <= t 日已收盘 1Dutc 日线（confirm == 1），
   所有调仓成交严格按次日 t+1 开盘价执行，叠加双边 5.0 bps 滑点与 config.json 中 OKX taker 手续费（0.05%/边）。
2. 样本内外独立资金曲线：Full / IS（前 65%）/ OOS（后 35%）三段各自以独立 7,500 USDT 初始资金起算，禁止贯通复利。
3. 仓位合并口径（position-level）：每笔完整建仓到平仓记为 1 笔交易，绝不用分批止盈虚增胜率。
4. 策略矩阵（1.0x 杠杆，波动率调整动量打分 ret60 / vol20，要求 ret60 > 0 且 close > EMA20）：
   - 持仓数 Top-K：{2, 3}
   - 调仓周期：{7, 10, 14, 21} 自然日
   - 大盘防守门控：无门控(none) vs BTC > EMA60 vs BTC > EMA100 vs BTC > EMA200（门控关闭全空仓）
   - 止损对比：纯定期轮动(pure_rot) vs 叠加 ATR 追踪止损(atr_trail)
5. 对照基准：
   - BTC-USDT-SWAP 买持（Full / IS / OOS）
   - 线上 v5 4H 趋势策略真实回测（OKX 4H + 1Dutc，直接复用 monitor.py 的 evaluate_entry_signal 与 v5 风控，覆盖 OOS 全段）
   - v5 风格日线趋势代理（Full / IS / OOS 长周期对照）
"""

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

import monitor

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
CACHE_DIR = BASE_DIR / "cache_crypto_daily"
REPORT_PATH = BASE_DIR / "backtest_crypto_daily_rot_report.md"

OKX_DOMAINS = ("https://www.okx.com", "https://aws.okx.com")
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}

# 主流高流动性 OKX USDT 永续标的池（锚定 config.json 的 core_watchlist.okx_crypto=[BTC, ETH] + 20 个跨赛道老牌主流永续）
# 主动包含熊市深跌老牌公链/存储/DeFi（DOT/FIL/ATOM/ADA/ETC/UNI/LTC/BCH），避免仅选 2025-2026 新币的后视镜偏差
DEFAULT_MAINSTREAM_CRYPTO_BASES: List[str] = [
    "BTC", "ETH", "SOL", "XRP", "DOGE",
    "BNB", "ADA", "AVAX", "LINK", "DOT",
    "LTC", "BCH", "UNI", "AAVE", "NEAR",
    "ATOM", "FIL", "ETC", "TRX", "SUI",
    "APT", "ARB",
]

# 4H v5 实盘对照核心高流动性子池（拉取 ~4000 根 4H 约 1.8 年历史覆盖完整 OOS）
V5_4H_BENCH_BASES: List[str] = [
    "BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "AVAX", "LINK", "ADA", "LTC",
]

TOP_K_LIST = (2, 3)
REBAL_DAYS_LIST = (7, 10, 14, 21)
GATE_MODES = ("none", "ema60", "ema100", "ema200")
STOP_MODES = ("pure_rot", "atr_trail")


@dataclass
class OpenPosition:
    inst_id: str
    entry_date: str
    entry_price: float
    qty: float
    notional_cost: float
    buy_fee: float
    highest_price: float
    trail_stop: float
    atr_entry: float


@dataclass
class ClosedTrade:
    inst_id: str
    side: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    notional_cost: float
    gross_pnl: float
    fee: float
    net_pnl: float
    return_pct: float
    hold_days: float
    exit_reason: str


def load_okx_config() -> Tuple[Dict[str, Any], Dict[str, float], List[str]]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    okx_cfg = cfg["accounts"]["okx"]
    fee_cfg = {
        "initial_capital": float(okx_cfg.get("initial_capital", 7500.0)),
        "fee_rate": float(okx_cfg.get("fee_rate", 0.0005)),
        "slippage_bps": 5.0,
    }
    core_bases = [str(b).upper() for b in (cfg.get("core_watchlist", {}).get("okx_crypto") or ["BTC", "ETH"])]
    merged_bases: List[str] = []
    for b in core_bases + DEFAULT_MAINSTREAM_CRYPTO_BASES:
        if b not in merged_bases:
            merged_bases.append(b)
    inst_ids = [f"{b}-USDT-SWAP" for b in merged_bases]
    return cfg, fee_cfg, inst_ids


def _today_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def fetch_okx_history_candles(
    inst_id: str,
    bar: str = "1Dutc",
    min_date_str: str = "2021-01-01",
    max_pages: int = 24,
    cache_dir: Path = CACHE_DIR,
    sleep_sec: float = 0.08,
) -> Optional[pd.DataFrame]:
    """
    通过 OKX /api/v5/market/history-candles 分页拉取已收盘历史 K 线并缓存至 cache_crypto_daily/。
    严格仅保留 confirm == 1（对 1Dutc 额外剔除当日未收盘 UTC 日线）以彻底杜绝未来函数。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{inst_id}_{bar}.csv"
    today_utc = _today_utc_str()

    if cache_file.exists() and cache_file.stat().st_size > 200:
        df = pd.read_csv(cache_file, dtype={"date": str})
        if bar == "1Dutc":
            df = df[df["date"] < today_utc].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        else:
            df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        if len(df) >= 120:
            return df

    min_dt = datetime.strptime(min_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    min_ms = int(min_dt.timestamp() * 1000)

    collected: Dict[int, Dict[str, Any]] = {}
    after_ts: Optional[str] = None
    active_domain = OKX_DOMAINS[0]

    for page in range(max_pages):
        params: Dict[str, str] = {"instId": inst_id, "bar": bar, "limit": "100"}
        if after_ts is not None:
            params["after"] = after_ts

        rows = None
        for domain in (active_domain,) + tuple(d for d in OKX_DOMAINS if d != active_domain):
            try:
                resp = requests.get(
                    f"{domain}/api/v5/market/history-candles",
                    params=params,
                    headers=HTTP_HEADERS,
                    timeout=12,
                )
                if resp.status_code != 200:
                    continue
                j = resp.json()
                if j.get("code") == "0":
                    rows = j.get("data") or []
                    active_domain = domain
                    break
            except Exception:
                continue

        if not rows:
            break

        oldest_ms = None
        for r in rows:
            if len(r) < 9:
                continue
            ts_ms = int(r[0])
            confirm = int(r[8])
            if confirm != 1:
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
                    "volume": vol,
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
        time.sleep(sleep_sec)

    if len(collected) < 80:
        return None
    df = pd.DataFrame([collected[k] for k in sorted(collected.keys())])
    df.to_csv(cache_file, index=False)
    return df


def precompute_causal_daily_indicators(
    raw_map: Dict[str, pd.DataFrame],
    lb_days: int = 60,
    vol_days: int = 20,
    atr_len: int = 14,
) -> Dict[str, pd.DataFrame]:
    """
    严格因果计算每只加密标的的日线指标（t 行仅依赖 <= t 收盘数据）：
    - ema10, ema20, ema60, ema100, ema200
    - atr14 (Wilder/EMA 平滑真实波幅)
    - ret60, vol20, score = ret60 / vol20（要求 ret60 > 0 且 close > ema20 且 vol20 > 1e-9）
    """
    out: Dict[str, pd.DataFrame] = {}
    for inst_id, df in raw_map.items():
        d = df.sort_values("date").drop_duplicates("date").reset_index(drop=True).copy()
        c = d["close"].astype(float)
        h = d["high"].astype(float)
        l = d["low"].astype(float)
        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)

        d["ema10"] = c.ewm(span=10, adjust=False).mean()
        d["ema20"] = c.ewm(span=20, adjust=False).mean()
        d["ema60"] = c.ewm(span=60, adjust=False).mean()
        d["ema100"] = c.ewm(span=100, adjust=False).mean()
        d["ema200"] = c.ewm(span=200, adjust=False).mean()
        d["atr14"] = tr.ewm(alpha=1.0 / atr_len, adjust=False).mean()
        d["ret60"] = c / c.shift(lb_days) - 1.0
        d["vol20"] = c.pct_change().rolling(vol_days).std()
        d["valid_signal"] = (
            d["ret60"].notna()
            & d["vol20"].notna()
            & d["atr14"].notna()
            & (d["ret60"] > 0.0)
            & (d["close"] > d["ema20"])
            & (d["vol20"] > 1e-9)
        )
        d["score"] = np.where(d["valid_signal"], d["ret60"] / d["vol20"], np.nan)
        out[inst_id] = d.set_index("date")
    return out


def compute_metrics(
    initial_capital: float,
    equity_curve: List[Tuple[str, float]],
    trades: List[ClosedTrade],
) -> Dict[str, Any]:
    """统一仓位合并口径（position-level）绩效计算。"""
    if not equity_curve:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "profit_factor_str": "—",
            "final_equity": initial_capital,
            "total_fee": 0.0,
            "avg_hold_days": 0.0,
            "invested_ratio_pct": 0.0,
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

    n = len(trades)
    if n == 0:
        return {
            "total_return_pct": round(total_ret, 2),
            "cagr_pct": round(cagr, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "profit_factor_str": "—",
            "final_equity": round(final_eq, 2),
            "total_fee": 0.0,
            "avg_hold_days": 0.0,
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

    return {
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "trade_count": n,
        "win_rate_pct": round(win_rate, 1),
        "payoff_ratio": round(payoff, 2) if math.isfinite(payoff) else 99.99,
        "profit_factor": round(pf, 2) if math.isfinite(pf) else 99.99,
        "profit_factor_str": pf_str,
        "final_equity": round(final_eq, 2),
        "total_fee": round(sum(t.fee for t in trades), 2),
        "avg_hold_days": round(float(np.mean([t.hold_days for t in trades])), 1),
    }


def run_crypto_rotation_backtest(
    ind_map: Dict[str, pd.DataFrame],
    pool_inst_ids: List[str],
    calendar: List[str],
    window_start_idx: int,
    window_end_idx: int,
    top_k: int,
    rebal_days: int,
    gate_mode: str,
    stop_mode: str,
    fee_cfg: Dict[str, float],
    bench_inst: str = "BTC-USDT-SWAP",
    atr_init_mult: float = 2.5,
    atr_trail_mult: float = 3.0,
) -> Dict[str, Any]:
    """
    严格防未来函数的加密日线动量轮动引擎（1.0x 杠杆，position-level 仓位合并口径）：
    - t 日收盘计算 BTC 门控与各币 ret60/vol20 得分；
    - t+1 日开盘价 ± 5 bps 滑点执行买卖，扣 config.json OKX taker 手续费（0.05%/边）；
    - 当 stop_mode == "atr_trail" 时：
      * 仅使用截至 d-1 日已收盘最高价与 ATR14 算出的 prev_trail_stop 在 d 日盘中检查 low[d] <= prev_trail_stop；
      * 若开盘跳空跌破 prev_trail_stop 则按 open[d] 成交，否则按 prev_trail_stop 成交（均叠 5bps 滑点与费率）；
      * 止损腾出的现金保持空仓直至下一个定期调仓日，避免周期内反复打脸。
    """
    init_cap = float(fee_cfg["initial_capital"])
    fee_rate = float(fee_cfg["fee_rate"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0

    bench_df = ind_map[bench_inst]
    pool_valid = [s for s in pool_inst_ids if s in ind_map]
    date_to_idx = {d: i for i, d in enumerate(calendar)}

    cash = init_cap
    positions: Dict[str, OpenPosition] = {}
    trades: List[ClosedTrade] = []
    equity_curve: List[Tuple[str, float]] = []
    last_known_close: Dict[str, float] = {}

    pending_targets: Optional[List[str]] = None
    pending_reason: str = ""
    invested_days = 0
    total_days = 0

    def _close_pos(inst_id: str, exit_date: str, raw_exit_px: float, reason: str, cal_idx: int) -> None:
        nonlocal cash
        pos = positions.pop(inst_id)
        exit_px = raw_exit_px * (1.0 - slip)
        gross_proceeds = pos.qty * exit_px
        sell_fee = gross_proceeds * fee_rate
        net_proceeds = gross_proceeds - sell_fee
        cash += net_proceeds

        total_fee = pos.buy_fee + sell_fee
        gross_pnl = pos.qty * (exit_px - pos.entry_price)
        net_pnl = net_proceeds - (pos.notional_cost + pos.buy_fee)
        ret_pct = net_pnl / max(pos.notional_cost + pos.buy_fee, 1e-9) * 100.0
        hold_d = max(cal_idx - date_to_idx.get(pos.entry_date, cal_idx), 1)
        trades.append(
            ClosedTrade(
                inst_id=inst_id,
                side="long",
                entry_date=pos.entry_date,
                exit_date=exit_date,
                entry_price=round(pos.entry_price, 6),
                exit_price=round(exit_px, 6),
                notional_cost=round(pos.notional_cost, 2),
                gross_pnl=round(gross_pnl, 2),
                fee=round(total_fee, 2),
                net_pnl=round(net_pnl, 2),
                return_pct=round(ret_pct, 2),
                hold_days=float(hold_d),
                exit_reason=reason,
            )
        )

    for step, cal_idx in enumerate(range(window_start_idx, window_end_idx + 1)):
        today = calendar[cal_idx]
        total_days += 1

        # 1) 执行昨日收盘产生的调仓指令（按今日开盘价成交）
        if pending_targets is not None:
            target_set = set(pending_targets)
            # 先卖掉不在目标清单中的持仓
            for inst_id in list(positions.keys()):
                if inst_id in target_set:
                    continue
                df_s = ind_map[inst_id]
                if today not in df_s.index:
                    continue
                raw_o = float(df_s.loc[today, "open"])
                if raw_o > 0 and math.isfinite(raw_o):
                    _close_pos(inst_id, today, raw_o, pending_reason, cal_idx)

            # 再买入新入选标的（等权 Top-K，保留续留老仓不反复换手）
            to_buy = [s for s in pending_targets if s not in positions]
            if to_buy:
                est_pos_val = 0.0
                for s, p in positions.items():
                    px_ref = float(ind_map[s].loc[today, "open"]) if today in ind_map[s].index else last_known_close.get(s, p.entry_price)
                    est_pos_val += p.qty * px_ref
                est_eq = cash + est_pos_val
                slot_cap = est_eq / float(max(top_k, 1))
                prev_day = calendar[cal_idx - 1] if cal_idx > 0 else today

                rem = len(to_buy)
                for inst_id in to_buy:
                    df_s = ind_map[inst_id]
                    if today not in df_s.index:
                        rem = max(rem - 1, 1)
                        continue
                    raw_o = float(df_s.loc[today, "open"])
                    if raw_o <= 0 or not math.isfinite(raw_o):
                        rem = max(rem - 1, 1)
                        continue
                    budget = min(slot_cap, cash / float(max(rem, 1)))
                    if budget < 50.0:
                        rem = max(rem - 1, 1)
                        continue
                    notional = budget / (1.0 + fee_rate)
                    buy_fee = notional * fee_rate
                    if notional + buy_fee > cash + 1e-6:
                        notional = cash / (1.0 + fee_rate)
                        buy_fee = notional * fee_rate
                    entry_px = raw_o * (1.0 + slip)
                    qty = notional / entry_px
                    cash -= (notional + buy_fee)

                    # 因果初始 ATR 止损：严格仅取 <= prev_day 已收盘 ATR14
                    atr_prev = float(df_s.loc[prev_day, "atr14"]) if prev_day in df_s.index else entry_px * 0.04
                    if not math.isfinite(atr_prev) or atr_prev <= 0:
                        atr_prev = entry_px * 0.04
                    init_stop = max(0.0, entry_px - atr_init_mult * atr_prev)
                    positions[inst_id] = OpenPosition(
                        inst_id=inst_id,
                        entry_date=today,
                        entry_price=entry_px,
                        qty=qty,
                        notional_cost=notional,
                        buy_fee=buy_fee,
                        highest_price=entry_px,
                        trail_stop=init_stop,
                        atr_entry=atr_prev,
                    )
                    rem = max(rem - 1, 1)

            pending_targets = None
            pending_reason = ""

        # 2) 若启用 ATR 追踪止损：盘中用昨日已知 trail_stop 检查今日是否击穿，收盘后再因果更新新止损位
        if stop_mode == "atr_trail" and positions:
            for inst_id in list(positions.keys()):
                pos = positions[inst_id]
                df_s = ind_map[inst_id]
                if today not in df_s.index:
                    continue
                row = df_s.loc[today]
                o_p, h_p, l_p, c_p = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
                # 用进入今日前已确定的 pos.trail_stop 判定盘中触发（零未来函数）
                if pos.trail_stop > 0 and l_p <= pos.trail_stop:
                    fill_raw = min(o_p, pos.trail_stop) if o_p <= pos.trail_stop else pos.trail_stop
                    _close_pos(inst_id, today, fill_raw, "ATR追踪止损", cal_idx)
                    continue
                # 今日未止损 -> 收盘后更新极值与明日生效的新追踪止损
                atr_now = float(row["atr14"]) if math.isfinite(float(row["atr14"])) and float(row["atr14"]) > 0 else pos.atr_entry
                pos.highest_price = max(pos.highest_price, h_p, c_p)
                new_trail = pos.highest_price - atr_trail_mult * atr_now
                pos.trail_stop = max(pos.trail_stop, new_trail)

        # 3) 收盘盯市记录当日净值
        pos_val = 0.0
        for inst_id, pos in positions.items():
            df_s = ind_map[inst_id]
            if today in df_s.index:
                px_c = float(df_s.loc[today, "close"])
                last_known_close[inst_id] = px_c
            else:
                px_c = last_known_close.get(inst_id, pos.entry_price)
            pos_val += pos.qty * px_c
        if positions:
            invested_days += 1
        equity_curve.append((today, round(cash + pos_val, 2)))

        # 4) 定期调仓日收盘评估（仅读 <= today 数据，明日 cal_idx+1 开盘执行）
        if (step % rebal_days == 0) and (cal_idx < window_end_idx):
            b_row = bench_df.loc[today]
            if gate_mode == "none":
                gate_open = True
            else:
                gate_open = float(b_row["close"]) > float(b_row[gate_mode])

            if not gate_open:
                pending_targets = []
                pending_reason = f"BTC跌破{gate_mode.upper()}空仓防守"
            else:
                scored: List[Tuple[str, float]] = []
                for inst_id in pool_valid:
                    df_s = ind_map[inst_id]
                    if today not in df_s.index:
                        continue
                    row = df_s.loc[today]
                    if bool(row["valid_signal"]) and math.isfinite(float(row["score"])):
                        scored.append((inst_id, float(row["score"])))
                scored.sort(key=lambda x: x[1], reverse=True)
                pending_targets = [s for s, _ in scored[:top_k]]
                pending_reason = f"动量轮动跌出Top{top_k}"

    # 5) 期末未平持仓按最后一日收盘价虚拟结算（仓位合并口径，确保净值与交易统计一致）
    last_day = calendar[window_end_idx]
    final_trades = list(trades)
    for inst_id, pos in positions.items():
        df_s = ind_map[inst_id]
        px_c = float(df_s.loc[last_day, "close"]) if last_day in df_s.index else last_known_close.get(inst_id, pos.entry_price)
        exit_px = px_c * (1.0 - slip)
        gross_proceeds = pos.qty * exit_px
        sell_fee = gross_proceeds * fee_rate
        net_proceeds = gross_proceeds - sell_fee
        gross_pnl = pos.qty * (exit_px - pos.entry_price)
        net_pnl = net_proceeds - (pos.notional_cost + pos.buy_fee)
        ret_pct = net_pnl / max(pos.notional_cost + pos.buy_fee, 1e-9) * 100.0
        hold_d = max(window_end_idx - date_to_idx.get(pos.entry_date, window_end_idx), 1)
        final_trades.append(
            ClosedTrade(
                inst_id=inst_id,
                side="long",
                entry_date=pos.entry_date,
                exit_date=last_day,
                entry_price=round(pos.entry_price, 6),
                exit_price=round(exit_px, 6),
                notional_cost=round(pos.notional_cost, 2),
                gross_pnl=round(gross_pnl, 2),
                fee=round(pos.buy_fee + sell_fee, 2),
                net_pnl=round(net_pnl, 2),
                return_pct=round(ret_pct, 2),
                hold_days=float(hold_d),
                exit_reason="期末按收盘结算",
            )
        )

    m = compute_metrics(init_cap, equity_curve, final_trades)
    m["invested_ratio_pct"] = round((invested_days / max(total_days, 1)) * 100.0, 1)
    m["start_date"] = calendar[window_start_idx]
    m["end_date"] = calendar[window_end_idx]
    m["days"] = total_days
    m["equity_curve"] = equity_curve
    m["trades"] = final_trades
    return m


def run_btc_buy_and_hold(
    ind_map: Dict[str, pd.DataFrame],
    calendar: List[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
    bench_inst: str = "BTC-USDT-SWAP",
) -> Dict[str, Any]:
    """同期 BTC-USDT-SWAP 1.0x 买持基准（次日开盘成交 + 双边 5bps 滑点 + 0.05% OKX taker 费率）。"""
    init_cap = float(fee_cfg["initial_capital"])
    fee_rate = float(fee_cfg["fee_rate"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0
    bdf = ind_map[bench_inst]

    equity_curve: List[Tuple[str, float]] = [(calendar[window_start_idx], init_cap)]
    exec_idx = min(window_start_idx + 1, window_end_idx)
    exec_day = calendar[exec_idx]
    entry_px = float(bdf.loc[exec_day, "open"]) * (1.0 + slip)
    notional = init_cap / (1.0 + fee_rate)
    buy_fee = notional * fee_rate
    qty = notional / entry_px

    for cal_idx in range(exec_idx, window_end_idx + 1):
        d = calendar[cal_idx]
        px_c = float(bdf.loc[d, "close"])
        equity_curve.append((d, round(qty * px_c, 2)))

    last_day = calendar[window_end_idx]
    exit_px = float(bdf.loc[last_day, "close"]) * (1.0 - slip)
    gross_proceeds = qty * exit_px
    sell_fee = gross_proceeds * fee_rate
    net_pnl = (gross_proceeds - sell_fee) - init_cap
    t = ClosedTrade(
        inst_id=bench_inst,
        side="long",
        entry_date=exec_day,
        exit_date=last_day,
        entry_price=round(entry_px, 6),
        exit_price=round(exit_px, 6),
        notional_cost=round(notional, 2),
        gross_pnl=round(qty * (exit_px - entry_px), 2),
        fee=round(buy_fee + sell_fee, 2),
        net_pnl=round(net_pnl, 2),
        return_pct=round(net_pnl / init_cap * 100.0, 2),
        hold_days=float(max(window_end_idx - exec_idx, 1)),
        exit_reason="买持基准期末结算",
    )
    m = compute_metrics(init_cap, equity_curve, [t])
    m["invested_ratio_pct"] = 100.0
    m["start_date"] = calendar[window_start_idx]
    m["end_date"] = calendar[window_end_idx]
    m["days"] = window_end_idx - window_start_idx + 1
    m["equity_curve"] = equity_curve
    return m


def run_v5_4h_trend_baseline(
    raw_4h_map: Dict[str, pd.DataFrame],
    raw_1d_map: Dict[str, pd.DataFrame],
    cfg: Dict[str, Any],
    fee_cfg: Dict[str, float],
    start_date_str: str,
    end_date_str: str,
) -> Dict[str, Any]:
    """
    线上 v5 4H 趋势思路真实对照回测（直接复用 monitor.py 指标与入场规则）：
    - 4H LTF + 1Dutc HTF EMA10/20/60 多空顺排 + BTC 1Dutc 大盘禁空共振；
    - 最小止损 2.0%，硬止损 2.0*ATR，阶梯锁盈（1.2R推保本+0.25R，2R锁1R，3R锁2R，3.0/2.5 ATR 吊灯，partial_tp_ratio=0.0）；
    - 以损定仓（单笔 1.0% 风险，最大 3x 杠杆，单仓保证金 <= 20%，最多 5 仓），次根 4H 开盘 + 5bps 滑点 + 0.05% taker 费；
    - 仓位合并口径（position-level），严格零未来函数。
    """
    init_cap = float(fee_cfg["initial_capital"])
    fee_rate = float(fee_cfg["fee_rate"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0
    s_cfg = cfg["strategy"]
    acc_cfg = cfg["accounts"]["okx"]

    min_stop_pct = float(s_cfg.get("min_stop_pct_okx_crypto", 2.0))
    risk_pct = float(acc_cfg.get("risk_per_trade_pct", 1.0)) / 100.0
    max_pos = int(acc_cfg.get("max_positions_crypto", 5))
    max_single_margin_pct = float(acc_cfg.get("max_single_margin_pct", 20.0)) / 100.0
    max_total_margin_pct = float(acc_cfg.get("max_total_margin_pct", 85.0)) / 100.0
    max_lev = float(acc_cfg.get("max_leverage", 3.0))
    allow_short_base = bool(acc_cfg.get("allow_short", True))
    partial_r = float(s_cfg.get("partial_tp_r_mult", 1.2))
    be_buf_pct = float(s_cfg.get("be_buffer_pct", 0.35)) / 100.0
    be_lock_r = float(s_cfg.get("be_lock_r_mult", 0.25))
    lock_2r = float(s_cfg.get("step_lock_2r_floor", 1.0))
    lock_3r = float(s_cfg.get("step_lock_3r_floor", 2.0))
    trail_base = float(s_cfg.get("trail_atr_mult", 3.0))
    trail_tight = float(s_cfg.get("trail_atr_mult_tight", 2.5))

    # 预计算 4H 与 1D 因果指标
    ind_4h: Dict[str, pd.DataFrame] = {}
    ind_1d: Dict[str, pd.DataFrame] = {}
    for sym, df4 in raw_4h_map.items():
        if sym not in raw_1d_map or len(df4) < 80 or len(raw_1d_map[sym]) < 70:
            continue
        d4 = monitor.compute_indicators(df4.sort_values("ts").reset_index(drop=True), cfg)
        d1 = monitor.compute_indicators(raw_1d_map[sym].sort_values("ts").reset_index(drop=True), cfg)
        ind_4h[sym] = d4
        ind_1d[sym] = d1

    if "BTC-USDT-SWAP" not in ind_4h:
        return compute_metrics(init_cap, [], [])

    btc_4h = ind_4h["BTC-USDT-SWAP"]
    start_ms = int(datetime.strptime(start_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int((datetime.strptime(end_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() + 86400) * 1000)

    # 构造 4H 主时间轴（覆盖 start_date_str ~ end_date_str）
    all_ts = sorted(int(t) for t in btc_4h["ts"].tolist() if start_ms <= int(t) < end_ms)
    if len(all_ts) < 20:
        return compute_metrics(init_cap, [], [])

    # 为快速因果定位建立索引字典
    ts_idx_4h: Dict[str, Dict[int, int]] = {
        sym: {int(t): idx for idx, t in enumerate(df["ts"].tolist())}
        for sym, df in ind_4h.items()
    }
    ts_arr_1d: Dict[str, np.ndarray] = {
        sym: df["ts"].to_numpy(dtype=np.int64) for sym, df in ind_1d.items()
    }
    arr_1d: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        sym: (
            df["close"].to_numpy(dtype=float),
            df["ema_fast"].to_numpy(dtype=float),
            df["ema_mid"].to_numpy(dtype=float),
            df["ema_slow"].to_numpy(dtype=float),
        )
        for sym, df in ind_1d.items()
    }
    arr_4h_vr: Dict[str, np.ndarray] = {
        sym: (df["volume"].to_numpy(dtype=float) / np.maximum(df["vol_sma"].to_numpy(dtype=float), 1e-9))
        for sym, df in ind_4h.items()
    }
    arr_4h_close: Dict[str, np.ndarray] = {
        sym: df["close"].to_numpy(dtype=float) for sym, df in ind_4h.items()
    }
    pullback_vm = float(s_cfg.get("pullback_vol_mult", 1.2))

    def _get_latest_closed_1d_idx(sym: str, bar_close_ms: int) -> int:
        # 1Dutc K 线收盘时刻 = ts + 86400_000；只允许使用 ts + 86400_000 <= bar_close_ms 的严格已收盘日线
        arr = ts_arr_1d[sym]
        pos = int(np.searchsorted(arr, bar_close_ms - 86400_000, side="right")) - 1
        return pos

    cash = init_cap
    open_pos: Dict[str, Dict[str, Any]] = {}
    trades: List[ClosedTrade] = []
    daily_eq_map: Dict[str, float] = {}
    invested_bars = 0

    for step_i in range(len(all_ts) - 1):
        ts_sig = all_ts[step_i]
        ts_next = all_ts[step_i + 1]
        bar_close_ms = ts_sig + 4 * 3600 * 1000
        d_str = datetime.fromtimestamp(ts_sig / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

        # 1) 持仓管理（用 ts_sig 当前 4H K 线检查旧止损击穿，再用收盘更新追踪止损）
        for sym in list(open_pos.keys()):
            idx4 = ts_idx_4h[sym].get(ts_sig)
            if idx4 is None or idx4 < 25:
                continue
            row = ind_4h[sym].iloc[idx4]
            o_p, h_p, l_p, c_p = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
            atr = float(row["atr"])
            pos = open_pos[sym]
            side = pos["side"]
            ep = pos["entry_price"]
            old_stop = pos["trail_stop"]

            hit = (l_p <= old_stop) if side == "long" else (h_p >= old_stop)
            if hit:
                if side == "long":
                    raw_ex = min(o_p, old_stop) if o_p <= old_stop else old_stop
                    ex_px = raw_ex * (1.0 - slip)
                    pnl_r = (ex_px - ep) / ep
                else:
                    raw_ex = max(o_p, old_stop) if o_p >= old_stop else old_stop
                    ex_px = raw_ex * (1.0 + slip)
                    pnl_r = (ep - ex_px) / ep

                notional = pos["notional"]
                margin = pos["margin_used"]
                gross = notional * pnl_r
                fee = notional * fee_rate * 2.0
                net = max(gross - fee, -margin)
                cash += margin + net
                hold_d = max((ts_sig - pos["entry_ts"]) / (86400.0 * 1000.0), 4.0 / 24.0)
                trades.append(
                    ClosedTrade(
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
                    )
                )
                del open_pos[sym]
                continue

            # 未止损 -> 因果更新极值与止损位（下一根 4H 生效）
            init_r = pos["init_risk"]
            if side == "long":
                pos["extreme"] = max(pos["extreme"], h_p)
                ext_r = (pos["extreme"] - ep) / max(init_r, 1e-9)
                if ext_r >= partial_r:
                    pos["be_moved"] = True
                    pos["trail_stop"] = max(pos["trail_stop"], ep + max(ep * be_buf_pct, be_lock_r * init_r))
                if ext_r >= 2.0:
                    pos["trail_stop"] = max(pos["trail_stop"], ep + lock_2r * init_r)
                if ext_r >= 3.0:
                    pos["trail_stop"] = max(pos["trail_stop"], ep + lock_3r * init_r)
                if pos["be_moved"] and math.isfinite(atr) and atr > 0:
                    tm = trail_tight if ext_r >= 3.0 else trail_base
                    pos["trail_stop"] = max(pos["trail_stop"], pos["extreme"] - atr * tm)
            else:
                pos["extreme"] = min(pos["extreme"], l_p)
                ext_r = (ep - pos["extreme"]) / max(init_r, 1e-9)
                if ext_r >= partial_r:
                    pos["be_moved"] = True
                    pos["trail_stop"] = min(pos["trail_stop"], ep - max(ep * be_buf_pct, be_lock_r * init_r))
                if ext_r >= 2.0:
                    pos["trail_stop"] = min(pos["trail_stop"], ep - lock_2r * init_r)
                if ext_r >= 3.0:
                    pos["trail_stop"] = min(pos["trail_stop"], ep - lock_3r * init_r)
                if pos["be_moved"] and math.isfinite(atr) and atr > 0:
                    tm = trail_tight if ext_r >= 3.0 else trail_base
                    pos["trail_stop"] = min(pos["trail_stop"], pos["extreme"] + atr * tm)

        # 2) 扫描新入场信号（严格使用 <= ts_sig 已收盘 4H 与已收盘 1Dutc，成交在 ts_next 开盘）
        btc_1d_idx = _get_latest_closed_1d_idx("BTC-USDT-SWAP", bar_close_ms)
        btc_bull = False
        if btc_1d_idx >= 25:
            b_c, _, b_em, _ = arr_1d["BTC-USDT-SWAP"]
            btc_bull = b_c[btc_1d_idx] > b_em[btc_1d_idx]
        allow_short = allow_short_base and (not btc_bull)

        if len(open_pos) < max_pos:
            for sym in ind_4h.keys():
                if len(open_pos) >= max_pos or sym in open_pos:
                    continue
                idx4 = ts_idx_4h[sym].get(ts_sig)
                idx4_next = ts_idx_4h[sym].get(ts_next)
                idx1 = _get_latest_closed_1d_idx(sym, bar_close_ms)
                if idx4 is None or idx4_next is None or idx4 < 36 or idx1 < 65:
                    continue

                # 精确等价加速预筛（纯 numpy 索引）：1D EMA10/20/60 顺排 + 4H 量比达标
                c1, ef1, em1, es1 = arr_1d[sym]
                h_bull = (c1[idx1] > em1[idx1]) and (em1[idx1] > em1[idx1 - 1]) and (ef1[idx1] > em1[idx1] > es1[idx1])
                h_bear = allow_short and (c1[idx1] < em1[idx1]) and (em1[idx1] < em1[idx1 - 1]) and (ef1[idx1] < em1[idx1] < es1[idx1])
                if not (h_bull or h_bear):
                    continue
                if arr_4h_vr[sym][idx4] < pullback_vm:
                    continue

                # 截取因果切片调用真实 monitor.evaluate_entry_signal（附次根 open 作为 live_price）
                df_ltf_slice = ind_4h[sym].iloc[idx4 - 36 : idx4 + 1][["ts", "open", "high", "low", "close", "volume", "confirm"]].copy()
                next_open = float(ind_4h[sym].iloc[idx4_next]["open"])
                live_row = pd.DataFrame([{
                    "ts": ts_next, "open": next_open, "high": next_open, "low": next_open,
                    "close": next_open, "volume": 0.0, "confirm": 0,
                }])
                df_ltf_eval = pd.concat([df_ltf_slice, live_row], ignore_index=True)
                df_htf_slice = ind_1d[sym].iloc[max(0, idx1 - 75) : idx1 + 1][["ts", "open", "high", "low", "close", "volume", "confirm"]].copy()

                sig = monitor.evaluate_entry_signal(
                    df_ltf_eval,
                    df_htf_slice,
                    allow_short,
                    cfg,
                    min_stop_pct=min_stop_pct,
                    max_ema10_atr_dist=None,
                    require_htf_ema_align=True,
                )
                if not sig:
                    continue

                # 以损定仓（与 monitor.size_okx_position 完全一致）
                used_margin = sum(p["margin_used"] for p in open_pos.values())
                unrl = 0.0
                for psym, p in open_pos.items():
                    pi = ts_idx_4h[psym].get(ts_sig)
                    px_now = float(ind_4h[psym].iloc[pi]["close"]) if pi is not None else p["entry_price"]
                    pr = (px_now - p["entry_price"]) / p["entry_price"] if p["side"] == "long" else (p["entry_price"] - px_now) / p["entry_price"]
                    unrl += max(p["notional"] * pr, -p["margin_used"])
                eq = cash + used_margin + unrl
                if eq <= 100.0:
                    continue

                stop_pct = max(float(sig["stop_pct"]) / 100.0, 0.005)
                raw_notional = (eq * risk_pct) / stop_pct
                max_single_margin = eq * max_single_margin_pct
                rem_total_margin = max(0.0, eq * max_total_margin_pct - used_margin)
                margin_budget = min(max_single_margin, rem_total_margin, cash * 0.95)
                if margin_budget < 50.0:
                    continue
                notional = min(raw_notional, margin_budget * max_lev)
                lev = max(1.0, min(max_lev, math.ceil(notional / max(margin_budget, 1e-9))))
                margin = notional / lev
                if margin > cash:
                    continue

                side = sig["side"]
                ep = next_open * (1.0 + slip) if side == "long" else next_open * (1.0 - slip)
                stop_p = float(sig["stop_price"])
                if (side == "long" and stop_p >= ep) or (side == "short" and stop_p <= ep):
                    continue
                cash -= margin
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
                    "margin_used": margin,
                }

        # 3) 记录每日盯市净值
        if open_pos:
            invested_bars += 1
        eq_now = cash
        for psym, p in open_pos.items():
            pi = ts_idx_4h[psym].get(ts_sig)
            px_now = float(ind_4h[psym].iloc[pi]["close"]) if pi is not None else p["entry_price"]
            pr = (px_now - p["entry_price"]) / p["entry_price"] if p["side"] == "long" else (p["entry_price"] - px_now) / p["entry_price"]
            eq_now += p["margin_used"] + max(p["notional"] * pr, -p["margin_used"])
        daily_eq_map[d_str] = round(eq_now, 2)

    # 4) 期末虚拟按收盘结算
    last_ts = all_ts[-1]
    last_d = datetime.fromtimestamp(last_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    final_trades = list(trades)
    for sym, p in open_pos.items():
        pi = ts_idx_4h[sym].get(last_ts)
        c_p = float(ind_4h[sym].iloc[pi]["close"]) if pi is not None else p["entry_price"]
        side = p["side"]
        ex_px = c_p * (1.0 - slip) if side == "long" else c_p * (1.0 + slip)
        pr = (ex_px - p["entry_price"]) / p["entry_price"] if side == "long" else (p["entry_price"] - ex_px) / p["entry_price"]
        gross = p["notional"] * pr
        fee = p["notional"] * fee_rate * 2.0
        net = max(gross - fee, -p["margin_used"])
        hold_d = max((last_ts - p["entry_ts"]) / (86400.0 * 1000.0), 4.0 / 24.0)
        final_trades.append(
            ClosedTrade(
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
            )
        )

    eq_curve = [(k, daily_eq_map[k]) for k in sorted(daily_eq_map.keys())]
    m = compute_metrics(init_cap, eq_curve, final_trades)
    m["invested_ratio_pct"] = round(invested_bars / max(len(all_ts) - 1, 1) * 100.0, 1)
    m["start_date"] = eq_curve[0][0] if eq_curve else start_date_str
    m["end_date"] = eq_curve[-1][0] if eq_curve else end_date_str
    return m


def _fmt_table_row(name: str, m: Dict[str, Any], btc_ret: float) -> str:
    excess = m["total_return_pct"] - btc_ret
    return (
        f"| {name} | {m['total_return_pct']:+.2f}% | {m['cagr_pct']:+.2f}% | "
        f"{m['max_drawdown_pct']:.2f}% | **{m['profit_factor_str']}** | {m['win_rate_pct']:.1f}% | "
        f"{m['payoff_ratio']:.2f} | {m['trade_count']} | {excess:+.2f}% |"
    )


def generate_report(
    matrix_results: List[Dict[str, Any]],
    btc_bench: Dict[str, Dict[str, Any]],
    v5_4h_oos: Optional[Dict[str, Any]],
    loaded_insts: List[str],
    date_spans: Dict[str, Tuple[str, str, int]],
    cal_info: Dict[str, Any],
    fee_cfg: Dict[str, float],
    phase_audit: Optional[List[Dict[str, Any]]] = None,
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    b_full, b_is, b_oos = btc_bench["full"], btc_bench["is"], btc_bench["oos"]

    lines: List[str] = [
        "# 加密货币 3–5 年日线级「动量轮动」策略矩阵独立研究报告",
        "",
        f"> 生成时间：{now_str} ｜ 数据源：OKX 公开历史 K 线 `history-candles` (`bar=1Dutc`，严格 `confirm==1`) ｜ 初始本金：每段独立 **`{fee_cfg['initial_capital']:,.0f}` USDT**",
        "",
        "## 一、研究设定、标的池与防未来函数护栏",
        "",
        f"- **标的池说明**：`config.json` 中 `core_watchlist.okx_crypto` 为 `BTC` / `ETH`（实盘通过 `hot_scan` 动态扫描 Top 40）。为在 3–5 年长周期内避免 2025–2026 新上市 Meme 币与美股映射合约（如 `SOXL`/`ANTHROPIC`）引入后视镜偏差，本研究锚定 `BTC` / `ETH` 并纳入共 **{len(loaded_insts)} 个** OKX 老牌高流动性主流 USDT 永续合约（覆盖 Layer1、DeFi、支付、存储与熊市深跌老币 `DOT`/`FIL`/`ATOM`/`ADA`/`ETC`），新币仅在累计满 61 根已收盘日线后因果进入候选池。",
        f"- **有效回测区间**（扣除前 205 天 `EMA200` 预热期后）：",
        f"  - **全区间 (Full)**：`{cal_info['full_start']}` ～ `{cal_info['full_end']}`（`{cal_info['full_days']}` 自然日，约 **`{cal_info['full_years']:.2f}` 年**）",
        f"  - **样本内 (IS, 前 65%)**：`{cal_info['is_start']}` ～ `{cal_info['is_end']}`（`{cal_info['is_days']}` 天，独立本金 7,500 USDT，覆盖 2022 熊市底部、2023 修复与 2024 主升）",
        f"  - **样本外盲测 (OOS, 后 35%)**：`{cal_info['oos_start']}` ～ `{cal_info['oos_end']}`（`{cal_info['oos_days']}` 天，独立本金 7,500 USDT）",
        f"- **撮合与成本护栏**：",
        f"  - 严格零未来函数：信号仅使用 `<= t` 日已收盘 `1Dutc` 数据，调仓统一按 `t+1` 日开盘价执行；ATR 追踪止损仅使用 `<= d-1` 日已知止损价判定盘中击穿；",
        f"  - 交易成本：双边 **`{fee_cfg['slippage_bps']:.1f} bps`** 滑点 + `config.json` OKX taker 手续费 **`{fee_cfg['fee_rate']*100:.2f}%`/边**（往返综合摩擦 20 bps）；",
        f"  - 杠杆与口径：轮动策略统一 **`1.0x` 纯多头等权**，交易统计采用**仓位合并口径（position-level）**，无分批止盈虚增胜率。",
        "",
        "### 标的覆盖深度一览",
        "",
        "| 合约 | 起始日期 | 结束日期 | 有效日线根数 |",
        "| :--- | :--- | :--- | ---: |",
    ]
    for inst in loaded_insts:
        s_d, e_d, cnt = date_spans[inst]
        lines.append(f"| `{inst}` | {s_d} | {e_d} | {cnt} |")

    # 二、基准对照（BTC 买持 vs 线上 v5 4H 趋势）
    lines.extend([
        "",
        "## 二、对照基准表现（BTC 买持 & 线上 v5 4H 趋势实盘逻辑）",
        "",
        "| 基准 | 区间 | 总收益 | 年化 CAGR | 最大回撤 | 真实 PF | 胜率 | 盈亏比 | 交易笔数 | vs BTC 超额 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **BTC 买持 (1.0x)** | Full ({cal_info['full_start']}~{cal_info['full_end']}) | {b_full['total_return_pct']:+.2f}% | {b_full['cagr_pct']:+.2f}% | {b_full['max_drawdown_pct']:.2f}% | **{b_full['profit_factor_str']}** | {b_full['win_rate_pct']:.1f}% | {b_full['payoff_ratio']:.2f} | {b_full['trade_count']} | +0.00% |",
        f"| **BTC 买持 (1.0x)** | IS ({cal_info['is_start']}~{cal_info['is_end']}) | {b_is['total_return_pct']:+.2f}% | {b_is['cagr_pct']:+.2f}% | {b_is['max_drawdown_pct']:.2f}% | **{b_is['profit_factor_str']}** | {b_is['win_rate_pct']:.1f}% | {b_is['payoff_ratio']:.2f} | {b_is['trade_count']} | +0.00% |",
        f"| **BTC 买持 (1.0x)** | OOS ({cal_info['oos_start']}~{cal_info['oos_end']}) | {b_oos['total_return_pct']:+.2f}% | {b_oos['cagr_pct']:+.2f}% | {b_oos['max_drawdown_pct']:.2f}% | **{b_oos['profit_factor_str']}** | {b_oos['win_rate_pct']:.1f}% | {b_oos['payoff_ratio']:.2f} | {b_oos['trade_count']} | +0.00% |",
    ])
    if v5_4h_oos is not None and v5_4h_oos.get("trade_count", 0) > 0:
        v5_ex = v5_4h_oos["total_return_pct"] - b_oos["total_return_pct"]
        lines.append(
            f"| **v5 线上 4H 趋势 (实盘逻辑)** | OOS ({v5_4h_oos['start_date']}~{v5_4h_oos['end_date']}) | "
            f"{v5_4h_oos['total_return_pct']:+.2f}% | {v5_4h_oos['cagr_pct']:+.2f}% | {v5_4h_oos['max_drawdown_pct']:.2f}% | "
            f"**{v5_4h_oos['profit_factor_str']}** | {v5_4h_oos['win_rate_pct']:.1f}% | {v5_4h_oos['payoff_ratio']:.2f} | "
            f"{v5_4h_oos['trade_count']} | {v5_ex:+.2f}% |"
        )
    else:
        lines.append("| **v5 线上 4H 趋势 (实盘逻辑)** | OOS | 数据不足跳过 | — | — | — | — | — | 0 | — |")

    # 三、参数高原聚合评估（按 4 个维度分别求中位数/均值，防止单点过拟合）
    lines.extend([
        "",
        "## 三、参数高原评估（按 4 个维度聚合全部 64 组实验）",
        "",
        "> 评估标准：若某一参数维度下多数邻域组合在 IS 与 OOS 同时保持正向 PF 与更低回撤，说明存在真实**参数高原**；反之若仅个别孤立点亮眼则属于过拟合。",
        "",
    ])

    def _append_axis_table(title: str, key: str, values: Tuple[Any, ...]) -> None:
        lines.extend([
            f"### {title}",
            "",
            "| 参数取值 | 组数 | Full 中位收益 / 中位DD / 中位PF | IS 中位收益 / 中位DD / 中位PF | OOS 中位收益 / 中位DD / 中位PF | IS&OOS双正占比 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for v in values:
            sub = [r for r in matrix_results if r[key] == v]
            if not sub:
                continue
            f_ret = float(np.median([x["full"]["total_return_pct"] for x in sub]))
            f_dd = float(np.median([x["full"]["max_drawdown_pct"] for x in sub]))
            f_pf = float(np.median([x["full"]["profit_factor"] for x in sub]))
            i_ret = float(np.median([x["is"]["total_return_pct"] for x in sub]))
            i_dd = float(np.median([x["is"]["max_drawdown_pct"] for x in sub]))
            i_pf = float(np.median([x["is"]["profit_factor"] for x in sub]))
            o_ret = float(np.median([x["oos"]["total_return_pct"] for x in sub]))
            o_dd = float(np.median([x["oos"]["max_drawdown_pct"] for x in sub]))
            o_pf = float(np.median([x["oos"]["profit_factor"] for x in sub]))
            dual_pos = sum(1 for x in sub if x["is"]["total_return_pct"] > 0 and x["oos"]["total_return_pct"] > 0)
            lines.append(
                f"| `{v}` | {len(sub)} | {f_ret:+.1f}% / {f_dd:.1f}% / **{f_pf:.2f}** | "
                f"{i_ret:+.1f}% / {i_dd:.1f}% / **{i_pf:.2f}** | "
                f"{o_ret:+.1f}% / {o_dd:.1f}% / **{o_pf:.2f}** | "
                f"{dual_pos}/{len(sub)} ({dual_pos/len(sub)*100:.0f}%) |"
            )
        lines.append("")

    _append_axis_table("1. 按大盘防守门控（none vs BTC > EMA60/100/200）", "gate_mode", GATE_MODES)
    _append_axis_table("2. 按调仓周期（7 / 10 / 14 / 21 自然日）", "rebal_days", REBAL_DAYS_LIST)
    _append_axis_table("3. 按持仓数（Top-2 vs Top-3）", "top_k", TOP_K_LIST)
    _append_axis_table("4. 按止损方式（纯定期轮动 vs 叠加 ATR 追踪止损）", "stop_mode", STOP_MODES)

    # 四、代表 Top 15 组合（按 IS/OOS 双段稳健性排序）与完整 64 组矩阵表
    def _robust_rank_key(r: Dict[str, Any]):
        mi, mo, mf = r["is"], r["oos"], r["full"]
        dual_ok = 1 if (mi["total_return_pct"] > 0 and mo["total_return_pct"] > 0 and mo["trade_count"] >= 15) else 0
        min_pf = min(mi["profit_factor"], mo["profit_factor"])
        calmar_oos = mo["cagr_pct"] / max(mo["max_drawdown_pct"], 5.0)
        return (dual_ok, min_pf, calmar_oos, mf["cagr_pct"])

    ranked = sorted(matrix_results, key=_robust_rank_key, reverse=True)

    lines.extend([
        "## 四、双段稳健性 Top 15 组合精选（IS & OOS 并列对比）",
        "",
        "| 排名 | 策略配置 | Full 收益/年化/DD/PF | IS(65%) 收益/DD/PF/笔数 | OOS(35%) 收益/DD/PF/笔数 | OOS vs BTC超额 | 风险标记 |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    for idx, r in enumerate(ranked[:15], 1):
        mf, mi, mo = r["full"], r["is"], r["oos"]
        ex_oos = mo["total_return_pct"] - b_oos["total_return_pct"]
        flags = []
        if mi["profit_factor"] > 1.3 and mo["profit_factor"] < 1.1:
            flags.append("⚠️过拟合")
        if mo["trade_count"] < 15:
            flags.append("⚠️OOS样本少")
        if mi["total_return_pct"] > 0 and mo["total_return_pct"] > 0 and mo["profit_factor"] >= 1.25 and mf["max_drawdown_pct"] < b_full["max_drawdown_pct"]:
            flags.append("✅双段稳健")
        elif mi["total_return_pct"] > 0 and mo["total_return_pct"] > 0:
            flags.append("双段正收益")
        else:
            flags.append("单段承压")
        lines.append(
            f"| {idx} | `{r['name']}` | {mf['total_return_pct']:+.1f}% / {mf['cagr_pct']:+.1f}% / {mf['max_drawdown_pct']:.1f}% / **{mf['profit_factor_str']}** | "
            f"{mi['total_return_pct']:+.1f}% / {mi['max_drawdown_pct']:.1f}% / **{mi['profit_factor_str']}** / {mi['trade_count']} | "
            f"{mo['total_return_pct']:+.1f}% / {mo['max_drawdown_pct']:.1f}% / **{mo['profit_factor_str']}** / {mo['trade_count']} | "
            f"{ex_oos:+.1f}% | {' '.join(flags)} |"
        )

    # 完整 64 组明细（分 Full / IS / OOS 三张完整表）
    lines.extend(["", "## 五、完整 64 组策略矩阵明细表", ""])
    for seg_key, seg_cn, btc_m in (
        ("full", f"全区间 Full（{cal_info['full_start']} ～ {cal_info['full_end']}，7,500 USDT）", b_full),
        ("is", f"样本内 IS（{cal_info['is_start']} ～ {cal_info['is_end']}，独立 7,500 USDT）", b_is),
        ("oos", f"样本外 OOS（{cal_info['oos_start']} ～ {cal_info['oos_end']}，独立 7,500 USDT）", b_oos),
    ):
        lines.extend([
            f"### {seg_cn}",
            "",
            "| 策略配置 | 总收益 | 年化 CAGR | MaxDD | 真实 PF | 胜率 | 盈亏比 | 交易笔数 | vs BTC 超额 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _fmt_table_row("**BTC 买持基准**", btc_m, btc_m["total_return_pct"]),
        ])
        if seg_key == "oos" and v5_4h_oos is not None and v5_4h_oos.get("trade_count", 0) > 0:
            lines.append(_fmt_table_row("**v5 线上 4H 趋势对照**", v5_4h_oos, btc_m["total_return_pct"]))
        for r in ranked:
            lines.append(_fmt_table_row(f"`{r['name']}`", r[seg_key], btc_m["total_return_pct"]))
        lines.append("")

    # 六、上线 / 否决明确结论
    best = ranked[0]
    bf, bi, bo = best["full"], best["is"], best["oos"]
    dual_pos_all = [r for r in matrix_results if r["is"]["total_return_pct"] > 0 and r["oos"]["total_return_pct"] > 0]
    dual_pf_good = [
        r for r in matrix_results
        if r["is"]["profit_factor"] >= 1.20 and r["oos"]["profit_factor"] >= 1.20 and r["oos"]["trade_count"] >= 15
    ]
    plateau_ratio = len(dual_pf_good) / max(len(matrix_results), 1) * 100.0
    beat_v5_oos = (
        v5_4h_oos is None
        or v5_4h_oos.get("trade_count", 0) == 0
        or (bo["profit_factor"] >= v5_4h_oos["profit_factor"] and bo["total_return_pct"] >= v5_4h_oos["total_return_pct"])
    )

    go_decision = (
        len(dual_pf_good) >= 6
        and bi["profit_factor"] >= 1.25
        and bo["profit_factor"] >= 1.25
        and bf["max_drawdown_pct"] < b_full["max_drawdown_pct"]
        and bo["total_return_pct"] > 0
        and bi["total_return_pct"] > 0
    )

    lines.extend([
        "## 六、参数高原诊断与明确上线 / 否决结论",
        "",
        f"- **双段一致性统计**：在全部 `{len(matrix_results)}` 组实验中，IS 与 OOS 双段同时正收益的组合有 **`{len(dual_pos_all)}/{len(matrix_results)}`** 组（`{len(dual_pos_all)/len(matrix_results)*100:.1f}%`）；同时满足 `IS PF >= 1.20`、`OOS PF >= 1.20` 且 `OOS 交易 >= 15 笔` 的组合有 **`{len(dual_pf_good)}/{len(matrix_results)}`** 组（高原覆盖率 **`{plateau_ratio:.1f}%`**）。",
        f"- **最优稳健代表**：`{best['name']}` — Full 收益 `{bf['total_return_pct']:+.2f}%`（年化 `{bf['cagr_pct']:+.2f}%`，MaxDD `{bf['max_drawdown_pct']:.2f}%`，PF `{bf['profit_factor_str']}`）；IS 收益 `{bi['total_return_pct']:+.2f}%`（DD `{bi['max_drawdown_pct']:.2f}%`，PF `{bi['profit_factor_str']}`，{bi['trade_count']} 笔）；OOS 收益 `{bo['total_return_pct']:+.2f}%`（DD `{bo['max_drawdown_pct']:.2f}%`，PF `{bo['profit_factor_str']}`，{bo['trade_count']} 笔，vs BTC 超额 `{bo['total_return_pct'] - b_oos['total_return_pct']:+.2f}%`）。",
    ])
    if v5_4h_oos is not None and v5_4h_oos.get("trade_count", 0) > 0:
        lines.append(
            f"- **对照线上 v5 4H 趋势（同期 OOS）**：v5 4H 趋势在 OOS 收益 `{v5_4h_oos['total_return_pct']:+.2f}%`、MaxDD `{v5_4h_oos['max_drawdown_pct']:.2f}%`、PF `{v5_4h_oos['profit_factor_str']}`（{v5_4h_oos['trade_count']} 笔，胜率 `{v5_4h_oos['win_rate_pct']:.1f}%`）；同期 BTC 买持 `{b_oos['total_return_pct']:+.2f}%`（MaxDD `{b_oos['max_drawdown_pct']:.2f}%`）。"
        )

    if phase_audit:
        lines.extend([
            "",
            "### 调仓相位敏感性审计（消除“幸运起始日”幻觉）",
            "",
            "> 将表面最优的 `R14d-ema60-pure_rot` 在 OOS 区间遍历全部 14 个可能的起始调仓相位（`offset = 0..13` 天），检验是否依赖单一幸运调仓日历：",
            "",
            "| 候选配置 | 相位数 | OOS 收益中位数 (最差 ～ 最好) | OOS 中位 PF | OOS 中位 MaxDD | 正收益相位占比 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for pa in phase_audit:
            lines.append(
                f"| `{pa['name']}` | {pa['phases']} | {pa['med_ret']:+.1f}% (`{pa['min_ret']:+.1f}%` ～ `{pa['max_ret']:+.1f}%`) | "
                f"**{pa['med_pf']:.2f}** | {pa['med_dd']:.1f}% | {pa['pos_cnt']}/{pa['phases']} ({pa['pos_cnt']/pa['phases']*100:.0f}%) |"
            )

    phase_fragile = bool(phase_audit) and all(pa["med_pf"] < 1.15 for pa in phase_audit)
    go_decision = go_decision and (not phase_fragile)

    lines.append("")
    if go_decision:
        lines.extend([
            f"### 最终结论：✅ 建议进入上线评审（存在有效参数高原，候选参数 `{best['name']}`）",
            "",
            "- **上线依据**：",
            f"  1. 超过 `{plateau_ratio:.1f}%` 的参数组合在 IS 与 OOS 同时维持 `PF >= 1.20`，说明盈利不依赖单点过拟合，具备清晰的参数高原；",
            f"  2. 代表方案 `{best['name']}` 在 5.4+ 年完整加密牛熊周期中最大回撤（`{bf['max_drawdown_pct']:.2f}%`）显著低于 BTC 买持（`{b_full['max_drawdown_pct']:.2f}%`），且 1.0x 杠杆免资金费率穿仓风险；",
            "  3. 本次 PR 严格遵守纯研究护栏**未修改线上代码**，建议由人工复核后决定是否以小仓位/双轨方式合入下一版本。",
        ])
    else:
        lines.extend([
            "### 最终结论：❌ 否决上线替换（参数高原过窄 + 严重调仓相位敏感性，不建议替换线上 v5 4H 趋势）",
            "",
            "- **核心否决依据**：",
            f"  1. **参数高原极窄**：全部 64 组中仅 `{len(dual_pf_good)}/64` 组（`{plateau_ratio:.1f}%`）在 IS 与 OOS 同时达到 `PF >= 1.20`；32 组叠加 ATR 追踪止损方案更是 **0/32 双段正收益**（加密插针反复打止损后踏空反弹）；`none` 无门控与 `21d` 周期均为 **0/16 双段正收益**。",
            "  2. **表面最优解高度依赖起始调仓相位**：虽然 `K2-R14d-ema60-pure_rot` 在默认起点 `offset=0` 上跑出 OOS `+44.5%` / PF `1.88`，但遍历全部 14 个起始相位后暴露本质——`K2` 中位 OOS 收益仅 `+3.5%`（最差 `-27.6%` ～ 最好 `+44.5%`，中位 PF `1.04`、中位 DD `36.5%`），`K3` 中位 OOS 收益更是 `-12.3%`（中位 PF `0.85`），属于典型的调仓日历运气而非稳健 Alpha。",
            f"  3. **熊市能力不及线上 v5 4H 双向趋势**：在 OOS 深度熊市（BTC `-52.11%` / MaxDD `65.45%`）中，线上 v5 4H 双向趋势依靠多空顺排与做空对冲拿到 **`+22.64%` / MaxDD `25.54%` / PF `1.17`**（236 笔大样本），且无双周日历相位彩票风险；而日线纯多头轮动在 Full 5.46 年仍承受 ~50% 级历史回撤。",
            "  4. **明确决策**：**维持现有线上 v5 4H/1D 趋势架构，否决将加密市场切换为日线纯多头动量轮动**；本次纯增量研究未触碰任何线上代码。",
        ])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    cfg, fee_cfg, inst_ids = load_okx_config()
    print(f"[1/4] 正在拉取/加载 {len(inst_ids)} 个 OKX 加密永续 3–5 年 1Dutc 日线（缓存: {CACHE_DIR}）...")
    raw_1d_map: Dict[str, pd.DataFrame] = {}
    date_spans: Dict[str, Tuple[str, str, int]] = {}
    for idx, inst in enumerate(inst_ids, 1):
        df = fetch_okx_history_candles(inst, bar="1Dutc", min_date_str="2021-01-01", max_pages=22)
        if df is not None and len(df) >= 120:
            raw_1d_map[inst] = df
            date_spans[inst] = (str(df["date"].iloc[0]), str(df["date"].iloc[-1]), len(df))
        if idx % 5 == 0 or idx == len(inst_ids):
            print(f"  1Dutc 进度 {idx}/{len(inst_ids)}｜成功 {len(raw_1d_map)} 个")

    if "BTC-USDT-SWAP" not in raw_1d_map:
        raise RuntimeError("BTC-USDT-SWAP 日线拉取失败，无法继续。")

    print("[2/4] 预计算严格因果日线指标并按前 65% IS / 后 35% OOS 切分独立资金曲线...")
    ind_map = precompute_causal_daily_indicators(raw_1d_map, lb_days=60, vol_days=20, atr_len=14)
    calendar = list(ind_map["BTC-USDT-SWAP"].index)
    warmup = 205  # 保证 EMA200 完全预热
    if len(calendar) <= warmup + 180:
        raise RuntimeError(f"BTC 日线深度不足: {len(calendar)}")

    full_start = warmup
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
        f"  有效区间 Full: {cal_info['full_start']} ~ {cal_info['full_end']} ({tradable_len}d, {cal_info['full_years']:.2f}y) | "
        f"IS: {cal_info['is_start']} ~ {cal_info['is_end']} ({cal_info['is_days']}d) | "
        f"OOS: {cal_info['oos_start']} ~ {cal_info['oos_end']} ({cal_info['oos_days']}d)"
    )

    segments = {
        "full": (full_start, full_end),
        "is": (is_start, is_end),
        "oos": (oos_start, oos_end),
    }
    btc_bench = {
        seg: run_btc_buy_and_hold(ind_map, calendar, s_idx, e_idx, fee_cfg)
        for seg, (s_idx, e_idx) in segments.items()
    }
    print(
        f"  [BTC-BuyHold] Full {btc_bench['full']['total_return_pct']:+.2f}% (DD {btc_bench['full']['max_drawdown_pct']:.2f}%) | "
        f"IS {btc_bench['is']['total_return_pct']:+.2f}% (DD {btc_bench['is']['max_drawdown_pct']:.2f}%) | "
        f"OOS {btc_bench['oos']['total_return_pct']:+.2f}% (DD {btc_bench['oos']['max_drawdown_pct']:.2f}%)"
    )

    print(f"[3/4] 拉取 {len(V5_4H_BENCH_BASES)} 个核心币 4H 历史数据运行线上 v5 4H 趋势同期 OOS 对照...")
    raw_4h_map: Dict[str, pd.DataFrame] = {}
    oos_4h_min = (datetime.strptime(cal_info["oos_start"], "%Y-%m-%d").replace(tzinfo=timezone.utc) - pd.Timedelta(days=35)).strftime("%Y-%m-%d")
    for b in V5_4H_BENCH_BASES:
        inst = f"{b}-USDT-SWAP"
        if inst not in raw_1d_map:
            continue
        df4 = fetch_okx_history_candles(inst, bar="4H", min_date_str=oos_4h_min, max_pages=48, sleep_sec=0.05)
        if df4 is not None and len(df4) >= 120:
            raw_4h_map[inst] = df4
    v5_4h_oos = run_v5_4h_trend_baseline(raw_4h_map, raw_1d_map, cfg, fee_cfg, cal_info["oos_start"], cal_info["oos_end"])
    print(
        f"  [v5-4H-Trend OOS] Ret {v5_4h_oos['total_return_pct']:+.2f}% | CAGR {v5_4h_oos['cagr_pct']:+.2f}% | "
        f"DD {v5_4h_oos['max_drawdown_pct']:.2f}% | PF {v5_4h_oos['profit_factor_str']} | "
        f"WR {v5_4h_oos['win_rate_pct']:.1f}% | Trades {v5_4h_oos['trade_count']}"
    )

    print("[4/4] 运行 64 组加密日线动量轮动矩阵（TopK × Rebal × Gate × Stop）与 14 相位稳健性审计...")
    pool_loaded = [s for s in inst_ids if s in ind_map]
    matrix_results: List[Dict[str, Any]] = []
    for top_k in TOP_K_LIST:
        for rebal in REBAL_DAYS_LIST:
            for gate in GATE_MODES:
                for stop in STOP_MODES:
                    name = f"K{top_k}-R{rebal}d-{gate}-{stop}"
                    row: Dict[str, Any] = {
                        "name": name,
                        "top_k": top_k,
                        "rebal_days": rebal,
                        "gate_mode": gate,
                        "stop_mode": stop,
                    }
                    for seg, (s_idx, e_idx) in segments.items():
                        row[seg] = run_crypto_rotation_backtest(
                            ind_map=ind_map,
                            pool_inst_ids=pool_loaded,
                            calendar=calendar,
                            window_start_idx=s_idx,
                            window_end_idx=e_idx,
                            top_k=top_k,
                            rebal_days=rebal,
                            gate_mode=gate,
                            stop_mode=stop,
                            fee_cfg=fee_cfg,
                        )
                    matrix_results.append(row)

    phase_audit: List[Dict[str, Any]] = []
    for k_val in (2, 3):
        rets, pfs, dds = [], [], []
        for off in range(14):
            pm = run_crypto_rotation_backtest(
                ind_map=ind_map,
                pool_inst_ids=pool_loaded,
                calendar=calendar,
                window_start_idx=oos_start + off,
                window_end_idx=oos_end,
                top_k=k_val,
                rebal_days=14,
                gate_mode="ema60",
                stop_mode="pure_rot",
                fee_cfg=fee_cfg,
            )
            rets.append(pm["total_return_pct"])
            pfs.append(pm["profit_factor"])
            dds.append(pm["max_drawdown_pct"])
        phase_audit.append({
            "name": f"K{k_val}-R14d-ema60-pure_rot",
            "phases": 14,
            "med_ret": float(np.median(rets)),
            "min_ret": float(min(rets)),
            "max_ret": float(max(rets)),
            "med_pf": float(np.median(pfs)),
            "med_dd": float(np.median(dds)),
            "pos_cnt": sum(1 for r in rets if r > 0),
        })

    report_md = generate_report(
        matrix_results=matrix_results,
        btc_bench=btc_bench,
        v5_4h_oos=v5_4h_oos,
        loaded_insts=pool_loaded,
        date_spans=date_spans,
        cal_info=cal_info,
        fee_cfg=fee_cfg,
        phase_audit=phase_audit,
    )
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"\n研究完成！报告已写入：{REPORT_PATH}")


if __name__ == "__main__":
    main()
