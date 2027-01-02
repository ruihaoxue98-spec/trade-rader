#!/usr/bin/env python3
"""
模拟盘可视化生成器：
1. 维护 data/equity_history.csv（首次自动从 trades_history.csv 回溯补齐历史净值曲线，后续按节流规则增量记点）
2. 纯标准库生成暗/亮模式均清晰的高清 SVG 资产曲线图（data/charts/equity_okx.svg、data/charts/equity_a_share.svg）
3. 自动刷新仓库首页 README.md 看板（保留 DASHBOARD 锚点外的自定义内容）
4. 导出 docs/dashboard_data.json 供 GitHub Pages 交互式看板（docs/index.html）实时读取
"""

import csv
import html
import io
import json
import math
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

BASE_DIR = Path(__file__).resolve().parent
BJ_TZ = ZoneInfo("Asia/Shanghai")
NY_TZ = ZoneInfo("America/New_York")
OKX_DOMAINS = ("https://www.okx.com", "https://aws.okx.com")
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

US_HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}
CN_HOLIDAYS = {
    "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-04-06", "2026-05-01", "2026-05-04",
    "2026-05-05", "2026-06-19", "2026-09-25", "2026-10-01", "2026-10-02",
    "2026-10-05", "2026-10-06", "2026-10-07",
    "2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",
    "2027-02-11", "2027-04-05", "2027-05-03", "2027-05-04", "2027-10-01",
}

EQUITY_FIELDNAMES = [
    "timestamp",
    "a_share_equity",
    "a_share_realized",
    "a_share_unrealized",
    "a_share_positions",
    "okx_equity",
    "okx_realized",
    "okx_unrealized",
    "okx_positions",
]

MARKET_LABELS = {
    "a_share": "A股",
    "okx_us_stock": "OKX美股",
    "okx_crypto": "OKX币圈",
}
MARKET_ORDER = {"a_share": 0, "okx_us_stock": 1, "okx_crypto": 2}

STRATEGY_BUCKET_ORDER = (
    "a_core_etf",
    "a_sat_stock",
    "us_mom_rot",
    "crypto_4h_trend",
    "legacy_short",
)
STRATEGY_BUCKET_META: Dict[str, Dict[str, str]] = {
    "a_core_etf": {
        "label": "A股核心ETF轮动",
        "unit": "元",
        "market": "a_share",
        "desc": "50% 桶 · 双周动量 Top 3",
    },
    "a_sat_stock": {
        "label": "A股卫星龙头轮动",
        "unit": "元",
        "market": "a_share",
        "desc": "50% 桶 · 月度动量 Top 2 · 同行业限1",
    },
    "us_mom_rot": {
        "label": "美股动量轮动",
        "unit": "USDT",
        "market": "okx_us_stock",
        "desc": "1x · 双周动量 Top 3 · SPY>EMA60",
    },
    "crypto_4h_trend": {
        "label": "币圈4H趋势",
        "unit": "USDT",
        "market": "okx_crypto",
        "desc": "4H 趋势 + 1D EMA 顺排 · 最高3x",
    },
    "legacy_short": {
        "label": "历史短线",
        "unit": "",
        "market": "mixed",
        "desc": "早期 1H/60m/5x 历史短线交易",
    },
}

DEFAULT_SAT_POOL_SECTORS = ["光通信", "半导体", "新能源", "金融", "消费", "医药", "资源周期"]


def _atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """进程/线程安全的原子写盘：唯一临时文件 + flush + fsync + os.replace，异常自动清理残留。"""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def _fmt_price(val: float) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(v):
        return "N/A"
    a = abs(v)
    if a == 0:
        return "0.00"
    if a >= 1000:
        return f"{v:.2f}"
    if a >= 10:
        return f"{v:.3f}"
    if a >= 1:
        return f"{v:.4f}"
    if a >= 0.01:
        return f"{v:.5f}"
    digits = max(5, -int(math.floor(math.log10(a))) + 3)
    return f"{v:.{min(digits, 10)}f}"


def _parse_dt(val: Any) -> Optional[datetime]:
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=BJ_TZ)
        return dt.astimezone(BJ_TZ)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=BJ_TZ)
        except ValueError:
            continue
    return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _calc_account_snapshot(acc: Dict[str, Any]) -> Dict[str, Any]:
    init_cap = _safe_float(acc.get("initial_capital"), 0.0)
    cash = _safe_float(acc.get("cash"), 0.0)
    realized = _safe_float(acc.get("realized_pnl"), 0.0)
    positions = acc.get("positions") or {}
    used_margin = sum(_safe_float(p.get("margin_used"), 0.0) for p in positions.values())
    unrl = sum(_safe_float(p.get("unrealized_pnl"), 0.0) for p in positions.values())
    equity = round(cash + used_margin + unrl, 2)
    ret_pct = ((equity - init_cap) / init_cap * 100.0) if init_cap > 0 else 0.0
    util_pct = (used_margin / equity * 100.0) if equity > 0 else 0.0
    return {
        "initial_capital": round(init_cap, 2),
        "cash": round(cash, 2),
        "used_margin": round(used_margin, 2),
        "realized_pnl": round(realized, 2),
        "unrealized_pnl": round(unrl, 2),
        "equity": equity,
        "total_pnl": round(equity - init_cap, 2),
        "return_pct": round(ret_pct, 2),
        "margin_util_pct": round(util_pct, 2),
        "open_positions": len(positions),
    }


def load_trades(trades_csv_path: Path) -> List[Dict[str, Any]]:
    if not trades_csv_path.exists() or trades_csv_path.stat().st_size == 0:
        return []
    rows: List[Dict[str, Any]] = []
    seen_ids: Dict[str, int] = {}
    with open(trades_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            symbol = str(raw.get("symbol") or "").strip()
            if not symbol:
                continue
            exit_reason = str(raw.get("exit_reason") or "").strip()
            entry_tag_raw = str(raw.get("entry_tag") or "").strip()
            exit_cat = str(raw.get("exit_category") or "").strip()
            if not exit_cat:
                if (
                    "动量轮动" in entry_tag_raw
                    or "双周轮动" in entry_tag_raw
                    or "月度轮动" in entry_tag_raw
                    or "SPY跌破EMA60" in exit_reason
                    or "510300跌破EMA" in exit_reason
                    or "双周动量排名" in exit_reason
                    or "双周轮动跌出" in exit_reason
                    or "月度轮动跌出" in exit_reason
                ):
                    exit_cat = "动量轮动换仓"
                else:
                    exit_cat = exit_reason.split("(")[0].strip()
            close_time = str(raw.get("close_time") or "").strip()
            entry_time = str(raw.get("entry_time") or "").strip()
            symbol = str(raw.get("symbol") or "").strip()
            raw_tid = str(raw.get("trade_id") or "").strip() or f"{symbol}|{entry_time}|{close_time}"
            if raw_tid in seen_ids:
                seen_ids[raw_tid] += 1
                tid = f"{raw_tid}#{seen_ids[raw_tid]}"
            else:
                seen_ids[raw_tid] = 0
                tid = raw_tid
            close_dt = _parse_dt(close_time)
            rows.append(
                {
                    "trade_id": tid,
                    "close_time": close_time,
                    "close_dt": close_dt,
                    "market": str(raw.get("market") or "").strip(),
                    "symbol": symbol,
                    "name": re.sub(r"\s+", "", str(raw.get("name") or symbol)),
                    "side": str(raw.get("side") or "").strip(),
                    "entry_tag": str(raw.get("entry_tag") or "").strip(),
                    "source_tag": str(raw.get("source_tag") or "").strip(),
                    "entry_time": entry_time,
                    "entry_price": _safe_float(raw.get("entry_price")),
                    "exit_price": _safe_float(raw.get("exit_price")),
                    "leverage": _safe_float(raw.get("leverage"), 1.0),
                    "notional": _safe_float(raw.get("notional")),
                    "margin_used": _safe_float(raw.get("margin_used")),
                    "hold_hours": _safe_float(raw.get("hold_hours")),
                    "exit_category": exit_cat,
                    "exit_reason": exit_reason,
                    "gross_pnl": _safe_float(raw.get("gross_pnl")),
                    "fee": _safe_float(raw.get("fee")),
                    "net_pnl": _safe_float(raw.get("net_pnl")),
                    "return_on_margin_pct": _safe_float(raw.get("return_on_margin_pct")),
                    "entry_rr": str(raw.get("entry_rr") or "").strip(),
                }
            )
    rows.sort(key=lambda r: r["close_dt"] or datetime.min.replace(tzinfo=BJ_TZ))
    return rows


def _calc_group_stats(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "count": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "avg_ret_pct": 0.0,
            "net_pnl": 0.0,
            "fee": 0.0,
            "profit_factor": None,
            "profit_factor_str": "—",
        }
    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] < 0]
    gw = sum(t["net_pnl"] for t in wins)
    gl = abs(sum(t["net_pnl"] for t in losses))
    if gw <= 0:
        pf_val = 0.0
        pf_str = "0.00"
    elif gl <= 0:
        pf_val = None
        pf_str = "∞（全胜）" if len(wins) == n else "∞（无亏损）"
    else:
        pf_val = round(gw / gl, 2)
        pf_str = f"{pf_val:.2f}"
    return {
        "count": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / n * 100.0, 1),
        "avg_ret_pct": round(sum(t["return_on_margin_pct"] for t in trades) / n, 2),
        "net_pnl": round(sum(t["net_pnl"] for t in trades), 2),
        "fee": round(sum(t["fee"] for t in trades), 2),
        "profit_factor": pf_val,
        "profit_factor_str": pf_str,
    }


def _calc_series_drawdown(values: List[float]) -> Tuple[float, float, float]:
    """返回 (max_dd_pct, max_dd_abs, peak_value)。"""
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not clean:
        return 0.0, 0.0, 0.0
    peak = clean[0]
    max_dd_abs = 0.0
    max_dd_pct = 0.0
    for v in clean:
        if v > peak:
            peak = v
        dd_abs = peak - v
        dd_pct = (dd_abs / peak * 100.0) if peak > 0 else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
            max_dd_abs = dd_abs
    return round(max_dd_pct, 2), round(max_dd_abs, 2), round(peak, 2)


def sync_equity_history(
    portfolio: Dict[str, Any],
    trades: List[Dict[str, Any]],
    equity_csv_path: Path,
    min_interval_minutes: int = 15,
) -> List[Dict[str, Any]]:
    """
    同步总资产时间序列 CSV：
    - 若文件不存在或为空，自动根据 created_at 与 trades_history.csv 回溯重建历史净值点；
    - 历史曲线若出现字段缺失/断档，自动前向填充并补齐断档期间的新增平仓净值拐点；
    - 增量追加实时净值点（满足间隔 >= 15 分钟、或仓位/已实现盈亏变化、或净值变动 >= 0.15%）。
    """
    a_snap = _calc_account_snapshot(portfolio.get("a_share") or {})
    o_snap = _calc_account_snapshot(portfolio.get("okx") or {})

    now_dt = _parse_dt(portfolio.get("updated_at")) or _now_bj()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M")

    rows: List[Dict[str, Any]] = []
    if equity_csv_path.exists() and equity_csv_path.stat().st_size > 0:
        with open(equity_csv_path, "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                ts_clean = str(r.get("timestamp") or "").strip()
                if not ts_clean:
                    continue
                prev_row = rows[-1] if rows else None
                default_a_eq = prev_row["a_share_equity"] if prev_row else a_snap["initial_capital"]
                default_a_real = prev_row["a_share_realized"] if prev_row else 0.0
                default_o_eq = prev_row["okx_equity"] if prev_row else o_snap["initial_capital"]
                default_o_real = prev_row["okx_realized"] if prev_row else 0.0
                rows.append(
                    {
                        "timestamp": ts_clean,
                        "a_share_equity": _safe_float(r.get("a_share_equity"), default_a_eq),
                        "a_share_realized": _safe_float(r.get("a_share_realized"), default_a_real),
                        "a_share_unrealized": _safe_float(r.get("a_share_unrealized"), 0.0),
                        "a_share_positions": int(_safe_float(r.get("a_share_positions"), 0)),
                        "okx_equity": _safe_float(r.get("okx_equity"), default_o_eq),
                        "okx_realized": _safe_float(r.get("okx_realized"), default_o_real),
                        "okx_unrealized": _safe_float(r.get("okx_unrealized"), 0.0),
                        "okx_positions": int(_safe_float(r.get("okx_positions"), 0)),
                    }
                )

    dirty = False
    if len(rows) > 1:
        sorted_rows = sorted(
            rows,
            key=lambda r: _parse_dt(r["timestamp"]) or datetime.min.replace(tzinfo=BJ_TZ),
        )
        if sorted_rows != rows:
            rows = sorted_rows
            dirty = True

    if not rows:
        # 首次初始化：从建账时间 + 历史已平仓逐笔回溯出完整曲线
        parsed_created = _parse_dt(portfolio.get("created_at"))
        trade_dts = [t["close_dt"] for t in trades if t.get("close_dt") is not None]
        if parsed_created is not None:
            created_dt = parsed_created
        elif trade_dts:
            created_dt = min(now_dt, min(trade_dts))
        else:
            created_dt = now_dt
        a_eq = a_snap["initial_capital"]
        o_eq = o_snap["initial_capital"]
        a_real = 0.0
        o_real = 0.0
        rows.append(
            {
                "timestamp": created_dt.strftime("%Y-%m-%d %H:%M"),
                "a_share_equity": round(a_eq, 2),
                "a_share_realized": 0.0,
                "a_share_unrealized": 0.0,
                "a_share_positions": 0,
                "okx_equity": round(o_eq, 2),
                "okx_realized": 0.0,
                "okx_unrealized": 0.0,
                "okx_positions": 0,
            }
        )
        for t in trades:
            if t["market"] == "a_share":
                a_real = round(a_real + t["net_pnl"], 2)
                a_eq = round(a_snap["initial_capital"] + a_real, 2)
            else:
                o_real = round(o_real + t["net_pnl"], 2)
                o_eq = round(o_snap["initial_capital"] + o_real, 2)
            ts_str = t["close_time"] or now_str
            pt = {
                "timestamp": ts_str,
                "a_share_equity": a_eq,
                "a_share_realized": a_real,
                "a_share_unrealized": 0.0,
                "a_share_positions": 0,
                "okx_equity": o_eq,
                "okx_realized": o_real,
                "okx_unrealized": 0.0,
                "okx_positions": 0,
            }
            if rows and rows[-1]["timestamp"] == ts_str:
                rows[-1] = pt
            else:
                rows.append(pt)
        dirty = True
    else:
        # 历史曲线断档修复：若 last_dt 之后、当前时刻之前有已平仓记录，增量补齐断档期已实现净值点
        last_dt_existing = _parse_dt(rows[-1]["timestamp"])
        now_min_dt = now_dt.replace(second=0, microsecond=0)
        if last_dt_existing is not None:
            gap_trades = [
                t for t in trades
                if t.get("close_dt") is not None
                and last_dt_existing < t["close_dt"] < now_min_dt
                and (t.get("close_time") or "") != now_str
            ]
            if gap_trades:
                cur_a_real = rows[-1]["a_share_realized"]
                cur_o_real = rows[-1]["okx_realized"]
                cur_a_eq = rows[-1]["a_share_equity"]
                cur_o_eq = rows[-1]["okx_equity"]
                for t in gap_trades:
                    if t["market"] == "a_share":
                        cur_a_real = round(cur_a_real + t["net_pnl"], 2)
                        cur_a_eq = round(a_snap["initial_capital"] + cur_a_real, 2)
                    else:
                        cur_o_real = round(cur_o_real + t["net_pnl"], 2)
                        cur_o_eq = round(o_snap["initial_capital"] + cur_o_real, 2)
                    ts_str = t["close_time"]
                    pt = {
                        "timestamp": ts_str,
                        "a_share_equity": cur_a_eq,
                        "a_share_realized": cur_a_real,
                        "a_share_unrealized": 0.0,
                        "a_share_positions": 0,
                        "okx_equity": cur_o_eq,
                        "okx_realized": cur_o_real,
                        "okx_unrealized": 0.0,
                        "okx_positions": 0,
                    }
                    if rows[-1]["timestamp"] == ts_str:
                        rows[-1] = pt
                    else:
                        rows.append(pt)
                dirty = True

    live_row = {
        "timestamp": now_str,
        "a_share_equity": a_snap["equity"],
        "a_share_realized": a_snap["realized_pnl"],
        "a_share_unrealized": a_snap["unrealized_pnl"],
        "a_share_positions": a_snap["open_positions"],
        "okx_equity": o_snap["equity"],
        "okx_realized": o_snap["realized_pnl"],
        "okx_unrealized": o_snap["unrealized_pnl"],
        "okx_positions": o_snap["open_positions"],
    }

    last = rows[-1]
    last_dt = _parse_dt(last["timestamp"])
    mins_diff = ((now_dt - last_dt).total_seconds() / 60.0) if last_dt else float(min_interval_minutes)
    a_move_pct = abs(live_row["a_share_equity"] - last["a_share_equity"]) / max(abs(last["a_share_equity"]), 1e-9) * 100.0
    o_move_pct = abs(live_row["okx_equity"] - last["okx_equity"]) / max(abs(last["okx_equity"]), 1e-9) * 100.0
    state_changed = (
        live_row["a_share_positions"] != last["a_share_positions"]
        or live_row["okx_positions"] != last["okx_positions"]
        or abs(live_row["a_share_realized"] - last["a_share_realized"]) >= 0.01
        or abs(live_row["okx_realized"] - last["okx_realized"]) >= 0.01
    )

    if last["timestamp"] == now_str:
        if last != live_row:
            rows[-1] = live_row
            dirty = True
    elif mins_diff >= min_interval_minutes or state_changed or a_move_pct >= 0.15 or o_move_pct >= 0.15:
        rows.append(live_row)
        dirty = True

    if dirty or not equity_csv_path.exists():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=EQUITY_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        _atomic_write_text(equity_csv_path, buf.getvalue(), encoding="utf-8")

    return rows


def downsample_equity_history(
    rows: List[Dict[str, Any]],
    keep_timestamps: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """
    对净值历史记录进行分层降采样（纯函数，不修改输入列表）：
    以最后一条记录的时间戳为基准 latest_dt：
    - 近 7 天内（age <= 7d）：保留全部原始点；
    - 7~30 天内（7d < age <= 30d）：按每 4 小时分桶，每桶保留最后一条记录；
    - 超过 30 天（age > 30d）：按自然日分桶，每日保留最后一条记录；
    强制保留首条、末条，以及 keep_timestamps 指定的锚点时间戳。
    返回列表严格按时间升序且无重复 timestamp。
    """
    if not rows:
        return []

    keep_set: Set[str] = {
        str(ts).strip() for ts in (keep_timestamps or ()) if str(ts).strip()
    }
    min_dt = datetime.min.replace(tzinfo=BJ_TZ)

    indexed: List[Tuple[datetime, int, str, Optional[datetime], Dict[str, Any]]] = []
    for orig_idx, row in enumerate(rows):
        ts_str = str(row.get("timestamp") or "").strip()
        dt = _parse_dt(ts_str)
        indexed.append((dt if dt is not None else min_dt, orig_idx, ts_str, dt, row))
    indexed.sort(key=lambda item: (item[0], item[1]))

    # 去重相同 timestamp（保留排序后更靠后的记录），保证返回无重复时间戳
    deduped: List[Tuple[str, Optional[datetime], Dict[str, Any]]] = []
    ts_to_pos: Dict[str, int] = {}
    for _, _, ts_str, dt, row in indexed:
        if ts_str in ts_to_pos:
            deduped[ts_to_pos[ts_str]] = (ts_str, dt, row)
        else:
            ts_to_pos[ts_str] = len(deduped)
            deduped.append((ts_str, dt, row))

    if len(deduped) <= 1:
        return [item[2] for item in deduped]

    latest_dt: Optional[datetime] = None
    for _, dt, _ in reversed(deduped):
        if dt is not None:
            latest_dt = dt
            break

    if latest_dt is None:
        return [item[2] for item in deduped]

    seven_days = timedelta(days=7)
    thirty_days = timedelta(days=30)

    kept_indices: Set[int] = {0, len(deduped) - 1}
    bucket_4h: Dict[Tuple[Any, int], int] = {}
    bucket_1d: Dict[Any, int] = {}

    for pos, (ts_str, dt, _) in enumerate(deduped):
        if ts_str in keep_set or dt is None:
            kept_indices.add(pos)
        if dt is None:
            continue
        age = latest_dt - dt
        if age <= seven_days:
            kept_indices.add(pos)
        elif age <= thirty_days:
            bucket_4h[(dt.date(), dt.hour // 4)] = pos
        else:
            bucket_1d[dt.date()] = pos

    kept_indices.update(bucket_4h.values())
    kept_indices.update(bucket_1d.values())

    return [deduped[i][2] for i in sorted(kept_indices)]


def render_equity_svg(
    title: str,
    unit: str,
    initial_capital: float,
    points: List[Tuple[str, float]],
    out_path: Path,
) -> str:
    """用纯标准库生成高清金融卡片风格 SVG 净值曲线（无需 matplotlib，GitHub README 原生渲染）。"""
    width, height = 880, 310
    pad_l, pad_r, pad_t, pad_b = 82, 28, 76, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    safe_init = _safe_float(initial_capital, 0.0)
    clean_points: List[Tuple[str, float]] = []
    for ts_label, raw_val in points:
        fallback_v = clean_points[-1][1] if clean_points else safe_init
        clean_points.append((str(ts_label or ""), _safe_float(raw_val, fallback_v)))
    if not clean_points:
        clean_points = [(_now_bj().strftime("%Y-%m-%d %H:%M"), safe_init)]
    points = clean_points
    initial_capital = safe_init

    values = [p[1] for p in points]
    curr_val = values[-1]
    ret_pct = ((curr_val - initial_capital) / initial_capital * 100.0) if initial_capital > 0 else 0.0
    max_dd_pct, _, peak_val = _calc_series_drawdown(values)

    is_positive = curr_val >= initial_capital
    accent = "#10b981" if is_positive else "#ef4444"
    accent_bg = "rgba(16,185,129,0.14)" if is_positive else "rgba(239,68,68,0.14)"
    grad_id = f"area_{re.sub(r'[^a-zA-Z0-9]', '_', out_path.stem)}"

    all_y = values + [initial_capital]
    y_min = min(all_y)
    y_max = max(all_y)
    span = y_max - y_min
    if span < max(initial_capital * 0.008, 1e-6):
        pad_y = max(initial_capital * 0.01, 1.0)
        y_min -= pad_y
        y_max += pad_y
    else:
        y_min -= span * 0.14
        y_max += span * 0.14
    y_span = max(y_max - y_min, 1e-9)

    def x_at(idx: int) -> float:
        if len(points) <= 1:
            return pad_l + plot_w * 0.5
        return pad_l + (idx / (len(points) - 1)) * plot_w

    def y_at(val: float) -> float:
        return pad_t + (y_max - val) / y_span * plot_h

    coords = [(x_at(i), y_at(v)) for i, (_, v) in enumerate(points)]
    line_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
    if len(coords) == 1:
        x0, y0 = coords[0]
        line_d = f"M{pad_l:.1f},{y0:.1f} L{pad_l + plot_w:.1f},{y0:.1f}"
        area_d = f"M{pad_l:.1f},{y0:.1f} L{pad_l + plot_w:.1f},{y0:.1f} L{pad_l + plot_w:.1f},{pad_t + plot_h:.1f} L{pad_l:.1f},{pad_t + plot_h:.1f} Z"
    else:
        area_d = (
            f"{line_d} L{coords[-1][0]:.1f},{pad_t + plot_h:.1f} "
            f"L{coords[0][0]:.1f},{pad_t + plot_h:.1f} Z"
        )

    # Y 轴 4 档网格
    grid_parts: List[str] = []
    for k in range(5):
        frac = k / 4.0
        yv = y_max - frac * y_span
        yp = pad_t + frac * plot_h
        lbl = f"{yv:,.0f}" if abs(yv) >= 1000 else f"{yv:,.2f}"
        grid_parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#222c38" stroke-width="1"/>'
            f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" fill="#8b9bb0" font-size="11" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{lbl}</text>'
        )

    # 初始本金虚线
    base_y = y_at(initial_capital)
    base_lbl = f"{initial_capital:,.0f}" if initial_capital >= 1000 else f"{initial_capital:,.2f}"
    baseline_svg = (
        f'<line x1="{pad_l}" y1="{base_y:.1f}" x2="{width - pad_r}" y2="{base_y:.1f}" '
        f'stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,5" opacity="0.85"/>'
        f'<text x="{width - pad_r - 4}" y="{base_y - 6:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">初始本金 {base_lbl}</text>'
    )

    # X 轴最多 5 个均匀分布的时间刻度
    x_labels: List[str] = []
    if len(points) == 1:
        idxs = [0]
    else:
        tick_n = min(5, len(points))
        idxs = sorted({round(t * (len(points) - 1) / (tick_n - 1)) for t in range(tick_n)})
    for idx in idxs:
        ts_raw = points[idx][0]
        short_ts = ts_raw[5:16] if len(ts_raw) >= 16 else ts_raw
        xp = x_at(idx)
        anchor = "start" if idx == idxs[0] and len(idxs) > 1 else ("end" if idx == idxs[-1] and len(idxs) > 1 else "middle")
        x_labels.append(
            f'<text x="{xp:.1f}" y="{height - 16}" text-anchor="{anchor}" fill="#8b9bb0" font-size="11" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(short_ts)}</text>'
        )

    last_x, last_y = coords[-1]
    sign = "+" if ret_pct >= 0 else ""
    safe_title = html.escape(title)
    safe_unit = html.escape(unit)
    curr_text = f"{curr_val:,.2f} {safe_unit}"
    ret_badge = f"{sign}{ret_pct:.2f}%"
    meta_text = f"峰值 {peak_val:,.2f} · 最大回撤 {max_dd_pct:.2f}% · 样本 {len(points)} 点"

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{safe_title}">
  <defs>
    <linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{accent}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="{accent}" stop-opacity="0.01"/>
    </linearGradient>
  </defs>
  <rect width="{width}" height="{height}" rx="12" fill="#0f141b"/>
  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="none" stroke="#222c38"/>

  <text x="24" y="30" fill="#94a3b8" font-size="13" font-weight="600" font-family="-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif">{safe_title}</text>
  <text x="24" y="57" fill="#f8fafc" font-size="22" font-weight="700" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{curr_text}</text>
  <rect x="{width - 118}" y="18" width="94" height="26" rx="6" fill="{accent_bg}"/>
  <text x="{width - 71}" y="35.5" text-anchor="middle" fill="{accent}" font-size="13" font-weight="700" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{ret_badge}</text>
  <text x="{width - 24}" y="57" text-anchor="end" fill="#8b9bb0" font-size="11.5" font-family="-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif">{html.escape(meta_text)}</text>

  {"".join(grid_parts)}
  {baseline_svg}
  <path d="{area_d}" fill="url(#{grad_id})"/>
  <path d="{line_d}" fill="none" stroke="{accent}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>
  <circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="7" fill="{accent}" opacity="0.22"/>
  <circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="3.6" fill="{accent}" stroke="#0f141b" stroke-width="1.5"/>
  {"".join(x_labels)}
</svg>
'''
    _atomic_write_text(out_path, svg, encoding="utf-8")
    return svg


def _build_order_guide(
    *,
    market: str,
    symbol: str,
    side: str,
    is_rotation: bool,
    entry_p: float,
    last_p: float,
    extreme_p: float,
    stop_p: float,
    init_stop: float,
    init_risk: float,
    last_atr: float,
    strategy_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """预计算持仓实盘挂单指引参数（山寨币比例追踪 / 主流币 ATR 价距 / 轮动 / 标准）。"""
    s = strategy_cfg or {}
    is_long = str(side or "long").strip().lower() != "short"
    sign = 1.0 if is_long else -1.0

    raw_exclude = s.get("crypto_alt_peak_dd_exclude_symbols")
    if isinstance(raw_exclude, (list, tuple, set)):
        alt_exclude = {str(x).strip() for x in raw_exclude if str(x).strip()}
    else:
        alt_exclude = {"BTC-USDT-SWAP", "ETH-USDT-SWAP"}

    if is_rotation:
        mode = "rotation"
    elif market == "okx_crypto":
        mode = "crypto_major" if str(symbol).strip() in alt_exclude else "crypto_alt"
    else:
        mode = "standard"

    cur_pct_raw = ((last_p - entry_p) / entry_p * 100.0 * sign) if entry_p > 0 else 0.0
    ext_pct_raw = ((extreme_p - entry_p) / entry_p * 100.0 * sign) if entry_p > 0 else 0.0
    cur_r_raw = ((last_p - entry_p) / init_risk * sign) if init_risk > 0 else 0.0
    ext_r_raw = ((extreme_p - entry_p) / init_risk * sign) if init_risk > 0 else 0.0

    partial_r = _safe_float(s.get("partial_tp_r_mult"), 1.2)
    be_buf_pct = _safe_float(s.get("be_buffer_pct"), 0.35) / 100.0
    be_lock_r = _safe_float(s.get("be_lock_r_mult"), 0.25)
    lock_2r_floor = _safe_float(s.get("step_lock_2r_floor"), 1.0)
    lock_3r_floor = _safe_float(s.get("step_lock_3r_floor"), 2.0)
    trail_atr_mult = _safe_float(s.get("trail_atr_mult"), 3.0)
    trail_atr_mult_tight = _safe_float(s.get("trail_atr_mult_tight"), 2.5)

    def _px(val: float) -> float:
        return round(max(val, 0.0), 8) if entry_p > 0 else 0.0

    be_offset = max(entry_p * be_buf_pct, be_lock_r * init_risk) if entry_p > 0 else 0.0
    r12_trigger = _px(entry_p + sign * partial_r * init_risk)
    r12_lock = _px(entry_p + sign * be_offset)
    r20_trigger = _px(entry_p + sign * 2.0 * init_risk)
    r20_lock = _px(entry_p + sign * lock_2r_floor * init_risk)
    r30_trigger = _px(entry_p + sign * 3.0 * init_risk)
    r30_lock = _px(entry_p + sign * lock_3r_floor * init_risk)

    safe_atr = max(last_atr, 0.0)
    trail_atr_3 = round(safe_atr * trail_atr_mult, 8)
    trail_atr_25 = round(safe_atr * trail_atr_mult_tight, 8)

    alt_trigger_pct: Optional[float] = None
    alt_lock_pct: Optional[float] = None
    alt_trigger_price: Optional[float] = None
    alt_activated = False
    alt_current_cap: Optional[float] = None

    if mode == "crypto_alt":
        trig_pct = _safe_float(s.get("crypto_alt_peak_dd_trigger_pct"), 15.0)
        lock_pct = _safe_float(s.get("crypto_alt_peak_dd_lock_pct"), 10.0)
        alt_trigger_pct = round(trig_pct, 4)
        alt_lock_pct = round(lock_pct, 4)
        if entry_p > 0:
            alt_trigger_price = round(
                max(entry_p * (1.0 + sign * trig_pct / 100.0), 0.0),
                8,
            )
        else:
            alt_trigger_price = 0.0
        if trig_pct > 0 and lock_pct > 0 and ext_pct_raw >= trig_pct:
            alt_activated = True
            if extreme_p > 0:
                alt_current_cap = round(
                    max(extreme_p * (1.0 - sign * lock_pct / 100.0), 0.0),
                    8,
                )

    return {
        "mode": mode,
        "hard_stop": round(stop_p, 8),
        "init_stop": round(init_stop, 8),
        "cur_r": round(cur_r_raw, 4),
        "ext_r": round(ext_r_raw, 4),
        "cur_pct": round(cur_pct_raw, 4),
        "ext_pct": round(ext_pct_raw, 4),
        "partial_r": partial_r,
        "r12_trigger": r12_trigger,
        "r12_lock": r12_lock,
        "r20_trigger": r20_trigger,
        "r20_lock": r20_lock,
        "r30_trigger": r30_trigger,
        "r30_lock": r30_lock,
        "trail_atr_mult": trail_atr_mult,
        "trail_atr_mult_tight": trail_atr_mult_tight,
        "trail_atr_3": trail_atr_3,
        "trail_atr_25": trail_atr_25,
        "alt_trigger_pct": alt_trigger_pct,
        "alt_lock_pct": alt_lock_pct,
        "alt_trigger_price": alt_trigger_price,
        "alt_activated": alt_activated,
        "alt_current_cap": alt_current_cap,
    }


def _collect_open_positions(
    portfolio: Dict[str, Any],
    sector_lookup: Optional[Dict[str, str]] = None,
    strategy_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    sec_map = sector_lookup or {}
    strat_cfg = (
        strategy_cfg
        if isinstance(strategy_cfg, dict)
        else (_load_dashboard_config().get("strategy") or {})
    )
    for acc_key, unit, short_unit in (("a_share", "CNY", "元"), ("okx", "USDT", "U")):
        acc = portfolio.get(acc_key) or {}
        acc_snap = _calc_account_snapshot(acc)
        equity = acc_snap["equity"]
        for pos_key, pos in (acc.get("positions") or {}).items():
            mkt = str(pos.get("market") or ("a_share" if acc_key == "a_share" else "okx_crypto"))
            raw_sym = str(pos.get("symbol") or "").strip()
            if acc_key == "a_share":
                if raw_sym and not raw_sym.startswith("A_SHARE:"):
                    sym = raw_sym
                elif str(pos_key).startswith("A_SHARE:") and len(str(pos_key).split(":")) >= 2:
                    sym = str(pos_key).split(":")[1].strip()
                else:
                    sym = str(pos_key)
                tranche_id = str(pos.get("tranche_id") or "").strip().upper()
                if not tranche_id and str(pos_key).upper().endswith((":S0", ":S1")):
                    tranche_id = str(pos_key).upper().rsplit(":", 1)[-1]
                if not tranche_id:
                    etag_u = str(pos.get("entry_tag") or "").upper()
                    if "[S1]" in etag_u:
                        tranche_id = "S1"
                    elif "[S0]" in etag_u:
                        tranche_id = "S0"
            elif mkt == "okx_us_stock" or str(pos_key).startswith("US:"):
                if raw_sym and not raw_sym.startswith("US:"):
                    sym = raw_sym
                elif str(pos_key).startswith("US:") and len(str(pos_key).split(":")) >= 2:
                    sym = str(pos_key).split(":")[1].strip()
                else:
                    sym = str(pos_key)
                tranche_id = str(pos.get("tranche_id") or "").strip().upper()
                if not tranche_id and str(pos_key).upper().endswith((":U0", ":U1")):
                    tranche_id = str(pos_key).upper().rsplit(":", 1)[-1]
                if not tranche_id:
                    etag_u = str(pos.get("entry_tag") or "").upper()
                    if "[U1]" in etag_u:
                        tranche_id = "U1"
                    elif "[U0]" in etag_u:
                        tranche_id = "U0"
            else:
                sym = str(pos_key)
                tranche_id = ""
            name = re.sub(r"\s+", "", str(pos.get("name") or sym)).replace("|", "/")
            side = str(pos.get("side") or "long")
            entry_p = _safe_float(pos.get("entry_price"))
            last_p = _safe_float(pos.get("last_price"), entry_p)
            stop_p = _safe_float(pos.get("trail_stop"), _safe_float(pos.get("init_stop")))
            init_stop = _safe_float(pos.get("init_stop"), stop_p)
            raw_init_risk = _safe_float(pos.get("init_risk"), -1.0)
            init_risk = raw_init_risk if raw_init_risk > 0 else abs(entry_p - init_stop)
            raw_extreme = _safe_float(pos.get("extreme_price"), 0.0)
            extreme_p = raw_extreme if raw_extreme > 0 else last_p
            last_atr = max(_safe_float(pos.get("last_atr"), 0.0), 0.0)
            stop_ts_f = _safe_float(pos.get("stop_updated_ts"), 0.0)
            stop_updated_ts = int(stop_ts_f) if stop_ts_f > 0 else None
            margin = _safe_float(pos.get("margin_used"))
            notional = _safe_float(pos.get("notional"))
            unrl = _safe_float(pos.get("unrealized_pnl"))
            ret_pct = (unrl / margin * 100.0) if margin > 0 else 0.0
            weight_pct = (margin / equity * 100.0) if equity > 0 else 0.0
            source_tag = str(pos.get("source_tag") or "")
            entry_tag = str(pos.get("entry_tag") or "")
            sector = str(pos.get("sector") or "").strip() or (sec_map.get(str(sym).strip(), "") if mkt == "a_share" else "")
            if source_tag == "A-Core-ETF-Rot" or "核心ETF双周轮动" in entry_tag:
                is_rotation = True
                rotation_type = "a_core_etf"
                rotation_badge = "核心ETF双周轮动"
                rotation_rule = "双周轮动(510300>EMA60)"
            elif source_tag == "A-Sat-Stock-Rot" or "卫星龙头月度轮动" in entry_tag:
                is_rotation = True
                rotation_type = "a_sat_stock"
                rotation_badge = f"卫星龙头[{tranche_id}]" if tranche_id else "卫星龙头月度轮动"
                rotation_rule = f"月度错峰[{tranche_id}](510300>EMA60)" if tranche_id else "月度轮动(510300>EMA60)"
            elif source_tag == "US-D4-MomRot" or "动量轮动" in entry_tag:
                is_rotation = True
                rotation_type = "us_mom_rot"
                rotation_badge = f"双周错峰[{tranche_id}]" if tranche_id else "双周轮动"
                rotation_rule = f"双周错峰[{tranche_id}](SPY>EMA60)" if tranche_id else "双周轮动(SPY>EMA60)"
            else:
                is_rotation = False
                rotation_type = ""
                rotation_badge = ""
                rotation_rule = ""
            order_guide = _build_order_guide(
                market=mkt,
                symbol=sym,
                side=side,
                is_rotation=is_rotation,
                entry_p=entry_p,
                last_p=last_p,
                extreme_p=extreme_p,
                stop_p=stop_p,
                init_stop=init_stop,
                init_risk=init_risk,
                last_atr=last_atr,
                strategy_cfg=strat_cfg,
            )
            items.append(
                {
                    "account": acc_key,
                    "market": mkt,
                    "market_label": MARKET_LABELS.get(mkt, mkt),
                    "pos_key": str(pos_key),
                    "symbol": sym,
                    "tranche_id": tranche_id,
                    "name": name,
                    "sector": sector,
                    "side": side,
                    "entry_tag": entry_tag,
                    "source_tag": source_tag,
                    "is_rotation": is_rotation,
                    "rotation_type": rotation_type,
                    "rotation_badge": rotation_badge,
                    "rotation_rule": rotation_rule,
                    "pending_rot_exit": str(pos.get("pending_rot_exit") or ""),
                    "entry_time": str(pos.get("entry_time") or "")[:16].replace("T", " "),
                    "entry_price": entry_p,
                    "last_price": last_p,
                    "extreme_price": extreme_p,
                    "trail_stop": stop_p,
                    "init_stop": init_stop,
                    "init_risk": round(init_risk, 8),
                    "last_atr": round(last_atr, 8),
                    "stop_updated_ts": stop_updated_ts,
                    "order_guide": order_guide,
                    "be_moved": bool(pos.get("be_moved", False)),
                    "partial_tp_done": bool(pos.get("partial_tp_done", False)),
                    "step_lock_level": int(_safe_float(pos.get("step_lock_level"), 0)),
                    "leverage": _safe_float(pos.get("leverage"), 1.0),
                    "notional": round(notional, 2),
                    "margin_used": round(margin, 2),
                    "weight_pct": round(weight_pct, 1),
                    "unrealized_pnl": round(unrl, 2),
                    "return_on_margin_pct": round(ret_pct, 2),
                    "currency": unit,
                    "short_unit": short_unit,
                }
            )
    items.sort(key=lambda x: (MARKET_ORDER.get(x["market"], 9), x["symbol"], x.get("tranche_id", "")))
    return items


def _http_get_json(url: str, timeout: int = 12) -> Any:
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def _a_share_prefix(code: str) -> str:
    c = re.sub(r"\D", "", str(code)).zfill(6)
    if c.startswith(("5", "6", "9")) and not c.startswith("92"):
        return f"sh{c}"
    if c.startswith(("4", "8", "92")):
        return f"bj{c}"
    return f"sz{c}"


def _bar_duration_ms(bar: str) -> int:
    mapping = {
        "5m": 5 * 60 * 1000,
        "15m": 15 * 60 * 1000,
        "m15": 15 * 60 * 1000,
        "1H": 60 * 60 * 1000,
        "m60": 60 * 60 * 1000,
        "4H": 4 * 60 * 60 * 1000,
        "1Dutc": 24 * 60 * 60 * 1000,
    }
    return mapping.get(bar, 15 * 60 * 1000)


def _choose_okx_bar(hold_hours: float) -> str:
    if hold_hours <= 6.0:
        return "5m"
    if hold_hours <= 20.0:
        return "15m"
    if hold_hours <= 85.0:
        return "1H"
    if hold_hours <= 360.0:
        return "4H"
    return "1Dutc"


def _fetch_okx_trade_candles(
    symbol: str, entry_dt: datetime, close_dt: datetime, hold_hours: float
) -> Tuple[str, List[List[Any]]]:
    bar = _choose_okx_bar(hold_hours)
    bar_ms = _bar_duration_ms(bar)
    pad_ms = bar_ms * 3
    start_ms = int(entry_dt.timestamp() * 1000) - pad_ms
    end_ms = int(close_dt.timestamp() * 1000) + pad_ms

    merged: Dict[int, List[Any]] = {}
    for endpoint in ("/api/v5/market/history-candles", "/api/v5/market/candles"):
        params = urllib.parse.urlencode(
            {
                "instId": symbol,
                "bar": bar,
                "after": str(end_ms),
                "before": str(start_ms),
                "limit": "100",
            }
        )
        fetched = False
        for domain in OKX_DOMAINS:
            try:
                j = _http_get_json(f"{domain}{endpoint}?{params}", timeout=10)
                if isinstance(j, dict) and j.get("code") == "0":
                    for row in j.get("data") or []:
                        if not isinstance(row, (list, tuple)) or len(row) < 5:
                            continue
                        try:
                            ts_ms = int(row[0])
                            o_v, h_v, l_v, c_v = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                        except (TypeError, ValueError):
                            continue
                        if not all(math.isfinite(x) and x > 0 for x in (o_v, h_v, l_v, c_v)):
                            continue
                        if start_ms - bar_ms <= ts_ms <= end_ms + bar_ms:
                            ts_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d %H:%M")
                            merged[ts_ms] = [
                                ts_str,
                                round(o_v, 6),
                                round(h_v, 6),
                                round(l_v, 6),
                                round(c_v, 6),
                            ]
                    fetched = True
                    break
            except Exception:
                continue
        # 若 history-candles 已覆盖到平仓时刻，无需再请求 candles
        if fetched and merged and max(merged.keys()) >= int(close_dt.timestamp() * 1000) - bar_ms:
            break

    bars = [merged[k] for k in sorted(merged.keys())]
    return bar, bars


def _fetch_a_share_trade_candles(
    symbol: str, entry_dt: datetime, close_dt: datetime, hold_hours: float
) -> Tuple[str, List[List[Any]]]:
    bar = "m15" if hold_hours <= 16.0 else "m60"
    bar_ms = _bar_duration_ms(bar)
    pad_ms = bar_ms * 3
    start_ms = int(entry_dt.timestamp() * 1000) - pad_ms
    end_ms = int(close_dt.timestamp() * 1000) + pad_ms
    sym = _a_share_prefix(symbol)

    raw_rows: List[Any] = []
    for host in ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn"):
        try:
            url = f"{host}/appstock/app/kline/mkline?param={sym},{bar},,120"
            j = _http_get_json(url, timeout=10)
            data_obj = j.get("data") if isinstance(j, dict) else None
            node = data_obj.get(sym) if isinstance(data_obj, dict) else None
            if isinstance(node, dict):
                raw_rows = node.get(bar) or []
            if isinstance(raw_rows, list) and raw_rows:
                break
        except Exception:
            continue

    bars: List[List[Any]] = []
    for row in raw_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        s = str(row[0]).strip()
        if len(s) == 12 and s.isdigit():
            ts_str = f"{s[0:4]}-{s[4:6]}-{s[6:8]} {s[8:10]}:{s[10:12]}"
        else:
            ts_str = s[:16]
        dt = _parse_dt(ts_str)
        if not dt:
            continue
        try:
            o_v, c_v, h_v, l_v = float(row[1]), float(row[2]), float(row[3]), float(row[4])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(x) and x > 0 for x in (o_v, h_v, l_v, c_v)):
            continue
        ts_ms = int(dt.timestamp() * 1000)
        if start_ms <= ts_ms <= end_ms:
            bars.append(
                [
                    dt.strftime("%Y-%m-%d %H:%M"),
                    round(o_v, 6),
                    round(h_v, 6),
                    round(l_v, 6),
                    round(c_v, 6),
                ]
            )
    return ("15m" if bar == "m15" else "1H"), bars


def compute_trade_excursions(
    trade: Dict[str, Any], bars: List[List[Any]], bar_label: str = "15m"
) -> Dict[str, Any]:
    """
    计算单笔已平仓交易在持仓窗口 [entry_time, close_time] 内的：
    - 最大浮盈 (MFE): mfe_pnl / mfe_pct / mfe_price / mfe_time
    - 最大浮亏 (MAE): mae_pnl / mae_pct / mae_price / mae_time
    - 持仓最大回撤 (从持仓峰值浮盈回落的最大幅度): max_dd_pnl / max_dd_pct
    严格限制只统计落在 [entry_time, close_time] 内部的完整 K 线 + 精确入场/平仓端点，避免把开仓前或平仓后的影线混入极值。
    """
    entry_p = _safe_float(trade.get("entry_price"))
    exit_p = _safe_float(trade.get("exit_price"), entry_p)
    notional = _safe_float(trade.get("notional"))
    margin = max(_safe_float(trade.get("margin_used")), 1e-9)
    side = str(trade.get("side") or "long")
    entry_time = str(trade.get("entry_time") or "")
    close_time = str(trade.get("close_time") or "")
    entry_dt = _parse_dt(entry_time)
    close_dt = _parse_dt(close_time)
    is_a_share = trade.get("market") == "a_share"
    bar_ms = _bar_duration_ms(bar_label)

    def pnl_at(price: float) -> float:
        if entry_p <= 0 or not math.isfinite(price):
            return 0.0
        ratio = (price - entry_p) / entry_p if side == "long" else (entry_p - price) / entry_p
        return notional * ratio

    # 收集持仓期间的有序 (ts, fav_price, adv_price)
    steps: List[Tuple[str, float, float]] = [(entry_time, entry_p, entry_p)]
    if entry_dt and close_dt and bars:
        e_ms = int(entry_dt.timestamp() * 1000)
        c_ms = int(close_dt.timestamp() * 1000)
        for b in bars:
            if not isinstance(b, (list, tuple)) or len(b) < 4:
                continue
            b_dt = _parse_dt(b[0])
            if not b_dt:
                continue
            b_ms = int(b_dt.timestamp() * 1000)
            # OKX 时间戳是 K 线开盘时刻，A 股腾讯时间戳是 K 线收盘时刻
            if is_a_share:
                in_window = (b_ms - bar_ms >= e_ms) and (b_ms <= c_ms)
            else:
                in_window = (b_ms >= e_ms) and (b_ms + bar_ms <= c_ms)
            if in_window:
                h_p = _safe_float(b[2], 0.0)
                l_p = _safe_float(b[3], 0.0)
                if h_p <= 0 or l_p <= 0:
                    continue
                fav_p, adv_p = (h_p, l_p) if side == "long" else (l_p, h_p)
                steps.append((str(b[0]), fav_p, adv_p))
    steps.append((close_time, exit_p, exit_p))

    mfe_pnl = 0.0
    mfe_price = entry_p
    mfe_time = entry_time
    mae_pnl = 0.0
    mae_price = entry_p
    mae_time = entry_time
    running_peak = 0.0
    max_dd_pnl = 0.0

    for ts_s, fav_p, adv_p in steps:
        p_fav = pnl_at(fav_p)
        p_adv = pnl_at(adv_p)
        if p_fav > mfe_pnl:
            mfe_pnl = p_fav
            mfe_price = fav_p
            mfe_time = ts_s
        if p_adv < mae_pnl:
            mae_pnl = p_adv
            mae_price = adv_p
            mae_time = ts_s
        if p_fav > running_peak:
            running_peak = p_fav
        dd_here = running_peak - p_adv
        if dd_here > max_dd_pnl:
            max_dd_pnl = dd_here

    return {
        "mfe_pnl": round(mfe_pnl, 2),
        "mfe_pct": round(mfe_pnl / margin * 100.0, 2),
        "mfe_price": round(mfe_price, 6),
        "mfe_time": mfe_time,
        "mae_pnl": round(mae_pnl, 2),
        "mae_pct": round(mae_pnl / margin * 100.0, 2),
        "mae_price": round(mae_price, 6),
        "mae_time": mae_time,
        "max_dd_pnl": round(max_dd_pnl, 2),
        "max_dd_pct": round(max_dd_pnl / margin * 100.0, 2),
    }


def sync_trade_tracks(
    trades: List[Dict[str, Any]],
    tracks_path: Path,
    fetch_missing: bool = True,
    max_fetch_per_run: int = 25,
) -> Dict[str, Any]:
    """
    同步并缓存每笔已平仓交易的开仓到平仓 K 线轨迹与极值统计（data/trade_tracks.json）。
    已缓存的交易直接复用（零重复请求），新平仓交易自动拉取并增量持久化。
    """
    tracks: Dict[str, Any] = {}
    if tracks_path.exists() and tracks_path.stat().st_size > 0:
        try:
            loaded = json.loads(tracks_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                tracks = loaded
        except Exception:
            tracks = {}

    dirty = False
    fetched_cnt = 0
    for t in trades:
        tid = t["trade_id"]
        entry = tracks.get(tid)
        if entry is None and fetch_missing and fetched_cnt < max_fetch_per_run:
            entry_dt = _parse_dt(t.get("entry_time"))
            close_dt = _parse_dt(t.get("close_time"))
            bar_label = "15m"
            bars: List[List[Any]] = []
            if entry_dt and close_dt:
                try:
                    if t["market"] == "a_share":
                        bar_label, bars = _fetch_a_share_trade_candles(
                            t["symbol"], entry_dt, close_dt, t["hold_hours"]
                        )
                    else:
                        bar_label, bars = _fetch_okx_trade_candles(
                            t["symbol"], entry_dt, close_dt, t["hold_hours"]
                        )
                    fetched_cnt += 1
                    time.sleep(0.12)
                except Exception as exc:
                    print(f"[Trade Track Fetch Warning] {tid}: {exc}")
            exc_metrics = compute_trade_excursions(t, bars, bar_label)
            entry = {
                "bar": bar_label,
                "bars": bars,
                **exc_metrics,
            }
            tracks[tid] = entry
            dirty = True

        if entry is not None:
            t["track_bar"] = entry.get("bar", "")
            t["has_track"] = bool(entry.get("bars"))
            for k in (
                "mfe_pnl", "mfe_pct", "mfe_price", "mfe_time",
                "mae_pnl", "mae_pct", "mae_price", "mae_time",
                "max_dd_pnl", "max_dd_pct",
            ):
                t[k] = entry.get(k)
        else:
            fallback = compute_trade_excursions(t, [], "15m")
            t["track_bar"] = ""
            t["has_track"] = False
            t.update(fallback)

    if dirty or not tracks_path.exists():
        _atomic_write_text(
            tracks_path,
            json.dumps(tracks, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    return tracks


def _load_dashboard_config(base_dir: Optional[Path] = None) -> Dict[str, Any]:
    candidates: List[Path] = []
    if base_dir is not None:
        candidates.append(base_dir / "config.json")
    candidates.append(BASE_DIR / "config.json")
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
            except Exception:
                continue
    return {}


def _build_sector_lookup(cfg: Dict[str, Any]) -> Tuple[Dict[str, str], List[str]]:
    pools = cfg.get("a_share_rotation_pools") or {}
    lookup: Dict[str, str] = {}
    sat_sectors: List[str] = []
    for item in pools.get("core_etfs") or []:
        if isinstance(item, dict) and item.get("code") and item.get("sector"):
            lookup[str(item["code"]).strip()] = str(item["sector"]).strip()
    for item in pools.get("sat_stocks") or []:
        if isinstance(item, dict) and item.get("code") and item.get("sector"):
            code = str(item["code"]).strip()
            sec = str(item["sector"]).strip()
            lookup[code] = sec
            if sec and sec not in sat_sectors:
                sat_sectors.append(sec)
    if not sat_sectors:
        sat_sectors = list(DEFAULT_SAT_POOL_SECTORS)
    return lookup, sat_sectors


def _count_trading_days(start_dt: datetime, end_dt: datetime, market: str = "a_share") -> int:
    target_tz = NY_TZ if market == "okx_us_stock" else BJ_TZ
    s_dt = start_dt.astimezone(target_tz) if start_dt.tzinfo is not None else start_dt
    e_dt = end_dt.astimezone(target_tz) if end_dt.tzinfo is not None else end_dt
    d1, d2 = s_dt.date(), e_dt.date()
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


def _build_rebalance_progress(
    label: str,
    last_date: str,
    interval_td: int,
    now_dt: datetime,
    market: str,
) -> Dict[str, Any]:
    interval = max(1, int(interval_td))
    clean_date = str(last_date or "").strip()[:10]
    if not clean_date:
        return {
            "label": label,
            "last_date": "",
            "interval_td": interval,
            "elapsed_td": 0,
            "remaining_td": 0,
            "progress_pct": 0.0,
            "due_now": True,
            "state": "pending_first",
            "status_text": "尚未首轮调仓",
        }
    target_tz = NY_TZ if market == "okx_us_stock" else BJ_TZ
    try:
        last_dt: Optional[datetime] = datetime.strptime(clean_date, "%Y-%m-%d").replace(tzinfo=target_tz)
    except ValueError:
        last_dt = None
    if last_dt is None:
        return {
            "label": label,
            "last_date": clean_date,
            "interval_td": interval,
            "elapsed_td": 0,
            "remaining_td": interval,
            "progress_pct": 0.0,
            "due_now": False,
            "state": "unknown",
            "status_text": f"日期异常 ({clean_date})",
        }
    ref_dt = now_dt.astimezone(target_tz)
    elapsed = _count_trading_days(last_dt, ref_dt, market=market)
    remaining = max(0, interval - elapsed)
    progress_pct = round(min(100.0, elapsed / interval * 100.0), 1)
    due_now = elapsed >= interval
    status_text = (
        f"{elapsed}/{interval} 交易日 · 已到期"
        if due_now
        else f"{elapsed}/{interval} 交易日 · 余 {remaining} 日"
    )
    return {
        "label": label,
        "last_date": clean_date,
        "interval_td": interval,
        "elapsed_td": elapsed,
        "remaining_td": remaining,
        "progress_pct": progress_pct,
        "due_now": due_now,
        "state": "due" if due_now else "holding",
        "status_text": status_text,
    }


def _calc_ema(values: List[float], span: int) -> Optional[float]:
    if not values or span <= 0:
        return None
    alpha = 2.0 / (span + 1.0)
    ema = float(values[0])
    for v in values[1:]:
        ema = alpha * float(v) + (1.0 - alpha) * ema
    return ema


def _fetch_a_share_daily_closes(code: str, timeout: int = 6) -> Tuple[List[float], str, str]:
    sym = _a_share_prefix(code)
    for host in ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn"):
        try:
            url = f"{host}/appstock/app/fqkline/get?param={sym},day,,,100,qfq"
            j = _http_get_json(url, timeout=timeout)
            data_obj = j.get("data") if isinstance(j, dict) else None
            node = data_obj.get(sym) if isinstance(data_obj, dict) else None
            rows = (node.get("qfqday") or node.get("day") or []) if isinstance(node, dict) else []
            pairs = [
                (str(r[0])[:10], _safe_float(r[2]))
                for r in rows
                if isinstance(r, list) and len(r) >= 3 and _safe_float(r[2]) > 0
            ]
            if len(pairs) >= 20:
                return [p[1] for p in pairs], pairs[-1][0], "腾讯"
        except Exception:
            continue
    try:
        params = urllib.parse.urlencode({"symbol": sym, "scale": "240", "ma": "no", "datalen": "100"})
        url = f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?{params}"
        j = _http_get_json(url, timeout=timeout)
        if isinstance(j, list):
            pairs = [
                (str(x.get("day") or "")[:10], _safe_float(x.get("close")))
                for x in j
                if isinstance(x, dict) and _safe_float(x.get("close")) > 0
            ]
            if len(pairs) >= 20:
                return [p[1] for p in pairs], pairs[-1][0], "新浪"
    except Exception:
        pass
    return [], "", ""


def _fetch_okx_daily_closes(inst_id: str, timeout: int = 6) -> Tuple[List[float], str, str]:
    params = urllib.parse.urlencode({"instId": inst_id, "bar": "1Dutc", "limit": "100"})
    for domain in OKX_DOMAINS:
        try:
            j = _http_get_json(f"{domain}/api/v5/market/candles?{params}", timeout=timeout)
            if isinstance(j, dict) and j.get("code") == "0":
                rows = j.get("data") or []
                parsed: List[Tuple[int, float]] = []
                for r in rows:
                    if not isinstance(r, list) or len(r) < 5:
                        continue
                    c = _safe_float(r[4])
                    ts_ms = int(_safe_float(r[0]))
                    if ts_ms > 0 and c > 0:
                        parsed.append((ts_ms, c))
                parsed.sort(key=lambda x: x[0])
                if len(parsed) >= 20:
                    as_of = datetime.fromtimestamp(parsed[-1][0] / 1000.0, tz=BJ_TZ).strftime("%Y-%m-%d")
                    return [p[1] for p in parsed], as_of, "OKX"
        except Exception:
            continue
    return [], "", ""


def _fetch_yahoo_daily_closes(ticker: str, timeout: int = 6) -> Tuple[List[float], str, str]:
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range=6mo&interval=1d"
        j = _http_get_json(url, timeout=timeout)
        res = ((j.get("chart") or {}).get("result") or [None])[0] or {}
        ts_list = res.get("timestamp") or []
        quote = ((res.get("indicators") or {}).get("quote") or [None])[0] or {}
        close_list = quote.get("close") or []
        pairs: List[Tuple[int, float]] = []
        for t, c in zip(ts_list, close_list):
            cv = _safe_float(c)
            if t and cv > 0:
                pairs.append((int(t), cv))
        if len(pairs) >= 20:
            as_of = datetime.fromtimestamp(pairs[-1][0], tz=NY_TZ).strftime("%Y-%m-%d")
            return [p[1] for p in pairs], as_of, "Yahoo"
    except Exception:
        pass
    return [], "", ""


def _degraded_macro_gate(symbol: str, name: str, rule: str, ema_len: int) -> Dict[str, Any]:
    return {
        "symbol": symbol,
        "name": name,
        "rule": rule,
        "available": False,
        "status": "unknown",
        "status_label": "离线/待刷新",
        "price": None,
        "ema_len": ema_len,
        "ema_val": None,
        "dev_pct": None,
        "as_of": "",
        "source": "",
    }


def fetch_macro_gates(
    cfg: Dict[str, Any],
    enabled: bool = True,
    timeout: int = 6,
) -> Dict[str, Any]:
    """
    拉取三大市场宏观门控快照（SPY vs EMA60、510300 vs EMA60、BTC 1D EMA20/顺排）。
    所有外部请求均带短超时与异常隔离，离线或接口抖动时平滑降级绝不中断看板生成。
    """
    s = cfg.get("strategy") or {}
    spy_ema_len = int(_safe_float(s.get("us_rot_spy_ema_len"), 60))
    a_bench_code = str(s.get("a_rot_benchmark_code") or "510300").strip()
    a_ema_len = int(_safe_float(s.get("a_rot_bench_ema_len"), 60))

    spy_gate = _degraded_macro_gate("SPY", "标普500 ETF", f"SPY > EMA{spy_ema_len}", spy_ema_len)
    hs300_gate = _degraded_macro_gate(a_bench_code, "沪深300ETF", f"{a_bench_code} > EMA{a_ema_len}", a_ema_len)
    btc_gate = _degraded_macro_gate("BTC", "BTC 1D 趋势", "1D EMA10/20/60 顺排", 20)
    btc_gate.update({"ema10": None, "ema20": None, "ema60": None, "short_blocked": None, "ema_aligned": "unknown"})

    if not enabled:
        return {"spy": spy_gate, "hs300": hs300_gate, "btc": btc_gate}

    # 1. SPY (OKX SPY-USDT-SWAP -> Yahoo SPY)
    try:
        closes, as_of, src = _fetch_okx_daily_closes("SPY-USDT-SWAP", timeout=timeout)
        if not closes:
            closes, as_of, src = _fetch_yahoo_daily_closes("SPY", timeout=timeout)
        if closes:
            px = closes[-1]
            ema_v = _calc_ema(closes, spy_ema_len)
            if ema_v and ema_v > 0:
                bull = px > ema_v
                dev = (px - ema_v) / ema_v * 100.0
                spy_gate.update(
                    {
                        "available": True,
                        "status": "bull" if bull else "defensive",
                        "status_label": "多头开启" if bull else "空仓防守",
                        "price": round(px, 3),
                        "ema_val": round(ema_v, 3),
                        "dev_pct": round(dev, 2),
                        "as_of": as_of,
                        "source": src,
                    }
                )
    except Exception:
        pass

    # 2. 510300 (Tencent -> Sina)
    try:
        closes, as_of, src = _fetch_a_share_daily_closes(a_bench_code, timeout=timeout)
        if closes:
            px = closes[-1]
            ema_v = _calc_ema(closes, a_ema_len)
            if ema_v and ema_v > 0:
                bull = px > ema_v
                dev = (px - ema_v) / ema_v * 100.0
                hs300_gate.update(
                    {
                        "available": True,
                        "status": "bull" if bull else "defensive",
                        "status_label": "多头开启" if bull else "空仓防守",
                        "price": round(px, 4),
                        "ema_val": round(ema_v, 4),
                        "dev_pct": round(dev, 2),
                        "as_of": as_of,
                        "source": src,
                    }
                )
    except Exception:
        pass

    # 3. BTC 1D (OKX BTC-USDT-SWAP)
    try:
        closes, as_of, src = _fetch_okx_daily_closes("BTC-USDT-SWAP", timeout=timeout)
        if closes:
            px = closes[-1]
            e10 = _calc_ema(closes, 10)
            e20 = _calc_ema(closes, 20)
            e60 = _calc_ema(closes, 60)
            if e10 and e20 and e60 and e20 > 0:
                dev20 = (px - e20) / e20 * 100.0
                short_blocked = px > e20
                if e10 > e20 > e60:
                    aligned = "bull_align"
                    status = "bull"
                    label = "多头顺排 (禁逆势空)" if short_blocked else "均线多头顺排"
                elif e10 < e20 < e60:
                    aligned = "bear_align"
                    status = "defensive"
                    label = "空头顺排 (可双向)" if not short_blocked else "空头弱反弹"
                else:
                    aligned = "mixed"
                    status = "neutral"
                    label = "震荡整理 (站上EMA20禁空)" if short_blocked else "震荡整理 (双边开放)"
                btc_gate.update(
                    {
                        "available": True,
                        "status": status,
                        "status_label": label,
                        "price": round(px, 2),
                        "ema_val": round(e20, 2),
                        "dev_pct": round(dev20, 2),
                        "ema10": round(e10, 2),
                        "ema20": round(e20, 2),
                        "ema60": round(e60, 2),
                        "short_blocked": short_blocked,
                        "ema_aligned": aligned,
                        "as_of": as_of,
                        "source": src,
                    }
                )
    except Exception:
        pass

    return {"spy": spy_gate, "hs300": hs300_gate, "btc": btc_gate}


def compute_underwater_drawdown(
    timestamps: List[str],
    values: List[float],
) -> Dict[str, Any]:
    """
    计算水下回撤曲线（Underwater Drawdown %, 恒 <= 0）及最大回撤区间与修复速度指标。
    """
    n = min(len(timestamps), len(values))
    if n == 0:
        return {
            "series": [],
            "max_drawdown_pct": 0.0,
            "max_drawdown_abs": 0.0,
            "current_drawdown_pct": 0.0,
            "peak_value": 0.0,
            "max_dd_peak_idx": None,
            "max_dd_trough_idx": None,
            "max_dd_recovery_idx": None,
            "max_dd_peak_time": "",
            "max_dd_trough_time": "",
            "max_dd_recovery_time": "",
            "recovered": True,
            "recovery_hours": None,
            "underwater_points": 0,
            "current_underwater_points": 0,
        }

    clean_vals: List[float] = []
    for raw_v in values[:n]:
        fallback = clean_vals[-1] if clean_vals else 0.0
        clean_vals.append(_safe_float(raw_v, fallback))

    running_peak = clean_vals[0]
    running_peak_idx = 0
    dd_series: List[float] = []

    max_dd_pct = 0.0
    max_dd_abs = 0.0
    max_dd_peak_idx = 0
    max_dd_peak_val = running_peak
    max_dd_trough_idx = 0

    underwater_points = 0
    current_underwater_points = 0

    for i in range(n):
        v = clean_vals[i]
        if v >= running_peak:
            running_peak = v
            running_peak_idx = i
            current_underwater_points = 0
            dd_pct_mag = 0.0
            dd_abs = 0.0
        else:
            dd_abs = running_peak - v
            dd_pct_mag = (dd_abs / running_peak * 100.0) if running_peak > 0 else 0.0
            if dd_pct_mag > 0:
                underwater_points += 1
                current_underwater_points += 1
        dd_series.append(round(-dd_pct_mag, 2) if dd_pct_mag > 0 else 0.0)
        if dd_pct_mag > max_dd_pct:
            max_dd_pct = dd_pct_mag
            max_dd_abs = dd_abs
            max_dd_peak_idx = running_peak_idx
            max_dd_peak_val = running_peak
            max_dd_trough_idx = i

    max_dd_recovery_idx: Optional[int] = None
    if max_dd_pct > 0:
        for j in range(max_dd_trough_idx + 1, n):
            if clean_vals[j] >= max_dd_peak_val - 1e-9:
                max_dd_recovery_idx = j
                break

    recovered = (max_dd_pct == 0.0) or (max_dd_recovery_idx is not None)
    peak_time = timestamps[max_dd_peak_idx] if max_dd_pct > 0 else ""
    trough_time = timestamps[max_dd_trough_idx] if max_dd_pct > 0 else ""
    recovery_time = timestamps[max_dd_recovery_idx] if max_dd_recovery_idx is not None else ""

    recovery_hours: Optional[float] = None
    if max_dd_recovery_idx is not None:
        t_trough = _parse_dt(trough_time)
        t_rec = _parse_dt(recovery_time)
        if t_trough and t_rec:
            recovery_hours = round(max(0.0, (t_rec - t_trough).total_seconds() / 3600.0), 1)

    return {
        "series": dd_series,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_abs": round(max_dd_abs, 2),
        "current_drawdown_pct": dd_series[-1],
        "peak_value": round(running_peak, 2),
        "max_dd_peak_idx": max_dd_peak_idx if max_dd_pct > 0 else None,
        "max_dd_trough_idx": max_dd_trough_idx if max_dd_pct > 0 else None,
        "max_dd_recovery_idx": max_dd_recovery_idx,
        "max_dd_peak_time": peak_time,
        "max_dd_trough_time": trough_time,
        "max_dd_recovery_time": recovery_time,
        "recovered": recovered,
        "recovery_hours": recovery_hours,
        "underwater_points": underwater_points,
        "current_underwater_points": current_underwater_points,
    }


def _extract_drawdown_anchors(analytics: Dict[str, Any]) -> Set[str]:
    """提取总览/A股/OKX 三视角的最大回撤峰/谷/修复锚点时间戳集合。"""
    anchors: Set[str] = set()
    for scope_key in ("overview", "a_share", "okx"):
        scope_data = analytics.get(scope_key)
        if not isinstance(scope_data, dict):
            continue
        for field in ("max_dd_peak_time", "max_dd_trough_time", "max_dd_recovery_time"):
            ts_val = str(scope_data.get(field) or "").strip()
            if ts_val:
                anchors.add(ts_val)
    return anchors


def _project_drawdown_analytics(
    full_analytics: Dict[str, Any],
    exported_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    将基于全量原始 equity_rows 计算出的回撤分析投影到降采样后的 exported_rows：
    - 核心汇总指标（max_drawdown_pct/abs、peak_value、peak/trough/recovery time、
      recovered、recovery_hours、underwater_points、current_underwater_points 等）
      与全量计算 100% 保持一致；
    - 仅对导出曲线数组（timestamps / nav / equity / return_pct / a_return_pct /
      okx_return_pct / series）应用降采样；
    - 将 max_dd_peak_idx / max_dd_trough_idx / max_dd_recovery_idx 重映射到降采样后序列索引。
    """
    raw_timestamps = [str(ts).strip() for ts in (full_analytics.get("timestamps") or [])]
    raw_ts_to_idx: Dict[str, int] = {}
    for idx, ts in enumerate(raw_timestamps):
        raw_ts_to_idx[ts] = idx

    kept_raw_indices: List[int] = []
    exported_timestamps: List[str] = []
    for row in exported_rows:
        ts = str(row.get("timestamp") or "").strip()
        raw_idx = raw_ts_to_idx.get(ts)
        if raw_idx is not None:
            kept_raw_indices.append(raw_idx)
            exported_timestamps.append(raw_timestamps[raw_idx])

    exp_ts_to_idx: Dict[str, int] = {ts: idx for idx, ts in enumerate(exported_timestamps)}

    def _project_scope(scope_data: Dict[str, Any], array_keys: Tuple[str, ...]) -> Dict[str, Any]:
        projected = dict(scope_data)
        for key in array_keys:
            arr = scope_data.get(key)
            if isinstance(arr, list):
                projected[key] = [arr[i] for i in kept_raw_indices if i < len(arr)]
        for idx_key, time_key in (
            ("max_dd_peak_idx", "max_dd_peak_time"),
            ("max_dd_trough_idx", "max_dd_trough_time"),
            ("max_dd_recovery_idx", "max_dd_recovery_time"),
        ):
            orig_idx = scope_data.get(idx_key)
            t_val = str(scope_data.get(time_key) or "").strip()
            projected[idx_key] = exp_ts_to_idx.get(t_val) if (orig_idx is not None and t_val) else None
        return projected

    return {
        "timestamps": exported_timestamps,
        "overview": _project_scope(
            full_analytics["overview"],
            ("nav", "return_pct", "a_return_pct", "okx_return_pct", "series"),
        ),
        "a_share": _project_scope(
            full_analytics["a_share"],
            ("equity", "return_pct", "series"),
        ),
        "okx": _project_scope(
            full_analytics["okx"],
            ("equity", "return_pct", "series"),
        ),
    }


def build_drawdown_analytics(
    equity_rows: List[Dict[str, Any]],
    a_init: float,
    o_init: float,
    *,
    downsample: bool = False,
    exported_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """构建总览（等权归一化净值 100 基点）、A股、OKX 三视角的净值与水下回撤序列。"""
    timestamps = [str(r.get("timestamp") or "").strip() for r in equity_rows]
    a_vals = [_safe_float(r.get("a_share_equity"), a_init) for r in equity_rows]
    o_vals = [_safe_float(r.get("okx_equity"), o_init) for r in equity_rows]

    a_rets = [round(((v - a_init) / a_init * 100.0), 2) if a_init > 0 else 0.0 for v in a_vals]
    o_rets = [round(((v - o_init) / o_init * 100.0), 2) if o_init > 0 else 0.0 for v in o_vals]

    overview_nav: List[float] = []
    overview_rets: List[float] = []
    for a_r, o_r in zip(a_rets, o_rets):
        if a_init > 0 and o_init > 0:
            comb_r = 0.5 * a_r + 0.5 * o_r
        elif a_init > 0:
            comb_r = a_r
        elif o_init > 0:
            comb_r = o_r
        else:
            comb_r = 0.0
        overview_rets.append(round(comb_r, 2))
        overview_nav.append(round(100.0 * (1.0 + comb_r / 100.0), 4))

    full_analytics = {
        "timestamps": timestamps,
        "overview": {
            "label": "双账户综合净值 (100基点)",
            "unit": "点",
            "nav": overview_nav,
            "return_pct": overview_rets,
            "a_return_pct": a_rets,
            "okx_return_pct": o_rets,
            **compute_underwater_drawdown(timestamps, overview_nav),
        },
        "a_share": {
            "label": "A股模拟盘",
            "unit": "元",
            "equity": [round(v, 2) for v in a_vals],
            "return_pct": a_rets,
            **compute_underwater_drawdown(timestamps, a_vals),
        },
        "okx": {
            "label": "OKX模拟盘",
            "unit": "USDT",
            "equity": [round(v, 2) for v in o_vals],
            "return_pct": o_rets,
            **compute_underwater_drawdown(timestamps, o_vals),
        },
    }

    if exported_rows is not None:
        return _project_drawdown_analytics(full_analytics, exported_rows)
    if downsample:
        anchors = _extract_drawdown_anchors(full_analytics)
        ds_rows = downsample_equity_history(equity_rows, keep_timestamps=anchors)
        return _project_drawdown_analytics(full_analytics, ds_rows)
    return full_analytics


def classify_strategy_bucket(trade: Dict[str, Any]) -> str:
    """
    将单笔已平仓交易归类至 5 大策略桶：
    - a_core_etf: A股核心ETF轮动
    - a_sat_stock: A股卫星龙头轮动
    - us_mom_rot: 美股动量轮动
    - crypto_4h_trend: 币圈4H趋势
    - legacy_short: 历史短线
    """
    mkt = str(trade.get("market") or "").strip()
    etag = str(trade.get("entry_tag") or "").strip()
    stag = str(trade.get("source_tag") or "").strip()
    ecat = str(trade.get("exit_category") or "").strip()
    ereason = str(trade.get("exit_reason") or "").strip()
    lev = _safe_float(trade.get("leverage"), 1.0)

    if mkt == "a_share":
        if (
            stag == "A-Core-ETF-Rot"
            or "核心ETF" in etag
            or "双周轮动" in etag
            or "核心ETF" in ereason
            or "双周轮动" in ereason
        ):
            return "a_core_etf"
        if (
            stag == "A-Sat-Stock-Rot"
            or "卫星龙头" in etag
            or "月度轮动" in etag
            or "卫星龙头" in ereason
            or "月度轮动" in ereason
        ):
            return "a_sat_stock"
        return "legacy_short"

    if mkt == "okx_us_stock":
        if (
            stag == "US-D4-MomRot"
            or "动量轮动" in etag
            or "US-D4" in etag
            or ecat == "动量轮动换仓"
            or "SPY跌破EMA60" in ereason
            or "双周动量排名" in ereason
        ):
            return "us_mom_rot"
        return "legacy_short"

    if mkt == "okx_crypto":
        if "4H" in etag.upper() or "4H" in stag.upper() or lev <= 3.0:
            return "crypto_4h_trend"
        return "legacy_short"

    return "legacy_short"


def build_strategy_bucket_stats(trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {k: [] for k in STRATEGY_BUCKET_ORDER}
    for t in trades:
        b = classify_strategy_bucket(t)
        grouped[b].append(t)

    result: List[Dict[str, Any]] = []
    for key in STRATEGY_BUCKET_ORDER:
        meta = STRATEGY_BUCKET_META[key]
        grp = grouped[key]
        base = _calc_group_stats(grp)
        cny_trades = [t for t in grp if t.get("market") == "a_share"]
        usdt_trades = [t for t in grp if t.get("market") != "a_share"]
        net_cny = round(sum(_safe_float(t.get("net_pnl")) for t in cny_trades), 2)
        net_usdt = round(sum(_safe_float(t.get("net_pnl")) for t in usdt_trades), 2)
        has_mixed = bool(cny_trades and usdt_trades)
        unit = meta["unit"]
        if key == "legacy_short":
            if cny_trades and not usdt_trades:
                unit = "元"
            elif usdt_trades and not cny_trades:
                unit = "USDT"
            else:
                unit = ""
        result.append(
            {
                "bucket": key,
                "label": meta["label"],
                "desc": meta["desc"],
                "market": meta["market"],
                "unit": unit,
                "net_pnl_cny": net_cny,
                "net_pnl_usdt": net_usdt,
                "cny_count": len(cny_trades),
                "usdt_count": len(usdt_trades),
                "has_mixed_currency": has_mixed,
                **base,
            }
        )
    return result


def build_sector_distribution(
    positions: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """汇总 A 股卫星龙头桶的行业标签分布（错峰模式下按子桶 S0/S1 各自独立校验同行业限 1 只）。"""
    s = cfg.get("strategy") or {}
    max_per_sector = int(_safe_float(s.get("a_rot_sat_max_per_sector"), 1))
    sat_top_k = int(_safe_float(s.get("a_rot_sat_top_k"), 2))
    sat_staggered = bool(s.get("a_rot_sat_staggered_enabled", False))
    _, pool_sectors = _build_sector_lookup(cfg)

    a_positions = [p for p in positions if p.get("market") == "a_share"]
    sat_positions = [
        p
        for p in a_positions
        if p.get("rotation_type") == "a_sat_stock" or p.get("source_tag") == "A-Sat-Stock-Rot"
    ]

    def _group_by_sector(pos_list: List[Dict[str, Any]], per_tranche_cap: bool = False) -> List[Dict[str, Any]]:
        bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for p in pos_list:
            sec = str(p.get("sector") or "").strip() or "未标注行业"
            bucket[sec].append(p)
        ordered_keys = [sec for sec in pool_sectors if sec in bucket] + [
            sec for sec in sorted(bucket.keys()) if sec not in pool_sectors
        ]
        out: List[Dict[str, Any]] = []
        for sec in ordered_keys:
            items = bucket[sec]
            if per_tranche_cap:
                by_tr: Dict[str, int] = defaultdict(int)
                for x in items:
                    tid = str(x.get("tranche_id") or "").strip().upper() or "S0"
                    by_tr[tid] += 1
                compliant = all(cnt <= max_per_sector for cnt in by_tr.values())
            else:
                compliant = len(items) <= max_per_sector
            out.append(
                {
                    "sector": sec,
                    "count": len(items),
                    "limit": max_per_sector,
                    "compliant": compliant,
                    "weight_pct": round(sum(_safe_float(x.get("weight_pct")) for x in items), 1),
                    "symbols": [
                        {
                            "symbol": x["symbol"],
                            "tranche_id": x.get("tranche_id") or "",
                            "name": x["name"],
                            "weight_pct": x["weight_pct"],
                            "return_on_margin_pct": x["return_on_margin_pct"],
                            "rotation_type": x.get("rotation_type") or "",
                        }
                        for x in items
                    ],
                }
            )
        return out

    sat_sectors = _group_by_sector(sat_positions, per_tranche_cap=sat_staggered)
    all_a_sectors = _group_by_sector(a_positions, per_tranche_cap=False)
    occupied_sat = {x["sector"] for x in sat_sectors}
    all_compliant = all(x["compliant"] for x in sat_sectors)

    return {
        "sat_max_per_sector": max_per_sector,
        "sat_top_k": sat_top_k,
        "sat_staggered_enabled": sat_staggered,
        "sat_total_slots": sat_top_k * 2 if sat_staggered else sat_top_k,
        "sat_positions_count": len(sat_positions),
        "all_a_share_positions_count": len(a_positions),
        "sat_sectors": sat_sectors,
        "all_a_share_sectors": all_a_sectors,
        "pool_sectors": pool_sectors,
        "available_sectors": [sec for sec in pool_sectors if sec not in occupied_sat],
        "all_compliant": all_compliant,
    }


def _build_sat_s1_rebalance_progress(
    s0_last: str,
    s1_last: str,
    sat_interval_td: int,
    offset_td: int,
    now_dt: datetime,
) -> Dict[str, Any]:
    """构建卫星 S1 子桶调仓进度：已激活走正常 20d 周期，未激活展示冷启动错峰倒计时。"""
    clean_s1 = str(s1_last or "").strip()[:10]
    if clean_s1:
        return _build_rebalance_progress("卫星龙头[S1]", clean_s1, sat_interval_td, now_dt, "a_share")

    offset = max(1, int(offset_td))
    clean_s0 = str(s0_last or "").strip()[:10]
    if not clean_s0:
        return {
            "label": "卫星龙头[S1]",
            "last_date": "",
            "interval_td": sat_interval_td,
            "elapsed_td": 0,
            "remaining_td": offset,
            "progress_pct": 0.0,
            "due_now": False,
            "state": "cold_start_wait",
            "status_text": f"冷启动错峰 · 待 S0 满 {offset} 交易日后激活",
        }
    try:
        s0_dt = datetime.strptime(clean_s0, "%Y-%m-%d").replace(tzinfo=BJ_TZ)
    except ValueError:
        s0_dt = None
    if s0_dt is None:
        return {
            "label": "卫星龙头[S1]",
            "last_date": "",
            "interval_td": sat_interval_td,
            "elapsed_td": 0,
            "remaining_td": offset,
            "progress_pct": 0.0,
            "due_now": False,
            "state": "cold_start_wait",
            "status_text": f"冷启动错峰 · 待 S0 满 {offset} 交易日后激活",
        }
    elapsed = _count_trading_days(s0_dt, now_dt.astimezone(BJ_TZ), market="a_share")
    if elapsed < offset:
        rem = offset - elapsed
        return {
            "label": "卫星龙头[S1]",
            "last_date": "",
            "interval_td": offset,
            "elapsed_td": elapsed,
            "remaining_td": rem,
            "progress_pct": round(min(100.0, elapsed / offset * 100.0), 1),
            "due_now": False,
            "state": "cold_start_wait",
            "status_text": f"冷启动错峰 {elapsed}/{offset} 日 · 余 {rem} 日激活",
        }
    return {
        "label": "卫星龙头[S1]",
        "last_date": "",
        "interval_td": offset,
        "elapsed_td": elapsed,
        "remaining_td": 0,
        "progress_pct": 100.0,
        "due_now": True,
        "state": "due",
        "status_text": f"冷启动满 {elapsed}/{offset} 日 · 本轮可首次激活",
    }


def _build_us_u1_rebalance_progress(
    u0_last: str,
    u1_last: str,
    us_interval_td: int,
    offset_td: int,
    now_dt: datetime,
) -> Dict[str, Any]:
    """构建美股 U1 槽位调仓进度：已激活走正常 10d 周期，未激活展示冷启动错峰倒计时。"""
    clean_u1 = str(u1_last or "").strip()[:10]
    if clean_u1:
        return _build_rebalance_progress("美股槽位[U1]", clean_u1, us_interval_td, now_dt, "okx_us_stock")

    offset = max(1, int(offset_td))
    clean_u0 = str(u0_last or "").strip()[:10]
    if not clean_u0:
        return {
            "label": "美股槽位[U1]",
            "last_date": "",
            "interval_td": us_interval_td,
            "elapsed_td": 0,
            "remaining_td": offset,
            "progress_pct": 0.0,
            "due_now": False,
            "state": "cold_start_wait",
            "status_text": f"冷启动错峰 · 待 U0 满 {offset} 交易日后激活",
        }
    try:
        u0_dt = datetime.strptime(clean_u0, "%Y-%m-%d").replace(tzinfo=NY_TZ)
    except ValueError:
        u0_dt = None
    if u0_dt is None:
        return {
            "label": "美股槽位[U1]",
            "last_date": "",
            "interval_td": us_interval_td,
            "elapsed_td": 0,
            "remaining_td": offset,
            "progress_pct": 0.0,
            "due_now": False,
            "state": "cold_start_wait",
            "status_text": f"冷启动错峰 · 待 U0 满 {offset} 交易日后激活",
        }
    elapsed = _count_trading_days(u0_dt, now_dt.astimezone(NY_TZ), market="okx_us_stock")
    if elapsed < offset:
        rem = offset - elapsed
        return {
            "label": "美股槽位[U1]",
            "last_date": "",
            "interval_td": offset,
            "elapsed_td": elapsed,
            "remaining_td": rem,
            "progress_pct": round(min(100.0, elapsed / offset * 100.0), 1),
            "due_now": False,
            "state": "cold_start_wait",
            "status_text": f"冷启动错峰 {elapsed}/{offset} 日 · 余 {rem} 日激活",
        }
    return {
        "label": "美股槽位[U1]",
        "last_date": "",
        "interval_td": offset,
        "elapsed_td": elapsed,
        "remaining_td": 0,
        "progress_pct": 100.0,
        "due_now": True,
        "state": "due",
        "status_text": f"冷启动满 {elapsed}/{offset} 日 · 本轮可首次激活",
    }


def build_strategy_status(
    portfolio: Dict[str, Any],
    positions: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    macro_gates: Dict[str, Any],
    now_dt: datetime,
) -> Dict[str, Any]:
    """构建顶部三大市场运行架构与调仓进度卡片数据。"""
    s = cfg.get("strategy") or {}
    us_interval = int(_safe_float(s.get("us_rot_rebalance_trading_days"), 10))
    us_top_k = int(_safe_float(s.get("us_rot_top_k"), 3))
    us_lev = _safe_float(s.get("us_rot_leverage"), 1.0)
    us_staggered = bool(s.get("us_rot_staggered_enabled", False))
    us_offset_td = max(1, int(_safe_float(s.get("us_rot_tranche_offset_td"), 5)))
    a_core_w = round(_safe_float(s.get("a_rot_core_weight"), 0.5) * 100.0)
    a_sat_w = round(_safe_float(s.get("a_rot_sat_weight"), 0.5) * 100.0)
    a_core_k = int(_safe_float(s.get("a_rot_core_top_k"), 3))
    a_sat_k = int(_safe_float(s.get("a_rot_sat_top_k"), 2))
    a_core_td = int(_safe_float(s.get("a_rot_core_rebalance_trading_days"), 10))
    a_sat_td = int(_safe_float(s.get("a_rot_sat_rebalance_trading_days"), 20))
    a_sat_cap = int(_safe_float(s.get("a_rot_sat_max_per_sector"), 1))
    a_sat_staggered = bool(s.get("a_rot_sat_staggered_enabled", False))
    a_sat_offset_td = max(1, int(_safe_float(s.get("a_rot_sat_tranche_offset_td"), 10)))
    crypto_ltf = str(s.get("crypto_ltf_bar") or "4H")
    crypto_htf = str(s.get("crypto_htf_bar") or "1Dutc")
    crypto_align = bool(s.get("enable_crypto_htf_ema_align", True))
    okx_max_lev = int(_safe_float((cfg.get("accounts") or {}).get("okx", {}).get("max_leverage"), 3))

    us_last = str(portfolio.get("us_rot_last_rebalance_date") or "").strip()
    us_u0_last = str(portfolio.get("us_rot_u0_last_rebalance_date") or us_last).strip()
    us_u1_last = str(portfolio.get("us_rot_u1_last_rebalance_date") or "").strip()
    a_etf_last = str(portfolio.get("a_rot_etf_last_rebalance_date") or "").strip()
    a_sat_last = str(portfolio.get("a_rot_stock_last_rebalance_date") or "").strip()
    a_sat_s0_last = str(portfolio.get("a_rot_stock_s0_last_rebalance_date") or a_sat_last).strip()
    a_sat_s1_last = str(portfolio.get("a_rot_stock_s1_last_rebalance_date") or "").strip()

    us_positions = [p for p in positions if p["market"] == "okx_us_stock"]
    us_open = len(us_positions)
    us_u1_open = sum(1 for p in us_positions if str(p.get("tranche_id") or "").upper() == "U1")
    us_u0_open = us_open - us_u1_open
    a_open = sum(1 for p in positions if p["market"] == "a_share")
    a_core_open = sum(1 for p in positions if p.get("rotation_type") == "a_core_etf")
    a_sat_positions = [p for p in positions if p.get("rotation_type") == "a_sat_stock"]
    a_sat_open = len(a_sat_positions)
    a_sat_s1_open = sum(1 for p in a_sat_positions if str(p.get("tranche_id") or "").upper() == "S1")
    a_sat_s0_open = a_sat_open - a_sat_s1_open
    crypto_open = sum(1 for p in positions if p["market"] == "okx_crypto")

    if us_staggered:
        us_arch_badge = f"双槽位错峰（50%×2）{us_lev:g}x"
        us_subtitle = (
            f"U0/U1 错峰 {us_offset_td} 交易日 · 单槽 Top {us_top_k} 风险调整动量 · "
            f"{us_lev:g}x 无杠杆 · SPY>EMA60 门控"
        )
    else:
        us_arch_badge = f"双周轮动 {us_lev:g}x"
        us_subtitle = f"Top {us_top_k} 风险调整动量 · {us_lev:g}x 无杠杆 · SPY>EMA60 门控"

    rebal_us_u0 = _build_rebalance_progress("美股槽位[U0]", us_u0_last, us_interval, now_dt, "okx_us_stock")
    rebal_us_u1 = _build_us_u1_rebalance_progress(us_u0_last, us_u1_last, us_interval, us_offset_td, now_dt)

    half_sat_w = a_sat_w / 2.0
    half_sat_str = f"{half_sat_w:g}%"
    if a_sat_staggered:
        a_arch_badge = f"{a_core_w}% 核心ETF + 卫星双子桶错峰（{half_sat_str}×2）"
        a_subtitle = (
            f"核心ETF双周Top{a_core_k} + 卫星双子桶错峰（{half_sat_str}×2，S0/S1错{a_sat_offset_td}日，"
            f"单桶Top{a_sat_k}同行业限{a_sat_cap}只）"
        )
    else:
        a_arch_badge = f"{a_core_w}% 核心ETF + {a_sat_w}% 卫星龙头"
        a_subtitle = f"核心ETF双周Top{a_core_k} + 卫星龙头月度Top{a_sat_k}（同行业限{a_sat_cap}只）"

    rebal_sat_s0 = _build_rebalance_progress("卫星龙头[S0]", a_sat_s0_last, a_sat_td, now_dt, "a_share")
    rebal_sat_s1 = _build_sat_s1_rebalance_progress(a_sat_s0_last, a_sat_s1_last, a_sat_td, a_sat_offset_td, now_dt)

    return {
        "us_stock": {
            "title": "美股 · 双周动量轮动",
            "arch_badge": us_arch_badge,
            "subtitle": us_subtitle,
            "leverage": us_lev,
            "top_k": us_top_k,
            "staggered_enabled": us_staggered,
            "tranche_offset_td": us_offset_td,
            "open_positions": us_open,
            "u0_open_positions": us_u0_open,
            "u1_open_positions": us_u1_open,
            "macro_gate": macro_gates.get("spy") or _degraded_macro_gate("SPY", "标普500 ETF", "SPY > EMA60", 60),
            "rebalance": _build_rebalance_progress("美股双周轮动", us_last, us_interval, now_dt, "okx_us_stock"),
            "rebalance_u0": rebal_us_u0,
            "rebalance_u1": rebal_us_u1,
        },
        "a_share": {
            "title": "A 股 · 双桶日线轮动",
            "arch_badge": a_arch_badge,
            "subtitle": a_subtitle,
            "core_weight_pct": a_core_w,
            "sat_weight_pct": a_sat_w,
            "core_top_k": a_core_k,
            "sat_top_k": a_sat_k,
            "sat_max_per_sector": a_sat_cap,
            "sat_staggered_enabled": a_sat_staggered,
            "sat_tranche_offset_td": a_sat_offset_td,
            "open_positions": a_open,
            "core_open_positions": a_core_open,
            "sat_open_positions": a_sat_open,
            "sat_s0_open_positions": a_sat_s0_open,
            "sat_s1_open_positions": a_sat_s1_open,
            "macro_gate": macro_gates.get("hs300") or _degraded_macro_gate("510300", "沪深300ETF", "510300 > EMA60", 60),
            "rebalance_core": _build_rebalance_progress("核心ETF双周", a_etf_last, a_core_td, now_dt, "a_share"),
            "rebalance_sat": _build_rebalance_progress("卫星龙头月度", a_sat_last, a_sat_td, now_dt, "a_share"),
            "rebalance_sat_s0": rebal_sat_s0,
            "rebalance_sat_s1": rebal_sat_s1,
        },
        "crypto": {
            "title": "币圈 · 4H/1D 顺排趋势",
            "arch_badge": f"{crypto_ltf}/1D 顺排 · ≤{okx_max_lev}x",
            "subtitle": f"{crypto_ltf} 信号 + 1D EMA 顺排过滤 · BTC>EMA20 禁逆势空",
            "ltf_bar": crypto_ltf,
            "htf_bar": crypto_htf,
            "htf_ema_align": crypto_align,
            "max_leverage": okx_max_lev,
            "open_positions": crypto_open,
            "macro_gate": macro_gates.get("btc") or _degraded_macro_gate("BTC", "BTC 1D 趋势", "1D EMA10/20/60 顺排", 20),
        },
    }


def build_dashboard_payload(
    portfolio: Dict[str, Any],
    trades: List[Dict[str, Any]],
    equity_rows: List[Dict[str, Any]],
    *,
    config: Optional[Dict[str, Any]] = None,
    macro_gates: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = config if isinstance(config, dict) else _load_dashboard_config()
    sector_lookup, _ = _build_sector_lookup(cfg)

    a_snap = _calc_account_snapshot(portfolio.get("a_share") or {})
    o_snap = _calc_account_snapshot(portfolio.get("okx") or {})

    a_trades = [t for t in trades if t["market"] == "a_share"]
    o_trades = [t for t in trades if t["market"] != "a_share"]
    a_stats = _calc_group_stats(a_trades)
    o_stats = _calc_group_stats(o_trades)
    all_stats = _calc_group_stats(trades)

    a_eq_series = [_safe_float(r.get("a_share_equity"), a_snap["initial_capital"]) for r in equity_rows]
    o_eq_series = [_safe_float(r.get("okx_equity"), o_snap["initial_capital"]) for r in equity_rows]
    a_dd_pct, a_dd_abs, a_peak = _calc_series_drawdown(a_eq_series)
    o_dd_pct, o_dd_abs, o_peak = _calc_series_drawdown(o_eq_series)
    if not a_eq_series:
        a_peak = round(max(a_snap["initial_capital"], a_snap["equity"]), 2)
    if not o_eq_series:
        o_peak = round(max(o_snap["initial_capital"], o_snap["equity"]), 2)
    a_snap.update({"max_drawdown_pct": a_dd_pct, "max_drawdown_abs": a_dd_abs, "peak_equity": a_peak, **a_stats})
    o_snap.update({"max_drawdown_pct": o_dd_pct, "max_drawdown_abs": o_dd_abs, "peak_equity": o_peak, **o_stats})

    by_market: Dict[str, Any] = {}
    for mkt in ("a_share", "okx_us_stock", "okx_crypto"):
        grp = [t for t in trades if t["market"] == mkt]
        by_market[mkt] = {"label": MARKET_LABELS[mkt], "unit": "元" if mkt == "a_share" else "USDT", **_calc_group_stats(grp)}

    by_strategy_bucket = build_strategy_bucket_stats(trades)

    by_tag_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_exit_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in trades:
        by_tag_map[t["entry_tag"] or "未标注"].append(t)
        by_exit_map[t["exit_category"] or "其他"].append(t)

    by_entry_tag = [
        {"tag": k, **_calc_group_stats(v)}
        for k, v in sorted(by_tag_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]
    by_exit_category = [
        {"category": k, **_calc_group_stats(v)}
        for k, v in sorted(by_exit_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]

    clean_trades = []
    for t in reversed(trades):
        item = {k: v for k, v in t.items() if k != "close_dt"}
        item["strategy_bucket"] = classify_strategy_bucket(t)
        clean_trades.append(item)

    positions = _collect_open_positions(
        portfolio,
        sector_lookup=sector_lookup,
        strategy_cfg=(cfg.get("strategy") or {}),
    )
    updated_dt = _parse_dt(portfolio.get("updated_at")) or _now_bj()
    us_rot_last_rebal = str(portfolio.get("us_rot_last_rebalance_date") or "").strip()
    us_rot_u0_last_rebal = str(portfolio.get("us_rot_u0_last_rebalance_date") or us_rot_last_rebal).strip()
    us_rot_u1_last_rebal = str(portfolio.get("us_rot_u1_last_rebalance_date") or "").strip()
    a_rot_etf_last_rebal = str(portfolio.get("a_rot_etf_last_rebalance_date") or "").strip()
    a_rot_stock_last_rebal = str(portfolio.get("a_rot_stock_last_rebalance_date") or "").strip()
    a_rot_stock_s0_last_rebal = str(portfolio.get("a_rot_stock_s0_last_rebalance_date") or a_rot_stock_last_rebal).strip()
    a_rot_stock_s1_last_rebal = str(portfolio.get("a_rot_stock_s1_last_rebalance_date") or "").strip()

    gates = macro_gates if isinstance(macro_gates, dict) else fetch_macro_gates(cfg, enabled=False)
    strategy_status = build_strategy_status(portfolio, positions, cfg, gates, updated_dt)
    full_drawdown_analytics = build_drawdown_analytics(
        equity_rows,
        a_init=a_snap["initial_capital"],
        o_init=o_snap["initial_capital"],
    )
    dd_anchors = _extract_drawdown_anchors(full_drawdown_analytics)
    exported_equity_rows = downsample_equity_history(equity_rows, keep_timestamps=dd_anchors)
    drawdown_analytics = _project_drawdown_analytics(full_drawdown_analytics, exported_equity_rows)
    sector_distribution = build_sector_distribution(positions, cfg)

    return {
        "updated_at": updated_dt.strftime("%Y-%m-%d %H:%M:%S CST"),
        "created_at": str(portfolio.get("created_at") or ""),
        "us_rot_last_rebalance_date": us_rot_last_rebal,
        "us_rot_u0_last_rebalance_date": us_rot_u0_last_rebal,
        "us_rot_u1_last_rebalance_date": us_rot_u1_last_rebal,
        "a_rot_etf_last_rebalance_date": a_rot_etf_last_rebal,
        "a_rot_stock_last_rebalance_date": a_rot_stock_last_rebal,
        "a_rot_stock_s0_last_rebalance_date": a_rot_stock_s0_last_rebal,
        "a_rot_stock_s1_last_rebalance_date": a_rot_stock_s1_last_rebal,
        "strategy_status": strategy_status,
        "drawdown_analytics": drawdown_analytics,
        "sector_distribution": sector_distribution,
        "overall": all_stats,
        "accounts": {"a_share": a_snap, "okx": o_snap},
        "positions": positions,
        "equity_history": exported_equity_rows,
        "equity_history_meta": {
            "raw_count": len(equity_rows),
            "exported_count": len(exported_equity_rows),
        },
        "stats": {
            "by_strategy_bucket": by_strategy_bucket,
            "by_market": by_market,
            "by_entry_tag": by_entry_tag,
            "by_exit_category": by_exit_category,
        },
        "trades": clean_trades,
    }


def render_readme_section(payload: Dict[str, Any]) -> str:
    a = payload["accounts"]["a_share"]
    o = payload["accounts"]["okx"]
    positions = payload["positions"]
    trades = payload["trades"]
    us_rot_date = payload.get("us_rot_last_rebalance_date") or "尚未调仓"
    us_rot_u1_date = payload.get("us_rot_u1_last_rebalance_date") or ""
    us_rot_display = f"U0 `{us_rot_date}` / U1 `{us_rot_u1_date}`" if us_rot_u1_date else f"**`{us_rot_date}`**"
    a_etf_date = payload.get("a_rot_etf_last_rebalance_date") or "尚未调仓"
    a_stk_date = payload.get("a_rot_stock_last_rebalance_date") or "尚未调仓"
    a_stk_s1_date = payload.get("a_rot_stock_s1_last_rebalance_date") or ""
    a_stk_display = f"S0 `{a_stk_date}` / S1 `{a_stk_s1_date}`" if a_stk_s1_date else f"**`{a_stk_date}`**"

    lines: List[str] = [
        (
            f"> 最后同步：**{payload['updated_at']}** ｜ 美股轮动调仓：{us_rot_display} ｜ "
            f"A股双桶调仓：核心ETF **`{a_etf_date}`** / 卫星龙头 {a_stk_display} ｜ "
            f"[打开交互式网页看板（可点击单笔交易查看走势图）](https://ruihaoxue98-spec.github.io/trade-rader/)"
        ),
        "",
        "## 账户总览",
        "",
        "| 账户 | 初始本金 | 当前总资产 | 累计收益 | 已实现盈亏 | 持仓浮盈亏 | 资金占用 | 最大回撤 | 胜率 / PF |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **A股模拟盘** | `{a['initial_capital']:,.2f} 元` | **`{a['equity']:,.2f} 元`** "
            f"| `{a['return_pct']:+.2f}%` | `{a['realized_pnl']:+.2f}` | `{a['unrealized_pnl']:+.2f}` "
            f"| `{a['margin_util_pct']:.1f}%` ({a['open_positions']}笔) | `{a['max_drawdown_pct']:.2f}%` "
            f"| `{a['win_rate_pct']:.1f}%` / `{a['profit_factor_str']}` |"
        ),
        (
            f"| **OKX模拟盘** | `{o['initial_capital']:,.2f} U` | **`{o['equity']:,.2f} U`** "
            f"| `{o['return_pct']:+.2f}%` | `{o['realized_pnl']:+.2f}` | `{o['unrealized_pnl']:+.2f}` "
            f"| `{o['margin_util_pct']:.1f}%` ({o['open_positions']}笔) | `{o['max_drawdown_pct']:.2f}%` "
            f"| `{o['win_rate_pct']:.1f}%` / `{o['profit_factor_str']}` |"
        ),
        "",
        "## 总资产变化曲线",
        "",
        "![OKX 模拟盘总资产曲线](data/charts/equity_okx.svg)",
        "",
        "![A 股模拟盘总资产曲线](data/charts/equity_a_share.svg)",
        "",
        "## 当前持仓明细",
        "",
    ]

    if positions:
        lines.extend(
            [
                "| 市场 | 标的(方向) | 买点类型 | 成本 → 现价 | 止损 / 退出机制 | 占用资金(占比) | 浮盈亏(收益%) |",
                "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
            ]
        )
        for p in positions:
            side_cn = "多" if p["side"] == "long" else "空"
            is_rot = bool(p.get("is_rotation"))
            if is_rot:
                lev_txt = f"{int(round(p['leverage']))}x" if p["account"] == "okx" else ""
                badge_short = p.get("rotation_badge") or "轮动"
                half_txt = f"·{badge_short}"
                stop_cell = p.get("rotation_rule") or "动量轮动(无短线止损)"
                if p.get("pending_rot_exit"):
                    stop_cell = f"{stop_cell} · 待T+1平仓"
            else:
                lev_txt = f"{int(round(p['leverage']))}x" if p["account"] == "okx" and p["leverage"] > 1.0 else ""
                half_txt = "·余半" if p["partial_tp_done"] else ""
                lock_icon = "🔒" if p["be_moved"] else ""
                stop_cell = f"`{_fmt_price(p['trail_stop'])}`{lock_icon}"
            lines.append(
                f"| {p['market_label']} | **{p['name']}** ({side_cn}{lev_txt}{half_txt}) | {p['entry_tag']} "
                f"| `{_fmt_price(p['entry_price'])}` → `{_fmt_price(p['last_price'])}` "
                f"| {stop_cell} "
                f"| `{p['margin_used']:,.0f} {p['short_unit']}` ({p['weight_pct']:.1f}%) "
                f"| **`{p['unrealized_pnl']:+.2f} {p['short_unit']}`** ({p['return_on_margin_pct']:+.2f}%) |"
            )
    else:
        lines.append("> 当前空仓（A股 0 笔｜OKX 0 笔）")

    lines.extend(["", "## 策略表现拆分", "", "| 维度 | 分类 | 笔数 | 胜率 | 均收益(保证金) | 真实 PF | 净盈亏 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"])
    for mkt in ("a_share", "okx_us_stock", "okx_crypto"):
        st = payload["stats"]["by_market"][mkt]
        lines.append(
            f"| 市场 | `{mkt}` ({st['label']}) | {st['count']} | {st['win_rate_pct']:.1f}% | {st['avg_ret_pct']:+.2f}% | {st['profit_factor_str']} | `{st['net_pnl']:+.2f} {st['unit']}` |"
        )
    for item in payload["stats"]["by_entry_tag"]:
        lines.append(
            f"| 买点 | {item['tag']} | {item['count']} | {item['win_rate_pct']:.1f}% | {item['avg_ret_pct']:+.2f}% | {item['profit_factor_str']} | `{item['net_pnl']:+.2f}` |"
        )
    for item in payload["stats"]["by_exit_category"]:
        lines.append(
            f"| 离场 | {item['category']} | {item['count']} | {item['win_rate_pct']:.1f}% | {item['avg_ret_pct']:+.2f}% | {item['profit_factor_str']} | `{item['net_pnl']:+.2f}` |"
        )

    lines.extend(["", "## 最近 15 笔已平仓记录", ""])
    if trades:
        lines.extend(
            [
                "| 平仓时间 | 市场 | 标的 | 方向/杠杆 | 买点 | 离场原因 | 最高浮盈 / 最大浮亏 | 最大回撤 | 净盈亏 (收益%) |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for t in trades[:15]:
            unit = "元" if t["market"] == "a_share" else "U"
            side_cn = "多" if t["side"] == "long" else "空"
            lev_txt = f"{int(round(t['leverage']))}x"
            mfe_str = f"+{t['mfe_pnl']:.1f}" if t.get("mfe_pnl") is not None else "—"
            mae_str = f"{t['mae_pnl']:.1f}" if t.get("mae_pnl") is not None else "—"
            dd_str = (
                f"-{t['max_dd_pnl']:.1f} ({t['max_dd_pct']:.1f}%)"
                if (t.get("max_dd_pnl") is not None and t.get("max_dd_pct") is not None)
                else "—"
            )
            lines.append(
                f"| {t['close_time']} | {MARKET_LABELS.get(t['market'], t['market'])} | {t['name']} | {side_cn} `{lev_txt}` "
                f"| {t['entry_tag']} | {t['exit_reason']} | `{mfe_str}` / `{mae_str}` {unit} | `{dd_str}` "
                f"| `{t['net_pnl']:+.2f} {unit}` (`{t['return_on_margin_pct']:+.2f}%`) |"
            )
    else:
        lines.append("> 暂无已平仓记录")

    return "\n".join(lines)


def update_readme_dashboard(payload: Dict[str, Any], readme_path: Path) -> None:
    start_marker = "<!-- DASHBOARD:START -->"
    end_marker = "<!-- DASHBOARD:END -->"
    section = f"{start_marker}\n{render_readme_section(payload)}\n{end_marker}"

    if readme_path.exists():
        existing = readme_path.read_text(encoding="utf-8")
    else:
        existing = "# Trade Radar · 多市场模拟盘实时看板\n"

    if start_marker in existing and end_marker in existing:
        pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), re.DOTALL)
        updated = pattern.sub(lambda _: section, existing)
    else:
        header = existing.rstrip() or "# Trade Radar · 多市场模拟盘实时看板"
        updated = f"{header}\n\n{section}\n"

    _atomic_write_text(readme_path, updated, encoding="utf-8")


def export_dashboard_json(payload: Dict[str, Any], out_path: Path) -> None:
    _atomic_write_text(
        out_path,
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def refresh_dashboard(
    portfolio: Dict[str, Any],
    base_dir: Path = BASE_DIR,
    fetch_tracks: bool = True,
    fetch_macro: Optional[bool] = None,
) -> Dict[str, Any]:
    """一键刷新：净值历史 CSV + 单笔走势与极值缓存 + 双账户 SVG 曲线 + 宏观门控 + README 看板 + GitHub Pages 数据 JSON。"""
    data_dir = base_dir / "data"
    charts_dir = data_dir / "charts"
    trades = load_trades(data_dir / "trades_history.csv")
    tracks = sync_trade_tracks(trades, data_dir / "trade_tracks.json", fetch_missing=fetch_tracks)
    equity_rows = sync_equity_history(portfolio, trades, data_dir / "equity_history.csv")

    a_init = _calc_account_snapshot(portfolio.get("a_share") or {})["initial_capital"]
    o_init = _calc_account_snapshot(portfolio.get("okx") or {})["initial_capital"]
    render_equity_svg(
        title="OKX 模拟盘总资产曲线 (USDT)",
        unit="USDT",
        initial_capital=o_init,
        points=[(r["timestamp"], r["okx_equity"]) for r in equity_rows],
        out_path=charts_dir / "equity_okx.svg",
    )
    render_equity_svg(
        title="A 股模拟盘总资产曲线 (CNY)",
        unit="元",
        initial_capital=a_init,
        points=[(r["timestamp"], r["a_share_equity"]) for r in equity_rows],
        out_path=charts_dir / "equity_a_share.svg",
    )

    cfg = _load_dashboard_config(base_dir)
    should_fetch_macro = fetch_tracks if fetch_macro is None else bool(fetch_macro)
    macro_gates = fetch_macro_gates(cfg, enabled=should_fetch_macro)

    payload = build_dashboard_payload(
        portfolio,
        trades,
        equity_rows,
        config=cfg,
        macro_gates=macro_gates,
    )
    update_readme_dashboard(payload, base_dir / "README.md")
    export_dashboard_json(payload, base_dir / "docs" / "dashboard_data.json")
    # 同步导出压缩版单笔走势缓存供 GitHub Pages 弹窗按需加载
    docs_tracks = base_dir / "docs" / "trade_tracks.json"
    _atomic_write_text(
        docs_tracks,
        json.dumps(tracks, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    pf_path = BASE_DIR / "data" / "paper_portfolio.json"
    with open(pf_path, "r", encoding="utf-8") as f:
        pf = json.load(f)
    res = refresh_dashboard(pf, BASE_DIR)
    print(
        f"Dashboard refreshed: {len(res['equity_history'])} equity points, "
        f"{len(res['positions'])} open positions, {len(res['trades'])} closed trades."
    )
