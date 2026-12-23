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
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

BASE_DIR = Path(__file__).resolve().parent
BJ_TZ = ZoneInfo("Asia/Shanghai")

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


def _now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def _fmt_price(val: float) -> str:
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
    digits = max(5, -int(math.floor(math.log10(a))) + 3)
    return f"{val:.{min(digits, 10)}f}"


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
    with open(trades_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            if not raw.get("symbol"):
                continue
            exit_reason = str(raw.get("exit_reason") or "").strip()
            exit_cat = str(raw.get("exit_category") or "").strip() or exit_reason.split("(")[0].strip()
            close_dt = _parse_dt(raw.get("close_time"))
            rows.append(
                {
                    "close_time": str(raw.get("close_time") or "").strip(),
                    "close_dt": close_dt,
                    "market": str(raw.get("market") or "").strip(),
                    "symbol": str(raw.get("symbol") or "").strip(),
                    "name": re.sub(r"\s+", "", str(raw.get("name") or raw.get("symbol") or "")),
                    "side": str(raw.get("side") or "").strip(),
                    "entry_tag": str(raw.get("entry_tag") or "").strip(),
                    "entry_time": str(raw.get("entry_time") or "").strip(),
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
    if not values:
        return 0.0, 0.0, 0.0
    peak = values[0]
    max_dd_abs = 0.0
    max_dd_pct = 0.0
    for v in values:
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
                if not r.get("timestamp"):
                    continue
                rows.append(
                    {
                        "timestamp": str(r["timestamp"]).strip(),
                        "a_share_equity": _safe_float(r.get("a_share_equity"), a_snap["initial_capital"]),
                        "a_share_realized": _safe_float(r.get("a_share_realized"), 0.0),
                        "a_share_unrealized": _safe_float(r.get("a_share_unrealized"), 0.0),
                        "a_share_positions": int(_safe_float(r.get("a_share_positions"), 0)),
                        "okx_equity": _safe_float(r.get("okx_equity"), o_snap["initial_capital"]),
                        "okx_realized": _safe_float(r.get("okx_realized"), 0.0),
                        "okx_unrealized": _safe_float(r.get("okx_unrealized"), 0.0),
                        "okx_positions": int(_safe_float(r.get("okx_positions"), 0)),
                    }
                )

    dirty = False
    if not rows:
        # 首次初始化：从建账时间 + 历史已平仓逐笔回溯出完整曲线
        created_dt = _parse_dt(portfolio.get("created_at")) or now_dt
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
    a_move_pct = abs(live_row["a_share_equity"] - last["a_share_equity"]) / max(last["a_share_equity"], 1e-9) * 100.0
    o_move_pct = abs(live_row["okx_equity"] - last["okx_equity"]) / max(last["okx_equity"], 1e-9) * 100.0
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
        equity_csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = equity_csv_path.with_suffix(".csv.tmp")
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=EQUITY_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, equity_csv_path)

    return rows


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

    if not points:
        points = [(_now_bj().strftime("%Y-%m-%d %H:%M"), initial_capital)]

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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".svg.tmp")
    tmp_path.write_text(svg, encoding="utf-8")
    os.replace(tmp_path, out_path)
    return svg


def _collect_open_positions(portfolio: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for acc_key, unit, short_unit in (("a_share", "CNY", "元"), ("okx", "USDT", "U")):
        acc = portfolio.get(acc_key) or {}
        acc_snap = _calc_account_snapshot(acc)
        equity = acc_snap["equity"]
        for sym, pos in (acc.get("positions") or {}).items():
            mkt = str(pos.get("market") or ("a_share" if acc_key == "a_share" else "okx_crypto"))
            name = re.sub(r"\s+", "", str(pos.get("name") or sym)).replace("|", "/")
            entry_p = _safe_float(pos.get("entry_price"))
            last_p = _safe_float(pos.get("last_price"), entry_p)
            stop_p = _safe_float(pos.get("trail_stop"), _safe_float(pos.get("init_stop")))
            margin = _safe_float(pos.get("margin_used"))
            notional = _safe_float(pos.get("notional"))
            unrl = _safe_float(pos.get("unrealized_pnl"))
            ret_pct = (unrl / margin * 100.0) if margin > 0 else 0.0
            weight_pct = (margin / equity * 100.0) if equity > 0 else 0.0
            items.append(
                {
                    "account": acc_key,
                    "market": mkt,
                    "market_label": MARKET_LABELS.get(mkt, mkt),
                    "symbol": sym,
                    "name": name,
                    "side": str(pos.get("side") or "long"),
                    "entry_tag": str(pos.get("entry_tag") or ""),
                    "entry_time": str(pos.get("entry_time") or "")[:16].replace("T", " "),
                    "entry_price": entry_p,
                    "last_price": last_p,
                    "trail_stop": stop_p,
                    "init_stop": _safe_float(pos.get("init_stop"), stop_p),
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
    items.sort(key=lambda x: (MARKET_ORDER.get(x["market"], 9), x["symbol"]))
    return items


def build_dashboard_payload(
    portfolio: Dict[str, Any],
    trades: List[Dict[str, Any]],
    equity_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    a_snap = _calc_account_snapshot(portfolio.get("a_share") or {})
    o_snap = _calc_account_snapshot(portfolio.get("okx") or {})

    a_trades = [t for t in trades if t["market"] == "a_share"]
    o_trades = [t for t in trades if t["market"] != "a_share"]
    a_stats = _calc_group_stats(a_trades)
    o_stats = _calc_group_stats(o_trades)
    all_stats = _calc_group_stats(trades)

    a_dd_pct, a_dd_abs, a_peak = _calc_series_drawdown([r["a_share_equity"] for r in equity_rows])
    o_dd_pct, o_dd_abs, o_peak = _calc_series_drawdown([r["okx_equity"] for r in equity_rows])
    a_snap.update({"max_drawdown_pct": a_dd_pct, "max_drawdown_abs": a_dd_abs, "peak_equity": a_peak, **a_stats})
    o_snap.update({"max_drawdown_pct": o_dd_pct, "max_drawdown_abs": o_dd_abs, "peak_equity": o_peak, **o_stats})

    by_market: Dict[str, Any] = {}
    for mkt in ("a_share", "okx_us_stock", "okx_crypto"):
        grp = [t for t in trades if t["market"] == mkt]
        by_market[mkt] = {"label": MARKET_LABELS[mkt], "unit": "元" if mkt == "a_share" else "USDT", **_calc_group_stats(grp)}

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
        clean_trades.append({k: v for k, v in t.items() if k != "close_dt"})

    updated_dt = _parse_dt(portfolio.get("updated_at")) or _now_bj()
    return {
        "updated_at": updated_dt.strftime("%Y-%m-%d %H:%M:%S CST"),
        "created_at": str(portfolio.get("created_at") or ""),
        "overall": all_stats,
        "accounts": {"a_share": a_snap, "okx": o_snap},
        "positions": _collect_open_positions(portfolio),
        "equity_history": equity_rows,
        "stats": {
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

    lines: List[str] = [
        f"> 最后同步：**{payload['updated_at']}** ｜ 由 GitHub Actions 每 5 分钟自动刷新 ｜ [打开交互式网页看板（需开启 GitHub Pages /docs）](https://ruihaoxue98-spec.github.io/trade-rader/)",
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
                "| 市场 | 标的(方向) | 买点类型 | 成本 → 现价 | 止损位 | 占用资金(占比) | 浮盈亏(收益%) |",
                "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
            ]
        )
        for p in positions:
            side_cn = "多" if p["side"] == "long" else "空"
            lev_txt = f"{int(round(p['leverage']))}x" if p["account"] == "okx" and p["leverage"] > 1.0 else ""
            half_txt = "·余半" if p["partial_tp_done"] else ""
            lock_icon = "🔒" if p["be_moved"] else ""
            lines.append(
                f"| {p['market_label']} | **{p['name']}** ({side_cn}{lev_txt}{half_txt}) | {p['entry_tag']} "
                f"| `{_fmt_price(p['entry_price'])}` → `{_fmt_price(p['last_price'])}` "
                f"| `{_fmt_price(p['trail_stop'])}`{lock_icon} "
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
                "| 平仓时间 | 市场 | 标的 | 方向 | 买点 | 离场原因 | 持仓(h) | 净盈亏 | 收益% |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for t in trades[:15]:
            unit = "元" if t["market"] == "a_share" else "U"
            side_cn = "多" if t["side"] == "long" else "空"
            lines.append(
                f"| {t['close_time']} | {MARKET_LABELS.get(t['market'], t['market'])} | {t['name']} | {side_cn} "
                f"| {t['entry_tag']} | {t['exit_reason']} | {t['hold_hours']:.1f} "
                f"| `{t['net_pnl']:+.2f} {unit}` | `{t['return_on_margin_pct']:+.2f}%` |"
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

    tmp_path = readme_path.with_suffix(".md.tmp")
    tmp_path.write_text(updated, encoding="utf-8")
    os.replace(tmp_path, readme_path)


def export_dashboard_json(payload: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, out_path)


def refresh_dashboard(portfolio: Dict[str, Any], base_dir: Path = BASE_DIR) -> Dict[str, Any]:
    """一键刷新：净值历史 CSV + 双账户 SVG 曲线 + README 看板 + GitHub Pages 数据 JSON。"""
    data_dir = base_dir / "data"
    charts_dir = data_dir / "charts"
    trades = load_trades(data_dir / "trades_history.csv")
    equity_rows = sync_equity_history(portfolio, trades, data_dir / "equity_history.csv")

    a_init = _safe_float((portfolio.get("a_share") or {}).get("initial_capital"), 300000.0)
    o_init = _safe_float((portfolio.get("okx") or {}).get("initial_capital"), 7500.0)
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

    payload = build_dashboard_payload(portfolio, trades, equity_rows)
    update_readme_dashboard(payload, base_dir / "README.md")
    export_dashboard_json(payload, base_dir / "docs" / "dashboard_data.json")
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
