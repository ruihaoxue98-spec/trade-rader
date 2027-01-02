"""模拟盘账本读写、原子落盘、仓位与真实税费计算、CSV 归档、周报统计及微信推送模块。"""

import csv
import io
import json
import math
import os
import re
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from radar._compat import resolve
from radar.config_time import (
    BJ_TZ,
    DATA_DIR,
    PORTFOLIO_PATH,
    TRADES_CSV_PATH,
    WEEKLY_REPORT_PATH,
    extract_a_share_code,
    extract_us_rot_symbol,
    fmt_price,
    now_bj,
)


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


# ==================== 微信 PushPlus 推送模块 ====================
def format_positions_snapshot_lines(portfolio: Dict[str, Any]) -> List[str]:
    """生成可直接附在微信推送末尾的当前持仓与盈亏明细 Markdown 表格。"""
    if not isinstance(portfolio, dict):
        return []

    _fmt_price = resolve("fmt_price", fmt_price)
    mkt_label = {"a_share": "A股", "okx_us_stock": "OKX美股", "okx_crypto": "OKX币圈"}
    mkt_order = {"a_share": 0, "okx_us_stock": 1, "okx_crypto": 2}

    summary_lines: List[str] = ["", "---", "### 当前持仓与盈亏明细", ""]
    table_rows: List[Tuple[int, str, str]] = []

    for acc_key, acc_cn, unit, short_unit in (
        ("a_share", "A股账户", "元", "元"),
        ("okx", "OKX账户", "USDT", "U"),
    ):
        acc = portfolio.get(acc_key)
        if not isinstance(acc, dict):
            continue
        positions = acc.get("positions") or {}
        init_cap = float(acc.get("initial_capital", 0.0))
        cash = float(acc.get("cash", 0.0))
        realized = float(acc.get("realized_pnl", 0.0))
        unrl_sum = sum(float(p.get("unrealized_pnl", 0.0)) for p in positions.values())
        equity = cash + sum(
            float(p.get("margin_used", 0.0)) + float(p.get("unrealized_pnl", 0.0))
            for p in positions.values()
        )
        total_ret_pct = ((equity - init_cap) / init_cap * 100.0) if init_cap > 0 else 0.0
        summary_lines.append(
            f"- **{acc_cn}**：权益 `{equity:,.2f} {unit}`（累计 `{total_ret_pct:+.2f}%`｜已实现 `{realized:+.2f}`｜浮盈亏 `{unrl_sum:+.2f}`｜持仓 `{len(positions)}` 笔）"
        )

        for sym, pos in positions.items():
            mkt = str(pos.get("market") or ("a_share" if acc_key == "a_share" else "okx_crypto"))
            raw_name = re.sub(r"\s+", "", str(pos.get("name") or sym)).replace("|", "/")
            tranche_id = str(pos.get("tranche_id") or "").strip()
            tranche_suffix = f"[{tranche_id}]" if tranche_id else ""
            side_cn = "多" if pos.get("side") == "long" else "空"
            lev = float(pos.get("leverage", 1.0))
            lev_txt = f"{int(round(lev))}x" if acc_key == "okx" and lev > 1.0 else ""
            half_txt = "·余半" if pos.get("partial_tp_done") else ""
            tag_txt = f"{raw_name}{tranche_suffix}({side_cn}{lev_txt}{half_txt})"

            entry_p = float(pos.get("entry_price", 0.0))
            last_p = float(pos.get("last_price", entry_p))
            stop_p = float(pos.get("trail_stop", pos.get("init_stop", 0.0)))
            lock_icon = "🔒" if pos.get("be_moved") else ""

            unrl = float(pos.get("unrealized_pnl", 0.0))
            margin = float(pos.get("margin_used", 0.0))
            ret_pct = (unrl / margin * 100.0) if margin > 0 else 0.0

            row_md = (
                f"| {mkt_label.get(mkt, mkt)} | {tag_txt} "
                f"| {_fmt_price(entry_p)} → {_fmt_price(last_p)} "
                f"| {_fmt_price(stop_p)}{lock_icon} "
                f"| {unrl:+.2f} {short_unit} ({ret_pct:+.2f}%) |"
            )
            table_rows.append((mkt_order.get(mkt, 9), str(sym), row_md))

    if table_rows:
        table_rows.sort(key=lambda x: (x[0], x[1]))
        summary_lines.extend(
            [
                "",
                "| 市场 | 标的(方向) | 成本 → 现价 | 止损位 | 浮盈亏(收益%) |",
                "| :--- | :--- | :--- | :--- | ---: |",
            ]
        )
        summary_lines.extend(r[2] for r in table_rows)
    else:
        summary_lines.extend(["", "> 当前空仓（A股 0 笔｜OKX 0 笔）"])

    return summary_lines


def send_wechat_push(title: str, lines: List[str], portfolio: Optional[Dict[str, Any]] = None) -> None:
    token = os.environ.get("PUSHPLUS_TOKEN", "").strip()
    body_lines = list(lines)
    if portfolio is not None:
        body_lines.extend(resolve("format_positions_snapshot_lines", format_positions_snapshot_lines)(portfolio))
    footer = f"\n\n> 扫描时间：{resolve('now_bj', now_bj)().strftime('%Y-%m-%d %H:%M:%S')} (UTC+8) ｜ v6 模拟盘已同步"
    md_content = "\n".join(body_lines) + footer

    if not token:
        if os.environ.get("GITHUB_ACTIONS", "").lower() == "true":
            print("::warning::未检测到 PUSHPLUS_TOKEN Secret，GitHub Actions 本轮仅模拟输出，微信不会收到消息！")
        print(f"\n[微信推送模拟输出] {title}\n{md_content}\n")
        return

    payload = {
        "token": token,
        "title": title,
        "content": md_content,
        "template": "markdown",
    }
    try:
        resp = resolve("requests", requests).post("https://www.pushplus.plus/send", json=payload, timeout=10)
        res = resp.json() if resp.status_code == 200 else {"code": resp.status_code, "msg": resp.text}
        if res.get("code") != 200:
            print(f"[PushPlus Error] {res}")
    except Exception as exc:
        print(f"[PushPlus Exception] {exc}")


# ==================== 模拟盘账本与仓位计算 ====================
def normalize_portfolio(pf: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """兼容旧版 paper_portfolio.json，自动补全缺失字段防止 KeyError。"""
    pf.setdefault("signal_history", {})
    pf.setdefault("last_weekly_report_week", "")
    pf.setdefault("pending_trades", [])
    for acc_key in ("a_share", "okx"):
        init_cap = cfg["accounts"][acc_key]["initial_capital"]
        acc = pf.setdefault(acc_key, {"initial_capital": init_cap, "cash": init_cap, "realized_pnl": 0.0, "positions": {}})
        acc.setdefault("positions", {})
        for sym, pos in acc["positions"].items():
            ep = float(pos.get("entry_price", 0.0))
            sp = float(pos.get("init_stop", ep * 0.97))
            pos.setdefault("last_price", ep)
            pos.setdefault("extreme_price", float(pos.get("last_price", ep)))
            pos.setdefault("adverse_price", min(ep, float(pos.get("last_price", ep))) if pos.get("side") == "long" else max(ep, float(pos.get("last_price", ep))))
            pos.setdefault("trail_stop", sp)
            pos.setdefault("init_risk", abs(ep - sp))
            pos.setdefault("be_moved", False)
            pos.setdefault("partial_tp_done", False)
            pos.setdefault("step_lock_level", 0)
            pos.setdefault("last_checked_ts", 0)
            pos.setdefault("leverage", 1.0)
            pos.setdefault("entry_rr", "")
            if acc_key == "a_share":
                clean_code = extract_a_share_code(sym, pos)
                pos.setdefault("symbol", clean_code)
                pos.setdefault("asset_type", "etf" if clean_code.startswith(("5", "1")) else "stock")
            else:
                if str(pos.get("market") or "") == "okx_us_stock" or str(sym).startswith("US:"):
                    clean_us = extract_us_rot_symbol(sym, pos)
                    pos.setdefault("symbol", clean_us)
                pos.setdefault("asset_type", "perp")
    return pf


def init_or_load_portfolio(cfg: Dict[str, Any]) -> Dict[str, Any]:
    data_dir = resolve("DATA_DIR", DATA_DIR)
    portfolio_path = resolve("PORTFOLIO_PATH", PORTFOLIO_PATH)
    _now_bj = resolve("now_bj", now_bj)
    data_dir.mkdir(parents=True, exist_ok=True)
    if portfolio_path.exists() and portfolio_path.stat().st_size > 0:
        with open(portfolio_path, "r", encoding="utf-8") as f:
            pf = json.load(f)
        return resolve("normalize_portfolio", normalize_portfolio)(pf, cfg)
    return {
        "created_at": _now_bj().isoformat(),
        "updated_at": _now_bj().isoformat(),
        "last_weekly_report_week": "",
        "pending_trades": [],
        "signal_history": {},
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
    """原子写入账本：唯一临时文件 + fsync + os.replace，避免并发碰撞或中途被杀导致 JSON 损坏。"""
    data_dir = resolve("DATA_DIR", DATA_DIR)
    portfolio_path = resolve("PORTFOLIO_PATH", PORTFOLIO_PATH)
    data_dir.mkdir(parents=True, exist_ok=True)
    portfolio["updated_at"] = resolve("now_bj", now_bj)().isoformat()
    payload = json.dumps(portfolio, ensure_ascii=False, indent=2)
    _atomic_write_text(portfolio_path, payload, encoding="utf-8")


def append_trade_history(row: Dict[str, Any]) -> None:
    """幂等、原子写入平仓历史：结构化 CSV 解析精确去重（兼容无 trade_id 旧表头）并补全表头与换行。"""
    data_dir = resolve("DATA_DIR", DATA_DIR)
    trades_csv_path = resolve("TRADES_CSV_PATH", TRADES_CSV_PATH)
    data_dir.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    trade_id = str(row.get("trade_id") or f"{row.get('symbol')}|{row.get('entry_time')}|{row.get('close_time')}").strip()
    row["trade_id"] = trade_id

    default_fieldnames = [
        "trade_id", "close_time", "market", "symbol", "name", "side", "entry_tag",
        "entry_time", "entry_price", "exit_price", "leverage", "notional",
        "margin_used", "hold_hours", "exit_category", "exit_reason",
        "gross_pnl", "fee", "net_pnl", "return_on_margin_pct", "entry_rr",
    ]

    def _legacy_sig(rec: Dict[str, Any]) -> Tuple[str, str, str, str, str, str]:
        return (
            str(rec.get("close_time") or "").strip(),
            str(rec.get("symbol") or "").strip(),
            str(rec.get("side") or "").strip(),
            str(rec.get("entry_tag") or "").strip(),
            str(rec.get("entry_time") or "").strip(),
            str(rec.get("exit_reason") or "").strip(),
        )

    existing_text = ""
    fieldnames = default_fieldnames
    has_valid_header = False

    if trades_csv_path.exists() and trades_csv_path.stat().st_size > 0:
        existing_text = trades_csv_path.read_text(encoding="utf-8-sig")
        if existing_text.strip():
            reader = csv.DictReader(io.StringIO(existing_text))
            parsed_header = [h.strip() for h in (reader.fieldnames or []) if h and h.strip()]
            if parsed_header:
                has_valid_header = True
                fieldnames = parsed_header
                target_sig = _legacy_sig(row)
                for existing_row in reader:
                    existing_tid = str(existing_row.get("trade_id") or "").strip()
                    if existing_tid:
                        if existing_tid == trade_id:
                            return
                    elif target_sig[0] and _legacy_sig(existing_row) == target_sig:
                        return

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    if not has_valid_header:
        writer.writeheader()
        writer.writerow(row)
        _atomic_write_text(trades_csv_path, buf.getvalue(), encoding="utf-8-sig")
    else:
        writer.writerow(row)
        prefix = existing_text if existing_text.endswith(("\n", "\r")) else f"{existing_text}\n"
        _atomic_write_text(trades_csv_path, prefix + buf.getvalue(), encoding="utf-8-sig")


def flush_pending_trades(portfolio: Dict[str, Any]) -> None:
    """将尚未落盘到 CSV 的待写平仓记录幂等刷入 trades_history.csv，防止中途崩溃丢单。"""
    pending = portfolio.get("pending_trades", [])
    if not pending:
        return
    _append_trade_history = resolve("append_trade_history", append_trade_history)
    remaining = []
    for row in pending:
        try:
            _append_trade_history(row)
        except Exception as exc:
            print(f"[CSV Outbox Warning] 写入失败，留待下次重试: {exc}")
            remaining.append(row)
    if len(remaining) != len(pending):
        portfolio["pending_trades"] = remaining
        resolve("save_portfolio", save_portfolio)(portfolio)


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

    max_single_margin = equity * (acc_cfg.get("max_single_margin_pct", 20.0) / 100.0)
    capped_margin = min(required_margin, max_single_margin, avail_margin)
    if capped_margin < 50:
        return None
    final_notional = capped_margin * safe_lev

    return {
        "equity": equity, "notional": round(final_notional, 2), "margin_used": round(capped_margin, 2),
        "notional_pct": round(final_notional / equity * 100.0, 1), "margin_pct": round(capped_margin / equity * 100.0, 1),
        "leverage": float(safe_lev), "risk_money": round(final_notional * stop_pct / 100.0, 2),
    }


def _calc_trade_pnl_and_fee(
    acc_key: str,
    symbol: str,
    pos: Dict[str, Any],
    notional: float,
    margin_used: float,
    pnl_ratio: float,
    cfg: Dict[str, Any],
) -> Tuple[float, float, float, float, str]:
    """统一计算单笔（全仓或分批）结算毛盈亏、税费、净盈亏、保证金收益率与币种单位。"""
    gross_pnl = notional * pnl_ratio
    if acc_key == "a_share":
        clean_code = extract_a_share_code(symbol, pos)
        is_etf = pos.get("asset_type") == "etf" or clean_code.startswith(("5", "1"))
        sell_rate = cfg["accounts"]["a_share"]["sell_fee_rate_etf"] if is_etf else cfg["accounts"]["a_share"]["sell_fee_rate_stock"]
        fee = notional * cfg["accounts"]["a_share"]["buy_fee_rate"] + max(notional + gross_pnl, 0.0) * sell_rate
        unit = "元"
        net_pnl = round(max(gross_pnl - fee, -margin_used), 2)
    else:
        fee = notional * cfg["accounts"]["okx"]["fee_rate"] * 2.0
        unit = "USDT"
        # 逐仓最大亏损封底为 -margin_used，绝不倒扣可用现金
        net_pnl = round(max(gross_pnl - fee, -margin_used), 2)
    ret_margin_pct = round(net_pnl / max(margin_used, 1e-9) * 100.0, 2)
    return gross_pnl, fee, net_pnl, ret_margin_pct, unit


def format_pf_ratio(df: pd.DataFrame) -> str:
    """单笔均盈亏比（Payoff Ratio：平均盈利% / 平均亏损%）。"""
    wins = df[df["net_pnl"] > 0]
    strict_losses = df[df["net_pnl"] < 0]
    if len(wins) == 0:
        return "0.00 : 1"
    if len(strict_losses) == 0:
        return "∞（全胜）" if len(wins) == len(df) else "∞（无亏损）"
    avg_w = wins["return_on_margin_pct"].mean()
    avg_l = abs(strict_losses["return_on_margin_pct"].mean())
    return f"{(avg_w / avg_l):.2f} : 1" if avg_l > 0 else "∞（无亏损）"


def format_profit_factor(df: pd.DataFrame) -> str:
    """真实盈利因子（Profit Factor = 总盈利金额 / 总亏损金额）。"""
    wins = df[df["net_pnl"] > 0]
    gross_win = float(wins["net_pnl"].sum())
    gross_loss = abs(float(df.loc[df["net_pnl"] < 0, "net_pnl"].sum()))
    if gross_win <= 0:
        return "0.00"
    if gross_loss <= 0:
        return "∞（全胜）" if len(wins) == len(df) else "∞（无亏损）"
    return f"{(gross_win / gross_loss):.2f}"


def generate_weekly_report(portfolio: Dict[str, Any]) -> None:
    trades_csv_path = resolve("TRADES_CSV_PATH", TRADES_CSV_PATH)
    weekly_report_path = resolve("WEEKLY_REPORT_PATH", WEEKLY_REPORT_PATH)
    _send_wechat_push = resolve("send_wechat_push", send_wechat_push)
    _calc_equity = resolve("calc_account_equity", calc_account_equity)
    _now_bj = resolve("now_bj", now_bj)

    if not trades_csv_path.exists() or trades_csv_path.stat().st_size == 0:
        _send_wechat_push(
            "【策略复盘周报】暂无已平仓记录",
            [
                f"- **A股账户净值**：`{_calc_equity(portfolio['a_share']):.2f} 元`｜持仓 `{len(portfolio['a_share']['positions'])}` 笔",
                f"- **OKX账户净值**：`{_calc_equity(portfolio['okx']):.2f} USDT`｜持仓 `{len(portfolio['okx']['positions'])}` 笔",
            ],
            portfolio=portfolio,
        )
        return

    try:
        df = pd.read_csv(trades_csv_path)
    except pd.errors.EmptyDataError:
        return
    if df.empty:
        return

    df["net_pnl"] = pd.to_numeric(df.get("net_pnl"), errors="coerce").fillna(0.0)
    df["return_on_margin_pct"] = pd.to_numeric(df.get("return_on_margin_pct"), errors="coerce").fillna(0.0)

    if "exit_category" not in df.columns:
        df["exit_category"] = df["exit_reason"].astype(str).apply(lambda x: x.split("(")[0])
    else:
        df["exit_category"] = df["exit_category"].fillna(df["exit_reason"].astype(str).apply(lambda x: x.split("(")[0]))

    close_dt = pd.to_datetime(df["close_time"], errors="coerce")
    if getattr(close_dt.dt, "tz", None) is not None:
        close_dt = close_dt.dt.tz_convert(BJ_TZ).dt.tz_localize(None)
    df["close_dt"] = close_dt
    cutoff = pd.Timestamp(_now_bj().astimezone(BJ_TZ).replace(tzinfo=None) - timedelta(days=7))
    df_7d = df[df["close_dt"] >= cutoff]

    total = len(df)
    win_rate = (df["net_pnl"] > 0).mean() * 100.0
    pf_all = format_pf_ratio(df)

    lines = [
        f"- **累计平仓**：`{total}` 笔｜总胜率 **`{win_rate:.1f}%`**｜单笔盈亏比 **`{pf_all}`**",
        f"- **近 7 天平仓**：`{len(df_7d)}` 笔" + (
            f"｜胜率 `{(df_7d['net_pnl']>0).mean()*100:.1f}%`｜单笔盈亏比 `{format_pf_ratio(df_7d)}`" if len(df_7d) else "（本周暂无平仓）"
        ),
        f"- **A股净值**：`{_calc_equity(portfolio['a_share']):.2f} 元`（已实现 `{portfolio['a_share']['realized_pnl']:+.2f} 元`）",
        f"- **OKX净值**：`{_calc_equity(portfolio['okx']):.2f} USDT`（已实现 `{portfolio['okx']['realized_pnl']:+.2f} USDT`）",
        "\n**分市场累计表现（含真实盈利因子 PF）**：",
    ]
    for mkt, grp in df.groupby("market"):
        unit = "元" if mkt == "a_share" else "USDT"
        lines.append(
            f"- `{mkt}`：{len(grp)} 笔｜胜率 `{(grp['net_pnl']>0).mean()*100:.1f}%`｜盈利因子 PF `{format_profit_factor(grp)}`｜净盈亏 `{grp['net_pnl'].sum():+.2f} {unit}`"
        )

    lines.append("\n**按买点类型**：")
    for tag, grp in df.groupby("entry_tag"):
        lines.append(f"- `{tag}`：{len(grp)} 笔｜胜率 `{(grp['net_pnl']>0).mean()*100:.1f}%`｜均收益 `{grp['return_on_margin_pct'].mean():+.2f}%`")

    lines.append("\n**按离场分类**：")
    for cat, grp in df.groupby("exit_category"):
        lines.append(f"- `{cat}`：{len(grp)} 笔｜均收益 `{grp['return_on_margin_pct'].mean():+.2f}%`")

    _atomic_write_text(weekly_report_path, "\n".join(lines), encoding="utf-8")
    _send_wechat_push("【超短策略模拟盘·复盘周报】", lines, portfolio=portfolio)
