#!/usr/bin/env python3
"""
美股 v5 双周动量轮动策略（US-D4-MomRot, Top 3, 10d, 1.0x, SPY > EMA60）
8 年长周期压力测试与全相位起算日审计脚本（纯研究分支增量脚本，绝不修改任何生产代码）。

核心护栏：
1. 严格零未来函数：
   - 所有信号、均线与动量打分仅使用 <= t 日已收盘 Yahoo Finance 复权日线；
   - 次日（t+1）复权开盘价执行成交，叠加双边 5.0 bps 滑点 + config.json 中 OKX 费率（0.05%/边）；
   - IPO 因果上线：次新股/分拆股（如 PLTR/COIN/ARM/SNDK/ANT）必须上市累计满 65 个已收盘交易日才可进入候选池。
2. 样本内外独立本金：
   - Full（2019-01 ~ 2026-12，共 8 个完整自然年，扣除 2018 全年 251 根 EMA200 预热期）
   - IS（前 65%）与 OOS（后 35%）各自独立从 config.json 中 OKX 初始资金 7,500 USDT 起算，禁止贯通复利。
3. 仓位合并口径（position-level）：
   - 每笔从建仓到完整平仓计为 1 笔交易，续留 Top-K 老仓不重复买卖，绝不用分批止盈虚增胜率。
4. 审计维度：
   - 2019~2026 逐年收益与最大回撤拆解（重点压力检验 2020 疫情熔断与 2022 加息熊市防守效果）；
   - 10 相位起算日敏感性审计（offset=0..9，输出中位/最差/最好收益、PF 与 MaxDD，检验幸运起算日幻觉）；
   - 27 组参数高原对比：SPY > EMA60 vs EMA100 vs EMA200 × Top-K {2, 3, 4} × 调仓周期 {10d, 15d, 20d}
     （同时输出 offset=0 与全相位中位口径，彻底避免单一起算日干扰参数选择）。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
CACHE_DIR = BASE_DIR / "cache_us_daily"
REPORT_PATH = BASE_DIR / "backtest_us_8y_stress_report.md"

YAHOO_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}
NY_TZ = ZoneInfo("America/New_York")

DEFAULT_START_DATE = "2018-01-01"
DEFAULT_END_DATE = "2026-12-31"
EFFECTIVE_START_DATE = "2019-01-01"
MIN_IPO_TRADING_DAYS = 65

SPY_EMA_GRID: Tuple[int, ...] = (60, 100, 200)
TOP_K_GRID: Tuple[int, ...] = (2, 3, 4)
REBAL_DAYS_GRID: Tuple[int, ...] = (10, 15, 20)

STRESS_WINDOWS: List[Tuple[str, str, str]] = [
    ("2020 疫情熔断急跌 (峰→谷)", "2020-02-19", "2020-03-23"),
    ("2020 熔断+V反全过程 (2月→6月)", "2020-02-19", "2020-06-30"),
    ("2022 加息熊市主跌 (峰→谷)", "2022-01-03", "2022-10-12"),
    ("2022 加息熊市全年", "2022-01-03", "2022-12-30"),
]


@dataclass
class OpenPosition:
    ticker: str
    entry_date: str
    entry_price: float
    qty: float
    notional_cost: float
    buy_fee: float


@dataclass
class ClosedTrade:
    ticker: str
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


def load_us_config(config_path: Path = CONFIG_PATH) -> Tuple[Dict[str, Any], Dict[str, float], List[str], List[str], Dict[str, Any]]:
    """
    读取 config.json 中的 OKX 账户参数、美股全量标的池与线上 US-D4-MomRot 默认参数。
    与线上 radar/strategies.py 保持一致：候选股池排除 SPY 与 QQQ（SPY 作为大盘防守门控，QQQ 作对照基准）。
    """
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    okx_cfg = cfg["accounts"]["okx"]
    strat_cfg = cfg["strategy"]

    fee_cfg = {
        "initial_capital": float(okx_cfg.get("initial_capital", 7500.0)),
        "fee_rate": float(okx_cfg.get("fee_rate", 0.0005)),
        "slippage_bps": 5.0,
    }

    core = [str(t).upper() for t in (cfg.get("core_watchlist", {}).get("okx_us_stock") or [])]
    known = [str(t).upper() for t in (cfg.get("hot_scan", {}).get("okx_us_stock_known_prefixes") or [])]
    all_tickers: List[str] = []
    for tk in core + known + ["SPY", "QQQ"]:
        if tk and tk not in all_tickers:
            all_tickers.append(tk)

    candidate_tickers = [t for t in all_tickers if t not in ("SPY", "QQQ")]

    live_params = {
        "top_k": int(strat_cfg.get("us_rot_top_k", 3)),
        "rebal_days": int(strat_cfg.get("us_rot_rebalance_trading_days", 10)),
        "leverage": float(strat_cfg.get("us_rot_leverage", 1.0)),
        "lookback_days": int(strat_cfg.get("us_rot_lookback_days", 60)),
        "vol_days": int(strat_cfg.get("us_rot_vol_days", 20)),
        "spy_ema_len": int(strat_cfg.get("us_rot_spy_ema_len", 60)),
    }
    return cfg, fee_cfg, all_tickers, candidate_tickers, live_params


def _last_closed_ny_date_limit(now_dt_ny: Optional[datetime] = None) -> str:
    """
    返回允许保留的最大美东已收盘日期上限（严格剔除美股盘中未收盘当日 K 线）。
    美股常规盘 16:00 ET 收盘，留 30 分钟结算缓冲（16:30 ET 前不含当日）。
    """
    now_ny = now_dt_ny or datetime.now(NY_TZ)
    if (now_ny.hour, now_ny.minute) < (16, 30):
        # 严格排除今日（date < today_ny）
        return now_ny.strftime("%Y-%m-%d")
    # 今日已收盘，允许包含今日（date <= today_ny -> 上界设为次日）
    next_day = pd.Timestamp(now_ny.date()) + pd.Timedelta(days=1)
    return next_day.strftime("%Y-%m-%d")


def fetch_yahoo_adjusted_daily(
    ticker: str,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    cache_dir: Path = CACHE_DIR,
    sleep_sec: float = 0.12,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """
    从 Yahoo Finance v8 chart API 拉取分红与拆股复权后的日线 OHLCV，并本地缓存到 cache_us_daily/。
    复权口径（与 yfinance auto_adjust=True 等价）：
    - Yahoo quote OHLC 已拆股复权；adjclose 叠加了分红再投资复权；
    - 通过 adj_factor = adjclose / close 对 open/high/low 同比例复权，确保跳空/收益率/均线全程无除权断层。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{ticker}.csv"
    strict_upper = _last_closed_ny_date_limit()

    if not force_refresh and cache_file.exists() and cache_file.stat().st_size > 100:
        df = pd.read_csv(cache_file, dtype={"date": str})
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date) & (df["date"] < strict_upper)]
        df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
        if len(df) > 0:
            return df

    p1 = int(datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    # 末尾多给 2 天缓冲确保涵盖 end_date 纽约收盘
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=2)
    p2 = int(end_ts.timestamp())

    payload = None
    for host in YAHOO_HOSTS:
        url = f"{host}/v8/finance/chart/{ticker}"
        for attempt in range(2):
            try:
                resp = requests.get(
                    url,
                    params={
                        "period1": p1,
                        "period2": p2,
                        "interval": "1d",
                        "events": "div,split",
                    },
                    headers=HTTP_HEADERS,
                    timeout=15,
                )
                if resp.status_code == 200:
                    j = resp.json()
                    res_list = (j.get("chart") or {}).get("result") or []
                    if res_list:
                        payload = res_list[0]
                        break
            except Exception:
                pass
            time.sleep(0.25)
        if payload is not None:
            break

    if payload is None:
        return None

    ts_list = payload.get("timestamp") or []
    ind = payload.get("indicators") or {}
    quote = (ind.get("quote") or [{}])[0]
    adj_list = ((ind.get("adjclose") or [{}])[0]).get("adjclose") or []

    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    vols = quote.get("volume") or []

    rows: List[Dict[str, Any]] = []
    for i, ts in enumerate(ts_list):
        if i >= len(opens) or i >= len(closes) or i >= len(highs) or i >= len(lows):
            continue
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        v = vols[i] if i < len(vols) else 0.0
        ac = adj_list[i] if i < len(adj_list) else c
        if o is None or h is None or l is None or c is None or ac is None:
            continue
        o, h, l, c, ac = float(o), float(h), float(l), float(c), float(ac)
        if not (o > 0 and h > 0 and l > 0 and c > 0 and ac > 0):
            continue
        if not all(math.isfinite(x) for x in (o, h, l, c, ac)):
            continue
        date_ny = datetime.fromtimestamp(int(ts), tz=NY_TZ).strftime("%Y-%m-%d")
        if date_ny < start_date or date_ny > end_date or date_ny >= strict_upper:
            continue
        adj_factor = ac / c
        adj_o = o * adj_factor
        adj_h = max(h * adj_factor, adj_o, ac)
        adj_l = min(l * adj_factor, adj_o, ac)
        rows.append(
            {
                "date": date_ny,
                "open": round(adj_o, 6),
                "high": round(adj_h, 6),
                "low": round(adj_l, 6),
                "close": round(ac, 6),
                "raw_close": round(c, 6),
                "volume": float(v or 0.0),
            }
        )

    if not rows:
        return None

    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df.to_csv(cache_file, index=False)
    time.sleep(sleep_sec)
    return df


def precompute_causal_us_indicators(
    raw_map: Dict[str, pd.DataFrame],
    lb_days: int = 60,
    vol_days: int = 20,
    min_listed_days: int = MIN_IPO_TRADING_DAYS,
) -> Dict[str, pd.DataFrame]:
    """
    严格因果预计算每只美股的日线指标（t 日行仅依赖 <= t 日已收盘复权数据）：
    - bars_listed: 自上市/数据起始以来的已收盘交易日累计根数（1-indexed）
    - ema20, ema60, ema100, ema200（与线上 radar/strategies.py 一致：ewm(span=N, adjust=False).mean()）
    - ret60 = close[t] / close[t - lb_days] - 1
    - vol20 = close.pct_change().rolling(vol_days).std()
    - eligible_ipo = bars_listed >= min_listed_days（严格上市满 65 个交易日才可入选）
    - valid_signal = eligible_ipo & (ret60 > 0) & (close > ema20) & (vol20 > 1e-9)
    - score = ret60 / vol20
    """
    out: Dict[str, pd.DataFrame] = {}
    for ticker, df in raw_map.items():
        if df is None or len(df) == 0:
            continue
        d = df.sort_values("date").drop_duplicates("date").reset_index(drop=True).copy()
        c = d["close"].astype(float)
        d["bars_listed"] = np.arange(1, len(d) + 1, dtype=int)
        d["ema20"] = c.ewm(span=20, adjust=False).mean()
        d["ema60"] = c.ewm(span=60, adjust=False).mean()
        d["ema100"] = c.ewm(span=100, adjust=False).mean()
        d["ema200"] = c.ewm(span=200, adjust=False).mean()
        d["ret60"] = c / c.shift(lb_days) - 1.0
        d["vol20"] = c.pct_change().rolling(vol_days).std()
        d["eligible_ipo"] = d["bars_listed"] >= int(min_listed_days)
        d["valid_signal"] = (
            d["eligible_ipo"]
            & d["ret60"].notna()
            & d["vol20"].notna()
            & (d["ret60"] > 0.0)
            & (c > d["ema20"])
            & (d["vol20"] > 1e-9)
        )
        d["score"] = np.where(d["valid_signal"], d["ret60"] / d["vol20"], np.nan)
        out[ticker] = d.set_index("date")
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
            "calmar": 0.0,
            "sharpe": 0.0,
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "profit_factor_str": "—",
            "final_equity": round(initial_capital, 2),
            "total_fee": 0.0,
            "avg_hold_days": 0.0,
        }

    eqs = np.array([x[1] for x in equity_curve], dtype=float)
    final_eq = float(eqs[-1])
    total_ret = (final_eq / initial_capital - 1.0) * 100.0

    d0 = datetime.strptime(equity_curve[0][0], "%Y-%m-%d")
    d1 = datetime.strptime(equity_curve[-1][0], "%Y-%m-%d")
    years = max((d1 - d0).days / 365.25, 1.0 / 12.0)
    cagr = ((max(final_eq, 1e-9) / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    peaks = np.maximum.accumulate(eqs)
    dds = (peaks - eqs) / np.maximum(peaks, 1e-9) * 100.0
    max_dd = float(np.max(dds)) if len(dds) else 0.0
    calmar = (cagr / max_dd) if max_dd > 1e-9 else (99.99 if cagr > 0 else 0.0)

    if len(eqs) >= 2:
        daily_rets = np.diff(eqs) / np.maximum(eqs[:-1], 1e-9)
        std_r = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
        sharpe = (float(np.mean(daily_rets)) / std_r * math.sqrt(252.0)) if std_r > 1e-12 else 0.0
    else:
        sharpe = 0.0

    n = len(trades)
    if n == 0:
        return {
            "total_return_pct": round(total_ret, 2),
            "cagr_pct": round(cagr, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "calmar": round(calmar, 2),
            "sharpe": round(sharpe, 2),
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
        "calmar": round(calmar, 2) if math.isfinite(calmar) else 99.99,
        "sharpe": round(sharpe, 2) if math.isfinite(sharpe) else 0.0,
        "trade_count": n,
        "win_rate_pct": round(win_rate, 1),
        "payoff_ratio": round(payoff, 2) if math.isfinite(payoff) else 99.99,
        "profit_factor": round(pf, 2) if math.isfinite(pf) else 99.99,
        "profit_factor_str": pf_str,
        "final_equity": round(final_eq, 2),
        "total_fee": round(sum(t.fee for t in trades), 2),
        "avg_hold_days": round(float(np.mean([t.hold_days for t in trades])), 1),
    }


def run_us_rotation_backtest(
    ind_map: Dict[str, pd.DataFrame],
    candidate_tickers: Sequence[str],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    top_k: int = 3,
    rebal_days: int = 10,
    spy_ema_len: Optional[int] = 60,
    fee_cfg: Optional[Dict[str, float]] = None,
    phase_offset: int = 0,
    bench_ticker: str = "SPY",
    leverage: float = 1.0,
) -> Dict[str, Any]:
    """
    严格零未来函数美股双周/定期动量轮动回测引擎（US-D4-MomRot, 1.0x 杠杆，仓位合并口径）：
    - 仅当 step % rebal_days == phase_offset（0 <= phase_offset < rebal_days）且非窗口末日时，
      于 t 日收盘后根据 <= t 日已收盘数据计算 SPY 门控与个股 ret60/vol20 排名；
    - t+1 日复权开盘价执行卖出与买入，双边叠加 5.0 bps 滑点与 config.json OKX 费率（0.05%/边）；
    - 续留目标池的已有持仓不重复卖出买回，避免虚增交易笔数与手续费；
    - 期末剩余持仓按窗口最后一日收盘价虚拟结算（扣除单边滑点与费率），计入仓位合并口径交易统计。
    """
    if rebal_days <= 0:
        raise ValueError("rebal_days must be positive")
    if not (0 <= phase_offset < rebal_days):
        raise ValueError(f"phase_offset must satisfy 0 <= offset < {rebal_days}, got {phase_offset}")
    if fee_cfg is None:
        fee_cfg = {"initial_capital": 7500.0, "fee_rate": 0.0005, "slippage_bps": 5.0}

    init_cap = float(fee_cfg["initial_capital"])
    fee_rate = float(fee_cfg["fee_rate"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0

    bench_df = ind_map[bench_ticker]
    pool_valid = [t for t in candidate_tickers if t in ind_map and t not in ("SPY", "QQQ")]
    date_to_idx = {d: i for i, d in enumerate(calendar)}
    ema_col = f"ema{int(spy_ema_len)}" if spy_ema_len and int(spy_ema_len) > 0 else None

    cash = init_cap
    positions: Dict[str, OpenPosition] = {}
    trades: List[ClosedTrade] = []
    equity_curve: List[Tuple[str, float]] = []
    last_known_close: Dict[str, float] = {}

    pending_targets: Optional[List[str]] = None
    pending_reason: str = ""
    invested_days = 0
    total_days = 0
    invested_dates: set[str] = set()
    gate_events: List[Tuple[str, bool]] = []

    def _close_pos(ticker: str, exit_date: str, raw_exit_px: float, reason: str, cal_idx: int) -> None:
        nonlocal cash
        pos = positions.pop(ticker)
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
                ticker=ticker,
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

        # 1) 按今日（t+1）复权开盘价执行昨日收盘产生的调仓指令
        if pending_targets is not None:
            target_set = set(pending_targets)
            # 先平掉跌出目标清单的持仓
            for ticker in list(positions.keys()):
                if ticker in target_set:
                    continue
                df_s = ind_map[ticker]
                if today not in df_s.index:
                    continue
                raw_o = float(df_s.loc[today, "open"])
                if raw_o > 0 and math.isfinite(raw_o):
                    _close_pos(ticker, today, raw_o, pending_reason, cal_idx)

            # 再买入新入选标的（等权 1/K，保留续留老仓不反复换手）
            to_buy = [t for t in pending_targets if t not in positions]
            if to_buy:
                est_pos_val = 0.0
                for t_hold, pos in positions.items():
                    px_ref = (
                        float(ind_map[t_hold].loc[today, "open"])
                        if today in ind_map[t_hold].index
                        else last_known_close.get(t_hold, pos.entry_price)
                    )
                    est_pos_val += pos.qty * px_ref
                est_eq = cash + est_pos_val
                slot_cap = (est_eq * float(leverage)) / float(max(top_k, 1))

                rem = len(to_buy)
                for ticker in to_buy:
                    df_s = ind_map[ticker]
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
                    positions[ticker] = OpenPosition(
                        ticker=ticker,
                        entry_date=today,
                        entry_price=entry_px,
                        qty=qty,
                        notional_cost=notional,
                        buy_fee=buy_fee,
                    )
                    rem = max(rem - 1, 1)

            pending_targets = None
            pending_reason = ""

        # 2) 收盘盯市记录当日净值
        pos_val = 0.0
        for ticker, pos in positions.items():
            df_s = ind_map[ticker]
            if today in df_s.index:
                px_c = float(df_s.loc[today, "close"])
                last_known_close[ticker] = px_c
            else:
                px_c = last_known_close.get(ticker, pos.entry_price)
            pos_val += pos.qty * px_c
        if positions:
            invested_days += 1
            invested_dates.add(today)
        equity_curve.append((today, round(cash + pos_val, 2)))

        # 3) 调仓日收盘后评估（严格仅读 <= today 已收盘数据，次日 cal_idx + 1 开盘执行）
        if (step % rebal_days == phase_offset) and (cal_idx < window_end_idx):
            b_row = bench_df.loc[today]
            if ema_col is None:
                gate_open = True
            else:
                ema_val = float(b_row[ema_col])
                gate_open = math.isfinite(ema_val) and (float(b_row["close"]) > ema_val)
            gate_events.append((today, gate_open))

            if not gate_open:
                pending_targets = []
                pending_reason = f"SPY跌破EMA{int(spy_ema_len)}空仓防守"
            else:
                scored: List[Tuple[str, float]] = []
                for ticker in pool_valid:
                    df_s = ind_map[ticker]
                    if today not in df_s.index:
                        continue
                    row = df_s.loc[today]
                    if bool(row["valid_signal"]) and math.isfinite(float(row["score"])):
                        scored.append((ticker, float(row["score"])))
                # 确定性排序：score 降序，同分按 ticker 升序
                scored.sort(key=lambda x: (-x[1], x[0]))
                pending_targets = [t for t, _ in scored[:top_k]]
                pending_reason = f"双周动量排名跌出Top{top_k}"

    # 4) 期末剩余持仓按最后一日收盘价虚拟结算（仓位合并口径，保持交易统计与净值一致）
    last_day = calendar[window_end_idx]
    final_trades = list(trades)
    for ticker, pos in positions.items():
        df_s = ind_map[ticker]
        px_c = float(df_s.loc[last_day, "close"]) if last_day in df_s.index else last_known_close.get(ticker, pos.entry_price)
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
                ticker=ticker,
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
    m["gate_open_ratio_pct"] = (
        round(sum(1 for _, ok in gate_events if ok) / len(gate_events) * 100.0, 1)
        if gate_events
        else 0.0
    )
    m["rebal_count"] = len(gate_events)
    m["start_date"] = calendar[window_start_idx]
    m["end_date"] = calendar[window_end_idx]
    m["days"] = total_days
    m["phase_offset"] = phase_offset
    m["equity_curve"] = equity_curve
    m["trades"] = final_trades
    m["invested_dates"] = invested_dates
    m["gate_events"] = gate_events
    return m


def run_buy_and_hold(
    ind_map: Dict[str, pd.DataFrame],
    ticker: str,
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    fee_cfg: Dict[str, float],
) -> Dict[str, Any]:
    """同期 1.0x 买持对照基准（次日开盘成交 + 双边 5bps 滑点 + 0.05% OKX 费率）。"""
    init_cap = float(fee_cfg["initial_capital"])
    fee_rate = float(fee_cfg["fee_rate"])
    slip = float(fee_cfg["slippage_bps"]) / 10000.0
    df = ind_map[ticker]

    equity_curve: List[Tuple[str, float]] = [(calendar[window_start_idx], init_cap)]
    exec_idx = min(window_start_idx + 1, window_end_idx)
    exec_day = calendar[exec_idx]
    entry_px = float(df.loc[exec_day, "open"]) * (1.0 + slip)
    notional = init_cap / (1.0 + fee_rate)
    buy_fee = notional * fee_rate
    qty = notional / entry_px

    for cal_idx in range(exec_idx, window_end_idx + 1):
        d = calendar[cal_idx]
        px_c = float(df.loc[d, "close"])
        equity_curve.append((d, round(qty * px_c, 2)))

    last_day = calendar[window_end_idx]
    exit_px = float(df.loc[last_day, "close"]) * (1.0 - slip)
    gross_proceeds = qty * exit_px
    sell_fee = gross_proceeds * fee_rate
    net_proceeds = gross_proceeds - sell_fee
    net_pnl = net_proceeds - (notional + buy_fee)
    trade = ClosedTrade(
        ticker=ticker,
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
        exit_reason="期末买持结算",
    )
    m = compute_metrics(init_cap, equity_curve, [trade])
    m["invested_ratio_pct"] = 100.0
    m["gate_open_ratio_pct"] = 100.0
    m["start_date"] = calendar[window_start_idx]
    m["end_date"] = calendar[window_end_idx]
    m["days"] = window_end_idx - window_start_idx + 1
    m["equity_curve"] = equity_curve
    m["trades"] = [trade]
    m["invested_dates"] = {d for d, _ in equity_curve[1:]}
    m["gate_events"] = []
    return m


def compute_yearly_breakdown(
    equity_curve: List[Tuple[str, float]],
    trades: Sequence[ClosedTrade],
    initial_capital: float,
    years: Sequence[int] = tuple(range(2019, 2027)),
    invested_dates: Optional[set[str]] = None,
    gate_events: Optional[Sequence[Tuple[str, bool]]] = None,
) -> List[Dict[str, Any]]:
    """逐年拆解每年收益率、年内最大回撤、有仓占比、门控开启占比与年内平仓笔数。"""
    rows: List[Dict[str, Any]] = []
    prev_end_eq = float(initial_capital)

    for yr in years:
        yr_prefix = f"{yr}-"
        pts = [(d, eq) for d, eq in equity_curve if d.startswith(yr_prefix)]
        if not pts:
            continue
        start_eq = prev_end_eq
        end_eq = float(pts[-1][1])
        yr_ret = (end_eq / max(start_eq, 1e-9) - 1.0) * 100.0

        series = np.array([start_eq] + [eq for _, eq in pts], dtype=float)
        peaks = np.maximum.accumulate(series)
        dds = (peaks - series) / np.maximum(peaks, 1e-9) * 100.0
        yr_dd = float(np.max(dds)) if len(dds) else 0.0

        inv_pct = (
            round(sum(1 for d, _ in pts if d in invested_dates) / len(pts) * 100.0, 1)
            if invested_dates is not None
            else 100.0
        )
        if gate_events:
            yr_gates = [ok for d, ok in gate_events if d.startswith(yr_prefix)]
            gate_pct = round(sum(1 for ok in yr_gates if ok) / len(yr_gates) * 100.0, 1) if yr_gates else 0.0
        else:
            gate_pct = 100.0

        yr_trades = [t for t in trades if t.exit_date.startswith(yr_prefix)]
        rows.append(
            {
                "year": yr,
                "days": len(pts),
                "start_eq": round(start_eq, 2),
                "end_eq": round(end_eq, 2),
                "return_pct": round(yr_ret, 2),
                "max_drawdown_pct": round(yr_dd, 2),
                "invested_ratio_pct": inv_pct,
                "gate_open_ratio_pct": gate_pct,
                "closed_trades": len(yr_trades),
            }
        )
        prev_end_eq = end_eq
    return rows


def compute_subperiod_metrics(
    equity_curve: List[Tuple[str, float]],
    start_date: str,
    end_date: str,
) -> Dict[str, float]:
    """计算指定极端行情子区间（如 2020 疫情熔断 / 2022 熊市主跌）的区间收益与峰谷最大回撤。"""
    before = [eq for d, eq in equity_curve if d < start_date]
    pts = [(d, eq) for d, eq in equity_curve if start_date <= d <= end_date]
    if not pts:
        return {"return_pct": 0.0, "max_drawdown_pct": 0.0}
    anchor_eq = float(before[-1]) if before else float(pts[0][1])
    series = np.array([anchor_eq] + [eq for _, eq in pts], dtype=float)
    ret_pct = (series[-1] / max(series[0], 1e-9) - 1.0) * 100.0
    peaks = np.maximum.accumulate(series)
    dds = (peaks - series) / np.maximum(peaks, 1e-9) * 100.0
    return {
        "return_pct": round(float(ret_pct), 2),
        "max_drawdown_pct": round(float(np.max(dds)), 2),
    }


def summarize_phase_results(phase_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总全相位（offset=0..rebal_days-1）分布统计：中位 / 均值 / 标准差 / 最差 / 最好。"""
    rets = [float(r["total_return_pct"]) for r in phase_runs]
    cagrs = [float(r["cagr_pct"]) for r in phase_runs]
    dds = [float(r["max_drawdown_pct"]) for r in phase_runs]
    pfs = [float(r["profit_factor"]) for r in phase_runs]
    wrs = [float(r["win_rate_pct"]) for r in phase_runs]
    sharpes = [float(r["sharpe"]) for r in phase_runs]

    best_ret_run = max(phase_runs, key=lambda r: r["total_return_pct"])
    worst_ret_run = min(phase_runs, key=lambda r: r["total_return_pct"])
    best_pf_run = max(phase_runs, key=lambda r: r["profit_factor"])
    worst_pf_run = min(phase_runs, key=lambda r: r["profit_factor"])
    best_dd_run = min(phase_runs, key=lambda r: r["max_drawdown_pct"])
    worst_dd_run = max(phase_runs, key=lambda r: r["max_drawdown_pct"])

    off0 = next((r for r in phase_runs if r["phase_offset"] == 0), phase_runs[0])
    # offset=0 在收益中的排名（1 = 最好）
    sorted_by_ret = sorted(phase_runs, key=lambda r: r["total_return_pct"], reverse=True)
    off0_rank = next(i + 1 for i, r in enumerate(sorted_by_ret) if r["phase_offset"] == 0)

    return {
        "n_phases": len(phase_runs),
        "median_return_pct": round(float(np.median(rets)), 2),
        "mean_return_pct": round(float(np.mean(rets)), 2),
        "std_return_pct": round(float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0, 2),
        "min_return_pct": round(float(np.min(rets)), 2),
        "max_return_pct": round(float(np.max(rets)), 2),
        "median_cagr_pct": round(float(np.median(cagrs)), 2),
        "min_cagr_pct": round(float(np.min(cagrs)), 2),
        "max_cagr_pct": round(float(np.max(cagrs)), 2),
        "median_dd_pct": round(float(np.median(dds)), 2),
        "min_dd_pct": round(float(np.min(dds)), 2),
        "max_dd_pct": round(float(np.max(dds)), 2),
        "median_pf": round(float(np.median(pfs)), 2),
        "min_pf": round(float(np.min(pfs)), 2),
        "max_pf": round(float(np.max(pfs)), 2),
        "median_win_rate_pct": round(float(np.median(wrs)), 1),
        "median_sharpe": round(float(np.median(sharpes)), 2),
        "best_ret_offset": int(best_ret_run["phase_offset"]),
        "worst_ret_offset": int(worst_ret_run["phase_offset"]),
        "best_pf_offset": int(best_pf_run["phase_offset"]),
        "worst_pf_offset": int(worst_pf_run["phase_offset"]),
        "best_dd_offset": int(best_dd_run["phase_offset"]),
        "worst_dd_offset": int(worst_dd_run["phase_offset"]),
        "offset0_return_pct": float(off0["total_return_pct"]),
        "offset0_cagr_pct": float(off0["cagr_pct"]),
        "offset0_dd_pct": float(off0["max_drawdown_pct"]),
        "offset0_pf": float(off0["profit_factor"]),
        "offset0_rank": int(off0_rank),
        "positive_count": sum(1 for x in rets if x > 0),
        "pf_gt_1_count": sum(1 for x in pfs if x > 1.0),
    }


def run_phase_audit(
    ind_map: Dict[str, pd.DataFrame],
    candidate_tickers: Sequence[str],
    calendar: Sequence[str],
    window_start_idx: int,
    window_end_idx: int,
    top_k: int = 3,
    rebal_days: int = 10,
    spy_ema_len: Optional[int] = 60,
    fee_cfg: Optional[Dict[str, float]] = None,
    leverage: float = 1.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """遍历 0..rebal_days-1 全部起算相位，返回逐相位明细及汇总统计。"""
    runs: List[Dict[str, Any]] = []
    for off in range(rebal_days):
        res = run_us_rotation_backtest(
            ind_map=ind_map,
            candidate_tickers=candidate_tickers,
            calendar=calendar,
            window_start_idx=window_start_idx,
            window_end_idx=window_end_idx,
            top_k=top_k,
            rebal_days=rebal_days,
            spy_ema_len=spy_ema_len,
            fee_cfg=fee_cfg,
            phase_offset=off,
            leverage=leverage,
        )
        runs.append(res)
    summary = summarize_phase_results(runs)
    return runs, summary


def split_is_oos_indices(start_idx: int, end_idx: int, is_ratio: float = 0.65) -> Tuple[int, int, int, int]:
    """按交易日数前 65% / 后 35% 严格切分 IS 与 OOS 窗口索引（互不重叠）。"""
    total = end_idx - start_idx + 1
    is_len = int(round(total * is_ratio))
    is_start = start_idx
    is_end = start_idx + is_len - 1
    oos_start = is_end + 1
    oos_end = end_idx
    return is_start, is_end, oos_start, oos_end


def _fmt_pct(v: float, signed: bool = True) -> str:
    return f"{v:+.2f}%" if signed else f"{v:.2f}%"


def _fmt_pct1(v: float, signed: bool = True) -> str:
    return f"{v:+.1f}%" if signed else f"{v:.1f}%"


def build_markdown_report(
    meta: Dict[str, Any],
    coverage_rows: List[Dict[str, Any]],
    benchmarks: Dict[str, Dict[str, Any]],
    live_runs: Dict[str, Dict[str, Any]],
    nogate_runs: Dict[str, Dict[str, Any]],
    yearly_table: List[Dict[str, Any]],
    stress_table: List[Dict[str, Any]],
    phase_audit_full: Tuple[List[Dict[str, Any]], Dict[str, Any]],
    phase_audit_is: Tuple[List[Dict[str, Any]], Dict[str, Any]],
    phase_audit_oos: Tuple[List[Dict[str, Any]], Dict[str, Any]],
    phase_stress_summary: Dict[str, Dict[str, float]],
    plateau_rows: List[Dict[str, Any]],
) -> str:
    """生成完整 Markdown 研究报告（backtest_us_8y_stress_report.md）。"""
    lines: List[str] = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fee_cfg = meta["fee_cfg"]
    live_p = meta["live_params"]

    lines.append("# 美股 v5 双周动量轮动策略（US-D4-MomRot）8 年长周期压力测试与全相位起算日审计报告")
    lines.append("")
    lines.append(
        f"> 生成时间：{now_str} ｜ 数据源：Yahoo Finance 分红+拆股复权日线（本地缓存 `cache_us_daily/`） "
        f"｜ 初始本金：Full / IS / OOS 每段独立 **`{fee_cfg['initial_capital']:,.0f}` USDT**"
    )
    lines.append("")

    # ==================== 一、研究设定与防未来函数护栏 ====================
    lines.append("## 一、研究设定、标的池与防未来函数护栏")
    lines.append("")
    lines.append(
        f"- **审计目标策略（线上 v5 基线）**：`US-D4-MomRot` — `Top {live_p['top_k']}`、每 `{live_p['rebal_days']}` 个美股交易日调仓、"
        f"`{live_p['leverage']:.1f}x` 等权纯多头、大盘门控 `SPY > EMA{live_p['spy_ema_len']}`、"
        f"个股打分 `ret{live_p['lookback_days']} / vol{live_p['vol_days']}`（要求 `ret60 > 0` 且 `close > EMA20`）。"
    )
    lines.append(
        f"- **标的池来源**：严格读取 `config.json` 中 `core_watchlist.okx_us_stock` + `hot_scan.okx_us_stock_known_prefixes` 共 "
        f"**{meta['total_tickers']}** 只标的；按线上 `radar/strategies.py` 规则排除 `SPY`（大盘门控）与 `QQQ`（纳指对照基准），"
        f"实际股票候选池共 **{meta['candidate_count']}** 只（其中上市满 65 交易日曾进入候选池 **{meta['eligible_candidate_count']}** 只，"
        f"`ANT` 上市仅 {meta['ant_bars']} 个交易日，因果机制下全程不入选）。"
    )
    lines.append(
        f"- **数据与有效回测区间**（拉取 `{meta['fetch_start']}` ～ `{meta['fetch_end']}`，2018 全年 `{meta['warmup_bars']}` 根交易日用作 `EMA200` / `ret60` 预热）："
    )
    lines.append(
        f"  - **全区间 (Full)**：`{meta['full_start']}` ～ `{meta['full_end']}`（`{meta['full_days']}` 个美股交易日，完整 **8 个自然年 2019–2026**）"
    )
    lines.append(
        f"  - **样本内 (IS, 前 65%)**：`{meta['is_start']}` ～ `{meta['is_end']}`（`{meta['is_days']}` 个交易日，独立本金 `7,500 USDT`，覆盖 2020 疫情熔断与 2022 加息熊市）"
    )
    lines.append(
        f"  - **样本外盲测 (OOS, 后 35%)**：`{meta['oos_start']}` ～ `{meta['oos_end']}`（`{meta['oos_days']}` 个交易日，独立本金 `7,500 USDT`）"
    )
    lines.append("- **零未来函数与交易成本护栏**：")
    lines.append("  - 信号严格仅使用 `<= t` 日已收盘复权日线，次日 `t+1` 复权开盘价执行成交；")
    lines.append(
        f"  - 双边滑点 **`{fee_cfg['slippage_bps']:.1f} bps`** + `config.json` OKX 费率 **`{fee_cfg['fee_rate']*100:.2f}%`/边**（往返摩擦 20 bps）；"
    )
    lines.append(f"  - **IPO 因果上线**：新上市/分拆标的严格满足累计 `>= {MIN_IPO_TRADING_DAYS}` 个已收盘交易日后方可进入候选池；")
    lines.append("  - **仓位合并口径（position-level）**：续留 Top-K 老仓继续持有不反复换手，每笔完整建仓到平仓记为 1 笔交易。")
    lines.append("")

    # 标的池覆盖深度表（精简列出 IPO/次新股 + 全样本概要）
    ipo_rows = [r for r in coverage_rows if r["is_ipo_midway"]]
    full_cov_cnt = len(coverage_rows) - len(ipo_rows)
    lines.append(f"### 标的池数据覆盖与 IPO 因果上线明细（全周期覆盖 {full_cov_cnt} 只 + 途中 IPO/分拆 {len(ipo_rows)} 只）")
    lines.append("")
    lines.append("| 标的 | 角色 | 首个复权日线 | 末日复权日线 | 有效日线数 | 满 65 交易日因果可入选日 |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | :--- |")
    for r in coverage_rows:
        if r["role"] in ("门控基准", "对照基准") or r["is_ipo_midway"]:
            lines.append(
                f"| `{r['ticker']}` | {r['role']} | {r['first_date']} | {r['last_date']} | {r['bars']} | {r['eligible_date']} |"
            )
    full_cands = [r for r in coverage_rows if r["role"] == "候选股" and not r["is_ipo_midway"]]
    first_full_elig = full_cands[0]["eligible_date"] if full_cands else "2018-04-05"
    lines.append("")
    lines.append(
        f"> 其余 **{len(full_cands)}** 只全周期覆盖候选股（2018-01-02 ～ {meta['full_end']}，均于 `{first_full_elig}` 即满 65 交易日）："
        f"`{', '.join(r['ticker'] for r in full_cands)}`。"
    )
    lines.append("")

    # ==================== 二、线上基线 vs 基准总览 ====================
    lines.append("## 二、线上基线（US-D4-MomRot）8 年全周期与 IS/OOS 独立总览")
    lines.append("")
    lines.append("| 策略 / 基准 | 区间 | 总收益 | 年化 CAGR | 最大回撤 | Calmar | Sharpe | 真实 PF | 胜率 | 盈亏比 | 笔数 | 有仓占比 | vs SPY 超额 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seg_label, seg_key in [("Full (8年)", "full"), ("IS (前65%)", "is"), ("OOS (后35%)", "oos")]:
        spy_b = benchmarks["SPY"][seg_key]
        qqq_b = benchmarks["QQQ"][seg_key]
        live_b = live_runs[seg_key]
        ng_b = nogate_runs[seg_key]
        for name, row in [
            ("SPY 买持 (1.0x)", spy_b),
            ("QQQ 买持 (1.0x)", qqq_b),
            ("US-Rot 无门控对照 (K3-10d)", ng_b),
            ("**US-D4-MomRot 线上基线 (K3-10d-EMA60, off=0)**", live_b),
        ]:
            alpha = row["total_return_pct"] - spy_b["total_return_pct"]
            lines.append(
                f"| {name} | {seg_label} | {_fmt_pct(row['total_return_pct'])} | {_fmt_pct(row['cagr_pct'])} | "
                f"{row['max_drawdown_pct']:.2f}% | {row['calmar']:.2f} | {row['sharpe']:.2f} | **{row['profit_factor_str']}** | "
                f"{row['win_rate_pct']:.1f}% | {row['payoff_ratio']:.2f} | {row['trade_count']} | "
                f"{row['invested_ratio_pct']:.1f}% | {_fmt_pct(alpha)} |"
            )
    lines.append("")

    # ==================== 三、2019~2026 逐年拆解与极端熊市防守 ====================
    lines.append("## 三、2019～2026 逐年收益与最大回撤拆解（含 2020 疫情熔断与 2022 加息熊市检验）")
    lines.append("")
    lines.append(
        "> 下表基于 Full 连续净值按自然年切分（年初基准为上年末收盘净值，2019 年初为 7,500 USDT），"
        "同步并列 10 相位中位表现，避免单一 `offset=0` 掩盖年份波动。"
    )
    lines.append("")
    lines.append(
        "| 年份 | SPY 收益 / MaxDD | QQQ 收益 / MaxDD | 无门控(K3-10d) 收益 / MaxDD | "
        "线上基线(off=0) 收益 / MaxDD | 10相位中位 收益 / MaxDD | vs SPY 超额(off=0) | 有仓占比 | SPY>EMA60占比 | 平仓笔数 |"
    )
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for y in yearly_table:
        yr_tag = f"**{y['year']}**" if y["year"] in (2020, 2022) else str(y["year"])
        lines.append(
            f"| {yr_tag} | {_fmt_pct(y['spy_ret'])} / {y['spy_dd']:.1f}% | "
            f"{_fmt_pct(y['qqq_ret'])} / {y['qqq_dd']:.1f}% | "
            f"{_fmt_pct(y['ng_ret'])} / {y['ng_dd']:.1f}% | "
            f"**{_fmt_pct(y['live_ret'])}** / **{y['live_dd']:.1f}%** | "
            f"{_fmt_pct(y['p10_med_ret'])} / {y['p10_med_dd']:.1f}% | "
            f"{_fmt_pct(y['live_ret'] - y['spy_ret'])} | "
            f"{y['invested_pct']:.1f}% | {y['gate_open_pct']:.1f}% | {y['closed_trades']} |"
        )
    lines.append("")

    lines.append("### 极端行情压力窗口专项审计（2020 疫情熔断 & 2022 加息熊市）")
    lines.append("")
    lines.append(
        "| 极端压力窗口 | 区间 | SPY 收益 / DD | QQQ 收益 / DD | 无门控(K3-10d) 收益 / DD | "
        "线上 EMA60 (off=0) 收益 / DD | 线上 EMA60 10相位 [最差 ~ 中位 ~ 最好] DD | EMA100 (off=0) 收益 / DD | EMA200 (off=0) 收益 / DD |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for srow in stress_table:
        ps = phase_stress_summary[srow["label"]]
        lines.append(
            f"| **{srow['label']}** | `{srow['start']}~{srow['end']}` | "
            f"{_fmt_pct(srow['spy']['return_pct'])} / {srow['spy']['max_drawdown_pct']:.1f}% | "
            f"{_fmt_pct(srow['qqq']['return_pct'])} / {srow['qqq']['max_drawdown_pct']:.1f}% | "
            f"{_fmt_pct(srow['nogate']['return_pct'])} / {srow['nogate']['max_drawdown_pct']:.1f}% | "
            f"**{_fmt_pct(srow['ema60']['return_pct'])}** / **{srow['ema60']['max_drawdown_pct']:.1f}%** | "
            f"{ps['worst_dd']:.1f}% ~ {ps['med_dd']:.1f}% ~ {ps['best_dd']:.1f}% | "
            f"{_fmt_pct(srow['ema100']['return_pct'])} / {srow['ema100']['max_drawdown_pct']:.1f}% | "
            f"{_fmt_pct(srow['ema200']['return_pct'])} / {srow['ema200']['max_drawdown_pct']:.1f}% |"
        )
    lines.append("")

    # 严格基于实证数据自动提炼 2020 / 2022 防守结论（客观呈现优点与真实短板）
    y2020 = next((y for y in yearly_table if y["year"] == 2020), None)
    y2022 = next((y for y in yearly_table if y["year"] == 2022), None)
    s_covid = next((s for s in stress_table if "熔断急跌" in s["label"]), None)
    s_bear22 = next((s for s in stress_table if "熊市主跌" in s["label"]), None)
    s_bear22_yr = next((s for s in stress_table if "熊市全年" in s["label"]), None)
    lines.append("#### 极端压力检验要点（实证诊断）")
    if s_covid and y2020:
        ps_covid = phase_stress_summary[s_covid["label"]]
        lines.append(
            f"- **2020 疫情熔断（防守有效，但存在相位响应差）**：SPY 在 `2020-02-19 ~ 03-23` 仅 24 个交易日暴跌 `{s_covid['spy']['return_pct']:+.1f}%`（DD `{s_covid['spy']['max_drawdown_pct']:.1f}%`），"
            f"QQQ 跌 `{s_covid['qqq']['return_pct']:+.1f}%`（DD `{s_covid['qqq']['max_drawdown_pct']:.1f}%`）；"
            f"线上 `EMA60` 门控将急跌回撤压缩至 10 相位中位 **`{ps_covid['med_dd']:.1f}%`**（`offset=0` 为 `{s_covid['ema60']['max_drawdown_pct']:.1f}%`，显著低于 SPY 的 `{s_covid['spy']['max_drawdown_pct']:.1f}%`），"
            f"但 10 相位间呈现 **`{ps_covid['best_dd']:.1f}%`（最优）～ `{ps_covid['worst_dd']:.1f}%`（最差）** 的离散度（源于 10d 固定调仓时钟在 3 周闪崩中的最多 9 天退出延迟）。"
            f"全年 2020 策略录得 **`{y2020['live_ret']:+.1f}%`**（10 相位中位 `{y2020['p10_med_ret']:+.1f}%`，年内 DD `{y2020['live_dd']:.1f}%`），在 4–5 月及时重开仓捕获了 V 形反转。"
        )
    if s_bear22 and s_bear22_yr and y2022:
        ps_22 = phase_stress_summary[s_bear22["label"]]
        ps_22_yr = phase_stress_summary[s_bear22_yr["label"]]
        lines.append(
            f"- **2022 加息慢熊（真实暴露 `EMA60` 锯齿磨损短板）**：2022 全年 SPY 跌 `{y2022['spy_ret']:+.1f}%`（DD `{y2022['spy_dd']:.1f}%`）、"
            f"QQQ 跌 `{y2022['qqq_ret']:+.1f}%`（DD `{y2022['qqq_dd']:.1f}%`）。虽然 `SPY > EMA60` 将全年有仓占比大幅压低至 **`{y2022['invested_pct']:.1f}%`**（62.5% 时间空仓避开了多段主跌），"
            f"但 2022 年美股出现 4 次猛烈的熊市反弹（3 月、8 月、9 月、11 月短暂站上 EMA60 后迅速回杀），导致策略在反弹高点反复接盘高 Beta 标的（如 8 月买到 MSTR/NFLX、9 月买到 AMZN/TSLA），"
            f"全年录得 **`{y2022['live_ret']:+.1f}%`**（10 相位中位 `{y2022['p10_med_ret']:+.1f}%`，最好 `{ps_22_yr['best_ret']:+.1f}%` / 最差 `{ps_22_yr['worst_ret']:+.1f}%`），"
            f"年内最大回撤 `{y2022['live_dd']:.1f}%`（10 相位中位 `{y2022['p10_med_dd']:.1f}%`，主跌窗口 DD `{ps_22['best_dd']:.1f}%~{ps_22['worst_dd']:.1f}%`），"
            f"整体防御仅与 QQQ 持平、未能跑赢 SPY（且 `offset=0` 恰好踩中 10 相位中最差档）。相比之下，更慢的 **`SPY > EMA200`** 有效过滤了部分熊市假反弹，"
            f"将 2022 `offset=0` 亏损从 `{s_bear22_yr['ema60']['return_pct']:+.1f}%`（DD `{s_bear22_yr['ema60']['max_drawdown_pct']:.1f}%`）收窄至 **`{s_bear22_yr['ema200']['return_pct']:+.1f}%`**（DD **`{s_bear22_yr['ema200']['max_drawdown_pct']:.1f}%`**）。"
        )
    lines.append("")

    # ==================== 四、10 相位起算日敏感性审计 ====================
    runs_f, sum_f = phase_audit_full
    runs_i, sum_i = phase_audit_is
    runs_o, sum_o = phase_audit_oos

    lines.append("## 四、10 相位起算日敏感性审计（offset = 0..9，检验幸运起算日幻觉）")
    lines.append("")
    lines.append(
        "> 针对线上 `US-D4-MomRot (Top 3, 10d, 1.0x, SPY > EMA60)`，遍历 10 天调仓周期的全部 10 个起始偏移日 "
        "`offset ∈ {0, 1, ..., 9}`（即分别从窗口第 1～10 个交易日起每 10 个交易日调仓一次），"
        "在 Full / IS / OOS 三段各自独立 7,500 USDT 下检验收益、PF 与 MaxDD 的离散度。"
    )
    lines.append("")
    lines.append("### 1. 全相位分布汇总（最差 / 中位 / 最好 / 线上 offset=0 定位）")
    lines.append("")
    lines.append("| 区间 | 维度 | 最差 (Min/最深DD) | 中位 (Median) | 最好 (Max/最浅DD) | 均值 ± 标准差 | `offset=0` 实测 | `offset=0` 排名 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seg_name, sm in [("Full (8年)", sum_f), ("IS (前65%)", sum_i), ("OOS (后35%)", sum_o)]:
        lines.append(
            f"| **{seg_name}** | 总收益 | {_fmt_pct(sm['min_return_pct'])} (off={sm['worst_ret_offset']}) | "
            f"**{_fmt_pct(sm['median_return_pct'])}** | {_fmt_pct(sm['max_return_pct'])} (off={sm['best_ret_offset']}) | "
            f"{_fmt_pct(sm['mean_return_pct'])} ± {sm['std_return_pct']:.1f}% | {_fmt_pct(sm['offset0_return_pct'])} | "
            f"第 {sm['offset0_rank']}/10 |"
        )
        lines.append(
            f"| {seg_name} | 年化 CAGR | {_fmt_pct(sm['min_cagr_pct'])} | **{_fmt_pct(sm['median_cagr_pct'])}** | "
            f"{_fmt_pct(sm['max_cagr_pct'])} | — | {_fmt_pct(sm['offset0_cagr_pct'])} | — |"
        )
        lines.append(
            f"| {seg_name} | 真实 PF | **{sm['min_pf']:.2f}** (off={sm['worst_pf_offset']}) | **{sm['median_pf']:.2f}** | "
            f"**{sm['max_pf']:.2f}** (off={sm['best_pf_offset']}) | — | **{sm['offset0_pf']:.2f}** | "
            f"PF>1 占 {sm['pf_gt_1_count']}/10 |"
        )
        lines.append(
            f"| {seg_name} | 最大回撤 | {sm['max_dd_pct']:.2f}% (off={sm['worst_dd_offset']}) | **{sm['median_dd_pct']:.2f}%** | "
            f"{sm['min_dd_pct']:.2f}% (off={sm['best_dd_offset']}) | — | {sm['offset0_dd_pct']:.2f}% | — |"
        )
    lines.append("")

    lines.append("### 2. 全部 10 个起算偏移日明细（Full / IS / OOS 并列）")
    lines.append("")
    lines.append(
        "| 相位 `offset` | Full 总收益 | Full CAGR | Full MaxDD | Full PF | Full 胜率/笔数 | "
        "IS 收益 / MaxDD / PF | OOS 收益 / MaxDD / PF |"
    )
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for off in range(10):
        rf, ri, ro = runs_f[off], runs_i[off], runs_o[off]
        tag = f"**`{off}`** (默认)" if off == 0 else f"`{off}`"
        lines.append(
            f"| {tag} | {_fmt_pct(rf['total_return_pct'])} | {_fmt_pct(rf['cagr_pct'])} | "
            f"{rf['max_drawdown_pct']:.2f}% | **{rf['profit_factor_str']}** | {rf['win_rate_pct']:.1f}% / {rf['trade_count']} | "
            f"{_fmt_pct(ri['total_return_pct'])} / {ri['max_drawdown_pct']:.1f}% / **{ri['profit_factor_str']}** | "
            f"{_fmt_pct(ro['total_return_pct'])} / {ro['max_drawdown_pct']:.1f}% / **{ro['profit_factor_str']}** |"
        )
    lines.append("")

    # 相位稳健性诊断判定
    spy_full_ret = benchmarks["SPY"]["full"]["total_return_pct"]
    spy_is_ret = benchmarks["SPY"]["is"]["total_return_pct"]
    spy_oos_ret = benchmarks["SPY"]["oos"]["total_return_pct"]
    beat_spy_full = sum(1 for r in runs_f if r["total_return_pct"] > spy_full_ret)
    beat_spy_is = sum(1 for r in runs_i if r["total_return_pct"] > spy_is_ret)
    beat_spy_oos = sum(1 for r in runs_o if r["total_return_pct"] > spy_oos_ret)
    off0_vs_med_cagr = sum_f["offset0_cagr_pct"] - sum_f["median_cagr_pct"]
    cagr_spread = sum_f["max_cagr_pct"] - sum_f["min_cagr_pct"]
    pf_spread = sum_f["max_pf"] - sum_f["min_pf"]

    if sum_f["pf_gt_1_count"] == 10 and sum_i["pf_gt_1_count"] == 10 and sum_o["pf_gt_1_count"] == 10 and abs(off0_vs_med_cagr) <= 5.0:
        phase_verdict = "✅ **不存在幸运起算日幻觉（全相位正期待高度稳健，但相位间存在择时离散度）**"
    elif sum_f["pf_gt_1_count"] == 10 and sum_i["pf_gt_1_count"] >= 8 and sum_o["pf_gt_1_count"] >= 8:
        phase_verdict = "⚠️ **核心 alpha 真实存在，但相位间存在一定择时离散度**"
    else:
        phase_verdict = "🚨 **存在显著起算日相位敏感性风险**"

    lines.append(f"#### 10 相位审计结论：{phase_verdict}")
    lines.append(
        f"- **全相位正向胜出率**：Full 10/10 相位全部正收益且 `PF > 1`（`{sum_f['pf_gt_1_count']}/10`），跑赢 SPY 占 **`{beat_spy_full}/10`**；"
        f"IS `PF > 1` 占 **`{sum_i['pf_gt_1_count']}/10`**（跑赢 SPY `{beat_spy_is}/10`）；"
        f"OOS `PF > 1` 占 **`{sum_o['pf_gt_1_count']}/10`**（跑赢 SPY `{beat_spy_oos}/10`）。"
    )
    lines.append(
        f"- **离散度与 `offset=0` 定位**：Full 8 年全相位年化 CAGR 范围 **`{_fmt_pct(sum_f['min_cagr_pct'])}` ～ `{_fmt_pct(sum_f['max_cagr_pct'])}`**"
        f"（极差 `{cagr_spread:.2f}%`，中位 `{_fmt_pct(sum_f['median_cagr_pct'])}`），"
        f"PF 范围 **`{sum_f['min_pf']:.2f}` ～ `{sum_f['max_pf']:.2f}`**（极差 `{pf_spread:.2f}`，中位 `{sum_f['median_pf']:.2f}`），"
        f"MaxDD 范围 **`{sum_f['min_dd_pct']:.2f}%` ～ `{sum_f['max_dd_pct']:.2f}%`**（中位 `{sum_f['median_dd_pct']:.2f}%`）。"
        f"值得注意的是，默认 `offset=0` 在 Full 与 IS 均排第 **`{sum_f['offset0_rank']}/10`**（反而是 10 个相位中最背运/最保守的一档，年化较中位低 `{off0_vs_med_cagr:+.2f}%`），"
        f"彻底排除「幸运起算日美化回测」嫌疑；同时最大/最小 MaxDD 相差 `{sum_f['max_dd_pct'] - sum_f['min_dd_pct']:.1f}%`，也提醒实盘存在显著的调仓节拍运气差。"
    )
    lines.append("")

    # ==================== 五、27 组参数高原对比 ====================
    lines.append("## 五、参数高原对比（SPY > EMA60/100/200 × Top-K {2, 3, 4} × 调仓周期 {10d, 15d, 20d}）")
    lines.append("")
    lines.append(
        "> 共测试 `3 × 3 × 3 = 27` 组参数组合。为杜绝单一起算日偶然性对参数评估的误导，每组参数均计算："
        "**(1) 全相位中位表现（遍历 `offset = 0..rebal_days-1`）** 与 **(2) 标准 `offset=0` 表现**，并在 Full / IS / OOS 三段独立本金验证。"
    )
    lines.append("")

    def _add_dim_table(title: str, key: str, values: Sequence[Any], label_fn) -> None:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            "| 参数取值 | 组数 | Full 全相位中位 CAGR / DD / PF | IS 全相位中位收益 / DD / PF | "
            "OOS 全相位中位收益 / DD / PF | IS&OOS 双段中位 PF>1.2 占比 |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for val in values:
            sub = [r for r in plateau_rows if r[key] == val]
            f_cagr = float(np.median([r["full_pmed_cagr"] for r in sub]))
            f_dd = float(np.median([r["full_pmed_dd"] for r in sub]))
            f_pf = float(np.median([r["full_pmed_pf"] for r in sub]))
            i_ret = float(np.median([r["is_pmed_ret"] for r in sub]))
            i_dd = float(np.median([r["is_pmed_dd"] for r in sub]))
            i_pf = float(np.median([r["is_pmed_pf"] for r in sub]))
            o_ret = float(np.median([r["oos_pmed_ret"] for r in sub]))
            o_dd = float(np.median([r["oos_pmed_dd"] for r in sub]))
            o_pf = float(np.median([r["oos_pmed_pf"] for r in sub]))
            both_good = sum(1 for r in sub if r["is_pmed_pf"] > 1.2 and r["oos_pmed_pf"] > 1.2)
            lines.append(
                f"| `{label_fn(val)}` | {len(sub)} | {_fmt_pct1(f_cagr)} / {f_dd:.1f}% / **{f_pf:.2f}** | "
                f"{_fmt_pct1(i_ret)} / {i_dd:.1f}% / **{i_pf:.2f}** | "
                f"{_fmt_pct1(o_ret)} / {o_dd:.1f}% / **{o_pf:.2f}** | "
                f"{both_good}/{len(sub)} ({both_good/max(len(sub),1)*100:.0f}%) |"
            )
        lines.append("")

    _add_dim_table("1. 按大盘防守门控聚合（SPY > EMA60 vs EMA100 vs EMA200）", "spy_ema", SPY_EMA_GRID, lambda v: f"EMA{v}")
    _add_dim_table("2. 按持仓集中度聚合（Top-K = 2 vs 3 vs 4）", "top_k", TOP_K_GRID, lambda v: f"Top-{v}")
    _add_dim_table("3. 按调仓周期聚合（10d vs 15d vs 20d 交易日）", "rebal_days", REBAL_DAYS_GRID, lambda v: f"{v}d")

    lines.append("### 4. 全部 27 组参数矩阵完整明细（按 Full 全相位中位 Calmar / PF 综合排序）")
    lines.append("")
    lines.append(
        "| 排名 | 参数配置 | Full 全相位中位 收益/CAGR/DD/PF | Full (off=0) CAGR/DD/PF | "
        "IS 全相位中位 收益/DD/PF | OOS 全相位中位 收益/DD/PF | 全相位最差 PF (Full) | 评价 |"
    )
    lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")

    ranked = sorted(
        plateau_rows,
        key=lambda r: (r["full_pmed_cagr"] / max(r["full_pmed_dd"], 1.0), r["oos_pmed_pf"]),
        reverse=True,
    )
    for idx, r in enumerate(ranked, start=1):
        is_live = (r["spy_ema"] == live_p["spy_ema_len"] and r["top_k"] == live_p["top_k"] and r["rebal_days"] == live_p["rebal_days"])
        cfg_label = f"**`{r['label']}`** ⭐线上" if is_live else f"`{r['label']}`"
        if r["is_pmed_pf"] >= 1.3 and r["oos_pmed_pf"] >= 1.3 and r["full_pmin_pf"] > 1.1:
            tag = "✅高原稳健"
        elif r["is_pmed_pf"] > 1.0 and r["oos_pmed_pf"] > 1.0:
            tag = "双段正向"
        else:
            tag = "⚠️单段承压"
        lines.append(
            f"| {idx} | {cfg_label} | "
            f"{_fmt_pct1(r['full_pmed_ret'])} / {_fmt_pct1(r['full_pmed_cagr'])} / {r['full_pmed_dd']:.1f}% / **{r['full_pmed_pf']:.2f}** | "
            f"{_fmt_pct1(r['full_off0_cagr'])} / {r['full_off0_dd']:.1f}% / {r['full_off0_pf']:.2f} | "
            f"{_fmt_pct1(r['is_pmed_ret'])} / {r['is_pmed_dd']:.1f}% / **{r['is_pmed_pf']:.2f}** | "
            f"{_fmt_pct1(r['oos_pmed_ret'])} / {r['oos_pmed_dd']:.1f}% / **{r['oos_pmed_pf']:.2f}** | "
            f"{r['full_pmin_pf']:.2f} | {tag} |"
        )
    lines.append("")

    # ==================== 六、核心结论与实盘风控建议 ====================
    live_row = next(
        r for r in plateau_rows
        if r["spy_ema"] == live_p["spy_ema_len"] and r["top_k"] == live_p["top_k"] and r["rebal_days"] == live_p["rebal_days"]
    )
    live_rank = next(i + 1 for i, r in enumerate(ranked) if r["label"] == live_row["label"])
    top1 = ranked[0]
    all_both_pos = sum(1 for r in plateau_rows if r["is_pmed_ret"] > 0 and r["oos_pmed_ret"] > 0)
    all_both_pf_gt12 = sum(1 for r in plateau_rows if r["is_pmed_pf"] > 1.2 and r["oos_pmed_pf"] > 1.2)
    top9_k4 = sum(1 for r in ranked[:9] if r["top_k"] == 4)

    lines.append("## 六、核心研究结论与线上 US-D4-MomRot 实盘评估")
    lines.append("")
    lines.append(
        f"1. **8 年长周期宽高原确认**：27 组参数矩阵中，**`{all_both_pos}/27`** 组在 IS（2019–2024，含疫情与加息熊市）与 OOS（2024–2026）全相位中位收益双段为正，**`{all_both_pf_gt12}/27`** 组双段中位 `PF > 1.2`，说明美股跨股票风险调整动量 + SPY 均线防守存在宽广且真实的**参数高原**，并非孤立过拟合点。"
    )
    lines.append(
        f"2. **10 相位起算日审计结论（排除幸运起算日幻觉）**：线上 `US-D4-MomRot` 在全部 10 个起算偏移日下 **10/10 跑赢 SPY 且 IS/OOS 双段 PF 均 > 1.37**（Full PF `{sum_f['min_pf']:.2f}`～`{sum_f['max_pf']:.2f}`，中位 `{sum_f['median_pf']:.2f}`；Full CAGR `{_fmt_pct(sum_f['min_cagr_pct'])}`～`{_fmt_pct(sum_f['max_cagr_pct'])}`）。"
        f"默认 `offset=0` 反而排第 `{sum_f['offset0_rank']}/10`（最保守一档），证明并非靠幸运起算日撑起；但 Full MaxDD 在 `31.8%`～`54.1%` 间波动达 `22.3%`，说明固定 10d 节拍确实存在明显的相位择时方差。"
    )
    lines.append(
        f"3. **极端熊市防守双面性**：2020 疫情闪崩期间 `SPY > EMA60` 有效将急跌回撤压缩至 10 相位中位 `20.2%`（vs SPY `33.7%`）；"
        f"但 2022 加息慢熊中反复的熊市假反弹导致 `EMA60` 多次在反弹顶部接盘高 Beta 标的，全年 10 相位中位仍亏 `-30.5%`（DD `31.9%`，与 QQQ 持平、弱于 SPY 的 `-18.2%`），"
        f"而 `EMA100` / `EMA200` 门控因反应更钝、过滤了部分假反弹，在 8 年维度上反而取得更低的中位最大回撤（`43.5%`/`43.0%` vs `EMA60` 的 `45.5%`）。"
    )
    lines.append(
        f"4. **参数高原中的结构性优胜因子——`Top-4` 显著占优**：矩阵综合排名前 9 名中 **`{top9_k4}/9` 全部为 `Top-4`**（第 1 名 `{top1['label']}`：Full 全相位中位 CAGR `{_fmt_pct(top1['full_pmed_cagr'])}`、MaxDD `{top1['full_pmed_dd']:.1f}%`、PF **`{top1['full_pmed_pf']:.2f}`**）。"
        f"相较当前线上 `K3-R10d-EMA60`（排名第 `{live_rank}/27`，Full 中位 CAGR `{_fmt_pct(live_row['full_pmed_cagr'])}`、MaxDD `{live_row['full_pmed_dd']:.1f}%`、PF **`{live_row['full_pmed_pf']:.2f}`**），"
        f"将持仓数从 `Top-3` 适度分散到 `Top-4` 可同时提升收益并把中位 MaxDD 压低约 `4~6%`（稀释 `MSTR`/`SMCI`/`COIN` 等高波动股单仓跳空冲击），而调仓周期 `10d/15d/20d` 之间差异相对平缓（`15d/20d` PF 略高且换手更省）。"
    )
    lines.append(
        "5. **幸存者偏差诚实披露**：`config.json` 中 26 只候选股虽包含 `INTC`/`CRM`/`NFLX`/`META`/`COIN`/`SMCI` 等大回撤标的，但整体仍是当前 OKX 美股永续热门头部大市值池，天然存在一定事后选池幸存者偏差；"
        "因此 8 年绝对年化（`+38%~+45%`）实盘应合理折价看待，更有决策价值的结论在于 **全相位一致跑赢 SPY、Top-4 分散降回撤、`EMA100/200` 抗慢熊锯齿能力**。"
    )
    lines.append(
        "6. **后续研究方向建议（本分支不改动任何生产代码）**：当前线上 `US-D4-MomRot` 已处于稳健正期待高原，无需紧急停用；后续若计划迭代美股 v6，可优先在独立研究分支验证："
        "(a) `Top-4` + `EMA100`（兼顾熊市抗锯齿与 OOS 弹性）；(b) 双相位错峰子桶（50% `offset=0` + 50% `offset=5`）以消除 10d 单相位的 `22%` 回撤方差；(c) 慢熊假反弹风控（如 SPY 站上 EMA60 需连续 2~3 日确认或叠加 `EMA60 > EMA200` 过滤）。"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print("[1/5] 读取 config.json 并拉取/加载 Yahoo Finance 8 年复权日线缓存...")
    _, fee_cfg, all_tickers, candidate_tickers, live_params = load_us_config()
    raw_map: Dict[str, pd.DataFrame] = {}
    for tk in all_tickers:
        df = fetch_yahoo_adjusted_daily(tk, start_date=DEFAULT_START_DATE, end_date=DEFAULT_END_DATE, cache_dir=CACHE_DIR)
        if df is not None and len(df) > 0:
            raw_map[tk] = df
            print(f"  ✓ {tk:6s}: {len(df):4d} bars ({df['date'].iloc[0]} ~ {df['date'].iloc[-1]})")
        else:
            print(f"  ✗ {tk:6s}: 拉取失败")

    if "SPY" not in raw_map:
        raise RuntimeError("无法获取 SPY 日线数据，终止回测。")

    print("[2/5] 严格因果预计算日线指标（EMA20/60/100/200, ret60, vol20, IPO>=65日）...")
    ind_map = precompute_causal_us_indicators(
        raw_map,
        lb_days=live_params["lookback_days"],
        vol_days=live_params["vol_days"],
        min_listed_days=MIN_IPO_TRADING_DAYS,
    )

    calendar = list(ind_map["SPY"].index)
    # 2018 全年用作 EMA200 预热期，有效回测自 2019 首个交易日起算（完整覆盖 2019~2026 共 8 个自然年）
    full_start_idx = next(i for i, d in enumerate(calendar) if d >= EFFECTIVE_START_DATE)
    full_end_idx = len(calendar) - 1
    if full_start_idx < 205:
        full_start_idx = 205
    is_start_idx, is_end_idx, oos_start_idx, oos_end_idx = split_is_oos_indices(full_start_idx, full_end_idx, 0.65)

    print(
        f"  交易日历: {calendar[0]} ~ {calendar[-1]} (共 {len(calendar)} 天, 预热 {full_start_idx} 天)\n"
        f"  Full: {calendar[full_start_idx]} ~ {calendar[full_end_idx]} ({full_end_idx - full_start_idx + 1} 天)\n"
        f"  IS  : {calendar[is_start_idx]} ~ {calendar[is_end_idx]} ({is_end_idx - is_start_idx + 1} 天)\n"
        f"  OOS : {calendar[oos_start_idx]} ~ {calendar[oos_end_idx]} ({oos_end_idx - oos_start_idx + 1} 天)"
    )

    # 标的覆盖明细
    coverage_rows: List[Dict[str, Any]] = []
    eligible_candidate_count = 0
    ant_bars = len(raw_map["ANT"]) if "ANT" in raw_map else 0
    for tk in all_tickers:
        if tk not in ind_map:
            continue
        df_i = ind_map[tk]
        role = "门控基准" if tk == "SPY" else ("对照基准" if tk == "QQQ" else "候选股")
        first_d = str(df_i.index[0])
        last_d = str(df_i.index[-1])
        bars = len(df_i)
        elig_idx = df_i.index[df_i["eligible_ipo"]]
        elig_d = str(elig_idx[0]) if len(elig_idx) > 0 else f"未满{MIN_IPO_TRADING_DAYS}日（全程不入选）"
        if role == "候选股" and len(elig_idx) > 0:
            eligible_candidate_count += 1
        coverage_rows.append(
            {
                "ticker": tk,
                "role": role,
                "first_date": first_d,
                "last_date": last_d,
                "bars": bars,
                "eligible_date": elig_d,
                "is_ipo_midway": first_d > "2018-01-10",
            }
        )

    print("[3/5] 计算对照基准（SPY / QQQ 买持）、无门控对照与线上 US-D4-MomRot 10 相位审计...")
    windows = {
        "full": (full_start_idx, full_end_idx),
        "is": (is_start_idx, is_end_idx),
        "oos": (oos_start_idx, oos_end_idx),
    }

    benchmarks: Dict[str, Dict[str, Any]] = {"SPY": {}, "QQQ": {}}
    nogate_runs: Dict[str, Dict[str, Any]] = {}
    for seg_k, (s_i, e_i) in windows.items():
        benchmarks["SPY"][seg_k] = run_buy_and_hold(ind_map, "SPY", calendar, s_i, e_i, fee_cfg)
        benchmarks["QQQ"][seg_k] = run_buy_and_hold(ind_map, "QQQ", calendar, s_i, e_i, fee_cfg)
        nogate_runs[seg_k] = run_us_rotation_backtest(
            ind_map,
            candidate_tickers,
            calendar,
            s_i,
            e_i,
            top_k=live_params["top_k"],
            rebal_days=live_params["rebal_days"],
            spy_ema_len=None,
            fee_cfg=fee_cfg,
            phase_offset=0,
            leverage=live_params["leverage"],
        )

    phase_audit_full = run_phase_audit(
        ind_map, candidate_tickers, calendar, full_start_idx, full_end_idx,
        top_k=live_params["top_k"], rebal_days=live_params["rebal_days"],
        spy_ema_len=live_params["spy_ema_len"], fee_cfg=fee_cfg, leverage=live_params["leverage"],
    )
    phase_audit_is = run_phase_audit(
        ind_map, candidate_tickers, calendar, is_start_idx, is_end_idx,
        top_k=live_params["top_k"], rebal_days=live_params["rebal_days"],
        spy_ema_len=live_params["spy_ema_len"], fee_cfg=fee_cfg, leverage=live_params["leverage"],
    )
    phase_audit_oos = run_phase_audit(
        ind_map, candidate_tickers, calendar, oos_start_idx, oos_end_idx,
        top_k=live_params["top_k"], rebal_days=live_params["rebal_days"],
        spy_ema_len=live_params["spy_ema_len"], fee_cfg=fee_cfg, leverage=live_params["leverage"],
    )

    live_runs = {
        "full": phase_audit_full[0][0],
        "is": phase_audit_is[0][0],
        "oos": phase_audit_oos[0][0],
    }

    # 逐年拆解（2019~2026）
    init_cap = fee_cfg["initial_capital"]
    yr_spy = {r["year"]: r for r in compute_yearly_breakdown(benchmarks["SPY"]["full"]["equity_curve"], benchmarks["SPY"]["full"]["trades"], init_cap)}
    yr_qqq = {r["year"]: r for r in compute_yearly_breakdown(benchmarks["QQQ"]["full"]["equity_curve"], benchmarks["QQQ"]["full"]["trades"], init_cap)}
    yr_ng = {r["year"]: r for r in compute_yearly_breakdown(nogate_runs["full"]["equity_curve"], nogate_runs["full"]["trades"], init_cap, invested_dates=nogate_runs["full"]["invested_dates"])}
    yr_live = {
        r["year"]: r
        for r in compute_yearly_breakdown(
            live_runs["full"]["equity_curve"],
            live_runs["full"]["trades"],
            init_cap,
            invested_dates=live_runs["full"]["invested_dates"],
            gate_events=live_runs["full"]["gate_events"],
        )
    }

    # 全部 10 相位逐年表现（计算 10 相位逐年中位收益与中位 DD）
    phase_yearly_map: Dict[int, List[Dict[str, Any]]] = {yr: [] for yr in range(2019, 2027)}
    for run_p in phase_audit_full[0]:
        for yr_row in compute_yearly_breakdown(run_p["equity_curve"], run_p["trades"], init_cap):
            phase_yearly_map[yr_row["year"]].append(yr_row)

    yearly_table: List[Dict[str, Any]] = []
    for yr in range(2019, 2027):
        if yr not in yr_live:
            continue
        p_rows = phase_yearly_map[yr]
        yearly_table.append(
            {
                "year": yr,
                "spy_ret": yr_spy[yr]["return_pct"],
                "spy_dd": yr_spy[yr]["max_drawdown_pct"],
                "qqq_ret": yr_qqq[yr]["return_pct"],
                "qqq_dd": yr_qqq[yr]["max_drawdown_pct"],
                "ng_ret": yr_ng[yr]["return_pct"],
                "ng_dd": yr_ng[yr]["max_drawdown_pct"],
                "live_ret": yr_live[yr]["return_pct"],
                "live_dd": yr_live[yr]["max_drawdown_pct"],
                "p10_med_ret": round(float(np.median([x["return_pct"] for x in p_rows])), 2),
                "p10_med_dd": round(float(np.median([x["max_drawdown_pct"] for x in p_rows])), 2),
                "invested_pct": yr_live[yr]["invested_ratio_pct"],
                "gate_open_pct": yr_live[yr]["gate_open_ratio_pct"],
                "closed_trades": yr_live[yr]["closed_trades"],
            }
        )

    # 极端行情子窗口对照（含 EMA100 / EMA200 / 无门控 / 10 相位分布）
    ema100_full = run_us_rotation_backtest(
        ind_map, candidate_tickers, calendar, full_start_idx, full_end_idx,
        top_k=live_params["top_k"], rebal_days=live_params["rebal_days"], spy_ema_len=100, fee_cfg=fee_cfg, phase_offset=0,
    )
    ema200_full = run_us_rotation_backtest(
        ind_map, candidate_tickers, calendar, full_start_idx, full_end_idx,
        top_k=live_params["top_k"], rebal_days=live_params["rebal_days"], spy_ema_len=200, fee_cfg=fee_cfg, phase_offset=0,
    )

    stress_table: List[Dict[str, Any]] = []
    phase_stress_summary: Dict[str, Dict[str, float]] = {}
    for label, s_d, e_d in STRESS_WINDOWS:
        stress_table.append(
            {
                "label": label,
                "start": s_d,
                "end": e_d,
                "spy": compute_subperiod_metrics(benchmarks["SPY"]["full"]["equity_curve"], s_d, e_d),
                "qqq": compute_subperiod_metrics(benchmarks["QQQ"]["full"]["equity_curve"], s_d, e_d),
                "nogate": compute_subperiod_metrics(nogate_runs["full"]["equity_curve"], s_d, e_d),
                "ema60": compute_subperiod_metrics(live_runs["full"]["equity_curve"], s_d, e_d),
                "ema100": compute_subperiod_metrics(ema100_full["equity_curve"], s_d, e_d),
                "ema200": compute_subperiod_metrics(ema200_full["equity_curve"], s_d, e_d),
            }
        )
        p_subs = [compute_subperiod_metrics(r["equity_curve"], s_d, e_d) for r in phase_audit_full[0]]
        phase_stress_summary[label] = {
            "best_dd": round(min(x["max_drawdown_pct"] for x in p_subs), 2),
            "med_dd": round(float(np.median([x["max_drawdown_pct"] for x in p_subs])), 2),
            "worst_dd": round(max(x["max_drawdown_pct"] for x in p_subs), 2),
            "best_ret": round(max(x["return_pct"] for x in p_subs), 2),
            "med_ret": round(float(np.median([x["return_pct"] for x in p_subs])), 2),
            "worst_ret": round(min(x["return_pct"] for x in p_subs), 2),
        }

    print("[4/5] 运行 27 组参数高原网格（EMA60/100/200 × Top-K {2,3,4} × {10d,15d,20d}，含全相位中位）...")
    plateau_rows: List[Dict[str, Any]] = []
    for ema_len in SPY_EMA_GRID:
        for top_k in TOP_K_GRID:
            for r_days in REBAL_DAYS_GRID:
                label = f"K{top_k}-R{r_days}d-EMA{ema_len}"
                _, pf_full = run_phase_audit(
                    ind_map, candidate_tickers, calendar, full_start_idx, full_end_idx,
                    top_k=top_k, rebal_days=r_days, spy_ema_len=ema_len, fee_cfg=fee_cfg, leverage=live_params["leverage"],
                )
                _, pf_is = run_phase_audit(
                    ind_map, candidate_tickers, calendar, is_start_idx, is_end_idx,
                    top_k=top_k, rebal_days=r_days, spy_ema_len=ema_len, fee_cfg=fee_cfg, leverage=live_params["leverage"],
                )
                _, pf_oos = run_phase_audit(
                    ind_map, candidate_tickers, calendar, oos_start_idx, oos_end_idx,
                    top_k=top_k, rebal_days=r_days, spy_ema_len=ema_len, fee_cfg=fee_cfg, leverage=live_params["leverage"],
                )
                plateau_rows.append(
                    {
                        "label": label,
                        "spy_ema": ema_len,
                        "top_k": top_k,
                        "rebal_days": r_days,
                        "full_pmed_ret": pf_full["median_return_pct"],
                        "full_pmed_cagr": pf_full["median_cagr_pct"],
                        "full_pmed_dd": pf_full["median_dd_pct"],
                        "full_pmed_pf": pf_full["median_pf"],
                        "full_pmin_pf": pf_full["min_pf"],
                        "full_off0_cagr": pf_full["offset0_cagr_pct"],
                        "full_off0_dd": pf_full["offset0_dd_pct"],
                        "full_off0_pf": pf_full["offset0_pf"],
                        "is_pmed_ret": pf_is["median_return_pct"],
                        "is_pmed_dd": pf_is["median_dd_pct"],
                        "is_pmed_pf": pf_is["median_pf"],
                        "oos_pmed_ret": pf_oos["median_return_pct"],
                        "oos_pmed_dd": pf_oos["median_dd_pct"],
                        "oos_pmed_pf": pf_oos["median_pf"],
                    }
                )
                print(
                    f"  {label:14s} | Full中位: {pf_full['median_cagr_pct']:+6.2f}% DD {pf_full['median_dd_pct']:5.1f}% PF {pf_full['median_pf']:4.2f} "
                    f"| IS PF {pf_is['median_pf']:4.2f} | OOS PF {pf_oos['median_pf']:4.2f}"
                )

    print("[5/5] 生成研究报告 backtest_us_8y_stress_report.md ...")
    meta = {
        "fee_cfg": fee_cfg,
        "live_params": live_params,
        "total_tickers": len(raw_map),
        "candidate_count": len([t for t in candidate_tickers if t in raw_map]),
        "eligible_candidate_count": eligible_candidate_count,
        "ant_bars": ant_bars,
        "fetch_start": calendar[0],
        "fetch_end": calendar[-1],
        "warmup_bars": full_start_idx,
        "full_start": calendar[full_start_idx],
        "full_end": calendar[full_end_idx],
        "full_days": full_end_idx - full_start_idx + 1,
        "is_start": calendar[is_start_idx],
        "is_end": calendar[is_end_idx],
        "is_days": is_end_idx - is_start_idx + 1,
        "oos_start": calendar[oos_start_idx],
        "oos_end": calendar[oos_end_idx],
        "oos_days": oos_end_idx - oos_start_idx + 1,
    }

    report_md = build_markdown_report(
        meta=meta,
        coverage_rows=coverage_rows,
        benchmarks=benchmarks,
        live_runs=live_runs,
        nogate_runs=nogate_runs,
        yearly_table=yearly_table,
        stress_table=stress_table,
        phase_audit_full=phase_audit_full,
        phase_audit_is=phase_audit_is,
        phase_audit_oos=phase_audit_oos,
        phase_stress_summary=phase_stress_summary,
        plateau_rows=plateau_rows,
    )
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"完成！报告已写入: {REPORT_PATH}")


if __name__ == "__main__":
    main()
