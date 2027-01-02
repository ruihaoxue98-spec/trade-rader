#!/usr/bin/env python3
"""
跨市场超短线雷达 + 自动模拟盘系统主入口与向后兼容 Re-Export Facade。

核心实现已按职责拆分至内部包 `radar/`：
- `radar.config_time`: 配置读取、路径常量、时区与 A 股/美股交易时段及交易日计数
- `radar.indicators`: EMA/ATR/RSI、支撑压力位、鱼尾止盈、收盘/实时切分及排序选股
- `radar.fetchers`: OKX、Yahoo Finance、腾讯/新浪/东方财富行情拉取与标的发现
- `radar.portfolio`: 账本读写、原子落盘、仓位与真实税费计算、CSV 归档、周报与微信推送
- `radar.strategies`: 入场信号、持仓管理、美股双周轮动、A 股门控/RS 与 v6 双桶轮动及主循环

保留本文件作为 `python monitor.py` 统一入口与全量 re-export 层，确保所有现有调用方、
常量、模块级变量以及 `unittest.mock.patch("monitor.xxx")` 100% 向后兼容。
"""

import csv
import json
import math
import os
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from radar._compat import register_originals
from radar.config_time import (
    A_ROT_CORE_ENTRY,
    A_ROT_CORE_SOURCE,
    A_ROT_SAT_ENTRY,
    A_ROT_SAT_SOURCE,
    BASE_DIR,
    BJ_TZ,
    CN_HOLIDAYS,
    CONFIG_PATH,
    CRYPTO_LINKED_US_STOCKS,
    DATA_DIR,
    NY_TZ,
    OKX_DOMAINS,
    PORTFOLIO_PATH,
    T0_ETF_EXACT_CODES,
    T0_ETF_PREFIXES,
    TRADES_CSV_PATH,
    US_HALF_DAYS,
    US_HOLIDAYS,
    US_ROT_ENTRY,
    US_ROT_SOURCE,
    WEEKLY_REPORT_PATH,
    _safe_float,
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
    parse_hhmm,
    run_with_timeout,
)
from radar.fetchers import (
    A_SHARE_HTTP_HEADERS,
    _fetch_a_share_daily_for_rotation,
    _fetch_a_share_eastmoney,
    _fetch_a_share_sina,
    _fetch_a_share_tencent,
    _fetch_hs300_spot_sina,
    _fetch_us_daily_for_rotation,
    _fetch_yahoo_daily_fallback,
    _filter_hot_etfs,
    _filter_hot_stocks,
    _okx_bar_max_age_ms,
    _parse_a_share_ts_ms,
    a_share_prefix,
    discover_a_share_targets,
    discover_okx_targets,
    extract_okx_base,
    fetch_a_share_klines,
    fetch_okx_candles,
    get_macro_bull_flags,
    okx_get,
)
from radar.indicators import (
    _select_a_share_bucket_top_k,
    calc_support_resistance,
    check_fishtail,
    compute_indicators,
    is_htf_above_ema,
    is_htf_bull,
    split_confirmed_and_live,
)
from radar.portfolio import (
    _calc_trade_pnl_and_fee,
    append_trade_history,
    calc_account_equity,
    flush_pending_trades,
    format_pf_ratio,
    format_positions_snapshot_lines,
    format_profit_factor,
    generate_weekly_report,
    init_or_load_portfolio,
    normalize_portfolio,
    save_portfolio,
    send_wechat_push,
    size_a_share_position,
    size_okx_position,
)
from radar.strategies import (
    _close_a_share_rotation_position,
    _close_us_rotation_position,
    evaluate_a_share_market_gate_and_rs,
    evaluate_entry_signal,
    main,
    manage_open_position,
    open_paper_position,
    run_a_share_dual_daily_rotation,
    run_us_stock_daily_rotation,
)

__all__ = [
    "BASE_DIR",
    "CONFIG_PATH",
    "DATA_DIR",
    "PORTFOLIO_PATH",
    "TRADES_CSV_PATH",
    "WEEKLY_REPORT_PATH",
    "BJ_TZ",
    "NY_TZ",
    "OKX_DOMAINS",
    "CRYPTO_LINKED_US_STOCKS",
    "US_HOLIDAYS",
    "US_HALF_DAYS",
    "CN_HOLIDAYS",
    "T0_ETF_PREFIXES",
    "T0_ETF_EXACT_CODES",
    "A_ROT_CORE_SOURCE",
    "A_ROT_CORE_ENTRY",
    "A_ROT_SAT_SOURCE",
    "A_ROT_SAT_ENTRY",
    "US_ROT_SOURCE",
    "US_ROT_ENTRY",
    "A_SHARE_HTTP_HEADERS",
    "now_bj",
    "now_ny",
    "load_config",
    "fmt_price",
    "count_trading_days",
    "parse_hhmm",
    "is_us_stock_entry_time",
    "is_a_share_t0_etf",
    "run_with_timeout",
    "is_a_share_trading_time",
    "is_a_share_entry_time",
    "_safe_float",
    "is_a_share_rotation_position",
    "make_a_share_sat_pos_key",
    "extract_a_share_code",
    "get_a_share_sat_tranche_id",
    "make_us_rot_pos_key",
    "extract_us_rot_symbol",
    "get_us_rot_tranche_id",
    "compute_indicators",
    "calc_support_resistance",
    "check_fishtail",
    "split_confirmed_and_live",
    "is_htf_bull",
    "is_htf_above_ema",
    "_select_a_share_bucket_top_k",
    "get_macro_bull_flags",
    "extract_okx_base",
    "okx_get",
    "_okx_bar_max_age_ms",
    "fetch_okx_candles",
    "discover_okx_targets",
    "a_share_prefix",
    "_parse_a_share_ts_ms",
    "_fetch_a_share_tencent",
    "_fetch_a_share_sina",
    "_fetch_a_share_eastmoney",
    "_filter_hot_etfs",
    "_fetch_hs300_spot_sina",
    "_filter_hot_stocks",
    "discover_a_share_targets",
    "fetch_a_share_klines",
    "_fetch_yahoo_daily_fallback",
    "_fetch_us_daily_for_rotation",
    "_fetch_a_share_daily_for_rotation",
    "format_positions_snapshot_lines",
    "send_wechat_push",
    "normalize_portfolio",
    "init_or_load_portfolio",
    "save_portfolio",
    "append_trade_history",
    "flush_pending_trades",
    "calc_account_equity",
    "size_a_share_position",
    "size_okx_position",
    "_calc_trade_pnl_and_fee",
    "format_pf_ratio",
    "format_profit_factor",
    "generate_weekly_report",
    "evaluate_entry_signal",
    "manage_open_position",
    "open_paper_position",
    "_close_us_rotation_position",
    "run_us_stock_daily_rotation",
    "evaluate_a_share_market_gate_and_rs",
    "_close_a_share_rotation_position",
    "run_a_share_dual_daily_rotation",
    "main",
]

# 向兼容桥注册原始符号引用，使单元测试对 monitor.xxx 的打桩或路径重绑定自动穿透到 radar.*
register_originals({name: globals()[name] for name in __all__ + ["requests", "time"]})


if __name__ == "__main__":
    main()