"""配置加载、路径常量、时区与 A 股/美股交易时段及交易日计数工具。"""

import json
import math
import os
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from radar._compat import resolve

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"
DATA_DIR = BASE_DIR / "data"
PORTFOLIO_PATH = DATA_DIR / "paper_portfolio.json"
TRADES_CSV_PATH = DATA_DIR / "trades_history.csv"
WEEKLY_REPORT_PATH = DATA_DIR / "weekly_report.md"

BJ_TZ = ZoneInfo("Asia/Shanghai")
NY_TZ = ZoneInfo("America/New_York")
OKX_DOMAINS = ["https://www.okx.com", "https://aws.okx.com"]
CRYPTO_LINKED_US_STOCKS = {"MSTR", "COIN"}

# 轻量级内置美股 NYSE / A股主要法定节假日（2026–2027），避免引入重型日历包破坏 CI 依赖
US_HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}
US_HALF_DAYS = {"2026-11-27", "2026-12-24", "2027-11-26"}
CN_HOLIDAYS = {
    "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-04-06", "2026-05-01", "2026-05-04",
    "2026-05-05", "2026-06-19", "2026-09-25", "2026-10-01", "2026-10-02",
    "2026-10-05", "2026-10-06", "2026-10-07",
    "2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",
    "2027-02-11", "2027-04-05", "2027-05-03", "2027-05-04", "2027-10-01",
}

# 严格 T+0 品种白名单前缀/代码（跨境 QDII 513xxx/520xxx、现货黄金商品 ETF 518xxx/159934/159937 等），
# 明确排除“黄金股ETF”等投资股票的 T+1 行业 ETF，避免误判交易规则。
T0_ETF_PREFIXES = ("513", "518", "520")
T0_ETF_EXACT_CODES = {
    "159934", "159937", "159941", "159605", "159607", "159632", "159659", "159509", "159501", "159513",
}

# v6 A 股双桶日线动量轮动来源与买点标识常量
A_ROT_CORE_SOURCE = "A-Core-ETF-Rot"
A_ROT_CORE_ENTRY = "A-核心ETF双周轮动"
A_ROT_SAT_SOURCE = "A-Sat-Stock-Rot"
A_ROT_SAT_ENTRY = "A-卫星龙头月度轮动"

# v6.1 美股双周日线动量轮动来源与买点标识常量
US_ROT_SOURCE = "US-D4-MomRot"
US_ROT_ENTRY = "US-D4双周动量轮动"


def now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def now_ny() -> datetime:
    return datetime.now(NY_TZ)


def load_config() -> Dict[str, Any]:
    config_path = resolve("CONFIG_PATH", CONFIG_PATH)
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_price(val: float) -> str:
    """按价格量级格式化：大数不用科学计数法，极小币价（如 0.0000012）也能保留有效精度。"""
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


def count_trading_days(start_dt: datetime, end_dt: datetime, market: str = "a_share") -> int:
    """按真实交易日计数（先对齐市场本地时区，再扣除周末及内置中美主要法定节假日）。"""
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


def parse_hhmm(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 100 + int(m)


def is_us_stock_entry_time(cfg: Dict[str, Any], dt_ny: Optional[datetime] = None) -> bool:
    """按美东时间 America/New_York 判断常规盘开仓窗口（默认 09:45–15:30），自动适配冬夏令时、节假日与半日市。"""
    if not cfg["strategy"].get("enable_us_stock_session_filter", True):
        return True
    cur = dt_ny or resolve("now_ny", now_ny)()
    if cur.tzinfo is not None:
        cur = cur.astimezone(NY_TZ)
    if cur.weekday() >= 5 or cur.date().isoformat() in US_HOLIDAYS:
        return False
    win = cfg["strategy"].get("us_stock_entry_window_ny", ["09:45", "15:30"])
    start_hm, end_hm = parse_hhmm(win[0]), parse_hhmm(win[1])
    if cur.date().isoformat() in US_HALF_DAYS:
        end_hm = min(end_hm, 1230)
    hm = cur.hour * 100 + cur.minute
    return start_hm <= hm <= end_hm


def make_a_share_sat_pos_key(code: str, tranche_id: Optional[str] = None) -> str:
    """构造 A 股卫星子桶唯一持仓键：开启错峰时返回 A_SHARE:{code}:S0 / S1，关闭时返回原 6 位代码。"""
    clean = extract_a_share_code(code)
    tid = str(tranche_id or "").strip().upper()
    if tid in ("S0", "S1"):
        return f"A_SHARE:{clean}:{tid}"
    return clean


def extract_a_share_code(pos_key: str, pos: Optional[Dict[str, Any]] = None) -> str:
    """从持仓键（兼容历史 300308 与错峰键 A_SHARE:300308:S0/S1）或持仓字典中提取纯净 6 位证券代码。"""
    if isinstance(pos, dict):
        sym = str(pos.get("symbol") or "").strip()
        if sym and not sym.startswith("A_SHARE:"):
            return sym
    raw = str(pos_key or "").strip()
    if raw.startswith("A_SHARE:"):
        parts = raw.split(":")
        if len(parts) >= 2 and parts[1]:
            return parts[1].strip()
    return raw


def get_a_share_sat_tranche_id(pos_key: str, pos: Optional[Dict[str, Any]] = None) -> str:
    """解析 A 股卫星持仓归属子桶（S0 / S1）；历史无后缀键默认归属 S0。"""
    if isinstance(pos, dict):
        tid = str(pos.get("tranche_id") or "").strip().upper()
        if tid in ("S0", "S1"):
            return tid
    raw = str(pos_key or "").strip().upper()
    if raw.endswith(":S1"):
        return "S1"
    if raw.endswith(":S0"):
        return "S0"
    if isinstance(pos, dict):
        etag = str(pos.get("entry_tag") or "").upper()
        if "[S1]" in etag:
            return "S1"
    return "S0"


def make_us_rot_pos_key(symbol: str, tranche_id: Optional[str] = None) -> str:
    """构造美股双槽位唯一持仓键：开启错峰时返回 US:{symbol}:U0 / U1，关闭时返回原 OKX 标的键。"""
    clean = extract_us_rot_symbol(symbol)
    tid = str(tranche_id or "").strip().upper()
    if tid in ("U0", "U1"):
        return f"US:{clean}:{tid}"
    return clean


def extract_us_rot_symbol(pos_key: str, pos: Optional[Dict[str, Any]] = None) -> str:
    """从持仓键（兼容历史 NVDA-USDT-SWAP 与错峰键 US:NVDA-USDT-SWAP:U0/U1）或持仓字典中提取纯净 OKX 标的键。"""
    if isinstance(pos, dict):
        sym = str(pos.get("symbol") or "").strip()
        if sym and not sym.startswith("US:"):
            return sym
    raw = str(pos_key or "").strip()
    if raw.startswith("US:"):
        parts = raw.split(":")
        if len(parts) >= 2 and parts[1]:
            return parts[1].strip()
    return raw


def get_us_rot_tranche_id(pos_key: str, pos: Optional[Dict[str, Any]] = None) -> str:
    """解析美股双周轮动持仓归属槽位（U0 / U1）；历史无后缀键默认归属 U0。"""
    if isinstance(pos, dict):
        tid = str(pos.get("tranche_id") or "").strip().upper()
        if tid in ("U0", "U1"):
            return tid
    raw = str(pos_key or "").strip().upper()
    if raw.endswith(":U1"):
        return "U1"
    if raw.endswith(":U0"):
        return "U0"
    if isinstance(pos, dict):
        etag = str(pos.get("entry_tag") or "").upper()
        if "[U1]" in etag:
            return "U1"
    return "U0"


def is_a_share_t0_etf(code: str, name: str = "") -> bool:
    if "黄金股" in name:
        return False
    clean = extract_a_share_code(code)
    return clean in T0_ETF_EXACT_CODES or clean.startswith(T0_ETF_PREFIXES)


def run_with_timeout(fn, *args, timeout: int = 20, **kwargs):
    """使用守护线程（daemon=True）执行耗时网络请求：超时立即抛出且进程退出时绝不死等挂起线程。"""
    result: List[Any] = []
    err: List[BaseException] = []

    def _worker() -> None:
        try:
            result.append(fn(*args, **kwargs))
        except BaseException as exc:
            err.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        raise TimeoutError(f"{getattr(fn, '__name__', 'call')} timed out after {timeout}s")
    if err:
        raise err[0]
    return result[0] if result else None


def is_a_share_trading_time() -> bool:
    """A 股连续竞价盯盘窗口（持仓管理）。"""
    if os.environ.get("FORCE_ASHARE", "false").lower() == "true":
        return True
    dt = resolve("now_bj", now_bj)()
    if dt.weekday() >= 5 or dt.date().isoformat() in CN_HOLIDAYS:
        return False
    hm = dt.hour * 100 + dt.minute
    return (930 <= hm <= 1130) or (1300 <= hm <= 1500)


def is_a_share_entry_time() -> bool:
    """A 股新开仓窗口：避开开盘前 5 分钟与收盘前 5 分钟（09:35–11:25，13:05–14:55）。"""
    if os.environ.get("FORCE_ASHARE", "false").lower() == "true":
        return True
    dt = resolve("now_bj", now_bj)()
    if dt.weekday() >= 5 or dt.date().isoformat() in CN_HOLIDAYS:
        return False
    hm = dt.hour * 100 + dt.minute
    return (935 <= hm <= 1125) or (1305 <= hm <= 1455)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(str(val).replace("%", "").strip())
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def is_a_share_rotation_position(pos: Dict[str, Any]) -> bool:
    src = str(pos.get("source_tag") or "")
    etag = str(pos.get("entry_tag") or "")
    return (
        src in (A_ROT_CORE_SOURCE, A_ROT_SAT_SOURCE)
        or etag in (A_ROT_CORE_ENTRY, A_ROT_SAT_ENTRY)
        or "核心ETF双周轮动" in etag
        or "卫星龙头月度轮动" in etag
    )
