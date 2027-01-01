"""大 A 热点雷达（仅限 1.5 万手瘾沙盒）独立只读情报脚本。

与主策略模拟盘（config.json / radar/strategies.py / data/ / docs/dashboard_data.json）
完全隔离，仅拉取公开行情/快讯并可选调用 DeepSeek 生成结构化题材卡片，原子写入
docs/hot_radar.json 供看板只读展示。任何外部源或 LLM 异常均优雅降级并退出码 0。
"""

import argparse
import html
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests

BJ_TZ = ZoneInfo("Asia/Shanghai")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

SINA_NEWS_URL = "https://zhibo.sina.com.cn/api/zhibo/feed?page=1&page_size=40&zhibo_id=152"
SINA_CONCEPT_URL = "https://vip.stock.finance.sina.com.cn/q/view/newFLJK.php?param=class"
EM_ZT_POOL_URL = (
    "https://push2ex.eastmoney.com/getTopicZTPool"
    "?ut=7eea3edcaed734bea9cbfc24409ed989&dpt=wz.ztzt&Pageindex=0&pagesize=50&sort=lbc:desc&date={date}"
)
EM_QS_POOL_URL = (
    "https://push2ex.eastmoney.com/getTopicQSPool"
    "?ut=7eea3edcaed734bea9cbfc24409ed989&dpt=wz.ztzt&Pageindex=0&pagesize=25&sort=zdp:desc&date={date}"
)
EM_ZB_POOL_URL = (
    "https://push2ex.eastmoney.com/getTopicZBPool"
    "?ut=7eea3edcaed734bea9cbfc24409ed989&dpt=wz.ztzt&Pageindex=0&pagesize=30&sort=fbt:asc&date={date}"
)

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
HTTP_TIMEOUT = 10
DEEPSEEK_TIMEOUT = 45
MAX_LOOKBACK_DAYS = 5
HISTORY_MAX_DAYS = 5
HISTORY_TOP_CONCEPTS_LIMIT = 10

VALID_STYLES = {"情绪连板", "产业趋势", "消息驱动"}
VALID_SUSTAINABILITIES = {"一日游风险", "短期波段", "产业/政策级"}

RELEVANCE_KEYWORDS = (
    "A股", "沪指", "深成指", "创业板", "科创板", "北交所", "涨停", "连板", "概念", "板块",
    "主力资金", "成交额", "证监会", "央行", "降准", "降息", "发改委", "工信部", "国资委",
    "关税", "美联储", "CPI", "PMI", "GDP", "算力", "AI", "人工智能", "大模型", "芯片",
    "半导体", "光模块", "CPO", "PCB", "液冷", "机器人", "人形机器人", "低空", "无人机",
    "商业航天", "卫星", "量子", "脑机", "固态电池", "储能", "锂电", "光伏", "风电", "核电",
    "新能源", "智能驾驶", "自动驾驶", "华为", "英伟达", "NVIDIA", "特斯拉", "苹果", "OpenAI",
    "谷歌", "微软", "Meta", "AMD", "台积电", "军工", "医药", "创新药", "消费", "黄金",
    "有色", "铜", "稀土", "化工", "涨价", "业绩", "预增", "回购", "并购", "重组", "中标",
    "订单", "突破", "量产", "国产替代", "鸿蒙", "信创", "数据要素", "云计算", "电力", "电网",
)
RELEVANT_TAGS = {"A股", "焦点", "宏观", "股市", "公司", "行业", "美股", "科技", "国际", "央行", "市场"}
NOISE_KEYWORDS = ("双色球", "大乐透", "体彩", "福彩", "彩票开奖", "星座运势", "天气预报")


def _now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        num = float(str(val).replace("%", "").replace(",", "").strip())
        if num != num or num in (float("inf"), float("-inf")):
            return default
        return num
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "":
            return default
        return int(float(str(val).replace(",", "").strip()))
    except (TypeError, ValueError):
        return default


def _clean_html_text(raw: Any) -> str:
    if not raw:
        return ""
    text = html.unescape(str(raw))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_hhmmss(raw: Any) -> str:
    s = re.sub(r"\D", "", str(raw or ""))
    if not s:
        return ""
    s = s.zfill(6)
    if len(s) >= 6:
        return f"{s[-6:-4]}:{s[-4:-2]}:{s[-2:]}"
    return s


def _strip_market_prefix(code: Any) -> str:
    s = str(code or "").strip()
    m = re.search(r"(\d{6})", s)
    return m.group(1) if m else s


def _decode_response_text(resp: Any, fallback_encoding: str = "gb18030") -> str:
    content = getattr(resp, "content", None)
    if isinstance(content, (bytes, bytearray)) and content:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode(fallback_encoding, errors="replace")
    return str(getattr(resp, "text", "") or "")


def get_slot_label(dt: datetime) -> str:
    """根据北京时间判断盘前 / 午盘 / 尾盘 / 盘后时段标签。"""
    local_dt = dt.astimezone(BJ_TZ) if dt.tzinfo is not None else dt
    hm = local_dt.hour * 100 + local_dt.minute
    if hm < 930:
        return "盘前"
    if hm < 1130:
        return "早盘"
    if hm < 1300:
        return "午盘"
    if hm <= 1505:
        return "尾盘"
    return "盘后"


def _score_news_relevance(text: str, tags: List[str]) -> int:
    if any(nk in text for nk in NOISE_KEYWORDS):
        return -10
    score = 0
    lower_text = text.lower()
    for kw in RELEVANCE_KEYWORDS:
        if kw.lower() in lower_text:
            score += 2
    for t in tags:
        if any(rt in t for rt in RELEVANT_TAGS):
            score += 3
    if len(text) >= 24:
        score += 1
    return score


def parse_sina_news(payload: Dict[str, Any], limit: int = 30) -> List[Dict[str, Any]]:
    """解析新浪 7x24 财经电报，去重清洗并挑选高相关前 limit 条快讯。"""
    feed_list = (
        payload.get("result", {})
        .get("data", {})
        .get("feed", {})
        .get("list", [])
    )
    if not isinstance(feed_list, list):
        return []

    seen_keys = set()
    candidates: List[Tuple[int, int, Dict[str, Any]]] = []

    for idx, item in enumerate(feed_list):
        if not isinstance(item, dict):
            continue
        raw_text = item.get("rich_text") or item.get("content") or item.get("text") or ""
        text = _clean_html_text(raw_text)
        if len(text) < 6:
            continue

        dedup_key = re.sub(r"[\s，。；、：！？【】\[\]（）()《》\"'·\-]", "", text)[:48].lower()
        if not dedup_key or dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        raw_tags = item.get("tag") or []
        tags: List[str] = []
        if isinstance(raw_tags, list):
            for t in raw_tags:
                if isinstance(t, dict) and t.get("name"):
                    tags.append(str(t["name"]).strip())
                elif isinstance(t, str) and t.strip():
                    tags.append(t.strip())

        score = _score_news_relevance(text, tags)
        if score < 0:
            continue

        create_time = str(item.get("create_time") or item.get("time") or "").strip()
        entry = {
            "time": create_time,
            "text": text,
            "tags": tags[:4],
        }
        candidates.append((score, idx, entry))

    if len(candidates) <= limit:
        selected = [c[2] for c in candidates]
    else:
        # 优先保留高相关快讯，同分按接口原始时间倒序保留最新，最终再按时间顺序输出
        ranked = sorted(candidates, key=lambda x: (-x[0], x[1]))[:limit]
        ranked.sort(key=lambda x: x[1])
        selected = [c[2] for c in ranked]

    return selected


def fetch_sina_news(
    session: Optional[requests.Session] = None,
    timeout: int = HTTP_TIMEOUT,
    limit: int = 30,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    client = session or requests
    headers = {**DEFAULT_HEADERS, "Referer": "https://finance.sina.com.cn/7x24/"}
    try:
        resp = client.get(SINA_NEWS_URL, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        items = parse_sina_news(data, limit=limit)
        return items, {"ok": True, "count": len(items), "error": ""}
    except Exception as exc:
        return [], {"ok": False, "count": 0, "error": str(exc)[:200]}


def parse_sina_concepts(raw_text: str, top_n: int = 12) -> List[Dict[str, Any]]:
    """解析新浪概念板块 JS 赋值对象，提取涨幅前 top_n 概念板块。"""
    if not raw_text:
        return []
    match = re.search(r"=\s*(\{.*\})\s*;?\s*$", raw_text.strip(), flags=re.DOTALL)
    if not match:
        match = re.search(r"(\{.*\})", raw_text, flags=re.DOTALL)
    if not match:
        return []

    obj_str = match.group(1)
    try:
        mapping = json.loads(obj_str)
    except json.JSONDecodeError:
        # 兼容极少数非标准引号格式
        fixed = re.sub(r"(?<!\\)'", '"', obj_str)
        mapping = json.loads(fixed)

    if not isinstance(mapping, dict):
        return []

    concepts: List[Dict[str, Any]] = []
    for key, val in mapping.items():
        if not isinstance(val, str):
            continue
        parts = [p.strip() for p in val.split(",")]
        if len(parts) < 9:
            continue
        code = parts[0] or str(key)
        name = parts[1]
        if not name:
            continue
        stock_count = _safe_int(parts[2], 0)
        change_pct = round(_safe_float(parts[5], 0.0), 2)
        turnover = _safe_float(parts[7], 0.0)
        leader_code = _strip_market_prefix(parts[8]) if len(parts) > 8 else ""
        leader_change_pct = round(_safe_float(parts[9], 0.0), 2) if len(parts) > 9 else 0.0
        leader_name = parts[12] if len(parts) > 12 else ""

        concepts.append(
            {
                "code": code,
                "name": name,
                "stock_count": stock_count,
                "change_pct": change_pct,
                "turnover": round(turnover, 2),
                "turnover_yi": round(turnover / 1e8, 2),
                "leader_code": leader_code,
                "leader_name": leader_name,
                "leader_change_pct": leader_change_pct,
            }
        )

    concepts.sort(key=lambda x: (x["change_pct"], x["turnover"]), reverse=True)
    return concepts[:top_n]


def fetch_sina_concepts(
    session: Optional[requests.Session] = None,
    timeout: int = HTTP_TIMEOUT,
    top_n: int = 12,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    client = session or requests
    headers = {**DEFAULT_HEADERS, "Referer": "https://vip.stock.finance.sina.com.cn/"}
    try:
        resp = client.get(SINA_CONCEPT_URL, headers=headers, timeout=timeout)
        resp.raise_for_status()
        text = _decode_response_text(resp, fallback_encoding="gb18030")
        items = parse_sina_concepts(text, top_n=top_n)
        return items, {"ok": True, "count": len(items), "error": ""}
    except Exception as exc:
        return [], {"ok": False, "count": 0, "error": str(exc)[:200]}


def parse_eastmoney_qdate(
    payload: Dict[str, Any],
    max_date: Optional[date] = None,
) -> str:
    """从东财股池响应中解析真实交易日字段 data.qdate（如 20261231 -> '2026-12-31'）。
    若缺失、格式非法或晚于 max_date（防止异常未来日期污染），返回空字符串。
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return ""
    raw = data.get("qdate")
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    parsed_dt: Optional[date] = None
    try:
        if re.fullmatch(r"\d{8}", s):
            parsed_dt = datetime.strptime(s, "%Y%m%d").date()
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            parsed_dt = datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return ""
    if parsed_dt is None:
        return ""
    if max_date is not None and parsed_dt > max_date:
        return ""
    return parsed_dt.strftime("%Y-%m-%d")


def parse_eastmoney_zt_pool(payload: Dict[str, Any]) -> Tuple[int, List[Dict[str, Any]]]:
    """解析东财涨停股池响应，返回 (涨停总数 tc, 规范化个股列表)。"""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return 0, []
    pool = data.get("pool")
    if not isinstance(pool, list):
        pool = []
    tc = _safe_int(data.get("tc"), len(pool))

    items: List[Dict[str, Any]] = []
    for row in pool:
        if not isinstance(row, dict):
            continue
        code = _strip_market_prefix(row.get("c"))
        name = str(row.get("n") or "").strip()
        if not code or not name:
            continue
        lbc = max(1, _safe_int(row.get("lbc"), 1))
        fbt = _format_hhmmss(row.get("fbt"))
        lbt = _format_hhmmss(row.get("lbt"))
        fund = _safe_float(row.get("fund"), 0.0)
        zbc = _safe_int(row.get("zbc"), 0)
        hybk = str(row.get("hybk") or "未分类").strip() or "未分类"
        zdp = round(_safe_float(row.get("zdp"), 0.0), 2)
        hs = round(_safe_float(row.get("hs"), 0.0), 2)
        amount = _safe_float(row.get("amount"), 0.0)
        zttj = row.get("zttj") if isinstance(row.get("zttj"), dict) else {}
        zttj_days = _safe_int(zttj.get("days"), 0)
        zttj_ct = _safe_int(zttj.get("ct"), 0)

        items.append(
            {
                "code": code,
                "name": name,
                "lbc": lbc,
                "fbt": fbt,
                "lbt": lbt,
                "fund": round(fund, 2),
                "fund_yi": round(fund / 1e8, 2),
                "zbc": zbc,
                "hybk": hybk,
                "zdp": zdp,
                "hs": hs,
                "amount_yi": round(amount / 1e8, 2),
                "zttj": f"{zttj_days}天{zttj_ct}板" if zttj_days > 0 and zttj_ct > 0 else "",
            }
        )

    items.sort(key=lambda x: (-x["lbc"], x["fbt"] or "99:99:99", -x["fund"]))
    return max(tc, len(items)), items


def parse_eastmoney_qs_pool(payload: Dict[str, Any]) -> Tuple[int, List[Dict[str, Any]]]:
    """解析东财强势股池响应，覆盖非涨停但走产业趋势的中军/弹性股。"""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return 0, []
    pool = data.get("pool")
    if not isinstance(pool, list):
        pool = []
    tc = _safe_int(data.get("tc"), len(pool))

    items: List[Dict[str, Any]] = []
    for row in pool:
        if not isinstance(row, dict):
            continue
        code = _strip_market_prefix(row.get("c"))
        name = str(row.get("n") or "").strip()
        if not code or not name:
            continue
        zdp = round(_safe_float(row.get("zdp"), 0.0), 2)
        hs = round(_safe_float(row.get("hs"), 0.0), 2)
        amount = _safe_float(row.get("amount"), 0.0)
        ltsz = _safe_float(row.get("ltsz"), 0.0)
        hybk = str(row.get("hybk") or "未分类").strip() or "未分类"
        nh = _safe_int(row.get("nh"), 0)
        zttj = row.get("zttj") if isinstance(row.get("zttj"), dict) else {}
        zttj_days = _safe_int(zttj.get("days"), 0)
        zttj_ct = _safe_int(zttj.get("ct"), 0)

        items.append(
            {
                "code": code,
                "name": name,
                "zdp": zdp,
                "hs": hs,
                "amount_yi": round(amount / 1e8, 2),
                "ltsz_yi": round(ltsz / 1e8, 2),
                "hybk": hybk,
                "new_high": bool(nh),
                "zttj": f"{zttj_days}天{zttj_ct}板" if zttj_days > 0 and zttj_ct > 0 else "",
            }
        )

    items.sort(key=lambda x: (-x["zdp"], -x["amount_yi"]))
    return max(tc, len(items)), items


def parse_eastmoney_zb_pool(payload: Dict[str, Any]) -> Tuple[int, List[Dict[str, Any]]]:
    """解析东财炸板股池响应，返回 (炸板总数 tc, 炸板个股列表)。"""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return 0, []
    pool = data.get("pool")
    if not isinstance(pool, list):
        pool = []
    tc = _safe_int(data.get("tc"), len(pool))

    items: List[Dict[str, Any]] = []
    for row in pool:
        if not isinstance(row, dict):
            continue
        code = _strip_market_prefix(row.get("c"))
        name = str(row.get("n") or "").strip()
        if not code or not name:
            continue
        items.append(
            {
                "code": code,
                "name": name,
                "zdp": round(_safe_float(row.get("zdp"), 0.0), 2),
                "fbt": _format_hhmmss(row.get("fbt")),
                "zbc": _safe_int(row.get("zbc"), 1),
                "hybk": str(row.get("hybk") or "未分类").strip() or "未分类",
            }
        )
    return max(tc, len(items)), items


def fetch_eastmoney_zt_with_lookback(
    base_date: date,
    session: Optional[requests.Session] = None,
    timeout: int = HTTP_TIMEOUT,
    max_lookback_days: int = MAX_LOOKBACK_DAYS,
) -> Tuple[str, int, List[Dict[str, Any]], Dict[str, Any]]:
    """拉取东财涨停股池，若当日非交易日或盘前返回空则自动向前最多回溯 max_lookback_days 个自然日。"""
    client = session or requests
    headers = {**DEFAULT_HEADERS, "Referer": "https://quote.eastmoney.com/ztb/"}
    last_error = ""
    any_http_ok = False

    for offset in range(max_lookback_days + 1):
        target_date = base_date - timedelta(days=offset)
        date_compact = target_date.strftime("%Y%m%d")
        date_iso = target_date.strftime("%Y-%m-%d")
        url = EM_ZT_POOL_URL.format(date=date_compact)
        try:
            resp = client.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            any_http_ok = True
            tc, items = parse_eastmoney_zt_pool(payload)
            if tc > 0 or items:
                qdate_iso = parse_eastmoney_qdate(payload, max_date=target_date)
                resolved_date = qdate_iso or date_iso
                return (
                    resolved_date,
                    tc,
                    items,
                    {
                        "ok": True,
                        "count": tc,
                        "market_date": resolved_date,
                        "request_date": date_iso,
                        "qdate": qdate_iso,
                        "lookback_days": offset,
                        "error": "",
                    },
                )
        except Exception as exc:
            last_error = str(exc)[:200]

    fallback_iso = base_date.strftime("%Y-%m-%d")
    return (
        fallback_iso,
        0,
        [],
        {
            "ok": any_http_ok,
            "count": 0,
            "market_date": fallback_iso,
            "lookback_days": max_lookback_days,
            "error": last_error if not any_http_ok else "empty_within_lookback",
        },
    )


def fetch_eastmoney_qs_pool(
    market_date_iso: str,
    session: Optional[requests.Session] = None,
    timeout: int = HTTP_TIMEOUT,
) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
    client = session or requests
    headers = {**DEFAULT_HEADERS, "Referer": "https://quote.eastmoney.com/ztb/"}
    date_compact = market_date_iso.replace("-", "")
    url = EM_QS_POOL_URL.format(date=date_compact)
    try:
        resp = client.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        tc, items = parse_eastmoney_qs_pool(payload)
        return tc, items, {"ok": True, "count": len(items), "total": tc, "error": ""}
    except Exception as exc:
        return 0, [], {"ok": False, "count": 0, "total": 0, "error": str(exc)[:200]}


def fetch_eastmoney_zb_pool(
    market_date_iso: str,
    session: Optional[requests.Session] = None,
    timeout: int = HTTP_TIMEOUT,
) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
    client = session or requests
    headers = {**DEFAULT_HEADERS, "Referer": "https://quote.eastmoney.com/ztb/"}
    date_compact = market_date_iso.replace("-", "")
    url = EM_ZB_POOL_URL.format(date=date_compact)
    try:
        resp = client.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        tc, items = parse_eastmoney_zb_pool(payload)
        return tc, items, {"ok": True, "count": tc, "error": ""}
    except Exception as exc:
        return 0, [], {"ok": False, "count": 0, "error": str(exc)[:200]}


def compute_sentiment(zt_count: int, zb_count: int, zt_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """计算 A 股短线情绪温度计指标。"""
    zt = max(0, _safe_int(zt_count, 0))
    zb = max(0, _safe_int(zb_count, 0))
    total_attempts = zt + zb
    seal_rate_pct = round((zt / total_attempts) * 100.0, 1) if total_attempts > 0 else 0.0
    max_lbc = max((_safe_int(x.get("lbc"), 0) for x in zt_items), default=0)

    if zt == 0 and zb == 0:
        mood_label = "冰点防守"
    elif (zt >= 95 and seal_rate_pct >= 75.0 and max_lbc >= 5) or (zt >= 110 and seal_rate_pct >= 72.0):
        mood_label = "高潮防分歧"
    elif zt >= 55 and seal_rate_pct >= 68.0:
        mood_label = "情绪活跃"
    elif zt >= 30 and seal_rate_pct >= 55.0:
        mood_label = "局部回暖"
    else:
        mood_label = "冰点防守"

    return {
        "zt_count": zt,
        "zb_count": zb,
        "seal_rate_pct": seal_rate_pct,
        "max_lbc": max_lbc,
        "mood_label": mood_label,
    }


def _infer_zt_tradability(stock: Dict[str, Any]) -> str:
    fbt = str(stock.get("fbt") or "")
    zbc = _safe_int(stock.get("zbc"), 0)
    hs = _safe_float(stock.get("hs"), 99.0)
    if fbt and fbt <= "09:26:00" and zbc == 0 and hs < 3.0:
        return "一字难买"
    if zbc >= 2:
        return "分歧炸板"
    return "换手可观察"


def build_fallback_analysis(
    sentiment: Dict[str, Any],
    top_concepts: List[Dict[str, Any]],
    zt_items: List[Dict[str, Any]],
    qs_items: List[Dict[str, Any]],
    news_items: List[Dict[str, Any]],
    reason: str = "",
) -> Tuple[str, List[Dict[str, Any]]]:
    """当未配置 DEEPSEEK_API_KEY 或接口失败时，按板块涨停家数 + 概念涨幅自动规则生成题材卡片。"""
    zt_by_hybk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in zt_items:
        hybk = item.get("hybk") or "未分类"
        if hybk != "未分类":
            zt_by_hybk[hybk].append(item)

    qs_by_hybk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in qs_items:
        hybk = item.get("hybk") or "未分类"
        if hybk != "未分类":
            qs_by_hybk[hybk].append(item)

    hybk_counts = Counter({k: len(v) for k, v in zt_by_hybk.items()})
    themes: List[Dict[str, Any]] = []
    used_names = set()

    def _match_news(keyword: str) -> str:
        tokens = [t for t in re.split(r"[/、\s]+", keyword) if len(t) >= 2]
        for n in news_items:
            txt = n.get("text", "")
            if any(tk in txt for tk in tokens):
                return txt[:72] + ("..." if len(txt) > 72 else "")
        return ""

    # 1. 先按涨停集中行业生成情绪/趋势共振题材
    for hybk, cnt in hybk_counts.most_common(4):
        if len(themes) >= 3:
            break
        used_names.add(hybk)
        hy_zt = zt_by_hybk[hybk]
        hy_qs = qs_by_hybk.get(hybk, [])
        max_h_lbc = max((x["lbc"] for x in hy_zt), default=1)

        leaders: List[Dict[str, str]] = []
        seen_codes = set()
        for st in hy_zt[:3]:
            if st["code"] in seen_codes:
                continue
            seen_codes.add(st["code"])
            leaders.append(
                {
                    "code": st["code"],
                    "name": st["name"],
                    "role": f"{st['lbc']}板前排" if st["lbc"] >= 2 else "首板领涨",
                    "tradability": _infer_zt_tradability(st),
                }
            )
        for st in hy_qs:
            if len(leaders) >= 4:
                break
            if st["code"] in seen_codes:
                continue
            seen_codes.add(st["code"])
            leaders.append(
                {
                    "code": st["code"],
                    "name": st["name"],
                    "role": "趋势中军",
                    "tradability": "未封板弹性" if st["zdp"] < 9.5 else "换手可观察",
                }
            )

        matched_news = _match_news(hybk)
        catalyst = (
            f"快讯催化：{matched_news}"
            if matched_news
            else f"板块涨停 {cnt} 家（最高 {max_h_lbc} 连板），强势股池共振 {len(hy_qs)} 只。"
        )
        style = "情绪连板" if max_h_lbc >= 3 else ("产业趋势" if len(hy_qs) >= 2 else "消息驱动")
        sustainability = "短期波段" if (cnt >= 4 or len(hy_qs) >= 2) else "一日游风险"
        risk_note = (
            "高标缩量一致性强，切忌追高接力，仅观察换手分歧后的低吸机会。"
            if max_h_lbc >= 3
            else "规则引擎自动汇总，注意板块轮动节奏，严守 -6%~7% 硬止损。"
        )
        themes.append(
            {
                "name": hybk,
                "style": style,
                "sustainability": sustainability,
                "catalyst": catalyst,
                "leaders": leaders[:4],
                "risk_note": risk_note,
            }
        )

    # 2. 用涨幅靠前的概念板块补足至 3~4 张卡片
    for concept in top_concepts:
        if len(themes) >= 4:
            break
        cname = concept.get("name", "").strip()
        if not cname or cname in used_names:
            continue
        used_names.add(cname)

        leaders = []
        l_code = concept.get("leader_code", "")
        l_name = concept.get("leader_name", "")
        l_chg = _safe_float(concept.get("leader_change_pct"), 0.0)
        if l_name:
            leaders.append(
                {
                    "code": l_code or "—",
                    "name": l_name,
                    "role": "概念领涨",
                    "tradability": "换手可观察" if l_chg >= 9.5 else "未封板弹性",
                }
            )

        # 补充名称/行业相关的强势中军股
        for st in qs_items:
            if len(leaders) >= 3:
                break
            if st["code"] == l_code:
                continue
            if st["hybk"] in cname or cname[:2] in st["hybk"]:
                leaders.append(
                    {
                        "code": st["code"],
                        "name": st["name"],
                        "role": "趋势中军",
                        "tradability": "未封板弹性",
                    }
                )

        matched_news = _match_news(cname)
        catalyst = (
            f"快讯催化：{matched_news}"
            if matched_news
            else f"新浪概念板块涨幅 +{concept['change_pct']:.2f}%，板块成交额 {concept['turnover_yi']:.1f} 亿元。"
        )
        themes.append(
            {
                "name": cname,
                "style": "产业趋势" if concept["turnover_yi"] >= 200 else "消息驱动",
                "sustainability": "短期波段" if concept["change_pct"] >= 3.0 else "一日游风险",
                "catalyst": catalyst,
                "leaders": leaders,
                "risk_note": "概念题材轮动较快，需确认成交额持续性，不追脉冲高点。",
            }
        )

    top_names = [t["name"] for t in themes[:3]]
    top_names_txt = "、".join(top_names) if top_names else "暂无显著共振主线"
    fallback_note = f"（规则降级模式：{reason}）" if reason else "（规则降级模式）"
    summary = (
        f"当日涨停 {sentiment['zt_count']} 家、炸板 {sentiment['zb_count']} 家，"
        f"封板率 {sentiment['seal_rate_pct']:.1f}%，最高 {sentiment['max_lbc']} 连板"
        f"（{sentiment['mood_label']}）；资金相对聚焦 {top_names_txt}。{fallback_note}"
    )
    return summary, themes


def _build_deepseek_messages(
    market_date: str,
    slot_label: str,
    sentiment: Dict[str, Any],
    news_items: List[Dict[str, Any]],
    top_concepts: List[Dict[str, Any]],
    zt_items: List[Dict[str, Any]],
    qs_items: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    system_prompt = (
        "你是资深 A 股短线题材与产业趋势情报分析师，服务于一个严格隔离的 1.5 万手瘾沙盒观察雷达。"
        "你必须同时扫描「纯情绪连板」和「产业/科技趋势题材」，避免遗漏无涨停但走趋势的中军/弹性主线。"
        "请只依据提供的客观行情和快讯事实输出严格 JSON，不得编造不存在的股票代码或未出现的利好消息。"
        "返回 JSON 顶层字段必须且仅包含：\n"
        "{\n"
        '  "market_summary": "1~2句总结当日主线与资金风格",\n'
        '  "themes": [\n'
        "    {\n"
        '      "name": "题材名称",\n'
        '      "style": "情绪连板 或 产业趋势 或 消息驱动",\n'
        '      "sustainability": "一日游风险 或 短期波段 或 产业/政策级",\n'
        '      "catalyst": "一句话催化逻辑，尽量引用输入中的具体快讯或盘面事实",\n'
        '      "leaders": [\n'
        '        {"code": "6位代码", "name": "股票简称", "role": "前排连板/趋势中军/弹性龙头", "tradability": "一字难买/换手可观察/未封板弹性"}\n'
        "      ],\n"
        '      "risk_note": "追高/接力/分歧风险提示"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "要求 themes 包含 3~4 个共振热点题材，每个题材 leaders 包含 2~4 只核心标的。"
    )

    # 压缩快讯摘要
    news_lines = [
        f"- [{n.get('time', '')}] {n.get('text', '')[:110]}"
        for n in news_items[:25]
    ]
    concept_lines = [
        f"- {c['name']}: 涨幅{c['change_pct']:+.2f}%, 成交额{c['turnover_yi']:.1f}亿, "
        f"领涨 {c['leader_name']}({c['leader_code']}) {c['leader_change_pct']:+.2f}%"
        for c in top_concepts[:12]
    ]

    # 连板梯队 + 涨停行业分布
    hybk_counter = Counter(x["hybk"] for x in zt_items if x.get("hybk"))
    hybk_summary = ", ".join(f"{k}({v}家)" for k, v in hybk_counter.most_common(8)) or "无"
    zt_lines = [
        f"- {x['code']} {x['name']} | {x['lbc']}连板 | 行业:{x['hybk']} | 首封:{x['fbt']} | "
        f"封单:{x['fund_yi']:.2f}亿 | 炸板:{x['zbc']}次 | 换手:{x['hs']:.1f}%"
        for x in zt_items[:25]
    ]
    qs_lines = [
        f"- {x['code']} {x['name']} | 涨幅:{x['zdp']:+.2f}% | 行业:{x['hybk']} | "
        f"成交额:{x['amount_yi']:.1f}亿 | 流通:{x['ltsz_yi']:.0f}亿"
        + (f" | {x['zttj']}" if x.get("zttj") else "")
        for x in qs_items[:20]
    ]

    user_content = (
        f"数据交易日：{market_date}（时段：{slot_label}）\n"
        f"情绪温度计：涨停 {sentiment['zt_count']} 家，炸板 {sentiment['zb_count']} 家，"
        f"封板率 {sentiment['seal_rate_pct']:.1f}%，最高 {sentiment['max_lbc']} 连板（{sentiment['mood_label']}）。\n"
        f"涨停行业分布 Top8：{hybk_summary}\n\n"
        f"【1. 新浪概念板块涨幅 Top12】\n" + ("\n".join(concept_lines) or "无数据") + "\n\n"
        f"【2. 东财涨停连板梯队（前25）】\n" + ("\n".join(zt_lines) or "无数据") + "\n\n"
        f"【3. 东财强势中军/趋势股池（前20）】\n" + ("\n".join(qs_lines) or "无数据") + "\n\n"
        f"【4. 最新高相关财经快讯】\n" + ("\n".join(news_lines) or "无数据")
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _normalize_deepseek_result(raw_obj: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    if not isinstance(raw_obj, dict):
        raise ValueError("DeepSeek response is not a JSON object")

    summary = str(raw_obj.get("market_summary") or "").strip()
    raw_themes = raw_obj.get("themes")
    if not summary or not isinstance(raw_themes, list) or not raw_themes:
        raise ValueError("DeepSeek response missing required market_summary or themes")

    normalized_themes: List[Dict[str, Any]] = []
    for item in raw_themes[:4]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        style = str(item.get("style") or "消息驱动").strip()
        if style not in VALID_STYLES:
            if "连板" in style or "情绪" in style:
                style = "情绪连板"
            elif "产业" in style or "趋势" in style:
                style = "产业趋势"
            else:
                style = "消息驱动"

        sustainability = str(item.get("sustainability") or "短期波段").strip()
        if sustainability not in VALID_SUSTAINABILITIES:
            if "一日游" in sustainability:
                sustainability = "一日游风险"
            elif "产业" in sustainability or "政策" in sustainability:
                sustainability = "产业/政策级"
            else:
                sustainability = "短期波段"

        catalyst = str(item.get("catalyst") or "").strip() or "盘面资金与消息面共振驱动。"
        risk_note = str(item.get("risk_note") or "").strip() or "谨防高位分歧回撤，严守纪律止损。"

        leaders: List[Dict[str, str]] = []
        raw_leaders = item.get("leaders")
        if isinstance(raw_leaders, list):
            for ld in raw_leaders[:4]:
                if not isinstance(ld, dict):
                    continue
                l_name = str(ld.get("name") or "").strip()
                l_code = _strip_market_prefix(ld.get("code"))
                if not l_name:
                    continue
                leaders.append(
                    {
                        "code": l_code or "—",
                        "name": l_name,
                        "role": str(ld.get("role") or "核心标的").strip(),
                        "tradability": str(ld.get("tradability") or "换手可观察").strip(),
                    }
                )

        normalized_themes.append(
            {
                "name": name,
                "style": style,
                "sustainability": sustainability,
                "catalyst": catalyst,
                "leaders": leaders,
                "risk_note": risk_note,
            }
        )

    if not normalized_themes:
        raise ValueError("DeepSeek response contained zero valid themes")

    return summary, normalized_themes


def call_deepseek_analysis(
    market_date: str,
    slot_label: str,
    sentiment: Dict[str, Any],
    news_items: List[Dict[str, Any]],
    top_concepts: List[Dict[str, Any]],
    zt_items: List[Dict[str, Any]],
    qs_items: List[Dict[str, Any]],
    session: Optional[requests.Session] = None,
    timeout: int = DEEPSEEK_TIMEOUT,
) -> Tuple[bool, str, List[Dict[str, Any]], Dict[str, Any]]:
    """调用 DeepSeek chat completions 生成热点共振 JSON；无 Key 或失败时自动降级。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        summary, themes = build_fallback_analysis(
            sentiment, top_concepts, zt_items, qs_items, news_items, reason="未配置 DEEPSEEK_API_KEY"
        )
        return False, summary, themes, {"ok": False, "enabled": False, "error": "missing_api_key"}

    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip() or DEFAULT_DEEPSEEK_BASE_URL
    base_url = base_url.rstrip("/")
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    messages = _build_deepseek_messages(
        market_date, slot_label, sentiment, news_items, top_concepts, zt_items, qs_items
    )
    payload = {
        "model": "deepseek-chat",
        "messages": messages,
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
        "max_tokens": 1600,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    client = session or requests
    try:
        resp = client.post(endpoint, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise ValueError("Empty choices in DeepSeek response")
        content = str(choices[0].get("message", {}).get("content") or "").strip()
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        parsed = json.loads(content)
        summary, themes = _normalize_deepseek_result(parsed)
        return True, summary, themes, {"ok": True, "enabled": True, "model": "deepseek-chat", "error": ""}
    except Exception as exc:
        err_msg = str(exc)[:200]
        summary, themes = build_fallback_analysis(
            sentiment, top_concepts, zt_items, qs_items, news_items, reason="DeepSeek 调用异常已自动降级"
        )
        return False, summary, themes, {"ok": False, "enabled": False, "error": err_msg}


def atomic_write_json(output_path: Path, payload: Dict[str, Any]) -> None:
    """以临时文件 + os.replace 原子写入 JSON，防止半截文件污染静态站点。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hot_radar_", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_name, output_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def normalize_topic_name(name: Any) -> str:
    """基础归一化主线/概念名：统一全角括号、去除空白并转为小写，用于跨日连榜匹配。"""
    s = str(name or "").strip()
    if not s:
        return ""
    s = s.replace("（", "(").replace("）", ")")
    s = re.sub(r"\s+", "", s).lower()
    return s


def _is_valid_iso_date(val: Any) -> bool:
    s = str(val or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return False
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _clean_name_list(raw_items: Any, limit: Optional[int] = None) -> List[str]:
    if not isinstance(raw_items, list):
        return []
    result: List[str] = []
    seen_norm = set()
    for item in raw_items:
        raw_name = item.get("name") if isinstance(item, dict) else item
        name = str(raw_name or "").strip()
        norm = normalize_topic_name(name)
        if not name or not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        result.append(name)
        if limit is not None and len(result) >= limit:
            break
    return result


def load_hot_radar_history(history_path: Path) -> List[Dict[str, Any]]:
    """读取近 5 日主线历史快照；若文件不存在或损坏则优雅降级返回空列表。"""
    try:
        if not history_path.exists() or history_path.stat().st_size == 0:
            return []
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    raw_days = raw.get("days") if isinstance(raw, dict) else raw
    if not isinstance(raw_days, list):
        return []

    by_date: Dict[str, Dict[str, Any]] = {}
    for entry in raw_days:
        if not isinstance(entry, dict):
            continue
        m_date = str(entry.get("market_date") or "").strip()
        if not _is_valid_iso_date(m_date):
            continue
        by_date[m_date] = {
            "market_date": m_date,
            "slot_label": str(entry.get("slot_label") or "").strip(),
            "themes": _clean_name_list(entry.get("themes")),
            "top_concepts": _clean_name_list(entry.get("top_concepts"), limit=HISTORY_TOP_CONCEPTS_LIMIT),
            "zt_count": max(0, _safe_int(entry.get("zt_count"), 0)),
            "seal_rate": round(_safe_float(entry.get("seal_rate"), 0.0), 1),
        }

    return [by_date[d] for d in sorted(by_date.keys())]


def build_history_snapshot(payload: Dict[str, Any]) -> Dict[str, Any]:
    """从完整热点雷达 payload 提炼单日极简历史快照。"""
    sentiment = payload.get("sentiment") if isinstance(payload.get("sentiment"), dict) else {}
    return {
        "market_date": str(payload.get("market_date") or "").strip(),
        "slot_label": str(payload.get("slot_label") or "").strip(),
        "themes": _clean_name_list(payload.get("themes")),
        "top_concepts": _clean_name_list(
            payload.get("top_concepts"), limit=HISTORY_TOP_CONCEPTS_LIMIT
        ),
        "zt_count": max(0, _safe_int(sentiment.get("zt_count"), 0)),
        "seal_rate": round(_safe_float(sentiment.get("seal_rate_pct"), 0.0), 1),
    }


def update_hot_radar_history(
    history_days: List[Dict[str, Any]],
    snapshot: Dict[str, Any],
    max_days: int = HISTORY_MAX_DAYS,
) -> List[Dict[str, Any]]:
    """按 market_date 幂等覆盖并滚动保留最近 max_days 个交易日快照（纯函数）。"""
    by_date: Dict[str, Dict[str, Any]] = {}
    for entry in history_days:
        if not isinstance(entry, dict):
            continue
        m_date = str(entry.get("market_date") or "").strip()
        if _is_valid_iso_date(m_date):
            by_date[m_date] = dict(entry)

    snap_date = str(snapshot.get("market_date") or "").strip()
    if _is_valid_iso_date(snap_date):
        by_date[snap_date] = {
            "market_date": snap_date,
            "slot_label": str(snapshot.get("slot_label") or "").strip(),
            "themes": _clean_name_list(snapshot.get("themes")),
            "top_concepts": _clean_name_list(
                snapshot.get("top_concepts"), limit=HISTORY_TOP_CONCEPTS_LIMIT
            ),
            "zt_count": max(0, _safe_int(snapshot.get("zt_count"), 0)),
            "seal_rate": round(_safe_float(snapshot.get("seal_rate"), 0.0), 1),
        }

    ordered = [by_date[d] for d in sorted(by_date.keys())]
    limit = max(1, int(max_days))
    return ordered[-limit:]


def compute_streak_days(
    name: str,
    market_date: str,
    history_days: List[Dict[str, Any]],
    field: str = "themes",
) -> int:
    """计算主线或概念截至 market_date 的连续上榜交易日数（含当日，至少为 1）。"""
    norm_target = normalize_topic_name(name)
    if not norm_target or not _is_valid_iso_date(market_date):
        return 1

    prior_days = sorted(
        (
            d
            for d in history_days
            if isinstance(d, dict)
            and _is_valid_iso_date(d.get("market_date"))
            and str(d["market_date"]).strip() < market_date
        ),
        key=lambda x: str(x["market_date"]).strip(),
        reverse=True,
    )

    streak = 1
    for day in prior_days:
        day_names = {
            normalize_topic_name(x) for x in (day.get(field) or []) if normalize_topic_name(x)
        }
        if norm_target in day_names:
            streak += 1
        else:
            break
    return streak


def apply_streak_days(
    payload: Dict[str, Any],
    history_days: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """基于历史记录为 payload 中的 themes 与 top_concepts 逐项写入 streak_days。"""
    market_date = str(payload.get("market_date") or "").strip()
    for theme in payload.get("themes") or []:
        if isinstance(theme, dict):
            theme["streak_days"] = compute_streak_days(
                str(theme.get("name") or ""),
                market_date,
                history_days,
                field="themes",
            )
    for concept in payload.get("top_concepts") or []:
        if isinstance(concept, dict):
            concept["streak_days"] = compute_streak_days(
                str(concept.get("name") or ""),
                market_date,
                history_days,
                field="top_concepts",
            )
    return payload


def save_hot_radar_history(
    history_path: Path,
    history_days: List[Dict[str, Any]],
    updated_at: str = "",
    max_days: int = HISTORY_MAX_DAYS,
) -> None:
    """原子保存近 5 日主线精简历史文件。"""
    limit = max(1, int(max_days))
    atomic_write_json(
        history_path,
        {
            "updated_at": updated_at,
            "max_days": limit,
            "days": history_days[-limit:],
        },
    )


def generate_hot_radar_data(
    now_dt: Optional[datetime] = None,
    override_date: Optional[str] = None,
    session: Optional[requests.Session] = None,
    history_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """执行完整的大 A 热点雷达只读采集与分析，返回待落盘 JSON 字典。"""
    cur_dt = now_dt or _now_bj()
    if cur_dt.tzinfo is None:
        cur_dt = cur_dt.replace(tzinfo=BJ_TZ)
    else:
        cur_dt = cur_dt.astimezone(BJ_TZ)

    if override_date:
        clean_date = override_date.replace("-", "").strip()
        base_date = datetime.strptime(clean_date, "%Y%m%d").date()
    else:
        base_date = cur_dt.date()

    today_bj = base_date.strftime("%Y-%m-%d")
    slot_label = get_slot_label(cur_dt)

    news_items, st_news = fetch_sina_news(session=session)
    top_concepts, st_concepts = fetch_sina_concepts(session=session)
    market_date, zt_count, zt_items, st_zt = fetch_eastmoney_zt_with_lookback(
        base_date=base_date, session=session
    )
    _, qs_items, st_qs = fetch_eastmoney_qs_pool(market_date_iso=market_date, session=session)
    zb_count, _, st_zb = fetch_eastmoney_zb_pool(market_date_iso=market_date, session=session)

    sentiment = compute_sentiment(zt_count=zt_count, zb_count=zb_count, zt_items=zt_items)
    ai_enabled, market_summary, themes, st_ai = call_deepseek_analysis(
        market_date=market_date,
        slot_label=slot_label,
        sentiment=sentiment,
        news_items=news_items,
        top_concepts=top_concepts,
        zt_items=zt_items,
        qs_items=qs_items,
        session=session,
    )

    is_non_trading_day = bool(market_date != today_bj)
    payload: Dict[str, Any] = {
        "updated_at": cur_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "slot_label": slot_label,
        "market_date": market_date,
        "is_non_trading_day": is_non_trading_day,
        "sentiment": sentiment,
        "ai_enabled": ai_enabled,
        "market_summary": market_summary,
        "themes": themes,
        "top_concepts": top_concepts,
        "latest_news": news_items[:10],
        "source_status": {
            "sina_news": st_news,
            "sina_concepts": st_concepts,
            "eastmoney_zt": st_zt,
            "eastmoney_qs": st_qs,
            "eastmoney_zb": st_zb,
            "deepseek": st_ai,
        },
    }

    history_days = load_hot_radar_history(history_path) if history_path is not None else []
    apply_streak_days(payload, history_days)

    if history_path is not None and (themes or top_concepts or zt_count > 0) and _is_valid_iso_date(market_date):
        try:
            snapshot = build_history_snapshot(payload)
            updated_history = update_hot_radar_history(
                history_days, snapshot, max_days=HISTORY_MAX_DAYS
            )
            save_hot_radar_history(
                history_path,
                updated_history,
                updated_at=payload["updated_at"],
                max_days=HISTORY_MAX_DAYS,
            )
        except Exception:
            pass

    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="大 A 热点雷达（仅限 1.5 万手瘾沙盒）只读情报生成脚本")
    parser.add_argument(
        "--output",
        default="docs/hot_radar.json",
        help="输出 JSON 路径（默认 docs/hot_radar.json）",
    )
    parser.add_argument(
        "--history",
        default=None,
        help="近 5 日主线历史 JSON 路径（默认与 --output 同目录的 hot_radar_history.json）",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="可选指定基准日期（YYYYMMDD 或 YYYY-MM-DD），默认使用北京时间当日",
    )
    args = parser.parse_args(argv)

    output_path = Path(args.output)
    history_path = Path(args.history) if args.history else (output_path.parent / "hot_radar_history.json")
    try:
        payload = generate_hot_radar_data(override_date=args.date, history_path=history_path)
    except Exception as exc:
        now_dt = _now_bj()
        fallback_date = now_dt.strftime("%Y-%m-%d")
        payload = {
            "updated_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "slot_label": get_slot_label(now_dt),
            "market_date": fallback_date,
            "is_non_trading_day": False,
            "sentiment": {
                "zt_count": 0,
                "zb_count": 0,
                "seal_rate_pct": 0.0,
                "max_lbc": 0,
                "mood_label": "冰点防守",
            },
            "ai_enabled": False,
            "market_summary": f"热点雷达运行遇到未预期异常，已输出空降级快照（{str(exc)[:120]}）。",
            "themes": [],
            "top_concepts": [],
            "latest_news": [],
            "source_status": {
                "fatal_fallback": {"ok": False, "error": str(exc)[:200]},
            },
        }

    atomic_write_json(output_path, payload)
    print(
        f"[hot_radar] wrote {output_path} | date={payload['market_date']} "
        f"| closed={payload.get('is_non_trading_day', False)} "
        f"| slot={payload['slot_label']} | zt={payload['sentiment']['zt_count']} "
        f"| zb={payload['sentiment']['zb_count']} | ai={payload['ai_enabled']} "
        f"| themes={len(payload['themes'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
