import contextlib
import io
import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd

import check_holdings as ch
import monitor


def make_daily_df(
    closes: List[float],
    *,
    highs: Optional[List[float]] = None,
    lows: Optional[List[float]] = None,
    opens: Optional[List[float]] = None,
    volumes: Optional[List[float]] = None,
    start: date = date(2026, 6, 1),
) -> pd.DataFrame:
    """构造离线 mock 日线 DataFrame（工作日递增日期）。"""
    n = len(closes)
    dates: List[str] = []
    cur = start
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)

    c_arr = [float(x) for x in closes]
    o_arr = [float(x) for x in opens] if opens is not None else list(c_arr)
    h_arr = [float(x) for x in highs] if highs is not None else [c * 1.01 for c in c_arr]
    l_arr = [float(x) for x in lows] if lows is not None else [c * 0.99 for c in c_arr]
    v_arr = [float(x) for x in volumes] if volumes is not None else [1_000_000.0] * n

    return pd.DataFrame(
        {
            "ts": dates,
            "open": o_arr,
            "high": h_arr,
            "low": l_arr,
            "close": c_arr,
            "volume": v_arr,
        }
    )


class TestIndicatorCalculations(unittest.TestCase):
    def test_ema_atr_lows_and_deviations_match_exact_formulas(self) -> None:
        # 构造 80 根日线，并在第 5 根(窗口外)、第 30 根(60日窗内)、第 70 根(20日窗内)放置特定低点
        n = 80
        closes = [100.0 + i * 0.5 for i in range(n)]
        highs = [c + 2.0 for c in closes]
        lows = [c - 2.0 for c in closes]
        # 窗口外极低点（索引 5，不在最近 60 根内）
        lows[5] = 50.0
        # 60 日窗内最低点（索引 30 -> 距末位 50 根，属于最近 60 根但不属于最近 20 根）
        lows[30] = 88.0
        # 20 日窗内最低点（索引 70 -> 距末位 10 根，属于最近 20 根）
        lows[70] = 125.0
        # 制造一个跳空缺口，检验 True Range 是否取 max(H-L, |H-prevC|, |L-prevC|)
        closes[-1] = 148.0
        highs[-1] = 150.0
        lows[-1] = 146.0

        df = make_daily_df(closes, highs=highs, lows=lows)
        ind = ch.compute_daily_indicators(df)

        # 与 pandas / monitor.compute_indicators 对齐验证
        cfg = monitor.load_config()
        mon_df = monitor.compute_indicators(df, cfg)
        expected_ema10 = float(mon_df["ema_fast"].iloc[-1])
        expected_ema20 = float(mon_df["ema_mid"].iloc[-1])
        expected_ema60 = float(mon_df["ema_slow"].iloc[-1])
        expected_atr14 = float(mon_df["atr"].iloc[-1])

        self.assertAlmostEqual(ind.price, 148.0, places=6)
        self.assertAlmostEqual(ind.ema10, expected_ema10, places=6)
        self.assertAlmostEqual(ind.ema20, expected_ema20, places=6)
        self.assertAlmostEqual(ind.ema60, expected_ema60, places=6)
        self.assertAlmostEqual(ind.atr14, expected_atr14, places=6)
        self.assertAlmostEqual(ind.atr14_pct, expected_atr14 / 148.0 * 100.0, places=6)

        # 验证 20 日低点与 60 日低点严格按窗口截取
        self.assertAlmostEqual(ind.low_20, 125.0, places=6)
        self.assertIsNotNone(ind.low_60)
        self.assertAlmostEqual(ind.low_60, 88.0, places=6)

        # 验证偏离与距离百分比
        self.assertAlmostEqual(ind.dev_ema20_pct, (148.0 - expected_ema20) / expected_ema20 * 100.0, places=6)
        self.assertAlmostEqual(ind.dev_ema60_pct, (148.0 - expected_ema60) / expected_ema60 * 100.0, places=6)
        self.assertAlmostEqual(ind.dist_low20_pct, (148.0 - 125.0) / 125.0 * 100.0, places=6)
        self.assertIsNotNone(ind.dist_low60_pct)
        self.assertAlmostEqual(ind.dist_low60_pct, (148.0 - 88.0) / 88.0 * 100.0, places=6)
        self.assertEqual(ind.bars_count, 80)

    def test_short_history_sets_low60_none_and_flags_tag(self) -> None:
        df = make_daily_df([10.0 + i * 0.1 for i in range(30)])
        ind = ch.compute_daily_indicators(df)
        self.assertIsNone(ind.low_60)
        self.assertIsNone(ind.dist_low60_pct)
        self.assertAlmostEqual(ind.low_20, float(df["low"].tail(20).min()), places=6)

        tags = ch.evaluate_holding_risk_tags(ind, weight_pct=10.0, pnl_pct=5.0)
        self.assertIn("历史K线不足60日", tags)


class TestPortfolioAggregationAndBenchmark(unittest.TestCase):
    def test_weights_pnl_sorting_and_benchmark_dedup_cache(self) -> None:
        book = ch.parse_holdings_data(
            {
                "cash": 20000.0,
                "holdings": [
                    {"code": "510300", "name": "沪深300ETF", "shares": 10000, "cost": 4.0},
                    {"code": "600519", "name": "贵州茅台", "shares": 100, "cost": 1000.0},
                    # 同一标的拆两笔，应自动合并为 200 股、均价 1050
                    {"code": "sh600519", "name": "贵州茅台", "shares": 100, "cost": 1100.0},
                ],
            },
            source_path="mock.json",
        )
        self.assertEqual(len(book.holdings), 2)
        self.assertEqual(book.holdings[1].shares, 200.0)
        self.assertAlmostEqual(book.holdings[1].cost, 1050.0, places=6)

        # 510300 稳步上涨至 5.0（市值 50,000）
        df_300 = make_daily_df([3.8 + i * 0.015 for i in range(80)] + [5.0])
        # 600519 下跌至 900.0（市值 180,000）
        df_mt = make_daily_df([1200.0 - i * 3.0 for i in range(80)] + [900.0])

        call_counts: Dict[str, int] = {}

        def mock_fetcher(code: str, asset_type: str, bars: int) -> Tuple[Optional[pd.DataFrame], str]:
            call_counts[code] = call_counts.get(code, 0) + 1
            if code == "510300":
                return df_300, "mock"
            if code == "600519":
                return df_mt, "mock"
            return None, "not found"

        report = ch.analyze_holdings_report(book, fetcher=mock_fetcher, sleep_sec=0.0)

        # 510300 既是基准又是持仓，应只拉取一次
        self.assertEqual(call_counts["510300"], 1)
        self.assertEqual(call_counts["600519"], 1)

        # 市值与权重汇总：cash=20,000, 510300=50,000, 600519=180,000 => 总资产 250,000
        self.assertAlmostEqual(report.total_market_value, 230000.0, places=4)
        self.assertAlmostEqual(report.total_equity, 250000.0, places=4)
        self.assertAlmostEqual(report.cash_weight_pct, 8.0, places=4)
        self.assertAlmostEqual(report.equity_position_pct, 92.0, places=4)

        # 成本：510300=40,000, 600519=210,000 => 总成本 250,000，总浮盈亏 -20,000 (-8%)
        self.assertAlmostEqual(report.total_cost_value, 250000.0, places=4)
        self.assertAlmostEqual(report.total_pnl_amount, -20000.0, places=4)
        self.assertAlmostEqual(report.total_pnl_pct, -8.0, places=4)

        # 排序按仓位降序：600519 (72%) 在前，510300 (20%) 在后
        self.assertEqual(report.holdings[0].holding.code, "600519")
        self.assertAlmostEqual(report.holdings[0].weight_pct, 72.0, places=4)
        self.assertEqual(report.holdings[1].holding.code, "510300")
        self.assertAlmostEqual(report.holdings[1].weight_pct, 20.0, places=4)

        weight_sum = sum(h.weight_pct for h in report.holdings if h.weight_pct is not None)
        self.assertAlmostEqual(weight_sum + report.cash_weight_pct, 100.0, places=6)

        # 510300 稳步上涨 => 多头强势
        self.assertEqual(report.benchmark.trend_code, "BULL_STRONG")
        # 总仓位 92% > 90% => 触发组合级现金缓冲偏低提示
        self.assertIn("总仓位>90%(现金缓冲偏低)", report.portfolio_risk_tags)

    def test_empty_holdings_and_zero_cash_no_zero_division(self) -> None:
        df_300 = make_daily_df([4.0 + i * 0.01 for i in range(70)])
        book = ch.parse_holdings_data({"cash": 0.0, "holdings": []})
        report = ch.analyze_holdings_report(
            book, fetcher=lambda c, t, b: (df_300, "mock"), sleep_sec=0.0
        )
        self.assertEqual(report.total_equity, 0.0)
        self.assertEqual(report.cash_weight_pct, 0.0)
        self.assertEqual(report.equity_position_pct, 0.0)
        self.assertEqual(report.total_pnl_pct, 0.0)
        self.assertIn("当前空仓", ch.format_text_report(report))
        self.assertIn("当前空仓", ch.format_markdown_report(report))

    def test_partial_fetch_failure_is_gracefully_reported(self) -> None:
        book = ch.parse_holdings_data(
            {
                "cash": 50000.0,
                "holdings": [
                    {"code": "510300", "name": "沪深300ETF", "shares": 10000, "cost": 4.0},
                    {"code": "000001", "name": "平安银行", "shares": 1000, "cost": 12.0},
                ],
            }
        )
        df_300 = make_daily_df([4.0 + i * 0.01 for i in range(70)])

        def fetcher(code: str, asset_type: str, bars: int) -> Tuple[Optional[pd.DataFrame], str]:
            if code == "510300":
                return df_300, "mock"
            return None, "腾讯:超时 | 新浪:超时"

        report = ch.analyze_holdings_report(book, fetcher=fetcher, sleep_sec=0.0)
        self.assertEqual(len(report.holdings), 2)
        self.assertTrue(report.holdings[0].data_ok)
        self.assertFalse(report.holdings[1].data_ok)
        self.assertIn("行情拉取失败", report.holdings[1].risk_tags)
        self.assertIn("1只持仓行情拉取失败", report.portfolio_risk_tags)


class TestRiskTagsAndBenchmarkTrends(unittest.TestCase):
    def _make_ind(
        self,
        *,
        price: float,
        ema10: float,
        ema20: float,
        ema60: float,
        low_20: float,
        low_60: Optional[float] = 80.0,
        bars_count: int = 100,
    ) -> ch.DailyIndicators:
        dev20 = (price - ema20) / ema20 * 100.0
        dev60 = (price - ema60) / ema60 * 100.0
        dist20 = (price - low_20) / low_20 * 100.0
        dist60 = ((price - low_60) / low_60 * 100.0) if low_60 is not None else None
        return ch.DailyIndicators(
            as_of_date="2026-12-24",
            bars_count=bars_count,
            price=price,
            ema10=ema10,
            ema20=ema20,
            ema60=ema60,
            atr14=2.0,
            atr14_pct=2.0 / price * 100.0,
            low_20=low_20,
            low_60=low_60,
            dev_ema20_pct=dev20,
            dev_ema60_pct=dev60,
            dist_low20_pct=dist20,
            dist_low60_pct=dist60,
        )

    def test_holding_risk_tags_all_major_rules(self) -> None:
        # 触发：单票仓位>25%、跌破EMA60、跌破EMA20、距20日低点<2%、距60日低点<3%、均线空头排列、浮亏>10%
        ind = self._make_ind(
            price=81.0,
            ema10=83.0,
            ema20=86.0,
            ema60=92.0,
            low_20=80.0,   # dist = +1.25% < 2%
            low_60=79.5,   # dist = +1.89% < 3%
        )
        tags = ch.evaluate_holding_risk_tags(ind, weight_pct=28.5, pnl_pct=-12.3)
        for expected in (
            "单票仓位>25%",
            "跌破EMA60",
            "跌破EMA20",
            "距20日低点<2%",
            "距60日低点<3%",
            "均线空头排列",
            "浮亏>10%",
        ):
            self.assertIn(expected, tags)

    def test_holding_healthy_no_risk_tags_and_boundary_checks(self) -> None:
        # 边界值测试：仓位恰好 25.0% 不触发 >25%，距20日低点恰好 2.0% 不触发 <2%
        ind = self._make_ind(
            price=102.0,
            ema10=101.0,
            ema20=100.0,
            ema60=95.0,
            low_20=100.0,  # dist = +2.0%
            low_60=90.0,   # dist = +13.33%
        )
        tags = ch.evaluate_holding_risk_tags(ind, weight_pct=25.0, pnl_pct=4.5)
        self.assertEqual(tags, [])

    def test_overextended_ema20_tag(self) -> None:
        ind = self._make_ind(
            price=115.0,
            ema10=106.0,
            ema20=100.0,  # +15% >= 12%
            ema60=90.0,
            low_20=95.0,
            low_60=85.0,
        )
        tags = ch.evaluate_holding_risk_tags(ind, weight_pct=15.0, pnl_pct=15.0)
        self.assertIn("偏离EMA20>+12%(短线乖离)", tags)

    def test_benchmark_trend_states_and_bear_portfolio_alert(self) -> None:
        b_bull = ch.evaluate_benchmark_trend(
            self._make_ind(price=4.5, ema10=4.4, ema20=4.3, ema60=4.1, low_20=4.2, low_60=4.0)
        )
        self.assertEqual(b_bull.trend_code, "BULL_STRONG")

        b_pullback = ch.evaluate_benchmark_trend(
            self._make_ind(price=4.2, ema10=4.25, ema20=4.3, ema60=4.0, low_20=4.1, low_60=3.9)
        )
        self.assertEqual(b_pullback.trend_code, "PULLBACK")

        b_rebound = ch.evaluate_benchmark_trend(
            self._make_ind(price=4.1, ema10=4.05, ema20=4.0, ema60=4.3, low_20=3.9, low_60=3.8)
        )
        self.assertEqual(b_rebound.trend_code, "REBOUND")

        b_bear = ch.evaluate_benchmark_trend(
            self._make_ind(price=3.8, ema10=3.9, ema20=4.0, ema60=4.2, low_20=3.75, low_60=3.7)
        )
        self.assertEqual(b_bear.trend_code, "BEAR")

        p_tags = ch.evaluate_portfolio_risk_tags(b_bear, equity_position_pct=65.0, failed_count=0)
        self.assertIn("大盘跌破EMA60", p_tags)
        self.assertIn("大盘空头且总仓位>50%", p_tags)

        b_unknown = ch.evaluate_benchmark_trend(None, error="网络超时")
        self.assertEqual(b_unknown.trend_code, "UNKNOWN")


class TestInputValidationAndFailover(unittest.TestCase):
    def test_normalize_a_share_code_valid_and_invalid(self) -> None:
        self.assertEqual(ch.normalize_a_share_code("510300"), "510300")
        self.assertEqual(ch.normalize_a_share_code("sh600519"), "600519")
        self.assertEqual(ch.normalize_a_share_code("300750.SZ"), "300750")
        self.assertEqual(ch.normalize_a_share_code("  bj830799 "), "830799")

        for bad in ("", "ABC", "12345", "1234567", "usAAPL", 600519, None, True):
            with self.assertRaises(ValueError):
                ch.normalize_a_share_code(bad)

    def test_parse_holdings_invalid_cases(self) -> None:
        invalid_payloads = [
            [],  # 非 dict
            {"holdings": []},  # 缺 cash
            {"cash": 1000},  # 缺 holdings
            {"cash": -100, "holdings": []},  # 负现金
            {"cash": True, "holdings": []},  # bool
            {"cash": float("nan"), "holdings": []},  # NaN
            {"cash": 1000, "holdings": "bad"},  # holdings 非 list
            {"cash": 1000, "holdings": ["not-dict"]},
            {"cash": 1000, "holdings": [{"code": "510300", "shares": 100}]},  # 缺 cost
            {"cash": 1000, "holdings": [{"code": "510300", "shares": 0, "cost": 4.0}]},  # shares <= 0
            {"cash": 1000, "holdings": [{"code": "510300", "shares": -10, "cost": 4.0}]},
            {"cash": 1000, "holdings": [{"code": "510300", "shares": 100, "cost": -1.0}]},  # cost <= 0
            {"cash": 1000, "holdings": [{"code": "510300", "shares": 100, "cost": 4.0, "name": 123}]},
            {"cash": 1000, "holdings": [{"code": "510300", "shares": 100, "cost": 4.0, "asset_type": "crypto"}]},
        ]
        for payload in invalid_payloads:
            with self.assertRaises(ValueError, msg=f"应拒绝非法输入: {payload!r}"):
                ch.parse_holdings_data(payload)

    def test_load_holdings_missing_and_corrupt_json(self) -> None:
        with self.assertRaises(FileNotFoundError):
            ch.load_holdings("/tmp/non_existent_holdings_file_987654.json")

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_json = Path(tmpdir) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                ch.load_holdings(bad_json)

    def test_compute_daily_indicators_rejects_insufficient_or_empty_df(self) -> None:
        with self.assertRaises(ValueError):
            ch.compute_daily_indicators(pd.DataFrame())
        with self.assertRaises(ValueError):
            ch.compute_daily_indicators(make_daily_df([10.0] * 10))
        with self.assertRaises(ValueError):
            ch.compute_daily_indicators(pd.DataFrame({"ts": ["2026-01-01"], "close": [10.0]}))

    def test_fetch_a_share_daily_klines_failover_tencent_to_sina(self) -> None:
        df_sina = make_daily_df([10.0 + i * 0.05 for i in range(65)])
        with patch.object(ch, "_fetch_daily_tencent", side_effect=RuntimeError("tencent down")), \
             patch.object(ch, "_fetch_daily_sina", return_value=df_sina) as mock_sina:
            df, src = ch.fetch_a_share_daily_klines("510300", "etf", bars=100)
            self.assertIsNotNone(df)
            self.assertEqual(src, "新浪")
            mock_sina.assert_called_once()


class TestCLIAndFormatting(unittest.TestCase):
    def test_cli_with_example_file_markdown_and_text_offline(self) -> None:
        example_path = Path(__file__).resolve().parent.parent / "holdings.example.json"
        self.assertTrue(example_path.exists(), "仓库应包含脱敏示例文件 holdings.example.json")

        buf_md = io.StringIO()
        with contextlib.redirect_stdout(buf_md):
            rc = ch.main(["--file", str(example_path), "--markdown", "--offline-mock"])
        self.assertEqual(rc, 0)
        md = buf_md.getvalue()
        self.assertIn("### A股/ETF 持仓体检摘要", md)
        self.assertIn("510300", md)
        self.assertIn("EMA10", md)
        self.assertIn("EMA20", md)
        self.assertIn("EMA60", md)
        self.assertIn("ATR14", md)
        self.assertIn("20日低", md)
        self.assertIn("60日低", md)
        self.assertIn("风险标签", md)

        buf_txt = io.StringIO()
        with contextlib.redirect_stdout(buf_txt):
            rc_txt = ch.main(["--file", str(example_path), "--offline-mock"])
        self.assertEqual(rc_txt, 0)
        txt = buf_txt.getvalue()
        self.assertIn("A股/ETF 实盘持仓技术面体检报告", txt)
        self.assertIn("大盘趋势", txt)
        self.assertIn("偏离EMA20", txt)
        self.assertIn("偏离EMA60", txt)

    def test_cli_returns_nonzero_on_invalid_file_or_bars(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc1 = ch.main(["--file", "/tmp/does_not_exist_12345.json"])
        self.assertEqual(rc1, 2)

        err2 = io.StringIO()
        with contextlib.redirect_stderr(err2):
            rc2 = ch.main(["--file", "holdings.example.json", "--bars", "5"])
        self.assertEqual(rc2, 2)


class TestWeChatPushAndV6Footer(unittest.TestCase):
    def setUp(self) -> None:
        self.example_path = Path(__file__).resolve().parent.parent / "holdings.example.json"
        self.book = ch.load_holdings(self.example_path)
        self.report = ch.analyze_holdings_report(
            self.book,
            benchmark_code="510300",
            fetcher=ch.make_offline_mock_fetcher(self.book),
            bars=100,
            sleep_sec=0.0,
            is_mock=False,
        )

    def test_push_success_cli_token_overrides_env_and_payload_format(self) -> None:
        """--push-token 优先于环境变量，向 PushPlus 发送 markdown 摘要，标题含日期、大盘状态与总浮盈亏。"""
        captured = {}

        class DummyResp:
            status_code = 200
            text = '{"code": 200, "msg": "ok"}'

            @staticmethod
            def json():
                return {"code": 200, "msg": "ok"}

        def fake_post(url, json=None, timeout=None):
            captured["url"] = url
            captured["json"] = json
            captured["timeout"] = timeout
            return DummyResp()

        buf_out = io.StringIO()
        with patch.dict("os.environ", {"PUSHPLUS_TOKEN": "env-token"}, clear=False), \
             patch.object(ch.requests, "post", side_effect=fake_post) as mock_post, \
             contextlib.redirect_stdout(buf_out):
            ok = ch.push_holdings_report_to_wechat(self.report, push_token="cli-token", is_offline_mock=False)

        self.assertTrue(ok)
        mock_post.assert_called_once()
        self.assertEqual(captured["url"], "https://www.pushplus.plus/send")
        self.assertEqual(captured["timeout"], 10)
        payload = captured["json"]
        self.assertEqual(payload["token"], "cli-token")
        self.assertEqual(payload["template"], "markdown")
        self.assertIn(self.report.generated_at[:10], payload["title"])
        self.assertIn(self.report.benchmark.trend_label, payload["title"])
        self.assertIn("浮盈亏", payload["title"])
        self.assertIn("### A股/ETF 持仓体检摘要", payload["content"])
        self.assertIn("微信推送成功", buf_out.getvalue())

    def test_push_falls_back_to_env_token_via_cli(self) -> None:
        """未传 --push-token 时自动读取环境变量 PUSHPLUS_TOKEN。"""
        captured = {}

        class DummyResp:
            status_code = 200
            text = '{"code": 200}'

            @staticmethod
            def json():
                return {"code": 200}

        def fake_post(url, json=None, timeout=None):
            captured["token"] = json["token"]
            return DummyResp()

        mock_fetcher = ch.make_offline_mock_fetcher(self.book)
        buf_out = io.StringIO()
        with patch.dict("os.environ", {"PUSHPLUS_TOKEN": "env-secret-123"}, clear=False), \
             patch.object(ch, "fetch_a_share_daily_klines", side_effect=mock_fetcher), \
             patch.object(ch.time, "sleep"), \
             patch.object(ch.requests, "post", side_effect=fake_post) as mock_post, \
             contextlib.redirect_stdout(buf_out):
            rc = ch.main(["--file", str(self.example_path), "--push"])

        self.assertEqual(rc, 0)
        mock_post.assert_called_once()
        self.assertEqual(captured["token"], "env-secret-123")

    def test_push_missing_token_degrades_without_network(self) -> None:
        """缺少 --push-token 且未设 PUSHPLUS_TOKEN 时严禁发网络请求并打印模拟提示。"""
        buf_out = io.StringIO()
        with patch.dict("os.environ", {"PUSHPLUS_TOKEN": ""}, clear=False), \
             patch.object(ch.requests, "post") as mock_post, \
             contextlib.redirect_stdout(buf_out):
            ok = ch.push_holdings_report_to_wechat(self.report, push_token="", is_offline_mock=False)

        self.assertFalse(ok)
        mock_post.assert_not_called()
        out = buf_out.getvalue()
        self.assertIn("微信推送模拟提示", out)
        self.assertIn("PUSHPLUS_TOKEN", out)

    def test_push_blocked_in_offline_mock_mode_even_with_token(self) -> None:
        """同时传入 --offline-mock 与 --push-token 时严禁发真实网络请求。"""
        buf_out = io.StringIO()
        with patch.dict("os.environ", {"PUSHPLUS_TOKEN": "env-token"}, clear=False), \
             patch.object(ch.requests, "post") as mock_post, \
             contextlib.redirect_stdout(buf_out):
            rc = ch.main([
                "--file", str(self.example_path),
                "--offline-mock", "--markdown", "--push", "--push-token", "cli-token",
            ])

        self.assertEqual(rc, 0)
        mock_post.assert_not_called()
        out = buf_out.getvalue()
        self.assertIn("微信推送模拟提示", out)
        self.assertIn("--offline-mock", out)

    def test_push_handles_http_non_200_and_network_exception_gracefully(self) -> None:
        """HTTP 非 200、接口返回异常或网络超时时均打印告警且不崩溃。"""
        class BadHttpResp:
            status_code = 502
            text = "Bad Gateway"

        err1 = io.StringIO()
        with patch.object(ch.requests, "post", return_value=BadHttpResp()), \
             contextlib.redirect_stderr(err1):
            ok1 = ch.push_holdings_report_to_wechat(self.report, push_token="tok", is_offline_mock=False)
        self.assertFalse(ok1)
        self.assertIn("HTTP 状态码 502", err1.getvalue())

        class BadBizResp:
            status_code = 200
            text = '{"code": 900, "msg": "invalid token"}'

            @staticmethod
            def json():
                return {"code": 900, "msg": "invalid token"}

        err2 = io.StringIO()
        with patch.object(ch.requests, "post", return_value=BadBizResp()), \
             contextlib.redirect_stderr(err2):
            ok2 = ch.push_holdings_report_to_wechat(self.report, push_token="tok", is_offline_mock=False)
        self.assertFalse(ok2)
        self.assertIn("接口返回异常", err2.getvalue())

        err3 = io.StringIO()
        with patch.object(ch.requests, "post", side_effect=ch.requests.Timeout("connect timeout")), \
             contextlib.redirect_stderr(err3):
            ok3 = ch.push_holdings_report_to_wechat(self.report, push_token="tok", is_offline_mock=False)
        self.assertFalse(ok3)
        self.assertIn("网络异常", err3.getvalue())

    def test_portfolio_send_wechat_push_footer_uses_v6(self) -> None:
        """radar/portfolio.py 中 send_wechat_push 页脚应已更新为 v6 模拟盘已同步。"""
        import monitor

        buf_out = io.StringIO()
        with patch.dict("os.environ", {"PUSHPLUS_TOKEN": ""}, clear=False), \
             contextlib.redirect_stdout(buf_out):
            monitor.send_wechat_push("测试页脚", ["- 行内容"])
        out = buf_out.getvalue()
        self.assertIn("v6 模拟盘已同步", out)
        self.assertNotIn("v3 模拟盘已同步", out)


if __name__ == "__main__":
    unittest.main()
