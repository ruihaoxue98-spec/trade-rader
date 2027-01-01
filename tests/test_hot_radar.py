"""大 A 热点雷达（仅限 1.5 万手瘾沙盒）全离线单元测试。"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import requests

from radar import hot_radar


def _make_mock_response(
    json_data=None,
    text="",
    content=b"",
    status_code=200,
    raise_exc=None,
):
    resp = mock.MagicMock()
    resp.status_code = status_code
    if raise_exc is not None:
        resp.raise_for_status.side_effect = raise_exc
    else:
        resp.raise_for_status.return_value = None
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON payload")
    resp.text = text
    resp.content = content
    return resp


SAMPLE_SINA_NEWS_PAYLOAD = {
    "result": {
        "data": {
            "feed": {
                "list": [
                    {
                        "id": 1,
                        "create_time": "2026-04-15 14:20:00",
                        "rich_text": "<p>【算力光模块景气度上行】海外头部云厂商上调 AI 算力资本开支，CPO 与光模块订单持续放量。</p>",
                        "tag": [{"name": "A股"}, {"name": "科技"}],
                    },
                    {
                        "id": 2,
                        "create_time": "2026-04-15 14:19:00",
                        "rich_text": "【算力光模块景气度上行】海外头部云厂商上调 AI 算力资本开支，CPO 与光模块订单持续放量。",
                        "tag": [{"name": "A股"}],
                    },
                    {
                        "id": 3,
                        "create_time": "2026-04-15 14:15:00",
                        "rich_text": "工信部发布人形机器人关键零部件攻关指南，核心减速器与传感器国产替代加速。",
                        "tag": [{"name": "宏观"}, {"name": "行业"}],
                    },
                    {
                        "id": 4,
                        "create_time": "2026-04-15 14:10:00",
                        "rich_text": "今日双色球开奖号码公布，本期头奖落户多地。",
                        "tag": [{"name": "社会"}],
                    },
                ]
            }
        }
    }
}

SAMPLE_SINA_CONCEPTS_JS = (
    'var S_Finance_bankuai_class = {'
    '"gn_cpo":"gn_cpo,共封装光学(CPO),42,58.2,3.1,5.62,12000000,32500000000,sz300308,12.45,148.5,16.4,中际旭创",'
    '"gn_jqr":"gn_jqr,人形机器人,96,31.4,1.2,4.18,22000000,48000000000,sz002747,10.01,24.8,2.26,埃斯顿",'
    '"gn_dk":"gn_dk,低空经济,65,22.1,0.5,2.35,9800000,18500000000,sz002085,10.00,18.2,1.65,万丰奥威"'
    '};'
)

SAMPLE_ZT_PAYLOAD = {
    "rc": 0,
    "data": {
        "tc": 64,
        "qdate": 20260415,
        "pool": [
            {
                "c": "002747",
                "n": "埃斯顿",
                "zdp": 10.01,
                "lbc": 4,
                "fbt": 92500,
                "lbt": 92500,
                "fund": 320000000,
                "zbc": 0,
                "hs": 1.8,
                "amount": 650000000,
                "hybk": "通用设备",
                "zttj": {"days": 4, "ct": 4},
            },
            {
                "c": "603083",
                "n": "剑桥科技",
                "zdp": 10.0,
                "lbc": 2,
                "fbt": 101230,
                "lbt": 101230,
                "fund": 180000000,
                "zbc": 1,
                "hs": 12.6,
                "amount": 2100000000,
                "hybk": "通信设备",
                "zttj": {"days": 3, "ct": 2},
            },
            {
                "c": "002281",
                "n": "光迅科技",
                "zdp": 10.0,
                "lbc": 1,
                "fbt": 133512,
                "lbt": 133512,
                "fund": 140000000,
                "zbc": 0,
                "hs": 8.4,
                "amount": 1800000000,
                "hybk": "通信设备",
                "zttj": {"days": 1, "ct": 1},
            },
        ],
    },
}

SAMPLE_QS_PAYLOAD = {
    "rc": 0,
    "data": {
        "tc": 25,
        "pool": [
            {
                "c": "300308",
                "n": "中际旭创",
                "zdp": 12.45,
                "hs": 6.2,
                "amount": 9200000000,
                "ltsz": 165000000000,
                "hybk": "通信设备",
                "nh": 1,
                "zttj": {"days": 5, "ct": 1},
            },
            {
                "c": "300502",
                "n": "新易盛",
                "zdp": 9.12,
                "hs": 7.1,
                "amount": 7100000000,
                "ltsz": 110000000000,
                "hybk": "通信设备",
                "nh": 1,
                "zttj": {"days": 0, "ct": 0},
            },
        ],
    },
}

SAMPLE_ZB_PAYLOAD = {
    "rc": 0,
    "data": {
        "tc": 16,
        "pool": [
            {
                "c": "002085",
                "n": "万丰奥威",
                "zdp": 5.32,
                "fbt": 102015,
                "zbc": 2,
                "hybk": "汽车零部件",
            }
        ],
    },
}


class TestHotRadarParsingAndSentiment(unittest.TestCase):
    def test_parse_sina_news_cleans_html_deduplicates_and_filters_noise(self) -> None:
        items = hot_radar.parse_sina_news(SAMPLE_SINA_NEWS_PAYLOAD, limit=30)
        # 4 条原始中：1 条重复、1 条双色球噪声被过滤 -> 剩 2 条
        self.assertEqual(len(items), 2)
        self.assertNotIn("<p>", items[0]["text"])
        self.assertIn("算力光模块", items[0]["text"])
        self.assertEqual(items[0]["time"], "2026-04-15 14:20:00")
        self.assertIn("人形机器人", items[1]["text"])

    def test_parse_sina_concepts_sorted_and_gbk_decode(self) -> None:
        gbk_bytes = SAMPLE_SINA_CONCEPTS_JS.encode("gb18030")
        mock_session = mock.MagicMock()
        mock_session.get.return_value = _make_mock_response(content=gbk_bytes)

        concepts, status = hot_radar.fetch_sina_concepts(session=mock_session, top_n=12)
        self.assertTrue(status["ok"])
        self.assertEqual(len(concepts), 3)
        self.assertEqual(concepts[0]["name"], "共封装光学(CPO)")
        self.assertAlmostEqual(concepts[0]["change_pct"], 5.62, places=2)
        self.assertAlmostEqual(concepts[0]["turnover_yi"], 325.0, places=1)
        self.assertEqual(concepts[0]["leader_code"], "300308")
        self.assertEqual(concepts[0]["leader_name"], "中际旭创")
        self.assertEqual(concepts[1]["name"], "人形机器人")
        self.assertEqual(concepts[2]["name"], "低空经济")

    def test_parse_eastmoney_pools_and_sentiment_calculation(self) -> None:
        zt_tc, zt_items = hot_radar.parse_eastmoney_zt_pool(SAMPLE_ZT_PAYLOAD)
        qs_tc, qs_items = hot_radar.parse_eastmoney_qs_pool(SAMPLE_QS_PAYLOAD)
        zb_tc, zb_items = hot_radar.parse_eastmoney_zb_pool(SAMPLE_ZB_PAYLOAD)

        self.assertEqual(zt_tc, 64)
        self.assertEqual(len(zt_items), 3)
        self.assertEqual(zt_items[0]["code"], "002747")
        self.assertEqual(zt_items[0]["lbc"], 4)
        self.assertEqual(zt_items[0]["fbt"], "09:25:00")
        self.assertAlmostEqual(zt_items[0]["fund_yi"], 3.2, places=2)
        self.assertEqual(zt_items[1]["fbt"], "10:12:30")

        self.assertEqual(qs_tc, 25)
        self.assertEqual(qs_items[0]["name"], "中际旭创")
        self.assertAlmostEqual(qs_items[0]["amount_yi"], 92.0, places=1)
        self.assertTrue(qs_items[0]["new_high"])

        self.assertEqual(zb_tc, 16)
        self.assertEqual(len(zb_items), 1)

        sentiment = hot_radar.compute_sentiment(zt_tc, zb_tc, zt_items)
        # 64 / (64 + 16) * 100 = 80.0%
        self.assertEqual(sentiment["zt_count"], 64)
        self.assertEqual(sentiment["zb_count"], 16)
        self.assertAlmostEqual(sentiment["seal_rate_pct"], 80.0, places=1)
        self.assertEqual(sentiment["max_lbc"], 4)
        self.assertEqual(sentiment["mood_label"], "情绪活跃")

        # 额外校验极端情绪分档
        climax = hot_radar.compute_sentiment(105, 18, [{"lbc": 6}])
        self.assertEqual(climax["mood_label"], "高潮防分歧")
        freezing = hot_radar.compute_sentiment(18, 22, [{"lbc": 2}])
        self.assertEqual(freezing["mood_label"], "冰点防守")
        warm = hot_radar.compute_sentiment(38, 20, [{"lbc": 3}])
        self.assertEqual(warm["mood_label"], "局部回暖")


class TestHotRadarLookbackAndDeepSeek(unittest.TestCase):
    def test_eastmoney_zt_non_trading_day_lookback(self) -> None:
        # 模拟周日(2026-04-12)和周六(2026-04-11)返回空，自动回溯到周五(2026-04-10)
        called_urls = []

        def fake_get(url, headers=None, timeout=10):
            called_urls.append(url)
            if "date=20260412" in url or "date=20260411" in url:
                return _make_mock_response(json_data={"rc": 0, "data": None})
            if "date=20260410" in url:
                return _make_mock_response(json_data=SAMPLE_ZT_PAYLOAD)
            return _make_mock_response(json_data={"rc": 0, "data": {"tc": 0, "pool": []}})

        mock_session = mock.MagicMock()
        mock_session.get.side_effect = fake_get

        market_date, zt_tc, zt_items, st = hot_radar.fetch_eastmoney_zt_with_lookback(
            base_date=date(2026, 4, 12),
            session=mock_session,
        )
        self.assertEqual(market_date, "2026-04-10")
        self.assertEqual(zt_tc, 64)
        self.assertEqual(len(zt_items), 3)
        self.assertTrue(st["ok"])
        self.assertEqual(st["lookback_days"], 2)
        self.assertEqual(len(called_urls), 3)

    def test_deepseek_valid_json_response_and_field_validation(self) -> None:
        deepseek_content = json.dumps(
            {
                "market_summary": "当日资金围绕算力光模块趋势中军与人形机器人连板双线共振，赚钱效应活跃。",
                "themes": [
                    {
                        "name": "AI算力光模块(CPO)",
                        "style": "产业趋势",
                        "sustainability": "产业/政策级",
                        "catalyst": "海外云厂商上调 AI 算力资本开支，CPO 订单放量。",
                        "leaders": [
                            {"code": "300308", "name": "中际旭创", "role": "趋势中军", "tradability": "未封板弹性"},
                            {"code": "603083", "name": "剑桥科技", "role": "前排连板", "tradability": "换手可观察"},
                        ],
                        "risk_note": "短线涨幅偏大，避免追高脉冲，关注5日线承接。",
                    },
                    {
                        "name": "人形机器人",
                        "style": "情绪连板",
                        "sustainability": "短期波段",
                        "catalyst": "工信部发布人形机器人关键零部件攻关指南。",
                        "leaders": [
                            {"code": "sz002747", "name": "埃斯顿", "role": "前排连板", "tradability": "一字难买"},
                        ],
                        "risk_note": "前排高标一字缩量，谨防开板分歧核按钮。",
                    },
                ],
            },
            ensure_ascii=False,
        )
        mock_session = mock.MagicMock()
        mock_session.post.return_value = _make_mock_response(
            json_data={"choices": [{"message": {"content": deepseek_content}}]}
        )

        _, zt_items = hot_radar.parse_eastmoney_zt_pool(SAMPLE_ZT_PAYLOAD)
        _, qs_items = hot_radar.parse_eastmoney_qs_pool(SAMPLE_QS_PAYLOAD)
        concepts = hot_radar.parse_sina_concepts(SAMPLE_SINA_CONCEPTS_JS)
        news = hot_radar.parse_sina_news(SAMPLE_SINA_NEWS_PAYLOAD)
        sentiment = hot_radar.compute_sentiment(64, 16, zt_items)

        with mock.patch.dict(
            os.environ,
            {"DEEPSEEK_API_KEY": "sk-test-offline", "DEEPSEEK_BASE_URL": "https://api.deepseek.com"},
            clear=False,
        ):
            ai_enabled, summary, themes, st = hot_radar.call_deepseek_analysis(
                market_date="2026-04-15",
                slot_label="尾盘",
                sentiment=sentiment,
                news_items=news,
                top_concepts=concepts,
                zt_items=zt_items,
                qs_items=qs_items,
                session=mock_session,
            )

        self.assertTrue(ai_enabled)
        self.assertTrue(st["ok"])
        self.assertIn("光模块", summary)
        self.assertEqual(len(themes), 2)
        self.assertEqual(themes[0]["style"], "产业趋势")
        self.assertEqual(themes[0]["sustainability"], "产业/政策级")
        self.assertEqual(themes[1]["leaders"][0]["code"], "002747")

        # 验证传给 DeepSeek 的请求体参数符合要求
        call_args = mock_session.post.call_args
        self.assertEqual(call_args.args[0], "https://api.deepseek.com/chat/completions")
        sent_payload = call_args.kwargs["json"]
        self.assertEqual(sent_payload["model"], "deepseek-chat")
        self.assertEqual(sent_payload["response_format"], {"type": "json_object"})
        self.assertAlmostEqual(sent_payload["temperature"], 0.2)
        self.assertEqual(sent_payload["max_tokens"], 1600)

    def test_missing_api_key_graceful_rule_fallback(self) -> None:
        _, zt_items = hot_radar.parse_eastmoney_zt_pool(SAMPLE_ZT_PAYLOAD)
        _, qs_items = hot_radar.parse_eastmoney_qs_pool(SAMPLE_QS_PAYLOAD)
        concepts = hot_radar.parse_sina_concepts(SAMPLE_SINA_CONCEPTS_JS)
        news = hot_radar.parse_sina_news(SAMPLE_SINA_NEWS_PAYLOAD)
        sentiment = hot_radar.compute_sentiment(64, 16, zt_items)

        env_clean = {k: v for k, v in os.environ.items() if k != "DEEPSEEK_API_KEY"}
        with mock.patch.dict(os.environ, env_clean, clear=True):
            ai_enabled, summary, themes, st = hot_radar.call_deepseek_analysis(
                market_date="2026-04-15",
                slot_label="午盘",
                sentiment=sentiment,
                news_items=news,
                top_concepts=concepts,
                zt_items=zt_items,
                qs_items=qs_items,
            )

        self.assertFalse(ai_enabled)
        self.assertFalse(st["ok"])
        self.assertEqual(st["error"], "missing_api_key")
        self.assertIn("规则降级模式", summary)
        self.assertGreaterEqual(len(themes), 3)
        for th in themes:
            self.assertIn(th["style"], hot_radar.VALID_STYLES)
            self.assertIn(th["sustainability"], hot_radar.VALID_SUSTAINABILITIES)
            self.assertTrue(th["catalyst"])
            self.assertTrue(th["risk_note"])

    def test_all_external_failures_exit_zero_and_write_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "hot_radar.json"
            env_clean = {k: v for k, v in os.environ.items() if k != "DEEPSEEK_API_KEY"}
            with (
                mock.patch.dict(os.environ, env_clean, clear=True),
                mock.patch.object(
                    hot_radar.requests,
                    "get",
                    side_effect=requests.Timeout("simulated network timeout"),
                ),
                mock.patch.object(
                    hot_radar,
                    "_now_bj",
                    return_value=datetime(2026, 4, 15, 11, 35, 0, tzinfo=hot_radar.BJ_TZ),
                ),
            ):
                exit_code = hot_radar.main(["--output", str(out_path)])

            self.assertEqual(exit_code, 0)
            self.assertTrue(out_path.exists())
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["slot_label"], "午盘")
            self.assertEqual(data["market_date"], "2026-04-15")
            self.assertFalse(data["ai_enabled"])
            self.assertEqual(data["sentiment"]["zt_count"], 0)
            self.assertEqual(data["sentiment"]["zb_count"], 0)
            self.assertEqual(data["sentiment"]["seal_rate_pct"], 0.0)
            self.assertEqual(data["top_concepts"], [])
            self.assertEqual(data["latest_news"], [])
            self.assertFalse(data["source_status"]["sina_news"]["ok"])
            self.assertFalse(data["source_status"]["sina_concepts"]["ok"])
            self.assertFalse(data["source_status"]["eastmoney_zt"]["ok"])
            self.assertFalse(data["source_status"]["eastmoney_qs"]["ok"])
            self.assertFalse(data["source_status"]["eastmoney_zb"]["ok"])

    def test_end_to_end_offline_pipeline_writes_full_snapshot(self) -> None:
        def fake_get(url, headers=None, timeout=10):
            if "zhibo.sina.com.cn" in url:
                return _make_mock_response(json_data=SAMPLE_SINA_NEWS_PAYLOAD)
            if "newFLJK.php" in url:
                return _make_mock_response(content=SAMPLE_SINA_CONCEPTS_JS.encode("gb18030"))
            if "getTopicZTPool" in url:
                return _make_mock_response(json_data=SAMPLE_ZT_PAYLOAD)
            if "getTopicQSPool" in url:
                return _make_mock_response(json_data=SAMPLE_QS_PAYLOAD)
            if "getTopicZBPool" in url:
                return _make_mock_response(json_data=SAMPLE_ZB_PAYLOAD)
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "hot_radar.json"
            env_clean = {k: v for k, v in os.environ.items() if k != "DEEPSEEK_API_KEY"}
            with (
                mock.patch.dict(os.environ, env_clean, clear=True),
                mock.patch.object(hot_radar.requests, "get", side_effect=fake_get),
                mock.patch.object(
                    hot_radar,
                    "_now_bj",
                    return_value=datetime(2026, 4, 15, 14, 35, 0, tzinfo=hot_radar.BJ_TZ),
                ),
            ):
                exit_code = hot_radar.main(["--output", str(out_path)])

            self.assertEqual(exit_code, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            for key in (
                "updated_at",
                "slot_label",
                "market_date",
                "sentiment",
                "ai_enabled",
                "market_summary",
                "themes",
                "top_concepts",
                "latest_news",
                "source_status",
            ):
                self.assertIn(key, payload)
            self.assertEqual(payload["slot_label"], "尾盘")
            self.assertEqual(payload["market_date"], "2026-04-15")
            self.assertEqual(payload["sentiment"]["zt_count"], 64)
            self.assertEqual(payload["sentiment"]["zb_count"], 16)
            self.assertAlmostEqual(payload["sentiment"]["seal_rate_pct"], 80.0, places=1)
            self.assertEqual(len(payload["top_concepts"]), 3)
            self.assertEqual(len(payload["latest_news"]), 2)
            self.assertGreaterEqual(len(payload["themes"]), 3)
            self.assertFalse(payload["is_non_trading_day"])
            for th in payload["themes"]:
                self.assertEqual(th["streak_days"], 1)
            for c in payload["top_concepts"]:
                self.assertEqual(c["streak_days"], 1)


class TestHotRadarQdateAndStreakHistory(unittest.TestCase):
    def test_eastmoney_qdate_holiday_correction_and_fallback(self) -> None:
        # 1) parse_eastmoney_qdate 合法与非法格式测试
        self.assertEqual(
            hot_radar.parse_eastmoney_qdate({"data": {"qdate": 20261231}}),
            "2026-12-31",
        )
        self.assertEqual(
            hot_radar.parse_eastmoney_qdate({"data": {"qdate": "2026-12-31"}}),
            "2026-12-31",
        )
        self.assertEqual(hot_radar.parse_eastmoney_qdate({"data": {}}), "")
        self.assertEqual(hot_radar.parse_eastmoney_qdate({"data": {"qdate": "invalid"}}), "")
        self.assertEqual(hot_radar.parse_eastmoney_qdate({"data": {"qdate": 20260230}}), "")
        self.assertEqual(
            hot_radar.parse_eastmoney_qdate(
                {"data": {"qdate": 20270105}}, max_date=date(2027, 1, 1)
            ),
            "",
        )

        # 2) 2027-01-01 元旦休市请求 date=20270101，东财返回上个交易日 qdate=20261231
        holiday_zt = {
            "rc": 0,
            "data": {
                "tc": 52,
                "qdate": 20261231,
                "pool": SAMPLE_ZT_PAYLOAD["data"]["pool"],
            },
        }
        mock_session = mock.MagicMock()
        mock_session.get.return_value = _make_mock_response(json_data=holiday_zt)

        market_date, zt_tc, zt_items, st = hot_radar.fetch_eastmoney_zt_with_lookback(
            base_date=date(2027, 1, 1),
            session=mock_session,
        )
        self.assertEqual(market_date, "2026-12-31")
        self.assertEqual(zt_tc, 52)
        self.assertEqual(len(zt_items), 3)
        self.assertEqual(st["market_date"], "2026-12-31")
        self.assertEqual(st["request_date"], "2027-01-01")
        self.assertEqual(st["qdate"], "2026-12-31")
        self.assertEqual(st["lookback_days"], 0)
        self.assertEqual(mock_session.get.call_count, 1)

        # 3) qdate 缺失或非法时回退到请求日期
        for bad_qdate in (None, "", "bad-date", 20260230):
            bad_payload = {
                "rc": 0,
                "data": {
                    "tc": 10,
                    "qdate": bad_qdate,
                    "pool": SAMPLE_ZT_PAYLOAD["data"]["pool"],
                },
            }
            sess = mock.MagicMock()
            sess.get.return_value = _make_mock_response(json_data=bad_payload)
            m_date, _, _, status = hot_radar.fetch_eastmoney_zt_with_lookback(
                base_date=date(2027, 1, 1),
                session=sess,
            )
            self.assertEqual(m_date, "2027-01-01")
            self.assertEqual(status["qdate"], "")

    def test_is_non_trading_day_flag_for_holiday_and_trading_day(self) -> None:
        called_urls = []
        holiday_zt = {
            "rc": 0,
            "data": {
                "tc": 64,
                "qdate": 20261231,
                "pool": SAMPLE_ZT_PAYLOAD["data"]["pool"],
            },
        }

        def fake_get(url, headers=None, timeout=10):
            called_urls.append(url)
            if "zhibo.sina.com.cn" in url:
                return _make_mock_response(json_data=SAMPLE_SINA_NEWS_PAYLOAD)
            if "newFLJK.php" in url:
                return _make_mock_response(content=SAMPLE_SINA_CONCEPTS_JS.encode("gb18030"))
            if "getTopicZTPool" in url:
                return _make_mock_response(json_data=holiday_zt)
            if "getTopicQSPool" in url:
                return _make_mock_response(json_data=SAMPLE_QS_PAYLOAD)
            if "getTopicZBPool" in url:
                return _make_mock_response(json_data=SAMPLE_ZB_PAYLOAD)
            raise AssertionError(f"Unexpected URL: {url}")

        env_clean = {k: v for k, v in os.environ.items() if k != "DEEPSEEK_API_KEY"}
        with tempfile.TemporaryDirectory() as tmpdir:
            hist_path = Path(tmpdir) / "hot_radar_history.json"
            with (
                mock.patch.dict(os.environ, env_clean, clear=True),
                mock.patch.object(hot_radar.requests, "get", side_effect=fake_get),
            ):
                # 元旦休市日运行：qdate 将 market_date 纠正为 2026-12-31，且 is_non_trading_day=True
                payload_holiday = hot_radar.generate_hot_radar_data(
                    now_dt=datetime(2027, 1, 1, 9, 5, 0, tzinfo=hot_radar.BJ_TZ),
                    history_path=hist_path,
                )
                self.assertEqual(payload_holiday["market_date"], "2026-12-31")
                self.assertTrue(payload_holiday["is_non_trading_day"])
                # 强势股与炸板股查询也已使用纠正后的 20261231
                qs_urls = [u for u in called_urls if "getTopicQSPool" in u]
                zb_urls = [u for u in called_urls if "getTopicZBPool" in u]
                self.assertTrue(any("date=20261231" in u for u in qs_urls))
                self.assertTrue(any("date=20261231" in u for u in zb_urls))

                # 正常交易日 2026-12-31 运行：market_date == today_bj -> is_non_trading_day=False
                payload_trading = hot_radar.generate_hot_radar_data(
                    now_dt=datetime(2026, 12, 31, 14, 35, 0, tzinfo=hot_radar.BJ_TZ),
                    history_path=hist_path,
                )
                self.assertEqual(payload_trading["market_date"], "2026-12-31")
                self.assertFalse(payload_trading["is_non_trading_day"])

    def test_history_5_day_rolling_and_same_day_idempotent_overwrite(self) -> None:
        days = []
        # 连续写入 7 个交易日，仅应保留最新 5 天
        trade_dates = [
            "2026-12-22",
            "2026-12-23",
            "2026-12-24",
            "2026-12-25",
            "2026-12-28",
            "2026-12-29",
            "2026-12-30",
        ]
        for idx, d_str in enumerate(trade_dates):
            snap = {
                "market_date": d_str,
                "slot_label": "午盘",
                "themes": ["通信设备", f"题材{idx}"],
                "top_concepts": [f"概念{i}" for i in range(15)],  # 超过 10 个应截断为前 10
                "zt_count": 50 + idx,
                "seal_rate": 70.0 + idx,
            }
            days = hot_radar.update_hot_radar_history(days, snap, max_days=5)

        self.assertEqual(len(days), 5)
        self.assertEqual(
            [d["market_date"] for d in days],
            ["2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29", "2026-12-30"],
        )
        self.assertEqual(len(days[-1]["top_concepts"]), 10)

        # 同一 market_date（2026-12-30）尾盘再次运行 -> 幂等覆盖，不新增条目
        overwrite_snap = {
            "market_date": "2026-12-30",
            "slot_label": "尾盘",
            "themes": ["通信设备", "人形机器人"],
            "top_concepts": ["共封装光学(CPO)", "人形机器人"],
            "zt_count": 88,
            "seal_rate": 81.5,
        }
        days_after = hot_radar.update_hot_radar_history(days, overwrite_snap, max_days=5)
        self.assertEqual(len(days_after), 5)
        self.assertEqual(days_after[-1]["market_date"], "2026-12-30")
        self.assertEqual(days_after[-1]["slot_label"], "尾盘")
        self.assertEqual(days_after[-1]["zt_count"], 88)
        self.assertAlmostEqual(days_after[-1]["seal_rate"], 81.5, places=1)
        self.assertEqual(days_after[-1]["themes"], ["通信设备", "人形机器人"])

    def test_streak_days_consecutive_gapped_and_normalized_matching(self) -> None:
        # 4 个历史交易日 + 当日 2026-12-31
        history_days = [
            {
                "market_date": "2026-12-25",
                "slot_label": "尾盘",
                "themes": ["ai算力光模块（cpo）", "人形机器人", "低空经济"],
                "top_concepts": ["共封装光学(CPO)", "人形机器人"],
                "zt_count": 60,
                "seal_rate": 75.0,
            },
            {
                "market_date": "2026-12-28",
                "slot_label": "尾盘",
                "themes": ["AI 算力光模块(CPO)", "低空经济"],  # 人形机器人断档
                "top_concepts": ["共封装光学（cpo）", "低空经济"],
                "zt_count": 55,
                "seal_rate": 72.0,
            },
            {
                "market_date": "2026-12-29",
                "slot_label": "尾盘",
                "themes": ["AI算力光模块(CPO)", "人形机器人"],
                "top_concepts": ["共封装光学(CPO)", "人形机器人"],
                "zt_count": 70,
                "seal_rate": 78.0,
            },
            {
                "market_date": "2026-12-30",
                "slot_label": "尾盘",
                "themes": ["  ai算力光模块(cpo) ", "人形机器人"],
                "top_concepts": ["共封装光学(CPO)", "人形机器人"],
                "zt_count": 68,
                "seal_rate": 76.5,
            },
            # 模拟同日早些时候已写过一次 2026-12-31，不应重复计入导致连榜虚增
            {
                "market_date": "2026-12-31",
                "slot_label": "午盘",
                "themes": ["AI算力光模块(CPO)", "人形机器人", "低空经济", "固态电池"],
                "top_concepts": ["共封装光学(CPO)", "人形机器人", "低空经济"],
                "zt_count": 64,
                "seal_rate": 80.0,
            },
        ]

        payload = {
            "market_date": "2026-12-31",
            "themes": [
                {"name": "AI算力光模块(CPO)"},
                {"name": "人形机器人"},
                {"name": "低空经济"},
                {"name": "固态电池"},
            ],
            "top_concepts": [
                {"name": "共封装光学 (CPO)"},
                {"name": "人形机器人"},
                {"name": "低空经济"},
            ],
        }
        hot_radar.apply_streak_days(payload, history_days)

        theme_streaks = {t["name"]: t["streak_days"] for t in payload["themes"]}
        self.assertEqual(theme_streaks["AI算力光模块(CPO)"], 5)  # 连续 5 个交易日（含大小写/空白/括号归一化）
        self.assertEqual(theme_streaks["人形机器人"], 3)        # 12-28 断档后，12-29/30/31 连续 3 日
        self.assertEqual(theme_streaks["低空经济"], 1)          # 12-29/30 断档，仅当日 1 日
        self.assertEqual(theme_streaks["固态电池"], 1)          # 新上榜 1 日

        concept_streaks = {c["name"]: c["streak_days"] for c in payload["top_concepts"]}
        self.assertEqual(concept_streaks["共封装光学 (CPO)"], 5)
        self.assertEqual(concept_streaks["人形机器人"], 3)
        self.assertEqual(concept_streaks["低空经济"], 1)

    def test_corrupted_history_graceful_degradation_and_cli_history_flag(self) -> None:
        def fake_get(url, headers=None, timeout=10):
            if "zhibo.sina.com.cn" in url:
                return _make_mock_response(json_data=SAMPLE_SINA_NEWS_PAYLOAD)
            if "newFLJK.php" in url:
                return _make_mock_response(content=SAMPLE_SINA_CONCEPTS_JS.encode("gb18030"))
            if "getTopicZTPool" in url:
                return _make_mock_response(json_data=SAMPLE_ZT_PAYLOAD)
            if "getTopicQSPool" in url:
                return _make_mock_response(json_data=SAMPLE_QS_PAYLOAD)
            if "getTopicZBPool" in url:
                return _make_mock_response(json_data=SAMPLE_ZB_PAYLOAD)
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_path = tmp / "hot_radar.json"
            hist_path = tmp / "custom_history.json"
            # 写入损坏 JSON 文件
            hist_path.write_text("{corrupted json !!!", encoding="utf-8")
            self.assertEqual(hot_radar.load_hot_radar_history(hist_path), [])

            env_clean = {k: v for k, v in os.environ.items() if k != "DEEPSEEK_API_KEY"}
            with (
                mock.patch.dict(os.environ, env_clean, clear=True),
                mock.patch.object(hot_radar.requests, "get", side_effect=fake_get),
                mock.patch.object(
                    hot_radar,
                    "_now_bj",
                    return_value=datetime(2026, 4, 15, 11, 35, 0, tzinfo=hot_radar.BJ_TZ),
                ),
            ):
                exit_code = hot_radar.main(
                    ["--output", str(out_path), "--history", str(hist_path)]
                )

            self.assertEqual(exit_code, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["market_date"], "2026-04-15")
            self.assertFalse(payload["is_non_trading_day"])
            self.assertGreaterEqual(len(payload["themes"]), 3)
            for th in payload["themes"]:
                self.assertEqual(th["streak_days"], 1)
            for c in payload["top_concepts"]:
                self.assertEqual(c["streak_days"], 1)

            # 历史文件应被自动修复并写入当日精简快照
            repaired = json.loads(hist_path.read_text(encoding="utf-8"))
            self.assertEqual(len(repaired["days"]), 1)
            snap = repaired["days"][0]
            self.assertEqual(snap["market_date"], "2026-04-15")
            self.assertEqual(snap["slot_label"], "午盘")
            self.assertEqual(snap["zt_count"], 64)
            self.assertAlmostEqual(snap["seal_rate"], 80.0, places=1)
            self.assertEqual(
                set(snap.keys()),
                {"market_date", "slot_label", "themes", "top_concepts", "zt_count", "seal_rate"},
            )

            # 同日尾盘再跑一次：应幂等覆盖且 streak_days 仍为 1
            with (
                mock.patch.dict(os.environ, env_clean, clear=True),
                mock.patch.object(hot_radar.requests, "get", side_effect=fake_get),
                mock.patch.object(
                    hot_radar,
                    "_now_bj",
                    return_value=datetime(2026, 4, 15, 14, 35, 0, tzinfo=hot_radar.BJ_TZ),
                ),
            ):
                exit_code2 = hot_radar.main(
                    ["--output", str(out_path), "--history", str(hist_path)]
                )
            self.assertEqual(exit_code2, 0)
            payload2 = json.loads(out_path.read_text(encoding="utf-8"))
            for th in payload2["themes"]:
                self.assertEqual(th["streak_days"], 1)
            repaired2 = json.loads(hist_path.read_text(encoding="utf-8"))
            self.assertEqual(len(repaired2["days"]), 1)
            self.assertEqual(repaired2["days"][0]["slot_label"], "尾盘")

    def test_frontend_hot_radar_non_trading_hint_and_streak_badges_present(self) -> None:
        docs_dir = Path(__file__).resolve().parent.parent / "docs"
        html_path = docs_dir / "index.html"
        css_path = docs_dir / "assets" / "app.css"
        js_path = docs_dir / "assets" / "app.js"
        self.assertTrue(css_path.is_file(), "缺少抽离后的样式文件 docs/assets/app.css")
        self.assertTrue(js_path.is_file(), "缺少抽离后的脚本文件 docs/assets/app.js")

        html_content = html_path.read_text(encoding="utf-8")
        self.assertIn('<link rel="stylesheet" href="assets/app.css">', html_content)
        self.assertIn('<script src="assets/app.js"></script>', html_content)
        inline_styles = [
            b for b in re.findall(r"<style[^>]*>(.*?)</style>", html_content, flags=re.DOTALL | re.I) if b.strip()
        ]
        inline_scripts = [
            b for b in re.findall(r"<script[^>]*>(.*?)</script>", html_content, flags=re.DOTALL | re.I) if b.strip()
        ]
        self.assertEqual(inline_styles, [], "docs/index.html 不应包含残余内联 <style> 样式块")
        self.assertEqual(inline_scripts, [], "docs/index.html 不应包含残余内联 <script> 脚本块")

        combined = "\n".join(
            [
                html_content,
                css_path.read_text(encoding="utf-8"),
                js_path.read_text(encoding="utf-8"),
            ]
        )
        for token in (
            'id="hot-radar-closed-pill"',
            "休市 · 展示上个交易日数据",
            "is_non_trading_day",
            "renderHrStreakBadge",
            "hr-streak-badge",
            "streak_days",
        ):
            self.assertIn(token, combined, f"前端静态文件缺少热点雷达 v1.1 标识: {token}")

        node_bin = shutil.which("node")
        if node_bin:
            proc = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, f"docs/assets/app.js 语法校验失败:\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
