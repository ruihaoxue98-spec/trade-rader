import json
import re
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import dashboard


class TestDashboard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "docs").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_backfill_and_throttling_equity_history(self) -> None:
        trades_csv = self.tmp / "data" / "trades_history.csv"
        trades_csv.write_text(
            "close_time,market,symbol,name,side,entry_tag,entry_time,entry_price,exit_price,leverage,notional,margin_used,hold_hours,exit_reason,gross_pnl,fee,net_pnl,return_on_margin_pct,entry_rr\n"
            "2026-12-19 02:00,okx_us_stock,SPY-USDT-SWAP,SPY,long,买点A-顺势回踩,2026-12-18 18:36,700,710,3,3000,1000,7.4,吊灯移动止盈,210,10,200,20.0,2.0\n"
            "2026-12-20 02:00,okx_crypto,BTC-USDT-SWAP,BTC,long,买点B-放量突破,2026-12-19 10:00,50000,49000,3,3000,1000,16.0,初始硬止损,-90,10,-100,-10.0,2.0\n",
            encoding="utf-8-sig",
        )
        pf = {
            "created_at": "2026-12-18T14:00:00+08:00",
            "updated_at": "2026-12-20T05:00:00+08:00",
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {
                "initial_capital": 7500.0,
                "cash": 6600.0,
                "realized_pnl": 100.0,
                "positions": {
                    "ETH-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "ETH",
                        "side": "long",
                        "entry_tag": "买点A-顺势回踩",
                        "entry_price": 1500.0,
                        "last_price": 1550.0,
                        "trail_stop": 1480.0,
                        "margin_used": 1000.0,
                        "notional": 3000.0,
                        "leverage": 3.0,
                        "unrealized_pnl": 50.0,
                        "be_moved": False,
                        "partial_tp_done": False,
                    }
                },
            },
        }
        trades = dashboard.load_trades(trades_csv)
        eq_csv = self.tmp / "data" / "equity_history.csv"
        rows = dashboard.sync_equity_history(pf, trades, eq_csv)
        # 应有 4 个点：建账初始 -> SPY平仓(7700) -> BTC平仓(7600) -> 实时含浮盈(7650)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["okx_equity"], 7500.0)
        self.assertEqual(rows[1]["okx_equity"], 7700.0)
        self.assertEqual(rows[2]["okx_equity"], 7600.0)
        self.assertEqual(rows[3]["okx_equity"], 7650.0)

        # 5 分钟后状态与净值几乎不变 -> 不应重复追加行
        pf["updated_at"] = "2026-12-20T05:05:00+08:00"
        rows2 = dashboard.sync_equity_history(pf, trades, eq_csv)
        self.assertEqual(len(rows2), 4)

        # 20 分钟后 -> 正常追加新点
        pf["updated_at"] = "2026-12-20T05:20:00+08:00"
        rows3 = dashboard.sync_equity_history(pf, trades, eq_csv)
        self.assertEqual(len(rows3), 5)

    def test_render_svg_xml_valid_for_single_flat_and_multi_points(self) -> None:
        for name, pts in (
            ("single", [("2026-12-20 10:00", 7500.0)]),
            ("flat", [("2026-12-20 10:00", 300000.0), ("2026-12-21 10:00", 300000.0)]),
            ("multi", [("2026-12-18 14:00", 7500.0), ("2026-12-19 02:00", 7869.4), ("2026-12-22 06:00", 6991.96)]),
        ):
            out = self.tmp / f"{name}.svg"
            svg = dashboard.render_equity_svg("测试曲线", "USDT", 7500.0, pts, out)
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertTrue(out.exists())

    def test_refresh_dashboard_preserves_custom_readme_and_exports_json(self) -> None:
        readme = self.tmp / "README.md"
        readme.write_text("# My Custom Title\n\n自定义说明顶部\n\n<!-- DASHBOARD:START -->\nold\n<!-- DASHBOARD:END -->\n\n自定义说明底部\n", encoding="utf-8")
        live_pf = json.loads(Path("data/paper_portfolio.json").read_text(encoding="utf-8"))
        # 复制真实 trades_history.csv 进行端到端测试（关闭外网拉取，保证单测快速离线可复现）
        (self.tmp / "data" / "trades_history.csv").write_text(
            Path("data/trades_history.csv").read_text(encoding="utf-8-sig"),
            encoding="utf-8-sig",
        )
        payload = dashboard.refresh_dashboard(live_pf, base_dir=self.tmp, fetch_tracks=False)

        updated_readme = readme.read_text(encoding="utf-8")
        self.assertIn("自定义说明顶部", updated_readme)
        self.assertIn("自定义说明底部", updated_readme)
        self.assertIn("data/charts/equity_okx.svg", updated_readme)
        self.assertIn("data/charts/equity_a_share.svg", updated_readme)
        self.assertIn("方向/杠杆", updated_readme)
        self.assertNotIn("\nold\n", updated_readme)

        json_out = self.tmp / "docs" / "dashboard_data.json"
        self.assertTrue(json_out.exists())
        self.assertTrue((self.tmp / "docs" / "trade_tracks.json").exists())
        loaded = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(loaded["overall"]["count"], payload["overall"]["count"])
        self.assertTrue((self.tmp / "data" / "charts" / "equity_okx.svg").exists())
        self.assertTrue((self.tmp / "data" / "charts" / "equity_a_share.svg").exists())

    def test_compute_trade_excursions_long_and_short(self) -> None:
        # 做空案例：入场 100，名义 5000，保证金 1000 (5x)
        # 含开仓前毛刺(09:45)与平仓后毛刺(11:15)，均应被窗口严格排除
        trade_short = {
            "market": "okx_crypto",
            "side": "short",
            "entry_time": "2026-12-22 10:00",
            "close_time": "2026-12-22 11:00",
            "entry_price": 100.0,
            "exit_price": 99.5,
            "notional": 5000.0,
            "margin_used": 1000.0,
        }
        bars = [
            ["2026-12-22 09:45", 100.0, 120.0, 80.0, 100.0],  # 开仓前，忽略
            ["2026-12-22 10:00", 100.0, 101.0, 96.0, 97.0],   # 持仓内：先涨到101(-50)跌到96(+200)
            ["2026-12-22 10:15", 97.0, 100.5, 97.0, 99.8],    # 持仓内：从峰值+200回撤到100.5(-25) -> 回撤225
            ["2026-12-22 10:30", 99.8, 100.0, 99.0, 99.5],    # 持仓内
            ["2026-12-22 11:00", 99.5, 130.0, 70.0, 110.0],   # 平仓后，忽略
        ]
        exc = dashboard.compute_trade_excursions(trade_short, bars, "15m")
        self.assertAlmostEqual(exc["mfe_pnl"], 200.0, places=2)
        self.assertAlmostEqual(exc["mfe_pct"], 20.0, places=2)
        self.assertAlmostEqual(exc["mfe_price"], 96.0, places=4)
        self.assertAlmostEqual(exc["mae_pnl"], -50.0, places=2)
        self.assertAlmostEqual(exc["mae_pct"], -5.0, places=2)
        self.assertAlmostEqual(exc["max_dd_pnl"], 250.0, places=2)
        self.assertAlmostEqual(exc["max_dd_pct"], 25.0, places=2)

    def test_v5_us_rotation_rendering_and_rebalance_date(self) -> None:
        trades_csv = self.tmp / "data" / "trades_history.csv"
        trades_csv.write_text(
            "trade_id,close_time,market,symbol,name,side,entry_tag,entry_time,entry_price,exit_price,leverage,notional,margin_used,hold_hours,exit_category,exit_reason,gross_pnl,fee,net_pnl,return_on_margin_pct,entry_rr\n"
            "NVDA-USDT-SWAP|2026-12-08 23:30|2026-12-22 23:30|rot,2026-12-22 23:30,okx_us_stock,NVDA-USDT-SWAP,NVDA,long,US-D4双周动量轮动,2026-12-08 23:30,130.0,143.0,1.0,1500.0,1500.0,336.0,动量轮动换仓,双周动量排名跌出Top3,150.0,1.5,148.5,9.9,\n",
            encoding="utf-8-sig",
        )
        pf = {
            "created_at": "2026-12-08T14:00:00+08:00",
            "updated_at": "2026-12-23T08:00:00+08:00",
            "us_rot_last_rebalance_date": "2026-12-22",
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {
                "initial_capital": 7500.0,
                "cash": 6148.5,
                "realized_pnl": 148.5,
                "positions": {
                    "AVGO-USDT-SWAP": {
                        "market": "okx_us_stock",
                        "symbol": "AVGO-USDT-SWAP",
                        "name": "AVGO",
                        "side": "long",
                        "entry_tag": "US-D4双周动量轮动",
                        "source_tag": "US-D4-MomRot",
                        "entry_time": "2026-12-22T23:30:00+08:00",
                        "entry_price": 220.0,
                        "last_price": 226.0,
                        "stop_price": 187.0,
                        "trail_stop": 187.0,
                        "margin_used": 1500.0,
                        "notional": 1500.0,
                        "leverage": 1.0,
                        "unrealized_pnl": 40.91,
                        "be_moved": False,
                        "partial_tp_done": True,
                    }
                },
            },
        }
        payload = dashboard.refresh_dashboard(pf, base_dir=self.tmp, fetch_tracks=False)
        self.assertEqual(payload["us_rot_last_rebalance_date"], "2026-12-22")
        self.assertEqual(len(payload["positions"]), 1)
        pos = payload["positions"][0]
        self.assertEqual(pos["source_tag"], "US-D4-MomRot")
        self.assertTrue(pos["is_rotation"])
        self.assertEqual(pos["entry_tag"], "US-D4双周动量轮动")
        exit_cats = {x["category"] for x in payload["stats"]["by_exit_category"]}
        self.assertIn("动量轮动换仓", exit_cats)

        readme_txt = (self.tmp / "README.md").read_text(encoding="utf-8")
        self.assertIn("2026-12-22", readme_txt)
        self.assertIn("双周轮动(SPY>EMA60)", readme_txt)
        self.assertNotIn("·余半", readme_txt)
        self.assertNotIn("`187.000`", readme_txt)
        self.assertIn("动量轮动换仓", readme_txt)
        self.assertEqual(dashboard._choose_okx_bar(480.0), "1Dutc")

        # 兼容线上 19 列旧版表头（无 exit_category 列）也能正确归类为 动量轮动换仓
        legacy_csv = self.tmp / "data" / "legacy_trades.csv"
        legacy_csv.write_text(
            "close_time,market,symbol,name,side,entry_tag,entry_time,entry_price,exit_price,leverage,notional,margin_used,hold_hours,exit_reason,gross_pnl,fee,net_pnl,return_on_margin_pct,entry_rr\n"
            "2026-12-22 23:30,okx_us_stock,NVDA-USDT-SWAP,NVDA,long,US-D4双周动量轮动,2026-12-08 23:30,130.0,143.0,1.0,1500.0,1500.0,336.0,SPY跌破EMA60触发空仓防守,150.0,1.5,148.5,9.9,\n",
            encoding="utf-8-sig",
        )
        legacy_rows = dashboard.load_trades(legacy_csv)
        self.assertEqual(legacy_rows[0]["exit_category"], "动量轮动换仓")

    def test_underwater_drawdown_peak_trough_recovery_and_overview(self) -> None:
        # 场景 1：先创新高 -> 回撤 10% -> 48 小时后完全修复
        ts = [
            "2026-12-18 10:00",
            "2026-12-19 10:00",
            "2026-12-20 10:00",
            "2026-12-21 10:00",
            "2026-12-22 10:00",
        ]
        vals = [100.0, 120.0, 108.0, 114.0, 125.0]
        dd = dashboard.compute_underwater_drawdown(ts, vals)
        self.assertEqual(dd["series"], [0.0, 0.0, -10.0, -5.0, 0.0])
        self.assertAlmostEqual(dd["max_drawdown_pct"], 10.0, places=2)
        self.assertAlmostEqual(dd["max_drawdown_abs"], 12.0, places=2)
        self.assertEqual(dd["current_drawdown_pct"], 0.0)
        self.assertEqual(dd["max_dd_peak_time"], "2026-12-19 10:00")
        self.assertEqual(dd["max_dd_trough_time"], "2026-12-20 10:00")
        self.assertEqual(dd["max_dd_recovery_time"], "2026-12-22 10:00")
        self.assertTrue(dd["recovered"])
        self.assertAlmostEqual(dd["recovery_hours"], 48.0, places=1)
        self.assertEqual(dd["underwater_points"], 2)
        self.assertEqual(dd["current_underwater_points"], 0)

        # 场景 2：持续水下未修复
        dd_open = dashboard.compute_underwater_drawdown(ts[:4], [100.0, 100.0, 90.0, 95.0])
        self.assertFalse(dd_open["recovered"])
        self.assertEqual(dd_open["max_dd_recovery_time"], "")
        self.assertIsNone(dd_open["recovery_hours"])
        self.assertAlmostEqual(dd_open["current_drawdown_pct"], -5.0, places=2)
        self.assertEqual(dd_open["current_underwater_points"], 2)

        # 场景 3：空序列与单调上涨序列
        dd_empty = dashboard.compute_underwater_drawdown([], [])
        self.assertEqual(dd_empty["series"], [])
        self.assertEqual(dd_empty["max_drawdown_pct"], 0.0)
        self.assertTrue(dd_empty["recovered"])

        dd_up = dashboard.compute_underwater_drawdown(ts[:3], [100.0, 105.0, 110.0])
        self.assertEqual(dd_up["series"], [0.0, 0.0, 0.0])
        self.assertEqual(dd_up["max_drawdown_pct"], 0.0)

        # 场景 4：总览双账户等权归一化净值 + A股/OKX 三视角
        eq_rows = [
            {"timestamp": "2026-12-18 10:00", "a_share_equity": 300000.0, "okx_equity": 7500.0},
            {"timestamp": "2026-12-19 10:00", "a_share_equity": 330000.0, "okx_equity": 8250.0},  # +10%, +10% => nav 110
            {"timestamp": "2026-12-20 10:00", "a_share_equity": 330000.0, "okx_equity": 6750.0},  # +10%, -10% => nav 100
        ]
        analytics = dashboard.build_drawdown_analytics(eq_rows, a_init=300000.0, o_init=7500.0)
        self.assertEqual(analytics["overview"]["nav"], [100.0, 110.0, 100.0])
        self.assertAlmostEqual(analytics["overview"]["max_drawdown_pct"], 9.09, places=2)
        self.assertEqual(analytics["a_share"]["max_drawdown_pct"], 0.0)
        self.assertAlmostEqual(analytics["okx"]["max_drawdown_pct"], 18.18, places=2)

    def test_strategy_bucket_attribution_and_sector_distribution(self) -> None:
        trades_csv = self.tmp / "data" / "trades_history.csv"
        trades_csv.write_text(
            "trade_id,close_time,market,symbol,name,side,entry_tag,entry_time,entry_price,exit_price,leverage,notional,margin_used,hold_hours,exit_category,exit_reason,gross_pnl,fee,net_pnl,return_on_margin_pct,entry_rr\n"
            "t1,2026-12-19 15:00,a_share,512480,半导体ETF,long,A-核心ETF双周轮动,2026-12-05 10:00,1.0,1.1,1.0,50000,50000,336,动量轮动换仓,双周轮动跌出Top3,5000,25,4975,9.95,\n"
            "t2,2026-12-20 15:00,a_share,300308,中际旭创,long,A-卫星龙头月度轮动,2026-11-20 10:00,100,115,1.0,75000,75000,720,动量轮动换仓,月度轮动跌出Top2,11250,75,11175,14.9,\n"
            "t3,2026-12-21 23:00,okx_us_stock,NVDA-USDT-SWAP,NVDA,long,US-D4双周动量轮动,2026-12-07 23:00,130,143,1.0,1500,1500,336,动量轮动换仓,双周动量排名跌出Top3,150,1.5,148.5,9.9,\n"
            "t4,2026-12-22 08:00,okx_crypto,ETH-USDT-SWAP,ETH,long,买点A-顺势回踩,2026-12-21 16:00,1500,1560,3.0,3000,1000,16,吊灯移动止盈,吊灯移动止盈,120,3,117,11.7,2.0\n"
            "t5,2026-12-22 12:00,okx_crypto,BTC-USDT-SWAP,BTC,short,空点B-放量破位,2026-12-21 04:00,50000,51000,5.0,5000,1000,32,初始硬止损,初始硬止损,-100,5,-105,-10.5,2.0\n"
            "t6,2026-12-23 10:00,a_share,000858,五粮液,long,买点A-顺势回踩,2026-12-22 10:00,80,78,1.0,80000,80000,24,初始硬止损,初始硬止损,-2000,80,-2080,-2.6,2.0\n",
            encoding="utf-8-sig",
        )
        pf = {
            "created_at": "2026-12-01T10:00:00+08:00",
            "updated_at": "2026-12-24T15:00:00+08:00",
            "us_rot_last_rebalance_date": "2026-12-18",
            "a_rot_etf_last_rebalance_date": "2026-12-18",
            "a_rot_stock_last_rebalance_date": "2026-12-10",
            "a_share": {
                "initial_capital": 300000.0,
                "cash": 150000.0,
                "realized_pnl": 14070.0,
                "positions": {
                    "300308": {
                        "market": "a_share",
                        "name": "中际旭创",
                        "sector": "光通信",
                        "side": "long",
                        "entry_tag": "A-卫星龙头月度轮动",
                        "source_tag": "A-Sat-Stock-Rot",
                        "entry_price": 100.0,
                        "last_price": 108.0,
                        "margin_used": 75000.0,
                        "notional": 75000.0,
                        "unrealized_pnl": 6000.0,
                    },
                    "688981": {
                        "market": "a_share",
                        "name": "中芯国际",
                        "sector": "半导体",
                        "side": "long",
                        "entry_tag": "A-卫星龙头月度轮动",
                        "source_tag": "A-Sat-Stock-Rot",
                        "entry_price": 80.0,
                        "last_price": 84.0,
                        "margin_used": 75000.0,
                        "notional": 75000.0,
                        "unrealized_pnl": 3750.0,
                    },
                },
            },
            "okx": {"initial_capital": 7500.0, "cash": 7660.5, "realized_pnl": 160.5, "positions": {}},
        }
        payload = dashboard.refresh_dashboard(pf, base_dir=self.tmp, fetch_tracks=False, fetch_macro=False)
        buckets = {b["bucket"]: b for b in payload["stats"]["by_strategy_bucket"]}
        self.assertEqual(
            [b["bucket"] for b in payload["stats"]["by_strategy_bucket"]],
            ["a_core_etf", "a_sat_stock", "us_mom_rot", "crypto_4h_trend", "legacy_short"],
        )
        self.assertEqual(buckets["a_core_etf"]["count"], 1)
        self.assertAlmostEqual(buckets["a_core_etf"]["net_pnl"], 4975.0, places=2)
        self.assertEqual(buckets["a_sat_stock"]["count"], 1)
        self.assertAlmostEqual(buckets["a_sat_stock"]["net_pnl"], 11175.0, places=2)
        self.assertEqual(buckets["us_mom_rot"]["count"], 1)
        self.assertAlmostEqual(buckets["us_mom_rot"]["net_pnl"], 148.5, places=2)
        self.assertEqual(buckets["crypto_4h_trend"]["count"], 1)
        self.assertAlmostEqual(buckets["crypto_4h_trend"]["net_pnl"], 117.0, places=2)
        # 历史短线包含 A股五粮液(-2080元) 与 币圈5x BTC(-105U)，应拆币种标记 has_mixed_currency=True
        self.assertEqual(buckets["legacy_short"]["count"], 2)
        self.assertTrue(buckets["legacy_short"]["has_mixed_currency"])
        self.assertAlmostEqual(buckets["legacy_short"]["net_pnl_cny"], -2080.0, places=2)
        self.assertAlmostEqual(buckets["legacy_short"]["net_pnl_usdt"], -105.0, places=2)

        # 验证 A 股卫星桶行业分布合规（光通信 1/1、半导体 1/1）
        sd = payload["sector_distribution"]
        self.assertTrue(sd["all_compliant"])
        self.assertEqual(sd["sat_positions_count"], 2)
        sec_map = {x["sector"]: x for x in sd["sat_sectors"]}
        self.assertEqual(sec_map["光通信"]["count"], 1)
        self.assertEqual(sec_map["半导体"]["count"], 1)

        # 验证同行业超限（两只光通信卫星股）能正确检出 all_compliant=False
        pf["a_share"]["positions"]["688981"]["sector"] = "光通信"
        payload_bad = dashboard.build_dashboard_payload(pf, [], [])
        self.assertFalse(payload_bad["sector_distribution"]["all_compliant"])
        self.assertFalse(payload_bad["sector_distribution"]["sat_sectors"][0]["compliant"])

    def test_strategy_status_progress_and_macro_gate_graceful_degradation(self) -> None:
        cfg = dashboard._load_dashboard_config()
        # 1) 外部基准拉取全部超时/断网时，必须平滑降级且不抛出异常
        with patch.object(dashboard, "_http_get_json", side_effect=TimeoutError("network down")):
            gates = dashboard.fetch_macro_gates(cfg, enabled=True, timeout=2)
        for k in ("spy", "hs300", "btc"):
            self.assertFalse(gates[k]["available"])
            self.assertEqual(gates[k]["status"], "unknown")

        # 2) Mock 正常外部行情，验证 SPY/510300/BTC 门控计算正确
        spy_closes = [500.0 + i * 1.5 for i in range(80)]
        hs_closes = [4.5 - i * 0.01 for i in range(80)]
        btc_closes = [80000.0 + i * 250.0 for i in range(80)]
        with patch.object(dashboard, "_fetch_okx_daily_closes", side_effect=[
            (spy_closes, "2026-12-24", "OKX"),
            (btc_closes, "2026-12-24", "OKX"),
        ]), patch.object(dashboard, "_fetch_a_share_daily_closes", return_value=(hs_closes, "2026-12-24", "腾讯")):
            live_gates = dashboard.fetch_macro_gates(cfg, enabled=True, timeout=3)

        self.assertTrue(live_gates["spy"]["available"])
        self.assertEqual(live_gates["spy"]["status"], "bull")
        self.assertTrue(live_gates["hs300"]["available"])
        self.assertEqual(live_gates["hs300"]["status"], "defensive")
        self.assertTrue(live_gates["btc"]["available"])
        self.assertEqual(live_gates["btc"]["ema_aligned"], "bull_align")
        self.assertTrue(live_gates["btc"]["short_blocked"])

        # 3) 验证调仓交易日进度计算（2026-12-10 至 2026-12-24 共 10 个工作日）
        now_dt = datetime(2026, 12, 24, 15, 0, tzinfo=dashboard.BJ_TZ)
        pf = {
            "updated_at": now_dt.isoformat(),
            "us_rot_last_rebalance_date": "2026-12-10",
            "a_rot_etf_last_rebalance_date": "2026-12-18",
            "a_rot_stock_last_rebalance_date": "",
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {"initial_capital": 7500.0, "cash": 7500.0, "realized_pnl": 0.0, "positions": {}},
        }
        status = dashboard.build_strategy_status(pf, [], cfg, live_gates, now_dt)
        self.assertEqual(status["us_stock"]["rebalance"]["elapsed_td"], 10)
        self.assertTrue(status["us_stock"]["rebalance"]["due_now"])
        self.assertEqual(status["a_share"]["rebalance_core"]["elapsed_td"], 4)
        self.assertFalse(status["a_share"]["rebalance_core"]["due_now"])
        self.assertEqual(status["a_share"]["rebalance_sat"]["state"], "pending_first")

    def test_empty_portfolio_and_empty_trades_graceful_degradation(self) -> None:
        empty_pf = {
            "created_at": "",
            "updated_at": "",
            "a_share": {"initial_capital": 0.0, "cash": 0.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {"initial_capital": 0.0, "cash": 0.0, "realized_pnl": 0.0, "positions": {}},
        }
        payload = dashboard.refresh_dashboard(empty_pf, base_dir=self.tmp, fetch_tracks=False, fetch_macro=False)
        self.assertEqual(payload["overall"]["count"], 0)
        self.assertEqual(payload["positions"], [])
        self.assertEqual(len(payload["stats"]["by_strategy_bucket"]), 5)
        self.assertTrue(all(b["count"] == 0 for b in payload["stats"]["by_strategy_bucket"]))
        self.assertEqual(payload["drawdown_analytics"]["overview"]["max_drawdown_pct"], 0.0)
        self.assertTrue(payload["sector_distribution"]["all_compliant"])
        self.assertIn("us_stock", payload["strategy_status"])
        self.assertIn("a_share", payload["strategy_status"])
        self.assertIn("crypto", payload["strategy_status"])

    def test_frontend_index_html_js_syntax_and_v6_components(self) -> None:
        docs_dir = Path(__file__).resolve().parent.parent / "docs"
        html_path = docs_dir / "index.html"
        css_path = docs_dir / "assets" / "app.css"
        js_path = docs_dir / "assets" / "app.js"

        self.assertTrue(css_path.is_file(), "缺少抽离后的样式文件 docs/assets/app.css")
        self.assertTrue(js_path.is_file(), "缺少抽离后的脚本文件 docs/assets/app.js")

        html_content = html_path.read_text(encoding="utf-8")
        css_content = css_path.read_text(encoding="utf-8")
        js_content = js_path.read_text(encoding="utf-8")

        # 校验 docs/index.html 正确以相对路径引入静态资源，且无残余大段内联样式/脚本
        self.assertIn('<link rel="stylesheet" href="assets/app.css">', html_content)
        self.assertIn('<script src="assets/app.js"></script>', html_content)

        inline_styles = [
            b for b in re.findall(r"<style[^>]*>(.*?)</style>", html_content, flags=re.DOTALL | re.I) if b.strip()
        ]
        self.assertEqual(inline_styles, [], "docs/index.html 不应包含残余内联 <style> 样式块")

        inline_scripts = [
            b for b in re.findall(r"<script[^>]*>(.*?)</script>", html_content, flags=re.DOTALL | re.I) if b.strip()
        ]
        self.assertEqual(inline_scripts, [], "docs/index.html 不应包含残余内联 <script> 脚本块")

        combined = "\n".join([html_content, css_content, js_content])

        # 校验关键 v6 组件、DOM 锚点、挂单指引弹窗与渲染函数存在
        for token in (
            'id="strategy-status-grid"',
            'id="drawdown-svg"',
            'id="dd-kpis"',
            'id="sector-dist-wrap"',
            'id="order-guide-modal"',
            'id="og-body"',
            'data-acc="overview"',
            'data-acc="a_share"',
            'data-acc="okx"',
            'data-tab="strategy_bucket"',
            "renderStrategyStatus",
            "renderRiskCharts",
            "renderSectorDistribution",
            "openOrderGuideModal",
            "closeOrderGuideModal",
            "copyTextToClipboard",
            "挂单指引",
        ):
            self.assertIn(token, combined, f"前端静态文件缺少关键 v6 标识: {token}")

        node_bin = shutil.which("node")
        if node_bin:
            proc = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"docs/assets/app.js 语法校验失败:\n{proc.stderr}",
            )

    def test_position_order_guide_alt_major_and_rotation(self) -> None:
        pf = {
            "created_at": "2026-12-18T14:00:00+08:00",
            "updated_at": "2026-12-29T09:00:00+08:00",
            "a_share": {
                "initial_capital": 300000.0,
                "cash": 250000.0,
                "realized_pnl": 0.0,
                "positions": {
                    "512480": {
                        "market": "a_share",
                        "name": "半导体ETF",
                        "side": "long",
                        "entry_tag": "A-核心ETF双周轮动",
                        "source_tag": "A-Core-ETF-Rot",
                        "entry_price": 1.0,
                        "last_price": 1.06,
                        "init_stop": 0.85,
                        "trail_stop": 0.85,
                        "margin_used": 50000.0,
                        "notional": 50000.0,
                        "unrealized_pnl": 3000.0,
                    }
                },
            },
            "okx": {
                "initial_capital": 7500.0,
                "cash": 2500.0,
                "realized_pnl": 0.0,
                "positions": {
                    # 1) 山寨币做多（未达 +15% 激活线，故意缺失 init_risk 验证兜底）
                    "RIVER-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "RIVER",
                        "side": "long",
                        "entry_tag": "买点A-顺势回踩",
                        "entry_price": 1.4,
                        "last_price": 1.47,
                        "extreme_price": 1.54,
                        "init_stop": 1.26,
                        "trail_stop": 1.26,
                        "last_atr": 0.04,
                        "stop_updated_ts": 1798444800000,
                        "leverage": 2.0,
                        "margin_used": 600.0,
                        "notional": 1200.0,
                        "unrealized_pnl": 60.0,
                    },
                    # 2) 山寨币做多（已达 +25% 激活 10% 峰顶追踪）
                    "DOGE-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "DOGE",
                        "side": "long",
                        "entry_tag": "买点B-放量突破",
                        "entry_price": 0.2,
                        "last_price": 0.24,
                        "extreme_price": 0.25,
                        "init_stop": 0.18,
                        "trail_stop": 0.225,
                        "init_risk": 0.02,
                        "last_atr": 0.008,
                        "be_moved": True,
                        "step_lock_level": 2,
                        "leverage": 3.0,
                        "margin_used": 600.0,
                        "notional": 1800.0,
                        "unrealized_pnl": 360.0,
                    },
                    # 3) 山寨币做空（已达 +20% 激活 10% 峰顶追踪）
                    "WLD-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "WLD",
                        "side": "short",
                        "entry_tag": "空点B-放量破位",
                        "entry_price": 2.0,
                        "last_price": 1.7,
                        "extreme_price": 1.6,
                        "init_stop": 2.2,
                        "trail_stop": 1.76,
                        "init_risk": 0.2,
                        "last_atr": 0.08,
                        "be_moved": True,
                        "step_lock_level": 2,
                        "leverage": 2.0,
                        "margin_used": 600.0,
                        "notional": 1200.0,
                        "unrealized_pnl": 180.0,
                    },
                    # 4) BTC 主流币（排除在山寨比例规则外，走 price gap ATR 追踪）
                    "BTC-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "BTC",
                        "side": "long",
                        "entry_tag": "买点B-放量突破",
                        "entry_price": 80000.0,
                        "last_price": 84800.0,
                        "extreme_price": 86400.0,
                        "init_stop": 78000.0,
                        "trail_stop": 84000.0,
                        "init_risk": 2000.0,
                        "last_atr": 1200.0,
                        "be_moved": True,
                        "step_lock_level": 3,
                        "leverage": 3.0,
                        "margin_used": 1000.0,
                        "notional": 3000.0,
                        "unrealized_pnl": 180.0,
                    },
                    # 5) 美股轮动仓位
                    "NVDA-USDT-SWAP": {
                        "market": "okx_us_stock",
                        "name": "NVDA",
                        "side": "long",
                        "entry_tag": "US-D4双周动量轮动",
                        "source_tag": "US-D4-MomRot",
                        "entry_price": 150.0,
                        "last_price": 156.0,
                        "init_stop": 127.5,
                        "trail_stop": 127.5,
                        "leverage": 1.0,
                        "margin_used": 1200.0,
                        "notional": 1200.0,
                        "unrealized_pnl": 48.0,
                    },
                },
            },
        }

        payload = dashboard.build_dashboard_payload(pf, [], [])
        pos_map = {p["symbol"]: p for p in payload["positions"]}

        # 山寨币做多（未激活 + init_risk 兜底）
        river = pos_map["RIVER-USDT-SWAP"]
        self.assertAlmostEqual(river["init_risk"], 0.14, places=6)
        self.assertAlmostEqual(river["extreme_price"], 1.54, places=6)
        self.assertAlmostEqual(river["last_atr"], 0.04, places=6)
        self.assertEqual(river["stop_updated_ts"], 1798444800000)
        og_r = river["order_guide"]
        self.assertEqual(og_r["mode"], "crypto_alt")
        self.assertAlmostEqual(og_r["hard_stop"], 1.26, places=6)
        self.assertAlmostEqual(og_r["init_stop"], 1.26, places=6)
        self.assertAlmostEqual(og_r["cur_pct"], 5.0, places=3)
        self.assertAlmostEqual(og_r["ext_pct"], 10.0, places=3)
        self.assertAlmostEqual(og_r["cur_r"], 0.5, places=3)
        self.assertAlmostEqual(og_r["ext_r"], 1.0, places=3)
        self.assertAlmostEqual(og_r["r12_trigger"], 1.568, places=6)
        self.assertAlmostEqual(og_r["r20_trigger"], 1.68, places=6)
        self.assertAlmostEqual(og_r["r30_trigger"], 1.82, places=6)
        self.assertAlmostEqual(og_r["r20_lock"], 1.54, places=6)
        self.assertAlmostEqual(og_r["r30_lock"], 1.68, places=6)
        self.assertAlmostEqual(og_r["trail_atr_3"], 0.12, places=6)
        self.assertAlmostEqual(og_r["trail_atr_25"], 0.10, places=6)
        self.assertAlmostEqual(og_r["alt_trigger_price"], 1.61, places=6)
        self.assertAlmostEqual(og_r["alt_lock_pct"], 10.0, places=4)
        self.assertFalse(og_r["alt_activated"])
        self.assertIsNone(og_r["alt_current_cap"])

        # 山寨币做多（已激活）
        doge = pos_map["DOGE-USDT-SWAP"]
        og_d = doge["order_guide"]
        self.assertEqual(og_d["mode"], "crypto_alt")
        self.assertTrue(og_d["alt_activated"])
        self.assertAlmostEqual(og_d["alt_trigger_price"], 0.23, places=6)
        self.assertAlmostEqual(og_d["alt_current_cap"], 0.225, places=6)

        # 山寨币做空（方向对称计算 + 已激活）
        wld = pos_map["WLD-USDT-SWAP"]
        og_w = wld["order_guide"]
        self.assertEqual(og_w["mode"], "crypto_alt")
        self.assertAlmostEqual(og_w["cur_pct"], 15.0, places=3)
        self.assertAlmostEqual(og_w["ext_pct"], 20.0, places=3)
        self.assertAlmostEqual(og_w["cur_r"], 1.5, places=3)
        self.assertAlmostEqual(og_w["ext_r"], 2.0, places=3)
        self.assertAlmostEqual(og_w["r12_trigger"], 1.76, places=6)
        self.assertAlmostEqual(og_w["r20_trigger"], 1.60, places=6)
        self.assertAlmostEqual(og_w["r30_trigger"], 1.40, places=6)
        self.assertAlmostEqual(og_w["r20_lock"], 1.80, places=6)
        self.assertAlmostEqual(og_w["r30_lock"], 1.60, places=6)
        self.assertAlmostEqual(og_w["alt_trigger_price"], 1.70, places=6)
        self.assertAlmostEqual(og_w["alt_lock_pct"], 10.0, places=4)
        self.assertTrue(og_w["alt_activated"])
        self.assertAlmostEqual(og_w["alt_current_cap"], 1.76, places=6)

        # BTC 主流币：排除山寨规则，走 ATR price gap
        btc = pos_map["BTC-USDT-SWAP"]
        self.assertAlmostEqual(btc["last_atr"], 1200.0, places=4)
        og_b = btc["order_guide"]
        self.assertEqual(og_b["mode"], "crypto_major")
        self.assertAlmostEqual(og_b["hard_stop"], 84000.0, places=4)
        self.assertAlmostEqual(og_b["cur_r"], 2.4, places=3)
        self.assertAlmostEqual(og_b["ext_r"], 3.2, places=3)
        self.assertAlmostEqual(og_b["r12_trigger"], 82400.0, places=4)
        self.assertAlmostEqual(og_b["trail_atr_3"], 3600.0, places=4)
        self.assertAlmostEqual(og_b["trail_atr_25"], 3000.0, places=4)
        self.assertIsNone(og_b["alt_trigger_price"])
        self.assertIsNone(og_b["alt_lock_pct"])
        self.assertIsNone(og_b["alt_current_cap"])
        self.assertFalse(og_b["alt_activated"])

        # 美股 & A 股轮动仓位
        nvda = pos_map["NVDA-USDT-SWAP"]
        self.assertEqual(nvda["order_guide"]["mode"], "rotation")
        self.assertAlmostEqual(nvda["extreme_price"], 156.0, places=4)
        self.assertEqual(nvda["last_atr"], 0.0)
        self.assertIsNone(nvda["stop_updated_ts"])

        etf = pos_map["512480"]
        self.assertEqual(etf["order_guide"]["mode"], "rotation")
        self.assertAlmostEqual(etf["init_risk"], 0.15, places=6)

    @staticmethod
    def _make_synthetic_equity_rows(
        total_days: int = 45,
        step_minutes: int = 30,
        start_dt: datetime = datetime(2026, 11, 17, 12, 0, tzinfo=dashboard.BJ_TZ),
    ) -> list[dict]:
        rows = []
        steps = int(total_days * 24 * 60 // step_minutes)
        for i in range(steps + 1):
            dt = start_dt + timedelta(minutes=i * step_minutes)
            rows.append(
                {
                    "timestamp": dt.strftime("%Y-%m-%d %H:%M"),
                    "a_share_equity": round(300000.0 + i * 2.0, 2),
                    "a_share_realized": 0.0,
                    "a_share_unrealized": round(i * 2.0, 2),
                    "a_share_positions": 1,
                    "okx_equity": round(7500.0 + i * 0.25, 2),
                    "okx_realized": 0.0,
                    "okx_unrealized": round(i * 0.25, 2),
                    "okx_positions": 1,
                }
            )
        return rows

    def test_downsample_equity_history_tiers_anchors_and_ordering(self) -> None:
        self.assertEqual(dashboard.downsample_equity_history([]), [])

        rows = self._make_synthetic_equity_rows(total_days=45, step_minutes=30)
        self.assertEqual(dashboard.downsample_equity_history([rows[0]]), [rows[0]])

        latest_dt = dashboard._parse_dt(rows[-1]["timestamp"])
        assert latest_dt is not None

        # 选两个非桶末锚点：一个在 >30d 的盘中，一个在 7~30d 的 4H 桶中间
        anchor_gt30 = (latest_dt - timedelta(days=36)).replace(hour=10, minute=30).strftime("%Y-%m-%d %H:%M")
        anchor_7_30 = (latest_dt - timedelta(days=15)).replace(hour=9, minute=0).strftime("%Y-%m-%d %H:%M")
        all_ts_set = {r["timestamp"] for r in rows}
        self.assertIn(anchor_gt30, all_ts_set)
        self.assertIn(anchor_7_30, all_ts_set)

        # 打乱顺序并塞入重复时间戳，验证纯函数不改动入参且输出严格升序去重
        messy_rows = list(reversed(rows)) + [dict(rows[10], okx_equity=9999.99)]
        messy_snapshot = list(messy_rows)
        ds = dashboard.downsample_equity_history(messy_rows, keep_timestamps={anchor_gt30, anchor_7_30})
        self.assertEqual(messy_rows, messy_snapshot)

        ds_ts = [r["timestamp"] for r in ds]
        ds_dts = [dashboard._parse_dt(t) for t in ds_ts]
        # 严格按时间升序且无重复 timestamp
        self.assertEqual(len(ds_ts), len(set(ds_ts)))
        for prev_dt, cur_dt in zip(ds_dts, ds_dts[1:]):
            assert prev_dt is not None and cur_dt is not None
            self.assertLess(prev_dt, cur_dt)

        # 首条、末条与锚点必须保留
        self.assertEqual(ds[0]["timestamp"], rows[0]["timestamp"])
        self.assertEqual(ds[-1]["timestamp"], rows[-1]["timestamp"])
        ds_ts_set = set(ds_ts)
        self.assertIn(anchor_gt30, ds_ts_set)
        self.assertIn(anchor_7_30, ds_ts_set)

        # 1) 近 7 天内（<= 7d）：全部原始点 100% 保留
        expected_recent = {
            r["timestamp"]
            for r in rows
            if (latest_dt - dashboard._parse_dt(r["timestamp"])) <= timedelta(days=7)
        }
        actual_recent = {
            t for t in ds_ts if (latest_dt - dashboard._parse_dt(t)) <= timedelta(days=7)
        }
        self.assertEqual(actual_recent, expected_recent)

        # 2) 7~30 天内（7d < age <= 30d）：按 4H 分桶，每桶保留最后一条（+ 锚点）
        expected_4h_buckets: dict[tuple, str] = {}
        for r in rows:
            dt = dashboard._parse_dt(r["timestamp"])
            assert dt is not None
            age = latest_dt - dt
            if timedelta(days=7) < age <= timedelta(days=30):
                expected_4h_buckets[(dt.date(), dt.hour // 4)] = r["timestamp"]
        expected_mid = set(expected_4h_buckets.values()) | {anchor_7_30}
        actual_mid = {
            t for t in ds_ts if timedelta(days=7) < (latest_dt - dashboard._parse_dt(t)) <= timedelta(days=30)
        }
        self.assertEqual(actual_mid, expected_mid)
        # 4H 桶中间非锚点应已被过滤掉
        dropped_mid_ts = (latest_dt - timedelta(days=15)).replace(hour=9, minute=30).strftime("%Y-%m-%d %H:%M")
        self.assertNotIn(dropped_mid_ts, ds_ts_set)

        # 3) 超过 30 天（> 30d）：按自然日分桶，每日保留最后一条（+ 首条 + 锚点）
        expected_1d_buckets: dict = {}
        for r in rows:
            dt = dashboard._parse_dt(r["timestamp"])
            assert dt is not None
            if (latest_dt - dt) > timedelta(days=30):
                expected_1d_buckets[dt.date()] = r["timestamp"]
        expected_old = set(expected_1d_buckets.values()) | {rows[0]["timestamp"], anchor_gt30}
        actual_old = {
            t for t in ds_ts if (latest_dt - dashboard._parse_dt(t)) > timedelta(days=30)
        }
        self.assertEqual(actual_old, expected_old)
        # >30d 的非首条、非日末、非锚点应被过滤掉
        dropped_old_ts = (latest_dt - timedelta(days=36)).replace(hour=11, minute=0).strftime("%Y-%m-%d %H:%M")
        self.assertNotIn(dropped_old_ts, ds_ts_set)

    def test_drawdown_analytics_downsampled_metrics_and_index_remapping(self) -> None:
        rows = self._make_synthetic_equity_rows(total_days=45, step_minutes=30)
        # 构造稳定基线后，在 >30d 区域注入 A 股最大回撤（峰 -> 谷 -> 修复，均为非日末时间点）
        # 在 7~30d 区域注入 OKX 最大回撤（峰 -> 谷，未修复，均为非 4H 桶末时间点）
        for r in rows:
            r["a_share_equity"] = 300000.0
            r["okx_equity"] = 7500.0

        latest_dt = dashboard._parse_dt(rows[-1]["timestamp"])
        assert latest_dt is not None
        ts_to_idx = {r["timestamp"]: i for i, r in enumerate(rows)}

        a_peak_ts = (latest_dt - timedelta(days=38)).replace(hour=10, minute=30).strftime("%Y-%m-%d %H:%M")
        a_trough_ts = (latest_dt - timedelta(days=36)).replace(hour=14, minute=0).strftime("%Y-%m-%d %H:%M")
        a_rec_ts = (latest_dt - timedelta(days=33)).replace(hour=11, minute=30).strftime("%Y-%m-%d %H:%M")

        o_peak_ts = (latest_dt - timedelta(days=20)).replace(hour=9, minute=0).strftime("%Y-%m-%d %H:%M")
        o_trough_ts = (latest_dt - timedelta(days=14)).replace(hour=13, minute=30).strftime("%Y-%m-%d %H:%M")

        i_ap, i_at, i_ar = ts_to_idx[a_peak_ts], ts_to_idx[a_trough_ts], ts_to_idx[a_rec_ts]
        i_op, i_ot = ts_to_idx[o_peak_ts], ts_to_idx[o_trough_ts]

        for i in range(i_ap, i_at):
            rows[i]["a_share_equity"] = 330000.0 if i == i_ap else 315000.0
        rows[i_at]["a_share_equity"] = 297000.0  # -10.0% from 330000
        for i in range(i_at + 1, i_ar):
            rows[i]["a_share_equity"] = 310000.0
        for i in range(i_ar, len(rows)):
            rows[i]["a_share_equity"] = 333000.0  # 修复并创新高

        for i in range(i_op, i_ot):
            rows[i]["okx_equity"] = 9000.0 if i == i_op else 8200.0
        rows[i_ot]["okx_equity"] = 7200.0  # -20.0% from 9000
        for i in range(i_ot + 1, len(rows)):
            rows[i]["okx_equity"] = 7800.0  # 持续水下未修复

        pf = {
            "created_at": rows[0]["timestamp"],
            "updated_at": rows[-1]["timestamp"],
            "a_share": {"initial_capital": 300000.0, "cash": 333000.0, "realized_pnl": 33000.0, "positions": {}},
            "okx": {"initial_capital": 7500.0, "cash": 7800.0, "realized_pnl": 300.0, "positions": {}},
        }

        full_dd = dashboard.build_drawdown_analytics(rows, a_init=300000.0, o_init=7500.0)
        payload = dashboard.build_dashboard_payload(pf, [], rows)
        ds_dd = payload["drawdown_analytics"]

        # 确认发生了显著降采样且元信息一致
        self.assertEqual(payload["equity_history_meta"]["raw_count"], len(rows))
        self.assertEqual(payload["equity_history_meta"]["exported_count"], len(payload["equity_history"]))
        self.assertLess(len(payload["equity_history"]), len(rows) // 3)
        self.assertEqual(ds_dd["timestamps"], [r["timestamp"] for r in payload["equity_history"]])

        # 核心汇总指标必须与全量原始计算 100% 完全一致
        core_fields = (
            "max_drawdown_pct",
            "max_drawdown_abs",
            "current_drawdown_pct",
            "peak_value",
            "max_dd_peak_time",
            "max_dd_trough_time",
            "max_dd_recovery_time",
            "recovered",
            "recovery_hours",
            "underwater_points",
            "current_underwater_points",
        )
        exported_len = len(payload["equity_history"])
        for scope, arr_keys in (
            ("overview", ("nav", "return_pct", "a_return_pct", "okx_return_pct", "series")),
            ("a_share", ("equity", "return_pct", "series")),
            ("okx", ("equity", "return_pct", "series")),
        ):
            for k in arr_keys:
                self.assertEqual(len(ds_dd[scope][k]), exported_len, f"{scope}.{k} 长度应与降采样序列一致")
            for k in core_fields:
                self.assertEqual(
                    ds_dd[scope][k],
                    full_dd[scope][k],
                    f"{scope}.{k} 应与全量计算口径 100% 一致",
                )
            # 校验重映射后的索引精确指向降采样序列里的对应锚点
            p_idx = ds_dd[scope]["max_dd_peak_idx"]
            t_idx = ds_dd[scope]["max_dd_trough_idx"]
            r_idx = ds_dd[scope]["max_dd_recovery_idx"]
            self.assertIsNotNone(p_idx)
            self.assertIsNotNone(t_idx)
            self.assertEqual(ds_dd["timestamps"][p_idx], full_dd[scope]["max_dd_peak_time"])
            self.assertEqual(ds_dd["timestamps"][t_idx], full_dd[scope]["max_dd_trough_time"])
            self.assertEqual(ds_dd[scope]["series"][p_idx], 0.0)
            self.assertAlmostEqual(ds_dd[scope]["series"][t_idx], -full_dd[scope]["max_drawdown_pct"], places=2)
            if full_dd[scope]["max_dd_recovery_time"]:
                self.assertIsNotNone(r_idx)
                self.assertEqual(ds_dd["timestamps"][r_idx], full_dd[scope]["max_dd_recovery_time"])
                self.assertEqual(ds_dd[scope]["series"][r_idx], 0.0)
            else:
                self.assertIsNone(r_idx)

        # 验证 A股 已修复、OKX 未修复的特定锚点时间被精确保留
        self.assertEqual(ds_dd["a_share"]["max_dd_peak_time"], a_peak_ts)
        self.assertEqual(ds_dd["a_share"]["max_dd_trough_time"], a_trough_ts)
        self.assertEqual(ds_dd["a_share"]["max_dd_recovery_time"], a_rec_ts)
        self.assertTrue(ds_dd["a_share"]["recovered"])
        self.assertEqual(ds_dd["okx"]["max_dd_peak_time"], o_peak_ts)
        self.assertEqual(ds_dd["okx"]["max_dd_trough_time"], o_trough_ts)
        self.assertFalse(ds_dd["okx"]["recovered"])
        self.assertIsNone(ds_dd["okx"]["max_dd_recovery_idx"])

        # 独立调用 build_drawdown_analytics(..., downsample=True) 与 payload 一致
        ds_direct = dashboard.build_drawdown_analytics(rows, a_init=300000.0, o_init=7500.0, downsample=True)
        self.assertEqual(ds_direct, ds_dd)

    def test_export_dashboard_json_compact_and_preserves_full_csv(self) -> None:
        rows = self._make_synthetic_equity_rows(total_days=45, step_minutes=30)
        eq_csv = self.tmp / "data" / "equity_history.csv"
        header = ",".join(dashboard.EQUITY_FIELDNAMES)
        body = "\n".join(
            ",".join(str(r[col]) for col in dashboard.EQUITY_FIELDNAMES)
            for r in rows
        )
        eq_csv.write_text(f"{header}\n{body}\n", encoding="utf-8")

        pf = {
            "created_at": rows[0]["timestamp"],
            "updated_at": rows[-1]["timestamp"],
            "a_share": {
                "initial_capital": 300000.0,
                "cash": rows[-1]["a_share_equity"],
                "realized_pnl": 0.0,
                "positions": {},
            },
            "okx": {
                "initial_capital": 7500.0,
                "cash": rows[-1]["okx_equity"],
                "realized_pnl": 0.0,
                "positions": {},
            },
        }

        payload = dashboard.refresh_dashboard(pf, base_dir=self.tmp, fetch_tracks=False, fetch_macro=False)

        # 1) data/equity_history.csv 必须保持全量完整，不能被降采样删减
        csv_lines = [ln for ln in eq_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(csv_lines) - 1, len(rows))

        # 2) docs/dashboard_data.json 应使用紧凑序列化且体积显著下降
        out_json = self.tmp / "docs" / "dashboard_data.json"
        compact_text = out_json.read_text(encoding="utf-8")
        self.assertNotIn("\n  ", compact_text)
        self.assertEqual(compact_text, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

        # 构造未降采样 + indent=2 基线进行体积对比
        full_dd = dashboard.build_drawdown_analytics(rows, a_init=300000.0, o_init=7500.0)
        unoptimized_payload = dict(payload)
        unoptimized_payload["equity_history"] = rows
        unoptimized_payload["drawdown_analytics"] = full_dd
        unoptimized_text = json.dumps(unoptimized_payload, ensure_ascii=False, indent=2)

        compact_bytes = len(compact_text.encode("utf-8"))
        unoptimized_bytes = len(unoptimized_text.encode("utf-8"))
        self.assertLess(compact_bytes, unoptimized_bytes * 0.30)


if __name__ == "__main__":
    unittest.main()
