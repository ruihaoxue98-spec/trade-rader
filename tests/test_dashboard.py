import json
import re
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from datetime import datetime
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
        html_path = Path(__file__).resolve().parent.parent / "docs" / "index.html"
        content = html_path.read_text(encoding="utf-8")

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
            self.assertIn(token, content, f"docs/index.html 缺少关键 v6 标识: {token}")

        scripts = re.findall(r"<script[^>]*>(.*?)</script>", content, flags=re.DOTALL)
        self.assertGreaterEqual(len(scripts), 1, "docs/index.html 应包含内联 JS 脚本")

        node_bin = shutil.which("node")
        if node_bin:
            for idx, js_code in enumerate(scripts):
                js_tmp = self.tmp / f"index_script_{idx}.js"
                js_tmp.write_text(js_code, encoding="utf-8")
                proc = subprocess.run(
                    [node_bin, "--check", str(js_tmp)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"docs/index.html 内联 JS 语法校验失败 (script #{idx}):\n{proc.stderr}",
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


if __name__ == "__main__":
    unittest.main()
