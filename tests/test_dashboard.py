import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
