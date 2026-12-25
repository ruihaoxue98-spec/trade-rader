"""验证 monitor.py 拆分至 radar/ 内部包后的导入隔离、全量 re-export 与 mock.patch 兼容性。"""

import importlib
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import monitor
import radar
from radar import config_time, fetchers, indicators, portfolio, strategies


class TestMonitorModularFacade(unittest.TestCase):
    def test_submodules_import_cleanly_and_base_dir_points_to_repo_root(self) -> None:
        expected_root = Path(__file__).resolve().parent.parent
        self.assertEqual(config_time.BASE_DIR, expected_root)
        self.assertEqual(monitor.BASE_DIR, expected_root)
        self.assertTrue((monitor.BASE_DIR / "config.json").exists())

        for mod_name in (
            "radar",
            "radar._compat",
            "radar.config_time",
            "radar.indicators",
            "radar.fetchers",
            "radar.portfolio",
            "radar.strategies",
        ):
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_monitor_reexports_all_radar_symbols_identically(self) -> None:
        self.assertTrue(len(monitor.__all__) >= 70)
        self.assertEqual(set(monitor.__all__), set(radar.__all__))
        for sym in monitor.__all__:
            self.assertTrue(hasattr(monitor, sym), f"monitor missing re-exported symbol: {sym}")
            self.assertIs(
                getattr(monitor, sym),
                getattr(radar, sym),
                f"monitor.{sym} does not match radar.{sym}",
            )

        # 抽查核心职责归属模块
        self.assertIs(monitor.load_config, config_time.load_config)
        self.assertIs(monitor.compute_indicators, indicators.compute_indicators)
        self.assertIs(monitor.fetch_okx_candles, fetchers.fetch_okx_candles)
        self.assertIs(monitor.save_portfolio, portfolio.save_portfolio)
        self.assertIs(monitor.evaluate_entry_signal, strategies.evaluate_entry_signal)
        self.assertIs(monitor.run_a_share_dual_daily_rotation, strategies.run_a_share_dual_daily_rotation)
        self.assertIs(monitor.main, strategies.main)

    def test_mock_patch_on_monitor_propagates_to_radar_submodules(self) -> None:
        # 1) 时间函数打桩穿透到 config_time.is_a_share_trading_time
        open_dt = datetime(2026, 6, 10, 10, 0, tzinfo=monitor.BJ_TZ)
        closed_dt = datetime(2026, 6, 10, 12, 0, tzinfo=monitor.BJ_TZ)
        with mock.patch.dict("os.environ", {"FORCE_ASHARE": "false"}):
            with mock.patch.object(monitor, "now_bj", return_value=open_dt):
                self.assertTrue(monitor.is_a_share_trading_time())
                self.assertTrue(config_time.is_a_share_trading_time())
            with mock.patch.object(monitor, "now_bj", return_value=closed_dt):
                self.assertFalse(monitor.is_a_share_trading_time())
                self.assertFalse(config_time.is_a_share_trading_time())

        # 2) 网络层打桩穿透到 fetchers.fetch_okx_candles
        now_ms = int(time.time() * 1000)
        fake_rows = [
            [str(now_ms - i * 3600 * 1000), "100", "101", "99", "100.5", "500", "0", "0", "1"]
            for i in range(40)
        ]
        with mock.patch("monitor.okx_get", return_value=fake_rows) as mocked_get:
            df = monitor.fetch_okx_candles("BTC-USDT-SWAP", bar="2H", limit=40)
            self.assertIsNotNone(df)
            self.assertEqual(len(df), 40)
            mocked_get.assert_called_once()

        # 3) 直接打桩子模块 radar.fetchers.okx_get 同样生效
        with mock.patch.object(fetchers, "okx_get", return_value=fake_rows) as direct_mock:
            df2 = fetchers.fetch_okx_candles("ETH-USDT-SWAP", bar="2H", limit=40)
            self.assertIsNotNone(df2)
            self.assertEqual(len(df2), 40)
            direct_mock.assert_called_once()

    def test_mutable_paths_on_monitor_redirect_portfolio_io(self) -> None:
        cfg = monitor.load_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pf_path = tmp / "paper_portfolio.json"
            csv_path = tmp / "trades_history.csv"
            with (
                mock.patch.object(monitor, "DATA_DIR", tmp),
                mock.patch.object(monitor, "PORTFOLIO_PATH", pf_path),
                mock.patch.object(monitor, "TRADES_CSV_PATH", csv_path),
            ):
                pf = monitor.init_or_load_portfolio(cfg)
                monitor.save_portfolio(pf)
                self.assertTrue(pf_path.exists())
                monitor.append_trade_history(
                    {
                        "trade_id": "TEST|1|2",
                        "close_time": "2026-06-10 14:00",
                        "market": "a_share",
                        "symbol": "510300",
                        "name": "沪深300ETF",
                        "side": "long",
                        "entry_tag": "test",
                        "entry_time": "2026-06-09 10:00",
                        "entry_price": 4.0,
                        "exit_price": 4.1,
                        "leverage": 1.0,
                        "notional": 10000.0,
                        "margin_used": 10000.0,
                        "hold_hours": 28.0,
                        "exit_category": "测试",
                        "exit_reason": "测试",
                        "gross_pnl": 250.0,
                        "fee": 5.0,
                        "net_pnl": 245.0,
                        "return_on_margin_pct": 2.45,
                        "entry_rr": "2.0",
                    }
                )
                self.assertTrue(csv_path.exists())
                self.assertIn("TEST|1|2", csv_path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
