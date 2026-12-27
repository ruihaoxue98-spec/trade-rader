import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import monitor


def _make_okx_ltf(prices, atr_spread=1.0, start_dt=None):
    """构造带 confirm 列的模拟 1H K 线，最后一根 confirm=0 代表当前实时价。"""
    if start_dt is None:
        start_dt = datetime(2026, 12, 20, 0, 0, tzinfo=monitor.BJ_TZ)
    rows = []
    for i, p in enumerate(prices):
        ts_ms = int((start_dt + timedelta(hours=i)).timestamp() * 1000)
        is_last = i == len(prices) - 1
        rows.append(
            {
                "ts": ts_ms,
                "open": p,
                "high": p + atr_spread * 0.5,
                "low": p - atr_spread * 0.5,
                "close": p,
                "volume": 1000.0,
                "confirm": 0 if is_last else 1,
            }
        )
    return pd.DataFrame(rows)


class TestRiskAndPartialTP(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = monitor.load_config()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.pf_patch = patch.object(monitor, "PORTFOLIO_PATH", self.tmp_path / "paper_portfolio.json")
        self.csv_patch = patch.object(monitor, "TRADES_CSV_PATH", self.tmp_path / "trades_history.csv")
        self.push_patch = patch.object(monitor, "send_wechat_push")
        self.pf_patch.start()
        self.csv_patch.start()
        self.mock_push = self.push_patch.start()

    def tearDown(self) -> None:
        self.pf_patch.stop()
        self.csv_patch.stop()
        self.push_patch.stop()
        self.tmpdir.cleanup()

    def _new_portfolio(self, symbol, side, entry_price, init_stop, notional=3000.0, margin=1000.0):
        entry_dt = monitor.now_bj() - timedelta(hours=4)
        init_risk = abs(entry_price - init_stop)
        pf = {
            "created_at": entry_dt.isoformat(),
            "updated_at": entry_dt.isoformat(),
            "last_weekly_report_week": "",
            "pending_trades": [],
            "signal_history": {},
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {
                "initial_capital": 7500.0,
                "cash": 6500.0,
                "realized_pnl": 0.0,
                "positions": {
                    symbol: {
                        "market": "okx_crypto",
                        "name": symbol.split("-")[0],
                        "asset_type": "perp",
                        "side": side,
                        "entry_tag": "买点A-顺势回踩" if side == "long" else "空点B-放量破位",
                        "entry_time": entry_dt.isoformat(),
                        "last_checked_ts": int((monitor.now_bj() - timedelta(minutes=5)).timestamp() * 1000),
                        "entry_price": entry_price,
                        "last_price": entry_price,
                        "extreme_price": entry_price,
                        "init_stop": init_stop,
                        "trail_stop": init_stop,
                        "init_risk": init_risk,
                        "be_moved": False,
                        "partial_tp_done": False,
                        "step_lock_level": 0,
                        "notional": notional,
                        "margin_used": margin,
                        "leverage": 3.0,
                        "unrealized_pnl": 0.0,
                        "entry_rr": 2.0,
                    }
                },
            },
        }
        return pf

    def test_config_risk_and_us_session_window(self) -> None:
        okx = self.cfg["accounts"]["okx"]
        st = self.cfg["strategy"]
        self.assertEqual(okx["risk_per_trade_pct"], 0.75)
        self.assertEqual(okx["max_leverage"], 3)
        self.assertEqual(okx["max_positions_us_stock"], 3)
        self.assertEqual(okx["max_new_entries_per_run_per_market"], 2)
        self.assertEqual(st["min_stop_pct_okx_us_stock"], 1.8)
        self.assertEqual(st["us_stock_entry_window_ny"], ["10:15", "15:30"])

        # 10:00 NY（原 23:00 团灭时段）应被拦住，10:15 起才放行
        dt_1000 = datetime(2026, 12, 22, 10, 0, tzinfo=monitor.NY_TZ)
        dt_1015 = datetime(2026, 12, 22, 10, 15, tzinfo=monitor.NY_TZ)
        dt_1530 = datetime(2026, 12, 22, 15, 30, tzinfo=monitor.NY_TZ)
        dt_1535 = datetime(2026, 12, 22, 15, 35, tzinfo=monitor.NY_TZ)
        self.assertFalse(monitor.is_us_stock_entry_time(self.cfg, dt_1000))
        self.assertTrue(monitor.is_us_stock_entry_time(self.cfg, dt_1015))
        self.assertTrue(monitor.is_us_stock_entry_time(self.cfg, dt_1530))
        self.assertFalse(monitor.is_us_stock_entry_time(self.cfg, dt_1535))

    def test_plan_a_partial_tp_and_positive_breakeven_short(self) -> None:
        # 复现类似 12/22 BTC 空单场景：入场 100，止损 102（init_risk = 2.0）
        # 到达 97.5（+1.25R）触发分批止盈 50% 并把剩余半仓止损锁到 <= 99.50（+0.25R，高于 0.35% 且远覆 0.10% 手续费）
        import copy
        plan_a_cfg = copy.deepcopy(self.cfg)
        plan_a_cfg["strategy"]["partial_tp_ratio"] = 0.5
        pf = self._new_portfolio("BTC-USDT-SWAP", "short", entry_price=100.0, init_stop=102.0, notional=3000.0, margin=1000.0)
        closed = set()

        # 1) 到达 +1.25R (97.5)
        prices = [100.0] * 35 + [97.5]
        df = _make_okx_ltf(prices, atr_spread=0.8)
        monitor.manage_open_position(pf, "okx", "BTC-USDT-SWAP", df, plan_a_cfg, closed)

        pos = pf["okx"]["positions"]["BTC-USDT-SWAP"]
        self.assertTrue(pos["partial_tp_done"])
        self.assertTrue(pos["be_moved"])
        self.assertAlmostEqual(pos["notional"], 1500.0, places=2)
        self.assertAlmostEqual(pos["margin_used"], 500.0, places=2)
        # 锁盈止损必须 <= 100 - max(0.35, 0.50) = 99.50
        self.assertLessEqual(pos["trail_stop"], 99.50)
        # 已实现净盈亏 = 1500 * 2.5% - 1500 * 0.1% = 37.5 - 1.5 = +36.00 USDT
        self.assertAlmostEqual(pf["okx"]["realized_pnl"], 36.0, places=2)
        self.assertAlmostEqual(pf["okx"]["cash"], 6500.0 + 500.0 + 36.0, places=2)
        # CSV 已写入分批止盈记录
        csv_text = (self.tmp_path / "trades_history.csv").read_text(encoding="utf-8-sig")
        self.assertIn("分批止盈", csv_text)

        # 2) 再次扫描 +1.3R 不应重复分批
        prices2 = [100.0] * 35 + [97.4]
        monitor.manage_open_position(pf, "okx", "BTC-USDT-SWAP", _make_okx_ltf(prices2, atr_spread=0.8), plan_a_cfg, closed)
        self.assertAlmostEqual(pf["okx"]["positions"]["BTC-USDT-SWAP"]["notional"], 1500.0, places=2)

        # 3) 价格反弹打到锁盈止损（如 99.55 >= 99.50），剩余半仓平仓后仍为正收益（绝不倒贴手续费）
        prices3 = [100.0] * 35 + [99.55]
        monitor.manage_open_position(pf, "okx", "BTC-USDT-SWAP", _make_okx_ltf(prices3, atr_spread=0.8), plan_a_cfg, closed)
        self.assertNotIn("BTC-USDT-SWAP", pf["okx"]["positions"])
        # 后半仓毛利 1500 * 0.45% = 6.75，手续费 1.50 -> 净赚 +5.25；总实现 +41.25 > 0
        self.assertGreater(pf["okx"]["realized_pnl"], 40.0)

    def test_plan_a_step_lock_2r_3r_and_tight_trail_long(self) -> None:
        # 入场 100，止损 98（init_risk = 2.0）
        import copy
        plan_a_cfg = copy.deepcopy(self.cfg)
        plan_a_cfg["strategy"]["partial_tp_ratio"] = 0.5
        plan_a_cfg["strategy"]["trail_atr_mult_tight"] = 1.5
        pf = self._new_portfolio("ETH-USDT-SWAP", "long", entry_price=100.0, init_stop=98.0, notional=3000.0, margin=1000.0)
        closed = set()

        # 1) 达 +2.1R (104.2)：触发分批止盈 + 阶梯锁盈 2R（止损硬抬至 >= 102.0）
        monitor.manage_open_position(pf, "okx", "ETH-USDT-SWAP", _make_okx_ltf([100.0] * 35 + [104.2], atr_spread=1.0), plan_a_cfg, closed)
        pos = pf["okx"]["positions"]["ETH-USDT-SWAP"]
        self.assertEqual(pos["step_lock_level"], 2)
        self.assertGreaterEqual(pos["trail_stop"], 102.0)

        # 2) 达 +3.2R (106.4)：阶梯锁盈 3R（止损硬抬至 >= 104.0），且吊灯收紧至 1.5*ATR
        # 设 atr_spread=1.0 -> ATR ≈ 1.0，106.4 - 1.5*1.0 = 104.9 > 104.0
        monitor.manage_open_position(pf, "okx", "ETH-USDT-SWAP", _make_okx_ltf([100.0] * 35 + [106.4], atr_spread=1.0), plan_a_cfg, closed)
        pos = pf["okx"]["positions"]["ETH-USDT-SWAP"]
        self.assertEqual(pos["step_lock_level"], 3)
        self.assertGreaterEqual(pos["trail_stop"], 104.8)

    def test_is_htf_above_ema_blocks_short_in_choppy_bull(self) -> None:
        # 先涨后高位略回踩：EMA20 斜率走平/微拐但 close 仍在 EMA20 上方 -> is_htf_above_ema 仍为 True（禁空）
        prices = [100.0 + i * 0.5 for i in range(35)] + [116.8, 116.5, 116.4, 116.3, 116.2]
        df = _make_okx_ltf(prices, atr_spread=0.5)
        self.assertTrue(monitor.is_htf_above_ema(df, self.cfg))

        # 真正跌破 EMA20 后才放行做空
        prices_bear = [100.0 + i * 0.2 for i in range(30)] + [104.0, 102.0, 100.0, 98.0, 96.0, 95.0]
        df_bear = _make_okx_ltf(prices_bear, atr_spread=0.5)
        self.assertFalse(monitor.is_htf_above_ema(df_bear, self.cfg))

    def test_normalize_portfolio_backward_compatible_with_live_file(self) -> None:
        # 直接加载仓库真实 paper_portfolio.json 验证向后兼容补全字段
        import json
        live_pf = json.loads(Path("data/paper_portfolio.json").read_text(encoding="utf-8"))
        norm = monitor.normalize_portfolio(live_pf, self.cfg)
        for acc_key in ("a_share", "okx"):
            for pos in norm[acc_key]["positions"].values():
                self.assertIn("partial_tp_done", pos)
                self.assertIn("step_lock_level", pos)


if __name__ == "__main__":
    unittest.main()
