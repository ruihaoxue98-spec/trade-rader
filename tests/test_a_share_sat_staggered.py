import copy
import csv
import json
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import dashboard
import monitor


def _make_a_daily(closes: list[float], end_date: str = "2026-10-30") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(closes))
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        c = float(c)
        o = float(closes[i - 1]) if i > 0 else c
        rows.append(
            {
                "ts": d.strftime("%Y-%m-%d"),
                "open": o,
                "close": c,
                "high": max(o, c) * 1.005,
                "low": min(o, c) * 0.995,
                "volume": 2_000_000.0,
            }
        )
    return pd.DataFrame(rows)


def _make_a_60m(last_close: float) -> pd.DataFrame:
    dates = pd.date_range(end="2026-12-22 10:30", periods=4, freq="60min", tz=monitor.BJ_TZ)
    c = np.array([last_close * 0.995, last_close * 0.998, last_close * 0.999, last_close], dtype=float)
    return pd.DataFrame(
        {
            "ts": [int(ts.timestamp() * 1000) for ts in dates],
            "dt": dates,
            "open": c * 0.999,
            "high": c * 1.005,
            "low": c * 0.995,
            "close": c,
            "volume": np.full(4, 500_000.0),
        }
    )


def _trend_series(n: int, start: float, daily_ret: float, noise: float = 0.002) -> list[float]:
    arr = [start]
    for i in range(1, n):
        jitter = noise if (i % 2 == 0) else -noise * 0.8
        arr.append(arr[-1] * (1.0 + daily_ret + jitter))
    return arr


class TestAShareSatStaggered(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.cfg = monitor.load_config()

        self._orig_data_dir = monitor.DATA_DIR
        self._orig_pf = monitor.PORTFOLIO_PATH
        self._orig_csv = monitor.TRADES_CSV_PATH
        self._orig_weekly = monitor.WEEKLY_REPORT_PATH
        monitor.DATA_DIR = self.tmp
        monitor.PORTFOLIO_PATH = self.tmp / "paper_portfolio.json"
        monitor.TRADES_CSV_PATH = self.tmp / "trades_history.csv"
        monitor.WEEKLY_REPORT_PATH = self.tmp / "weekly_report.md"

    def tearDown(self) -> None:
        monitor.DATA_DIR = self._orig_data_dir
        monitor.PORTFOLIO_PATH = self._orig_pf
        monitor.TRADES_CSV_PATH = self._orig_csv
        monitor.WEEKLY_REPORT_PATH = self._orig_weekly
        self._tmpdir.cleanup()

    def _empty_pf(self, a_cash: float = 300000.0) -> dict:
        return {
            "updated_at": "",
            "pending_trades": [],
            "okx": {
                "initial_capital": 7500.0,
                "cash": 7500.0,
                "realized_pnl": 0.0,
                "positions": {},
            },
            "a_share": {
                "initial_capital": a_cash,
                "cash": a_cash,
                "realized_pnl": 0.0,
                "positions": {},
            },
        }

    def _mini_cfg(self) -> dict:
        cfg = copy.deepcopy(self.cfg)
        cfg["a_share_rotation_pools"] = {
            "core_etfs": [
                {"code": "515880", "name": "通信ETF", "asset_type": "etf", "sector": "光通信"},
                {"code": "512480", "name": "半导体ETF", "asset_type": "etf", "sector": "半导体"},
                {"code": "512880", "name": "证券ETF", "asset_type": "etf", "sector": "金融"},
                {"code": "515790", "name": "光伏ETF", "asset_type": "etf", "sector": "新能源"},
            ],
            "sat_stocks": [
                {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信"},
                {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体"},
                {"code": "601899", "name": "紫金矿业", "asset_type": "stock", "sector": "资源周期"},
                {"code": "002281", "name": "光迅科技", "asset_type": "stock", "sector": "光通信"},
                {"code": "601012", "name": "隆基绿能", "asset_type": "stock", "sector": "新能源"},
            ],
        }
        return cfg

    def test_v6_1_config_schema_preserves_capital_us_and_crypto(self) -> None:
        """校验 config.json v6.1 错峰参数齐全，且 initial_capital / 美股 / 币圈参数保持原样。"""
        s = self.cfg["strategy"]
        self.assertTrue(s.get("a_rot_sat_staggered_enabled"))
        self.assertEqual(s.get("a_rot_sat_tranche_offset_td"), 10)
        self.assertAlmostEqual(float(s.get("a_rot_sat_lot_overrun_tolerance")), 1.20)
        self.assertAlmostEqual(float(s.get("a_rot_sat_weight")), 0.50)
        self.assertEqual(s.get("a_rot_sat_top_k"), 2)
        self.assertEqual(s.get("a_rot_sat_rebalance_trading_days"), 20)
        # 严格校验未触碰资金及美股/币圈配置
        self.assertEqual(self.cfg["accounts"]["okx"]["initial_capital"], 7500.0)
        self.assertEqual(self.cfg["accounts"]["a_share"]["initial_capital"], 300000.0)
        self.assertEqual(s.get("us_rot_top_k"), 3)
        self.assertEqual(s.get("us_rot_rebalance_trading_days"), 10)
        self.assertEqual(s.get("crypto_ltf_bar"), "4H")

    def test_cold_start_s0_opens_25pct_and_s1_waits_10_trading_days(self) -> None:
        """1) 冷启动 S0 首次开仓 25% 且 S1 受护栏延迟，满 10 个交易日后 S1 首次激活。"""
        cfg = self._mini_cfg()
        pf = self._empty_pf(a_cash=300000.0)
        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "515880": (_trend_series(80, 1.0, 0.006, 0.001), 1.62),
            "512480": (_trend_series(80, 1.0, 0.005, 0.001), 1.48),
            "512880": (_trend_series(80, 1.0, 0.004, 0.001), 1.36),
            "515790": (_trend_series(80, 1.0, -0.003, 0.002), 0.78),
            "300308": (_trend_series(80, 100.0, 0.007, 0.001), 120.0),  # Top1 光通信
            "688981": (_trend_series(80, 50.0, 0.005, 0.001), 70.0),    # Top2 半导体
            "601899": (_trend_series(80, 15.0, 0.003, 0.001), 19.0),    # Top3 资源周期
            "002281": (_trend_series(80, 40.0, 0.006, 0.001), 65.0),    # 同光通信被过滤
            "601012": (_trend_series(80, 20.0, -0.004, 0.002), 14.5),
        }

        def _fake_fetch(code, asset_type):
            closes, live = kline_map[code]
            return _make_a_daily(closes), _make_a_60m(live)

        # Day 0: 2026-11-02 冷启动
        dt_day0 = datetime(2026, 11, 2, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fake_fetch),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day0),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        pos = pf["a_share"]["positions"]
        core_keys = {k for k, v in pos.items() if v["source_tag"] == monitor.A_ROT_CORE_SOURCE}
        sat_keys = {k for k, v in pos.items() if v["source_tag"] == monitor.A_ROT_SAT_SOURCE}
        self.assertEqual(core_keys, {"515880", "512480", "512880"})
        self.assertEqual(sat_keys, {"A_SHARE:300308:S0", "A_SHARE:688981:S0"})
        for k in sat_keys:
            self.assertEqual(pos[k]["tranche_id"], "S0")
            self.assertEqual(pos[k]["entry_tag"], "卫星龙头月度轮动[S0]")
            self.assertEqual(pos[k]["source_tag"], monitor.A_ROT_SAT_SOURCE)
            self.assertEqual(pos[k]["shares"] % 100, 0)

        # 卫星 S0 仅占 ~25%（75k），留出 ~25% 现金给 S1
        s0_sum = sum(pos[k]["notional"] for k in sat_keys)
        self.assertAlmostEqual(s0_sum, 75000.0, delta=6000.0)
        self.assertEqual(pf["a_rot_stock_last_rebalance_date"], "2026-11-02")
        self.assertEqual(pf["a_rot_stock_s0_last_rebalance_date"], "2026-11-02")
        self.assertFalse(pf.get("a_rot_stock_s1_last_rebalance_date"))

        # Day +5 交易日（2026-11-09）：不足 10 交易日，S1 仍不激活
        dt_day5 = datetime(2026, 11, 9, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fake_fetch),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day5),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        self.assertFalse(pf.get("a_rot_stock_s1_last_rebalance_date"))
        self.assertEqual(
            {k for k, v in pf["a_share"]["positions"].items() if v["source_tag"] == monitor.A_ROT_SAT_SOURCE},
            {"A_SHARE:300308:S0", "A_SHARE:688981:S0"},
        )

        # Day +10 交易日（2026-11-16）：满 10 个交易日，S1 首次激活（与核心桶同频）
        dt_day10 = datetime(2026, 11, 16, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fake_fetch),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day10),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        self.assertEqual(pf["a_rot_stock_s0_last_rebalance_date"], "2026-11-02")
        self.assertEqual(pf["a_rot_stock_s1_last_rebalance_date"], "2026-11-16")
        sat_keys_after = {k for k, v in pf["a_share"]["positions"].items() if v["source_tag"] == monitor.A_ROT_SAT_SOURCE}
        self.assertEqual(
            sat_keys_after,
            {"A_SHARE:300308:S0", "A_SHARE:688981:S0", "A_SHARE:300308:S1", "A_SHARE:688981:S1"},
        )
        self.assertEqual(pf["a_share"]["positions"]["A_SHARE:300308:S1"]["tranche_id"], "S1")
        self.assertEqual(pf["a_share"]["positions"]["A_SHARE:300308:S1"]["entry_tag"], "卫星龙头月度轮动[S1]")

    def test_s0_and_s1_coexist_same_stock_and_rebalance_independently(self) -> None:
        """2) S0 与 S1 同持 300308 互不覆盖；S0 到期换仓卖出 300308 时 S1 的 300308 完好保留。"""
        cfg = self._mini_cfg()
        pf = self._empty_pf(a_cash=150000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-11-30"
        pf["a_rot_stock_last_rebalance_date"] = "2026-11-02"
        pf["a_rot_stock_s0_last_rebalance_date"] = "2026-11-02"  # 到 11-30 满 20 td -> S0 到期
        pf["a_rot_stock_s1_last_rebalance_date"] = "2026-11-16"  # 到 11-30 仅 10 td -> S1 未到期

        pf["a_share"]["positions"] = {
            "A_SHARE:300308:S0": {
                "market": "a_share", "symbol": "300308", "tranche_id": "S0", "shares": 300,
                "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S0]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-02T10:30:00+08:00", "entry_price": 120.0, "last_price": 115.0,
                "leverage": 1.0, "notional": 36000.0, "margin_used": 36000.0, "unrealized_pnl": -1500.0,
            },
            "A_SHARE:688981:S0": {
                "market": "a_share", "symbol": "688981", "tranche_id": "S0", "shares": 500,
                "name": "中芯国际", "asset_type": "stock", "sector": "半导体", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S0]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-02T10:30:00+08:00", "entry_price": 70.0, "last_price": 80.0,
                "leverage": 1.0, "notional": 35000.0, "margin_used": 35000.0, "unrealized_pnl": 5000.0,
            },
            "A_SHARE:300308:S1": {
                "market": "a_share", "symbol": "300308", "tranche_id": "S1", "shares": 300,
                "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S1]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-16T10:30:00+08:00", "entry_price": 125.0, "last_price": 115.0,
                "leverage": 1.0, "notional": 37500.0, "margin_used": 37500.0, "unrealized_pnl": -3000.0,
            },
            "A_SHARE:688981:S1": {
                "market": "a_share", "symbol": "688981", "tranche_id": "S1", "shares": 500,
                "name": "中芯国际", "asset_type": "stock", "sector": "半导体", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S1]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-16T10:30:00+08:00", "entry_price": 74.0, "last_price": 80.0,
                "leverage": 1.0, "notional": 37000.0, "margin_used": 37000.0, "unrealized_pnl": 3000.0,
            },
        }

        # 本轮 300308 转弱跌出 Top2，601899(紫金矿业) 与 688981(中芯国际) 为新 Top2
        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "300308": (_trend_series(80, 120.0, -0.003, 0.001), 115.0),  # 转弱
            "688981": (_trend_series(80, 50.0, 0.007, 0.001), 80.0),     # Top1 半导体
            "601899": (_trend_series(80, 15.0, 0.006, 0.001), 22.0),     # Top2 资源周期
            "002281": (_trend_series(80, 40.0, -0.002, 0.001), 35.0),
            "601012": (_trend_series(80, 20.0, -0.003, 0.001), 15.0),
        }
        dt_day20 = datetime(2026, 11, 30, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (_make_a_daily(kline_map[c][0]), _make_a_60m(kline_map[c][1]))),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day20),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        pos = pf["a_share"]["positions"]
        self.assertNotIn("A_SHARE:300308:S0", pos)
        self.assertIn("A_SHARE:688981:S0", pos)
        self.assertIn("A_SHARE:601899:S0", pos)
        # S1 未到期，原 300308 与 688981 完好保留
        self.assertIn("A_SHARE:300308:S1", pos)
        self.assertIn("A_SHARE:688981:S1", pos)
        self.assertEqual(pf["a_rot_stock_s0_last_rebalance_date"], "2026-11-30")
        self.assertEqual(pf["a_rot_stock_s1_last_rebalance_date"], "2026-11-16")

    def test_legacy_bare_key_treated_as_s0_without_duplication(self) -> None:
        """历史无后缀键（300308 / 601012）升级后自动归属 S0：留任不重复开仓，跌出时正常平仓。"""
        cfg = self._mini_cfg()
        pf = self._empty_pf(a_cash=200000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-11-30"
        pf["a_rot_stock_last_rebalance_date"] = "2026-11-02"  # S0 到期，且 S1 尚未激活（冷启动保护）
        pf["a_share"]["positions"] = {
            "300308": {
                "market": "a_share", "symbol": "300308", "name": "中际旭创", "asset_type": "stock",
                "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_SAT_ENTRY,
                "source_tag": monitor.A_ROT_SAT_SOURCE, "entry_time": "2026-11-02T10:00:00+08:00",
                "entry_price": 100.0, "last_price": 120.0, "leverage": 1.0,
                "notional": 37000.0, "margin_used": 37000.0, "unrealized_pnl": 7400.0,
            },
            "601012": {
                "market": "a_share", "symbol": "601012", "name": "隆基绿能", "asset_type": "stock",
                "sector": "新能源", "side": "long", "entry_tag": monitor.A_ROT_SAT_ENTRY,
                "source_tag": monitor.A_ROT_SAT_SOURCE, "entry_time": "2026-11-02T10:00:00+08:00",
                "entry_price": 20.0, "last_price": 16.0, "leverage": 1.0,
                "notional": 37000.0, "margin_used": 37000.0, "unrealized_pnl": -7400.0,
            },
        }
        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "300308": (_trend_series(80, 100.0, 0.008, 0.001), 120.0),  # 留任
            "688981": (_trend_series(80, 50.0, 0.006, 0.001), 70.0),    # 新进
            "601899": (_trend_series(80, 15.0, 0.003, 0.001), 18.0),
            "002281": (_trend_series(80, 40.0, 0.005, 0.001), 55.0),
            "601012": (_trend_series(80, 20.0, -0.004, 0.001), 16.0),   # 跌出平仓
        }
        dt_now = datetime(2026, 11, 30, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (_make_a_daily(kline_map[c][0]), _make_a_60m(kline_map[c][1]))),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_now),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        pos = pf["a_share"]["positions"]
        self.assertIn("300308", pos)
        self.assertNotIn("A_SHARE:300308:S0", pos)  # 不重复开仓
        self.assertNotIn("601012", pos)             # 历史裸键正常平仓
        self.assertIn("A_SHARE:688981:S0", pos)     # 补开第 2 槽

    def test_bear_defense_clears_core_s0_s1_with_t1_and_suspension_deferral(self) -> None:
        """3) 510300 <= EMA60 时清仓核心 + S0/S1；覆盖 T+1 拦截、停牌顺延、以及同股 S0+S1 同日平仓 CSV 无去重碰撞。"""
        cfg = self._mini_cfg()
        pf = self._empty_pf(a_cash=80000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-11-02"  # 到期触发大盘门控检查
        pf["a_rot_stock_s0_last_rebalance_date"] = "2026-11-02"
        pf["a_rot_stock_s1_last_rebalance_date"] = "2026-11-16"
        pf["a_share"]["positions"] = {
            "515880": {
                "market": "a_share", "symbol": "515880", "name": "通信ETF", "asset_type": "etf",
                "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_CORE_ENTRY,
                "source_tag": monitor.A_ROT_CORE_SOURCE, "entry_time": "2026-11-10T10:00:00+08:00",
                "entry_price": 1.50, "last_price": 1.40, "leverage": 1.0,
                "notional": 50000.0, "margin_used": 50000.0, "unrealized_pnl": -3333.33,
            },
            # 同一只股 300308 同时在 S0 与 S1 隔夜持仓 -> 同分钟双平仓不得发生 trade_id 碰撞
            "A_SHARE:300308:S0": {
                "market": "a_share", "symbol": "300308", "tranche_id": "S0", "shares": 300,
                "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S0]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-10T10:00:00+08:00", "entry_price": 120.0, "last_price": 110.0,
                "leverage": 1.0, "notional": 36000.0, "margin_used": 36000.0, "unrealized_pnl": -3000.0,
            },
            "A_SHARE:300308:S1": {
                "market": "a_share", "symbol": "300308", "tranche_id": "S1", "shares": 300,
                "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S1]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-10T10:00:00+08:00", "entry_price": 120.0, "last_price": 110.0,
                "leverage": 1.0, "notional": 36000.0, "margin_used": 36000.0, "unrealized_pnl": -3000.0,
            },
            # 当日新买 S1 -> T+1 拦截
            "A_SHARE:688981:S1": {
                "market": "a_share", "symbol": "688981", "tranche_id": "S1", "shares": 500,
                "name": "中芯国际", "asset_type": "stock", "sector": "半导体", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S1]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-30T09:45:00+08:00", "entry_price": 72.0, "last_price": 70.0,
                "leverage": 1.0, "notional": 36000.0, "margin_used": 36000.0, "unrealized_pnl": -1000.0,
            },
            # 停牌 S0（行情返回 None, None）-> 标记 pending_rot_exit 顺延
            "A_SHARE:601899:S0": {
                "market": "a_share", "symbol": "601899", "tranche_id": "S0", "shares": 1800,
                "name": "紫金矿业", "asset_type": "stock", "sector": "资源周期", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S0]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-11-10T10:00:00+08:00", "entry_price": 20.0, "last_price": 20.0,
                "leverage": 1.0, "notional": 36000.0, "margin_used": 36000.0, "unrealized_pnl": 0.0,
            },
        }

        bear_bench = _trend_series(80, 4.8, -0.004, 0.001)
        kline_day1 = {
            "510300": (_make_a_daily(bear_bench), _make_a_60m(bear_bench[-1])),
            "515880": (_make_a_daily(_trend_series(80, 1.5, -0.002)), _make_a_60m(1.40)),
            "300308": (_make_a_daily(_trend_series(80, 120.0, -0.002)), _make_a_60m(110.0)),
            "688981": (_make_a_daily(_trend_series(80, 72.0, -0.002)), _make_a_60m(70.0)),
            "601899": (None, None),  # 停牌/行情缺失
        }
        dt_day1 = datetime(2026, 11, 30, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: kline_day1[c]),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day1),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        pos = pf["a_share"]["positions"]
        self.assertNotIn("515880", pos)
        self.assertNotIn("A_SHARE:300308:S0", pos)
        self.assertNotIn("A_SHARE:300308:S1", pos)
        # T+1 与停牌持仓均保留并标记 pending_rot_exit
        self.assertIn("A_SHARE:688981:S1", pos)
        self.assertIn("510300跌破EMA60", pos["A_SHARE:688981:S1"]["pending_rot_exit"])
        self.assertIn("A_SHARE:601899:S0", pos)
        self.assertIn("510300跌破EMA60", pos["A_SHARE:601899:S0"]["pending_rot_exit"])

        # 检查 CSV 落盘了 3 笔（515880 + 300308[S0] + 300308[S1]），无去重碰撞
        with open(monitor.TRADES_CSV_PATH, "r", encoding="utf-8-sig") as f:
            rows_day1 = list(csv.DictReader(f))
        self.assertEqual(len(rows_day1), 3)
        self.assertEqual([r["symbol"] for r in rows_day1].count("300308"), 2)
        self.assertEqual(len({r["trade_id"] for r in rows_day1}), 3)

        # 次交易日（2026-12-01）：601899 复牌 + 688981 T+1 解锁 -> 两笔顺延仓位全部清空
        kline_day2 = {
            "510300": (_make_a_daily(bear_bench), _make_a_60m(bear_bench[-1])),
            "688981": (_make_a_daily(_trend_series(80, 72.0, -0.002)), _make_a_60m(69.0)),
            "601899": (_make_a_daily(_trend_series(80, 20.0, -0.001)), _make_a_60m(19.5)),
        }
        dt_day2 = datetime(2026, 12, 1, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: kline_day2[c]),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day2),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        self.assertEqual(pf["a_share"]["positions"], {})
        with open(monitor.TRADES_CSV_PATH, "r", encoding="utf-8-sig") as f:
            rows_day2 = list(csv.DictReader(f))
        self.assertEqual(len(rows_day2), 5)

    def test_high_price_stock_lot_tolerance_and_auto_fallback(self) -> None:
        """4) 高价股 1 手超限自动顺延下一候选龙头；在 1.20x 容差内允许买 1 手；现金不足 1 手亦顺延。"""
        cfg = self._mini_cfg()
        cfg["a_share_rotation_pools"]["sat_stocks"] = [
            {"code": "688256", "name": "寒武纪", "asset_type": "stock", "sector": "AI芯片"},
            {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信"},
            {"code": "002281", "name": "光迅科技", "asset_type": "stock", "sector": "光通信"},
            {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体"},
            {"code": "601899", "name": "紫金矿业", "asset_type": "stock", "sector": "资源周期"},
        ]
        pf = self._empty_pf(a_cash=300000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-12-21"  # 仅测卫星桶 S0
        # 单槽预算 = 300k * 25% / 2 = 37,500；容差上限 = 37,500 * 1.20 = 45,000
        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "688256": (_trend_series(80, 400.0, 0.010, 0.001), 600.0),  # #1 1手=60k > 45k -> 顺延跳过
            "300308": (_trend_series(80, 300.0, 0.008, 0.001), 420.0),  # #2 1手=42k <= 45k -> 容差内买 1 手
            "002281": (_trend_series(80, 40.0, 0.007, 0.001), 60.0),    # #3 同光通信 -> 同行业跳过
            "688981": (_trend_series(80, 50.0, 0.006, 0.001), 80.0),    # #4 半导体 -> 顺延入选，按整手买入
            "601899": (_trend_series(80, 15.0, 0.004, 0.001), 20.0),    # #5 备选
        }
        dt_now = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (_make_a_daily(kline_map[c][0]), _make_a_60m(kline_map[c][1]))),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_now),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        pos = pf["a_share"]["positions"]
        self.assertNotIn("A_SHARE:688256:S0", pos)
        self.assertNotIn("A_SHARE:002281:S0", pos)
        self.assertEqual(set(pos.keys()), {"A_SHARE:300308:S0", "A_SHARE:688981:S0"})
        self.assertEqual(pos["A_SHARE:300308:S0"]["shares"], 100)
        self.assertAlmostEqual(pos["A_SHARE:300308:S0"]["notional"], 42000.0, places=2)
        # 剩余 room = 75,000 - 42,000 = 33,000 -> floor(33,000 / 8,000) = 4 手 = 400 股 = 32,000
        self.assertEqual(pos["A_SHARE:688981:S0"]["shares"], 400)
        self.assertAlmostEqual(pos["A_SHARE:688981:S0"]["notional"], 32000.0, places=2)

        # 额外验证：现金不足买 1 手高价股时自动顺延至低价股
        pf2 = self._empty_pf(a_cash=300000.0)
        pf2["a_share"]["cash"] = 25000.0  # 仅余 2.5 万现金（300308 1手=4.2万买不起，688981 1手=8千买得起）
        pf2["a_rot_etf_last_rebalance_date"] = "2026-12-21"
        pf2["a_share"]["positions"]["515880"] = {
            "market": "a_share", "symbol": "515880", "name": "通信ETF", "asset_type": "etf",
            "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_CORE_ENTRY,
            "source_tag": monitor.A_ROT_CORE_SOURCE, "entry_time": "2026-12-20T10:00:00+08:00",
            "entry_price": 1.5, "last_price": 1.5, "leverage": 1.0,
            "notional": 275000.0, "margin_used": 275000.0, "unrealized_pnl": 0.0,
        }
        kline_map["515880"] = (_trend_series(80, 1.0, 0.005, 0.001), 1.5)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (_make_a_daily(kline_map[c][0]), _make_a_60m(kline_map[c][1]))),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_now),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf2, cfg, set())

        sat2 = {k for k, v in pf2["a_share"]["positions"].items() if v["source_tag"] == monitor.A_ROT_SAT_SOURCE}
        self.assertNotIn("A_SHARE:300308:S0", sat2)
        self.assertIn("A_SHARE:002281:S0", sat2)  # 300308 现金不足跳过后，同行业光通信由 002281(60元/股) 顺延补位

    def test_staggered_disabled_preserves_legacy_single_satellite_behavior(self) -> None:
        """5) a_rot_sat_staggered_enabled=false 时 100% 退回原 v6 单卫星桶行为（50% 仓位、无后缀键、无 S1）。"""
        cfg = self._mini_cfg()
        cfg["strategy"]["a_rot_sat_staggered_enabled"] = False
        pf = self._empty_pf(a_cash=300000.0)
        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "515880": (_trend_series(80, 1.0, 0.006, 0.001), 1.62),
            "512480": (_trend_series(80, 1.0, 0.005, 0.001), 1.48),
            "512880": (_trend_series(80, 1.0, 0.004, 0.001), 1.36),
            "515790": (_trend_series(80, 1.0, -0.003, 0.002), 0.78),
            "300308": (_trend_series(80, 100.0, 0.007, 0.001), 175.0),
            "688981": (_trend_series(80, 50.0, 0.005, 0.001), 74.5),
            "601899": (_trend_series(80, 15.0, 0.003, 0.001), 19.0),
            "002281": (_trend_series(80, 40.0, 0.006, 0.001), 65.0),
            "601012": (_trend_series(80, 20.0, -0.004, 0.002), 14.5),
        }
        dt_now = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (_make_a_daily(kline_map[c][0]), _make_a_60m(kline_map[c][1]))),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_now),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        pos = pf["a_share"]["positions"]
        sat_pos = {k: v for k, v in pos.items() if v["source_tag"] == monitor.A_ROT_SAT_SOURCE}
        self.assertEqual(set(sat_pos.keys()), {"300308", "688981"})
        self.assertAlmostEqual(sum(v["notional"] for v in sat_pos.values()), 150000.0, delta=2000.0)
        for v in sat_pos.values():
            self.assertNotIn("tranche_id", v)
            self.assertEqual(v["entry_tag"], monitor.A_ROT_SAT_ENTRY)
        self.assertEqual(pf["a_rot_stock_last_rebalance_date"], "2026-12-22")
        self.assertNotIn("a_rot_stock_s1_last_rebalance_date", pf)

    def test_dashboard_exports_staggered_s0_s1_and_app_js_valid(self) -> None:
        """6) dashboard.py 正确导出 S0/S1 双子桶进度、冷启动状态、同股跨子桶合规性，且 docs/assets/app.js 语法与转义正常。"""
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "docs").mkdir(parents=True, exist_ok=True)

        # Case A: 冷启动期（S0 刚开仓，S1 等待满 10 交易日）
        today_bj = datetime.now(monitor.BJ_TZ).date().isoformat()
        pf_cold = self._empty_pf(a_cash=225000.0)
        pf_cold["a_rot_etf_last_rebalance_date"] = today_bj
        pf_cold["a_rot_stock_last_rebalance_date"] = today_bj
        pf_cold["a_rot_stock_s0_last_rebalance_date"] = today_bj
        pf_cold["a_share"]["positions"] = {
            "A_SHARE:300308:S0": {
                "market": "a_share", "symbol": "300308", "tranche_id": "S0", "shares": 200,
                "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S0]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": f"{today_bj}T10:00:00+08:00", "entry_price": 175.0, "last_price": 180.0,
                "leverage": 1.0, "notional": 35000.0, "margin_used": 35000.0, "unrealized_pnl": 1000.0,
            },
        }
        payload_cold = dashboard.refresh_dashboard(pf_cold, base_dir=self.tmp, fetch_tracks=False)
        ash_cold = payload_cold["strategy_status"]["a_share"]
        self.assertTrue(ash_cold["sat_staggered_enabled"])
        self.assertIn("卫星双子桶错峰（25%×2）", ash_cold["arch_badge"])
        self.assertIn("卫星双子桶错峰（25%×2", ash_cold["subtitle"])
        self.assertEqual(ash_cold["rebalance_sat_s1"]["state"], "cold_start_wait")
        self.assertFalse(ash_cold["rebalance_sat_s1"]["due_now"])
        self.assertEqual(payload_cold["a_rot_stock_last_rebalance_date"], today_bj)
        self.assertEqual(payload_cold["a_rot_stock_s1_last_rebalance_date"], "")

        # 精确验证 build_strategy_status 在 S0 后第 3 个交易日的冷启动倒计时进度
        pf_mid = copy.deepcopy(pf_cold)
        pf_mid["a_rot_stock_last_rebalance_date"] = "2026-12-18"
        pf_mid["a_rot_stock_s0_last_rebalance_date"] = "2026-12-18"
        dt_cold = datetime(2026, 12, 23, 14, 0, tzinfo=monitor.BJ_TZ)
        st_mid = dashboard.build_strategy_status(pf_mid, payload_cold["positions"], self.cfg, {}, dt_cold)
        self.assertEqual(st_mid["a_share"]["rebalance_sat_s1"]["state"], "cold_start_wait")
        self.assertEqual(st_mid["a_share"]["rebalance_sat_s1"]["elapsed_td"], 3)
        self.assertEqual(st_mid["a_share"]["rebalance_sat_s1"]["remaining_td"], 7)

        # Case B: 双子桶均激活且 S0/S1 同时持有 300308（光通信），桶内仍应判定合规
        pf_both = self._empty_pf(a_cash=150000.0)
        pf_both["a_rot_etf_last_rebalance_date"] = "2026-12-22"
        pf_both["a_rot_stock_last_rebalance_date"] = "2026-12-08"
        pf_both["a_rot_stock_s0_last_rebalance_date"] = "2026-12-08"
        pf_both["a_rot_stock_s1_last_rebalance_date"] = "2026-12-22"
        pf_both["a_share"]["positions"] = {
            "A_SHARE:300308:S0": {
                "market": "a_share", "symbol": "300308", "tranche_id": "S0", "shares": 200,
                "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S0]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-12-08T10:00:00+08:00", "entry_price": 170.0, "last_price": 185.0,
                "leverage": 1.0, "notional": 34000.0, "margin_used": 34000.0, "unrealized_pnl": 3000.0,
            },
            "A_SHARE:300308:S1": {
                "market": "a_share", "symbol": "300308", "tranche_id": "S1", "shares": 200,
                "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "side": "long",
                "entry_tag": "卫星龙头月度轮动[S1]", "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-12-22T10:00:00+08:00", "entry_price": 180.0, "last_price": 185.0,
                "leverage": 1.0, "notional": 36000.0, "margin_used": 36000.0, "unrealized_pnl": 1000.0,
            },
        }
        payload_both = dashboard.refresh_dashboard(pf_both, base_dir=self.tmp, fetch_tracks=False)
        self.assertEqual(payload_both["a_rot_stock_last_rebalance_date"], "2026-12-08")
        self.assertEqual(payload_both["a_rot_stock_s1_last_rebalance_date"], "2026-12-22")
        self.assertEqual(len(payload_both["positions"]), 2)
        self.assertEqual({p["pos_key"] for p in payload_both["positions"]}, {"A_SHARE:300308:S0", "A_SHARE:300308:S1"})
        self.assertEqual({p["tranche_id"] for p in payload_both["positions"]}, {"S0", "S1"})
        self.assertTrue(all(p["symbol"] == "300308" for p in payload_both["positions"]))
        self.assertTrue(payload_both["sector_distribution"]["all_compliant"])
        self.assertEqual(payload_both["sector_distribution"]["sat_total_slots"], 4)
        self.assertEqual(payload_both["strategy_status"]["a_share"]["sat_s0_open_positions"], 1)
        self.assertEqual(payload_both["strategy_status"]["a_share"]["sat_s1_open_positions"], 1)

        # 前端 JS 语法检查与 XSS 转义检查
        app_js = Path(monitor.__file__).resolve().parent / "docs" / "assets" / "app.js"
        res = subprocess.run(["node", "--check", str(app_js)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        js_text = app_js.read_text(encoding="utf-8")
        self.assertIn("rebalance_sat_s0", js_text)
        self.assertIn("rebalance_sat_s1", js_text)
        self.assertIn("a_rot_stock_s1_last_rebalance_date", js_text)
        self.assertIn("esc(p.tranche_id)", js_text)
        self.assertIn("esc(pos.tranche_id)", js_text)
        self.assertIn("卫星龙头月度轮动", js_text)


if __name__ == "__main__":
    unittest.main()
