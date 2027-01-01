import copy
import json
import re
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

import backtest_a_share_daily_rot as bt
import dashboard
import monitor


def _trend_series(n: int, start: float, rate: float, amp: float = 0.001) -> list:
    vals = [float(start)]
    for i in range(1, n):
        vals.append(vals[-1] * (1.0 + rate + (amp if i % 2 == 0 else -amp)))
    return vals


def _make_a_daily(closes, end_date: str = "2026-12-21") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(closes))
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        c = float(c)
        o = float(closes[i - 1]) if i > 0 else c
        rows.append({
            "ts": d.strftime("%Y-%m-%d"),
            "open": o,
            "close": c,
            "high": max(o, c) * 1.005,
            "low": min(o, c) * 0.995,
            "volume": 1e6,
        })
    return pd.DataFrame(rows)


def _make_a_60m(live_px: float, n: int = 40) -> pd.DataFrame:
    base_ms = 1766000000000
    rows = []
    for i in range(n):
        c = float(live_px)
        rows.append({
            "ts": base_ms + i * 3600_000,
            "open": c,
            "high": c * 1.002,
            "low": c * 0.998,
            "close": c,
            "volume": 5e5,
        })
    return pd.DataFrame(rows)


class TestAShareDualRotation(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = monitor.load_config()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self._orig_data_dir = monitor.DATA_DIR
        self._orig_pf_path = monitor.PORTFOLIO_PATH
        self._orig_csv_path = monitor.TRADES_CSV_PATH
        self._orig_weekly_path = monitor.WEEKLY_REPORT_PATH
        monitor.DATA_DIR = self.tmp
        monitor.PORTFOLIO_PATH = self.tmp / "paper_portfolio.json"
        monitor.TRADES_CSV_PATH = self.tmp / "trades_history.csv"
        monitor.WEEKLY_REPORT_PATH = self.tmp / "weekly_report.md"

    def tearDown(self) -> None:
        monitor.DATA_DIR = self._orig_data_dir
        monitor.PORTFOLIO_PATH = self._orig_pf_path
        monitor.TRADES_CSV_PATH = self._orig_csv_path
        monitor.WEEKLY_REPORT_PATH = self._orig_weekly_path
        self.tmpdir.cleanup()

    def _empty_pf(self, a_cash: float = 300000.0) -> dict:
        return {
            "created_at": "2026-12-01T00:00:00+08:00",
            "updated_at": "2026-12-22T00:00:00+08:00",
            "last_weekly_report_week": "2026-W52",
            "pending_trades": [],
            "signal_history": {},
            "a_share": {
                "initial_capital": 300000.0,
                "cash": a_cash,
                "realized_pnl": 0.0,
                "positions": {},
            },
            "okx": {
                "initial_capital": 7500.0,
                "cash": 7500.0,
                "realized_pnl": 0.0,
                "positions": {},
            },
        }

    def test_v6_config_schema_and_sector_tags(self) -> None:
        s = self.cfg["strategy"]
        self.assertEqual(s["a_share_strategy_mode"], "dual_daily_rotation")
        self.assertEqual(s["a_rot_benchmark_code"], "510300")
        self.assertEqual(s["a_rot_bench_ema_len"], 60)
        self.assertEqual(s["a_rot_core_weight"], 0.5)
        self.assertEqual(s["a_rot_core_top_k"], 3)
        self.assertEqual(s["a_rot_core_rebalance_trading_days"], 10)
        self.assertEqual(s["a_rot_sat_weight"], 0.5)
        self.assertEqual(s["a_rot_sat_top_k"], 2)
        self.assertEqual(s["a_rot_sat_rebalance_trading_days"], 20)
        self.assertEqual(s["a_rot_sat_max_per_sector"], 1)

        pools = self.cfg["a_share_rotation_pools"]
        self.assertEqual(len(pools["core_etfs"]), 15)
        self.assertEqual(len(pools["sat_stocks"]), 35)
        self.assertTrue(all(x.get("sector") for x in pools["sat_stocks"]))

    def test_dual_bucket_normal_entry_weights_and_dates(self) -> None:
        """510300 > EMA60 时，核心 ETF 桶 50%(Top 3) 与卫星个股桶 50%(Top 2) 各自建仓并记录双桶调仓日期（v6 单卫星桶回归）。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["a_rot_sat_staggered_enabled"] = False
        cfg["a_share_rotation_pools"] = {
            "core_etfs": [
                {"code": "515880", "name": "通信ETF", "asset_type": "etf", "sector": "光通信"},
                {"code": "512480", "name": "半导体ETF", "asset_type": "etf", "sector": "半导体"},
                {"code": "512880", "name": "证券ETF", "asset_type": "etf", "sector": "金融"},
                {"code": "510300", "name": "沪深300ETF", "asset_type": "etf", "sector": "宽基ETF"},
                {"code": "515790", "name": "光伏ETF", "asset_type": "etf", "sector": "新能源"},
            ],
            "sat_stocks": [
                {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信"},
                {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体"},
                {"code": "601899", "name": "紫金矿业", "asset_type": "stock", "sector": "资源周期"},
                {"code": "601012", "name": "隆基绿能", "asset_type": "stock", "sector": "新能源"},
            ],
        }
        pf = self._empty_pf(a_cash=300000.0)
        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "515880": (_trend_series(80, 1.0, 0.006, 0.001), 1.62),  # ETF #1
            "512480": (_trend_series(80, 1.0, 0.005, 0.001), 1.48),  # ETF #2
            "512880": (_trend_series(80, 1.0, 0.004, 0.001), 1.36),  # ETF #3
            "515790": (_trend_series(80, 1.0, -0.003, 0.002), 0.78),  # 负收益剔除
            "300308": (_trend_series(80, 100.0, 0.007, 0.001), 175.0),  # Stock #1 光通信
            "688981": (_trend_series(80, 50.0, 0.005, 0.001), 74.5),    # Stock #2 半导体
            "601899": (_trend_series(80, 15.0, 0.003, 0.002), 19.0),    # Stock #3 落选
            "601012": (_trend_series(80, 20.0, -0.004, 0.002), 14.5),   # 负收益剔除
        }

        def _fake_fetch(code, asset_type):
            closes, live = kline_map[code]
            return _make_a_daily(closes), _make_a_60m(live)

        dt_bj = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fake_fetch),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        pos = pf["a_share"]["positions"]
        core_syms = {k for k, v in pos.items() if v["source_tag"] == monitor.A_ROT_CORE_SOURCE}
        sat_syms = {k for k, v in pos.items() if v["source_tag"] == monitor.A_ROT_SAT_SOURCE}
        self.assertEqual(core_syms, {"515880", "512480", "512880"})
        self.assertEqual(sat_syms, {"300308", "688981"})

        # 50% 核心桶 (150k / 3 = 50k 每仓) + 50% 卫星桶 (150k / 2 = 75k 每仓)
        core_sum = sum(pos[k]["notional"] for k in core_syms)
        sat_sum = sum(pos[k]["notional"] for k in sat_syms)
        self.assertAlmostEqual(core_sum, 150000.0, delta=1500.0)
        self.assertAlmostEqual(sat_sum, 150000.0, delta=2000.0)
        self.assertEqual(pf["a_rot_etf_last_rebalance_date"], "2026-12-22")
        self.assertEqual(pf["a_rot_stock_last_rebalance_date"], "2026-12-22")
        self.assertEqual(mock_push.call_count, 5)

    def test_satellite_bucket_enforces_max_one_per_sector(self) -> None:
        """卫星桶同行业限 1 只：前三名同属光通信时，仅选第 1 名，顺延选取半导体龙头（v6 单卫星桶回归）。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["a_rot_sat_staggered_enabled"] = False
        cfg["a_share_rotation_pools"] = {
            "core_etfs": [{"code": "515880", "name": "通信ETF", "asset_type": "etf", "sector": "光通信"}],
            "sat_stocks": [
                {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信"},
                {"code": "002281", "name": "光迅科技", "asset_type": "stock", "sector": "光通信"},
                {"code": "601138", "name": "工业富联", "asset_type": "stock", "sector": "光通信"},
                {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体"},
                {"code": "601899", "name": "紫金矿业", "asset_type": "stock", "sector": "资源周期"},
            ],
        }
        pf = self._empty_pf(a_cash=300000.0)
        # 跳过核心桶，仅测卫星桶
        pf["a_rot_etf_last_rebalance_date"] = "2026-12-21"
        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "300308": (_trend_series(80, 100.0, 0.009, 0.001), 205.0),  # 光通信 #1
            "002281": (_trend_series(80, 40.0, 0.008, 0.001), 76.0),    # 光通信 #2 -> 同行业应跳过
            "601138": (_trend_series(80, 20.0, 0.007, 0.001), 35.0),    # 光通信 #3 -> 同行业应跳过
            "688981": (_trend_series(80, 50.0, 0.005, 0.001), 74.0),    # 半导体 #4 -> 应入选第 2 槽
            "601899": (_trend_series(80, 15.0, 0.003, 0.001), 19.0),    # 资源周期 #5 -> 满额 Top 2 不选
        }

        dt_bj = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (_make_a_daily(kline_map[c][0]), _make_a_60m(kline_map[c][1]))),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        sat_pos = {k: v for k, v in pf["a_share"]["positions"].items() if v["source_tag"] == monitor.A_ROT_SAT_SOURCE}
        self.assertEqual(set(sat_pos.keys()), {"300308", "688981"})
        sectors = [v["sector"] for v in sat_pos.values()]
        self.assertEqual(len(set(sectors)), 2)

        # 同步校验回测脚本同行业限额函数一致
        meta_map = {x["code"]: x for x in cfg["a_share_rotation_pools"]["sat_stocks"]}
        bt_picks = bt.select_top_k_with_sector_cap(
            [("300308", 10.0), ("002281", 9.0), ("601138", 8.0), ("688981", 6.0), ("601899", 4.0)],
            meta_map,
            top_k=2,
            max_per_sector=1,
        )
        self.assertEqual(bt_picks, ["300308", "688981"])

    def test_defense_exit_below_ema60_with_t_plus_1_deferral_and_exact_fees(self) -> None:
        """510300 <= EMA60 全仓防守退出：隔夜仓位立即平仓扣真实税费，当日建仓受 T+1 拦截并顺延次交易日清仓。"""
        pf = self._empty_pf(a_cash=100000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-12-01"
        pf["a_rot_stock_last_rebalance_date"] = "2026-12-01"
        pf["a_share"]["positions"] = {
            "512480": {
                "market": "a_share", "symbol": "512480", "name": "半导体ETF", "asset_type": "etf",
                "sector": "半导体", "side": "long", "entry_tag": monitor.A_ROT_CORE_ENTRY,
                "source_tag": monitor.A_ROT_CORE_SOURCE, "entry_time": "2026-12-10T10:00:00+08:00",
                "entry_price": 1.00, "last_price": 1.00, "leverage": 1.0,
                "notional": 50000.0, "margin_used": 50000.0, "unrealized_pnl": 0.0,
            },
            "300308": {
                "market": "a_share", "symbol": "300308", "name": "中际旭创", "asset_type": "stock",
                "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_SAT_ENTRY,
                "source_tag": monitor.A_ROT_SAT_SOURCE, "entry_time": "2026-12-10T10:00:00+08:00",
                "entry_price": 100.0, "last_price": 100.0, "leverage": 1.0,
                "notional": 75000.0, "margin_used": 75000.0, "unrealized_pnl": 0.0,
            },
            "688981": {
                "market": "a_share", "symbol": "688981", "name": "中芯国际", "asset_type": "stock",
                "sector": "半导体", "side": "long", "entry_tag": monitor.A_ROT_SAT_ENTRY,
                "source_tag": monitor.A_ROT_SAT_SOURCE, "entry_time": "2026-12-22T09:50:00+08:00",  # 当日刚买入 -> T+1 拦截
                "entry_price": 50.0, "last_price": 50.0, "leverage": 1.0,
                "notional": 75000.0, "margin_used": 75000.0, "unrealized_pnl": 0.0,
            },
        }

        bear_bench = _trend_series(80, 5.0, -0.003, 0.001)  # close < EMA60
        price_map = {
            "510300": (bear_bench, bear_bench[-1]),
            "512480": (_trend_series(80, 1.0, 0.001), 1.10),   # +10% -> gross +5000, fee = 50000*0.00025 + 55000*0.00025 = 26.25
            "300308": (_trend_series(80, 100.0, 0.001), 110.0),  # +10% -> gross +7500, fee = 75000*0.00025 + 82500*0.00075 = 80.625
            "688981": (_trend_series(80, 50.0, 0.001), 52.0),  # +4% -> Day 1 T+1 拦截，Day 2 平仓
        }

        def _fake_fetch(code, asset_type):
            closes, live = price_map[code]
            return _make_a_daily(closes), _make_a_60m(live)

        # Day 1: 2026-12-22 10:30 触发 510300 <= EMA60 防守退出
        dt_day1 = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fake_fetch),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day1),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_d1,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, self.cfg, set())

        # 512480 与 300308 当日平仓，688981 受 T+1 拦截保留且带 pending_rot_exit
        self.assertEqual(set(pf["a_share"]["positions"].keys()), {"688981"})
        self.assertIn("510300跌破EMA60", pf["a_share"]["positions"]["688981"]["pending_rot_exit"])
        self.assertEqual(mock_push_d1.call_count, 2)

        df_d1 = pd.read_csv(monitor.TRADES_CSV_PATH)
        self.assertEqual(len(df_d1), 2)
        self.assertTrue(all(df_d1["exit_category"] == "动量轮动换仓"))
        fee_etf = float(df_d1.loc[df_d1["symbol"] == 512480, "fee"].iloc[0]) if df_d1["symbol"].dtype != object else float(df_d1.loc[df_d1["symbol"] == "512480", "fee"].iloc[0])
        fee_stk = float(df_d1.loc[df_d1["symbol"] == 300308, "fee"].iloc[0]) if df_d1["symbol"].dtype != object else float(df_d1.loc[df_d1["symbol"] == "300308", "fee"].iloc[0])
        self.assertAlmostEqual(fee_etf, round(26.25, 2), places=2)
        self.assertAlmostEqual(fee_stk, round(80.625, 2), places=2)

        # Day 2: 2026-12-23 10:00（即使未到 10d/20d 调仓期）自动执行 T+1 顺延平仓
        dt_day2 = datetime(2026, 12, 23, 10, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fake_fetch),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_day2),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_d2,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, self.cfg, set())

        self.assertEqual(pf["a_share"]["positions"], {})
        self.assertEqual(mock_push_d2.call_count, 1)
        df_d2 = pd.read_csv(monitor.TRADES_CSV_PATH)
        self.assertEqual(len(df_d2), 3)

    def test_non_rebalance_day_mtm_only_and_legacy_60m_coexistence(self) -> None:
        """非调仓日：轮动持仓仅刷新盯市浮盈浮亏，不被旧 60m manage_open_position 误止损；旧版 60m 持仓照常受止损管理。"""
        pf = self._empty_pf(a_cash=100000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-12-18"    # 仅 2 个交易日 < 10
        pf["a_rot_stock_last_rebalance_date"] = "2026-12-10"  # 仅 8 个交易日 < 20
        pf["a_share"]["positions"] = {
            "512480": {
                "market": "a_share", "symbol": "512480", "name": "半导体ETF", "asset_type": "etf",
                "sector": "半导体", "side": "long", "entry_tag": monitor.A_ROT_CORE_ENTRY,
                "source_tag": monitor.A_ROT_CORE_SOURCE, "entry_time": "2026-12-18T10:00:00+08:00",
                "entry_price": 1.00, "last_price": 1.00, "init_stop": 0.92, "trail_stop": 0.92,
                "init_risk": 0.08, "extreme_price": 1.00, "leverage": 1.0,
                "notional": 50000.0, "margin_used": 50000.0, "unrealized_pnl": 0.0,
            },
            "300308": {
                "market": "a_share", "symbol": "300308", "name": "中际旭创", "asset_type": "stock",
                "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_SAT_ENTRY,
                "source_tag": monitor.A_ROT_SAT_SOURCE, "entry_time": "2026-12-10T10:00:00+08:00",
                "entry_price": 100.0, "last_price": 100.0, "init_stop": 90.0, "trail_stop": 90.0,
                "init_risk": 10.0, "extreme_price": 100.0, "leverage": 1.0,
                "notional": 75000.0, "margin_used": 75000.0, "unrealized_pnl": 0.0,
            },
            "000333": {
                "market": "a_share", "symbol": "000333", "name": "美的集团", "asset_type": "stock",
                "side": "long", "entry_tag": "买点A-顺势回踩", "source_tag": "核心自选",
                "entry_time": "2026-12-15T10:30:00+08:00", "entry_price": 70.0, "last_price": 70.0,
                "init_stop": 67.0, "trail_stop": 67.0, "init_risk": 3.0, "extreme_price": 70.0,
                "leverage": 1.0, "notional": 75000.0, "margin_used": 75000.0, "unrealized_pnl": 0.0,
            },
        }

        managed_syms = []
        fetched_syms = []

        def _fake_fetch(code, asset_type):
            fetched_syms.append(code)
            if code == "512480":
                return _make_a_daily(_trend_series(80, 1.0, 0.001)), _make_a_60m(0.85)  # 跌破 trail_stop=0.92 也不得止损
            if code == "300308":
                return _make_a_daily(_trend_series(80, 100.0, 0.001)), _make_a_60m(82.0)  # 跌破 trail_stop=90 也不得止损
            return _make_a_daily(_trend_series(80, 70.0, 0.001)), _make_a_60m(71.0)

        def _spy_manage(portfolio, acc_key, sym, df_ltf, cfg, closed_set):
            managed_syms.append((acc_key, sym))

        dt_bj = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "init_or_load_portfolio", return_value=pf),
            mock.patch.object(monitor, "discover_okx_targets", return_value=([], [])),
            mock.patch.object(monitor, "get_macro_bull_flags", return_value=(False, False)),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=False),
            mock.patch.object(monitor, "is_a_share_trading_time", return_value=True),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fake_fetch),
            mock.patch.object(monitor, "manage_open_position", side_effect=_spy_manage),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push,
            mock.patch.object(dashboard, "refresh_dashboard"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.main()

        # 旧版 60m 持仓 000333 照常管理，两个轮动仓绝不走 manage_open_position
        self.assertEqual(managed_syms, [("a_share", "000333")])
        self.assertIn("512480", pf["a_share"]["positions"])
        self.assertIn("300308", pf["a_share"]["positions"])
        self.assertAlmostEqual(pf["a_share"]["positions"]["512480"]["last_price"], 0.85, places=4)
        self.assertAlmostEqual(pf["a_share"]["positions"]["512480"]["unrealized_pnl"], -7500.0, places=2)
        self.assertAlmostEqual(pf["a_share"]["positions"]["300308"]["last_price"], 82.0, places=4)
        self.assertAlmostEqual(pf["a_share"]["positions"]["300308"]["unrealized_pnl"], -13500.0, places=2)
        # 非调仓日未扫描 510300 基准，也未改动调仓日期或发推送
        self.assertNotIn("510300", fetched_syms)
        self.assertEqual(pf["a_rot_etf_last_rebalance_date"], "2026-12-18")
        self.assertEqual(pf["a_rot_stock_last_rebalance_date"], "2026-12-10")
        self.assertEqual(mock_push.call_count, 0)

    def test_independent_cadence_core_rebalances_while_sat_holds(self) -> None:
        """核心 ETF 桶满 10 个交易日触发调仓，而卫星个股桶未满 20 个交易日维持原持仓与原调仓日（v6 单卫星桶回归）。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["a_rot_sat_staggered_enabled"] = False
        cfg["a_share_rotation_pools"] = {
            "core_etfs": [
                {"code": "515880", "name": "通信ETF", "asset_type": "etf", "sector": "光通信"},
                {"code": "512480", "name": "半导体ETF", "asset_type": "etf", "sector": "半导体"},
                {"code": "512880", "name": "证券ETF", "asset_type": "etf", "sector": "金融"},
            ],
            "sat_stocks": [
                {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信"},
                {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体"},
            ],
        }
        pf = self._empty_pf(a_cash=225000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-12-07"    # 到 12-22 共 11 个交易日 >= 10 -> 到期
        pf["a_rot_stock_last_rebalance_date"] = "2026-12-07"  # 11 < 20 -> 未到期
        pf["a_share"]["positions"]["688981"] = {
            "market": "a_share", "symbol": "688981", "name": "中芯国际", "asset_type": "stock",
            "sector": "半导体", "side": "long", "entry_tag": monitor.A_ROT_SAT_ENTRY,
            "source_tag": monitor.A_ROT_SAT_SOURCE, "entry_time": "2026-12-07T10:00:00+08:00",
            "entry_price": 50.0, "last_price": 52.0, "leverage": 1.0,
            "notional": 75000.0, "margin_used": 75000.0, "unrealized_pnl": 3000.0,
        }

        kline_map = {
            "510300": (_trend_series(80, 4.0, 0.002, 0.001), 4.65),
            "515880": (_trend_series(80, 1.0, 0.006, 0.001), 1.62),
            "512480": (_trend_series(80, 1.0, 0.005, 0.001), 1.48),
            "512880": (_trend_series(80, 1.0, 0.004, 0.001), 1.36),
            "688981": (_trend_series(80, 50.0, -0.001, 0.001), 52.0),
            "300308": (_trend_series(80, 100.0, 0.009, 0.001), 180.0),
        }
        dt_bj = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (_make_a_daily(kline_map[c][0]), _make_a_60m(kline_map[c][1]))),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        self.assertEqual(pf["a_rot_etf_last_rebalance_date"], "2026-12-22")
        self.assertEqual(pf["a_rot_stock_last_rebalance_date"], "2026-12-07")
        self.assertIn("688981", pf["a_share"]["positions"])
        self.assertNotIn("300308", pf["a_share"]["positions"])
        self.assertTrue({"515880", "512480", "512880"}.issubset(pf["a_share"]["positions"].keys()))

    def test_dashboard_renders_a_share_dual_rotation_and_js_valid(self) -> None:
        """看板冒烟测试：正确识别 A-Core-ETF-Rot 与 A-Sat-Stock-Rot 徽章与调仓日、不显示短线止损价、前端 JS 语法零错误。"""
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "docs").mkdir(parents=True, exist_ok=True)
        trades_csv = self.tmp / "data" / "trades_history.csv"
        # 用线上 19 列旧表头验证 A 股轮动平仓自动归类为 动量轮动换仓
        trades_csv.write_text(
            "close_time,market,symbol,name,side,entry_tag,entry_time,entry_price,exit_price,leverage,notional,margin_used,hold_hours,exit_reason,gross_pnl,fee,net_pnl,return_on_margin_pct,entry_rr\n"
            "2026-12-22 10:30,a_share,512480,半导体ETF,long,A-核心ETF双周轮动,2026-12-08 10:00,1.0,1.08,1.0,50000.0,50000.0,336.5,510300跌破EMA60触发空仓防守,4000.0,26.0,3974.0,7.95,\n",
            encoding="utf-8-sig",
        )
        pf = self._empty_pf(a_cash=175000.0)
        pf["us_rot_last_rebalance_date"] = "2026-12-22"
        pf["a_rot_etf_last_rebalance_date"] = "2026-12-22"
        pf["a_rot_stock_last_rebalance_date"] = "2026-12-10"
        pf["a_share"]["positions"] = {
            "515880": {
                "market": "a_share", "symbol": "515880", "name": "通信ETF", "asset_type": "etf",
                "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_CORE_ENTRY,
                "source_tag": monitor.A_ROT_CORE_SOURCE, "entry_time": "2026-12-22T10:00:00+08:00",
                "entry_price": 1.50, "last_price": 1.56, "init_stop": 1.275, "trail_stop": 1.275,
                "leverage": 1.0, "notional": 50000.0, "margin_used": 50000.0, "unrealized_pnl": 2000.0,
            },
            "300308": {
                "market": "a_share", "symbol": "300308", "name": "中际旭创", "asset_type": "stock",
                "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_SAT_ENTRY,
                "source_tag": monitor.A_ROT_SAT_SOURCE, "entry_time": "2026-12-10T10:00:00+08:00",
                "entry_price": 150.0, "last_price": 165.0, "init_stop": 127.5, "trail_stop": 127.5,
                "leverage": 1.0, "notional": 75000.0, "margin_used": 75000.0, "unrealized_pnl": 7500.0,
            },
        }
        payload = dashboard.refresh_dashboard(pf, base_dir=self.tmp, fetch_tracks=False)
        self.assertEqual(payload["a_rot_etf_last_rebalance_date"], "2026-12-22")
        self.assertEqual(payload["a_rot_stock_last_rebalance_date"], "2026-12-10")
        pos_by_sym = {p["symbol"]: p for p in payload["positions"]}
        self.assertEqual(pos_by_sym["515880"]["rotation_type"], "a_core_etf")
        self.assertEqual(pos_by_sym["515880"]["rotation_badge"], "核心ETF双周轮动")
        self.assertTrue(pos_by_sym["515880"]["is_rotation"])
        self.assertEqual(pos_by_sym["300308"]["rotation_type"], "a_sat_stock")
        self.assertEqual(pos_by_sym["300308"]["rotation_badge"], "卫星龙头月度轮动")
        self.assertEqual(pos_by_sym["300308"]["sector"], "光通信")
        self.assertIn("动量轮动换仓", {c["category"] for c in payload["stats"]["by_exit_category"]})

        readme = (self.tmp / "README.md").read_text(encoding="utf-8")
        self.assertIn("核心ETF双周轮动", readme)
        self.assertIn("卫星龙头月度轮动", readme)
        self.assertIn("2026-12-22", readme)
        self.assertIn("2026-12-10", readme)
        self.assertNotIn("`1.2750`", readme)
        self.assertNotIn("`127.500`", readme)

        # 前端静态拆分资产引用、文案与 JS 语法检查
        docs_dir = Path(dashboard.BASE_DIR) / "docs"
        html_text = (docs_dir / "index.html").read_text(encoding="utf-8")
        css_path = docs_dir / "assets" / "app.css"
        js_path = docs_dir / "assets" / "app.js"
        self.assertTrue(css_path.is_file())
        self.assertTrue(js_path.is_file())
        self.assertIn('<link rel="stylesheet" href="assets/app.css">', html_text)
        self.assertIn('<script src="assets/app.js"></script>', html_text)
        inline_styles = [
            b for b in re.findall(r"<style[^>]*>(.*?)</style>", html_text, flags=re.DOTALL | re.I) if b.strip()
        ]
        inline_scripts = [
            b for b in re.findall(r"<script[^>]*>(.*?)</script>", html_text, flags=re.DOTALL | re.I) if b.strip()
        ]
        self.assertEqual(inline_styles, [])
        self.assertEqual(inline_scripts, [])

        combined = "\n".join(
            [
                html_text,
                css_path.read_text(encoding="utf-8"),
                js_path.read_text(encoding="utf-8"),
            ]
        )
        self.assertIn("核心ETF双周轮动", combined)
        self.assertIn("卫星龙头月度轮动", combined)
        subprocess.run(["node", "--check", str(js_path)], check=True)


if __name__ == "__main__":
    unittest.main()
