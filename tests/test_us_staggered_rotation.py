import copy
import csv
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

import dashboard
import monitor


def _make_daily_df(
    closes: list[float],
    live_close: float | None = None,
    start_ts_ms: int = 1750000000000,
) -> pd.DataFrame:
    rows = []
    step_ms = 24 * 3600 * 1000
    for i, c in enumerate(closes):
        c = float(c)
        o = float(closes[i - 1]) if i > 0 else c
        rows.append(
            {
                "ts": start_ts_ms + i * step_ms,
                "open": o,
                "high": max(o, c) * 1.005,
                "low": min(o, c) * 0.995,
                "close": c,
                "volume": 10000.0,
                "confirm": 1,
            }
        )
    if live_close is not None:
        c = float(live_close)
        o = float(closes[-1])
        rows.append(
            {
                "ts": start_ts_ms + len(closes) * step_ms,
                "open": o,
                "high": max(o, c) * 1.002,
                "low": min(o, c) * 0.998,
                "close": c,
                "volume": 5000.0,
                "confirm": 0,
            }
        )
    return pd.DataFrame(rows)


def _make_1h_df(closes: list[float], start_ts_ms: int = 1766000000000) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(closes):
        c = float(c)
        rows.append(
            {
                "ts": start_ts_ms + i * 3600_000,
                "open": c,
                "high": c * 1.003,
                "low": c * 0.997,
                "close": c,
                "volume": 5000.0,
                "confirm": 1 if i < len(closes) - 1 else 0,
            }
        )
    return pd.DataFrame(rows)


def _trend_series(n: int, start: float, daily_ret: float, noise: float = 0.001) -> list[float]:
    arr = [float(start)]
    for i in range(1, n):
        jitter = noise if (i % 2 == 0) else -noise * 0.8
        arr.append(arr[-1] * (1.0 + daily_ret + jitter))
    return arr


class TestUSStaggeredRotation(unittest.TestCase):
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

    def _empty_pf(self, okx_cash: float = 7500.0) -> dict:
        return {
            "created_at": "2026-11-01T00:00:00+08:00",
            "updated_at": "",
            "pending_trades": [],
            "signal_history": {},
            "a_share": {
                "initial_capital": 300000.0,
                "cash": 300000.0,
                "realized_pnl": 0.0,
                "positions": {},
            },
            "okx": {
                "initial_capital": 7500.0,
                "cash": okx_cash,
                "realized_pnl": 0.0,
                "positions": {},
            },
        }

    def _us_targets(self) -> list[tuple[str, str]]:
        return [
            ("SPY-USDT-SWAP", "Core"),
            ("QQQ-USDT-SWAP", "Core"),
            ("NVDA-USDT-SWAP", "Core"),
            ("AVGO-USDT-SWAP", "Hot"),
            ("MSFT-USDT-SWAP", "Hot"),
            ("AAPL-USDT-SWAP", "Hot"),
            ("META-USDT-SWAP", "Hot"),
            ("AMZN-USDT-SWAP", "Hot"),
        ]

    def _make_us_pos(
        self,
        symbol: str,
        ticker: str,
        *,
        tranche_id: str = "",
        entry_price: float = 100.0,
        last_price: float = 100.0,
        margin: float = 750.0,
        entry_time: str = "2026-11-02T23:30:00+08:00",
    ) -> dict:
        pos = {
            "market": "okx_us_stock",
            "symbol": symbol,
            "name": ticker,
            "asset_type": "perp",
            "side": "long",
            "entry_tag": f"{monitor.US_ROT_ENTRY}[{tranche_id}]" if tranche_id else monitor.US_ROT_ENTRY,
            "source_tag": monitor.US_ROT_SOURCE,
            "entry_time": entry_time,
            "entry_price": entry_price,
            "last_price": last_price,
            "init_stop": round(entry_price * 0.85, 6),
            "stop_price": round(entry_price * 0.85, 6),
            "trail_stop": round(entry_price * 0.85, 6),
            "init_risk": round(entry_price * 0.15, 6),
            "extreme_price": max(entry_price, last_price),
            "adverse_price": min(entry_price, last_price),
            "be_moved": False,
            "partial_tp_done": True,
            "step_lock_level": 0,
            "leverage": 1.0,
            "notional": margin,
            "margin_used": margin,
            "unrealized_pnl": round(margin * (last_price - entry_price) / entry_price, 2),
            "last_checked_ts": 0,
        }
        if tranche_id:
            pos["tranche_id"] = tranche_id
        return pos

    # ==================== 1. 配置红线与工具函数校验 ====================
    def test_v6_1_us_config_schema_and_redlines(self) -> None:
        """校验 config.json 美股双槽位参数齐全，且 initial_capital / A 股 / 币圈配置零触碰。"""
        s = self.cfg["strategy"]
        self.assertTrue(s.get("us_rot_staggered_enabled"))
        self.assertEqual(s.get("us_rot_tranche_offset_td"), 5)
        self.assertEqual(s.get("us_rot_top_k"), 3)
        self.assertEqual(s.get("us_rot_rebalance_trading_days"), 10)
        self.assertAlmostEqual(float(s.get("us_rot_leverage")), 1.0)
        # 严格红线校验
        self.assertEqual(self.cfg["accounts"]["okx"]["initial_capital"], 7500.0)
        self.assertEqual(self.cfg["accounts"]["a_share"]["initial_capital"], 300000.0)
        self.assertTrue(s.get("a_rot_sat_staggered_enabled"))
        self.assertEqual(s.get("a_rot_sat_tranche_offset_td"), 10)
        self.assertEqual(s.get("crypto_ltf_bar"), "4H")

    def test_us_pos_key_helpers_and_normalize_portfolio(self) -> None:
        """校验 US:<SYMBOL>:U0/U1 键构造、纯净标的提取、槽位归属与 normalize_portfolio 兼容性。"""
        self.assertEqual(monitor.make_us_rot_pos_key("NVDA-USDT-SWAP", "U0"), "US:NVDA-USDT-SWAP:U0")
        self.assertEqual(monitor.make_us_rot_pos_key("US:NVDA-USDT-SWAP:U0", "U1"), "US:NVDA-USDT-SWAP:U1")
        self.assertEqual(monitor.make_us_rot_pos_key("NVDA-USDT-SWAP", None), "NVDA-USDT-SWAP")
        self.assertEqual(monitor.extract_us_rot_symbol("US:NVDA-USDT-SWAP:U0"), "NVDA-USDT-SWAP")
        self.assertEqual(monitor.extract_us_rot_symbol("META-USDT-SWAP"), "META-USDT-SWAP")
        self.assertEqual(monitor.get_us_rot_tranche_id("US:NVDA-USDT-SWAP:U0"), "U0")
        self.assertEqual(monitor.get_us_rot_tranche_id("US:NVDA-USDT-SWAP:U1"), "U1")
        self.assertEqual(monitor.get_us_rot_tranche_id("META-USDT-SWAP"), "U0")

        pf = self._empty_pf(okx_cash=6750.0)
        pf["okx"]["positions"]["US:NVDA-USDT-SWAP:U1"] = {
            "market": "okx_us_stock",
            "name": "NVDA",
            "side": "long",
            "entry_price": 120.0,
            "margin_used": 750.0,
            "notional": 750.0,
        }
        norm = monitor.normalize_portfolio(pf, self.cfg)
        self.assertEqual(norm["okx"]["positions"]["US:NVDA-USDT-SWAP:U1"]["symbol"], "NVDA-USDT-SWAP")
        self.assertEqual(norm["okx"]["positions"]["US:NVDA-USDT-SWAP:U1"]["asset_type"], "perp")

    # ==================== 2. 冷启动错峰 5 交易日触发 ====================
    def test_cold_start_u0_opens_50pct_and_u1_staggers_5_trading_days(self) -> None:
        """冷启动首日仅 U0 开仓 50%（每槽 750 USDT），U1 受护栏延后；第 3 交易日仍不开；满 5 交易日 U1 首次激活补足另外 50%。"""
        pf = self._empty_pf(okx_cash=7500.0)
        targets = self._us_targets()
        series_map = {
            "SPY": (_make_daily_df(_trend_series(80, 500.0, 0.002, 0.001)), 590.0),
            "NVDA": (_make_daily_df(_trend_series(80, 100.0, 0.006, 0.001)), 150.0),  # Rank 1
            "AVGO": (_make_daily_df(_trend_series(80, 100.0, 0.005, 0.001)), 140.0),  # Rank 2
            "MSFT": (_make_daily_df(_trend_series(80, 100.0, 0.004, 0.001)), 130.0),  # Rank 3
            "AAPL": (_make_daily_df(_trend_series(80, 100.0, 0.002, 0.003)), 115.0),  # Rank 4
            "META": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 90.0),
            "AMZN": (_make_daily_df(_trend_series(80, 100.0, -0.003, 0.002)), 85.0),
        }

        def _fake_us_daily(inst_id, ticker):
            return series_map[ticker]

        def _fake_1h(inst_id, bar="1H", limit=5):
            ticker = monitor.extract_okx_base(inst_id)
            return _make_1h_df([series_map[ticker][1]])

        # Day 0: 2026-11-02 (Mon) 冷启动
        dt_day0_ny = datetime(2026, 11, 2, 11, 0, tzinfo=monitor.NY_TZ)
        dt_day0_bj = datetime(2026, 11, 3, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=_fake_us_daily),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_1h),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_day0_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_day0_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push0,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, targets, self.cfg, set())

        pos = pf["okx"]["positions"]
        self.assertEqual(
            set(pos.keys()),
            {"US:NVDA-USDT-SWAP:U0", "US:AVGO-USDT-SWAP:U0", "US:MSFT-USDT-SWAP:U0"},
        )
        for k, v in pos.items():
            self.assertEqual(v["tranche_id"], "U0")
            self.assertEqual(v["entry_tag"], "US-D4双周动量轮动[U0]")
            self.assertEqual(v["source_tag"], monitor.US_ROT_SOURCE)
            self.assertAlmostEqual(v["margin_used"], 750.0, places=2)
            self.assertAlmostEqual(v["notional"], 750.0, places=2)
        self.assertAlmostEqual(pf["okx"]["cash"], 7500.0 - 2250.0, places=2)
        self.assertEqual(pf["us_rot_last_rebalance_date"], "2026-11-02")
        self.assertEqual(pf["us_rot_u0_last_rebalance_date"], "2026-11-02")
        self.assertFalse(pf.get("us_rot_u1_last_rebalance_date"))
        self.assertEqual(mock_push0.call_count, 3)

        # Day +3 trading days: 2026-11-05 (Thu) -> 不足 5 交易日，U1 仍不激活
        dt_day3_ny = datetime(2026, 11, 5, 11, 0, tzinfo=monitor.NY_TZ)
        dt_day3_bj = datetime(2026, 11, 6, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=_fake_us_daily),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_1h),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_day3_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_day3_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push3,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, targets, self.cfg, set())

        self.assertFalse(pf.get("us_rot_u1_last_rebalance_date"))
        self.assertEqual(len(pf["okx"]["positions"]), 3)
        mock_push3.assert_not_called()

        # Day +5 trading days: 2026-11-09 (Mon) -> 满 5 交易日，U1 首次错峰激活
        dt_day5_ny = datetime(2026, 11, 9, 11, 0, tzinfo=monitor.NY_TZ)
        dt_day5_bj = datetime(2026, 11, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=_fake_us_daily),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_1h),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_day5_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_day5_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push5,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, targets, self.cfg, set())

        self.assertEqual(pf["us_rot_u0_last_rebalance_date"], "2026-11-02")
        self.assertEqual(pf["us_rot_u1_last_rebalance_date"], "2026-11-09")
        self.assertEqual(
            set(pf["okx"]["positions"].keys()),
            {
                "US:NVDA-USDT-SWAP:U0",
                "US:AVGO-USDT-SWAP:U0",
                "US:MSFT-USDT-SWAP:U0",
                "US:NVDA-USDT-SWAP:U1",
                "US:AVGO-USDT-SWAP:U1",
                "US:MSFT-USDT-SWAP:U1",
            },
        )
        total_margin = sum(p["margin_used"] for p in pf["okx"]["positions"].values())
        self.assertAlmostEqual(total_margin, 4500.0, places=2)
        self.assertEqual(mock_push5.call_count, 3)

    # ==================== 3. 同标的并存与双槽位独立交错换仓 ====================
    def test_same_symbol_coexistence_and_independent_rebalance(self) -> None:
        """U0 与 U1 同时持有 NVDA/AVGO/MSFT；U0 到期卖出 NVDA 换入 AAPL 时，U1 的 NVDA 完好保留，且 1H 盯市按纯净标的去重。"""
        pf = self._empty_pf(okx_cash=3000.0)
        pf["us_rot_last_rebalance_date"] = "2026-11-02"
        pf["us_rot_u0_last_rebalance_date"] = "2026-11-02"  # 到 11-16 满 10 td -> U0 到期
        pf["us_rot_u1_last_rebalance_date"] = "2026-11-09"  # 到 11-16 仅 5 td -> U1 未到期
        pf["okx"]["positions"] = {
            "US:NVDA-USDT-SWAP:U0": self._make_us_pos("NVDA-USDT-SWAP", "NVDA", tranche_id="U0", entry_price=150.0, last_price=140.0, margin=750.0, entry_time="2026-11-02T23:30:00+08:00"),
            "US:AVGO-USDT-SWAP:U0": self._make_us_pos("AVGO-USDT-SWAP", "AVGO", tranche_id="U0", entry_price=140.0, last_price=150.0, margin=750.0, entry_time="2026-11-02T23:30:00+08:00"),
            "US:MSFT-USDT-SWAP:U0": self._make_us_pos("MSFT-USDT-SWAP", "MSFT", tranche_id="U0", entry_price=130.0, last_price=135.0, margin=750.0, entry_time="2026-11-02T23:30:00+08:00"),
            "US:NVDA-USDT-SWAP:U1": self._make_us_pos("NVDA-USDT-SWAP", "NVDA", tranche_id="U1", entry_price=155.0, last_price=140.0, margin=750.0, entry_time="2026-11-09T23:30:00+08:00"),
            "US:AVGO-USDT-SWAP:U1": self._make_us_pos("AVGO-USDT-SWAP", "AVGO", tranche_id="U1", entry_price=145.0, last_price=150.0, margin=750.0, entry_time="2026-11-09T23:30:00+08:00"),
            "US:MSFT-USDT-SWAP:U1": self._make_us_pos("MSFT-USDT-SWAP", "MSFT", tranche_id="U1", entry_price=132.0, last_price=135.0, margin=750.0, entry_time="2026-11-09T23:30:00+08:00"),
        }

        # 新一轮 NVDA 转弱跌出 Top3，AVGO / MSFT / AAPL 为新 Top3
        series_map = {
            "SPY": (_make_daily_df(_trend_series(80, 500.0, 0.002, 0.001)), 595.0),
            "AVGO": (_make_daily_df(_trend_series(80, 100.0, 0.006, 0.001)), 155.0),  # Top1
            "MSFT": (_make_daily_df(_trend_series(80, 100.0, 0.005, 0.001)), 140.0),  # Top2
            "AAPL": (_make_daily_df(_trend_series(80, 100.0, 0.004, 0.001)), 230.0),  # Top3 (新进)
            "NVDA": (_make_daily_df(_trend_series(80, 150.0, -0.003, 0.001)), 138.0),  # 转弱
            "META": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 90.0),
            "AMZN": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 85.0),
        }
        fetched_1h_syms: list[str] = []

        def _fake_1h(inst_id, bar="1H", limit=5):
            fetched_1h_syms.append(inst_id)
            ticker = monitor.extract_okx_base(inst_id)
            return _make_1h_df([series_map[ticker][1]])

        # Day +10 (2026-11-16): U0 调仓，U1 不动
        dt_day10_ny = datetime(2026, 11, 16, 11, 0, tzinfo=monitor.NY_TZ)
        dt_day10_bj = datetime(2026, 11, 17, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=lambda inst, t: series_map[t]),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_1h),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_day10_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_day10_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, self._us_targets(), self.cfg, set())

        pos = pf["okx"]["positions"]
        # 1H 盯市对 6 笔持仓（3 个唯一标的）仅发 3 次请求
        self.assertEqual(len(fetched_1h_syms), 3)
        self.assertEqual(set(fetched_1h_syms), {"NVDA-USDT-SWAP", "AVGO-USDT-SWAP", "MSFT-USDT-SWAP"})
        # U0 已将 NVDA 换为 AAPL
        self.assertNotIn("US:NVDA-USDT-SWAP:U0", pos)
        self.assertIn("US:AAPL-USDT-SWAP:U0", pos)
        self.assertIn("US:AVGO-USDT-SWAP:U0", pos)
        self.assertIn("US:MSFT-USDT-SWAP:U0", pos)
        # U1 未到期，原 NVDA/AVGO/MSFT 完好保留且盯市价已同步更新
        self.assertIn("US:NVDA-USDT-SWAP:U1", pos)
        self.assertAlmostEqual(pos["US:NVDA-USDT-SWAP:U1"]["last_price"], 138.0, places=2)
        self.assertEqual(pf["us_rot_u0_last_rebalance_date"], "2026-11-16")
        self.assertEqual(pf["us_rot_u1_last_rebalance_date"], "2026-11-09")

        # Day +15 (2026-11-23): U1 到期满 10 td，U0 未到期（仅 5 td）-> U1 将 NVDA 换为 AAPL
        dt_day15_ny = datetime(2026, 11, 23, 11, 0, tzinfo=monitor.NY_TZ)
        dt_day15_bj = datetime(2026, 11, 24, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=lambda inst, t: series_map[t]),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_1h),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_day15_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_day15_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, self._us_targets(), self.cfg, set())

        pos2 = pf["okx"]["positions"]
        self.assertNotIn("US:NVDA-USDT-SWAP:U1", pos2)
        self.assertIn("US:AAPL-USDT-SWAP:U1", pos2)
        self.assertIn("US:AAPL-USDT-SWAP:U0", pos2)
        self.assertEqual(pf["us_rot_u0_last_rebalance_date"], "2026-11-16")
        self.assertEqual(pf["us_rot_u1_last_rebalance_date"], "2026-11-23")

    # ==================== 4. 历史裸键升级冷启动平滑过渡 ====================
    def test_legacy_bare_key_smooth_transition_without_double_open_or_misclose(self) -> None:
        """
        模拟线上 paper_portfolio.json 从单槽位升级到双槽位：
        - 历史无后缀持仓 META-USDT-SWAP(1400) / AMZN-USDT-SWAP(1400) 归属 U0；
        - 未满 5 交易日时不误清仓、不重复开仓；
        - 满 5 交易日 U1 首次激活时，不会对已占满 20% 单票上限的历史满额 META/AMZN 重复加倍开仓，仅用余量开新标的 NVDA；
        - 满 10 交易日 U0 调仓时，留任的 META 保留原裸键不重复建仓，跌出的 AMZN 正常平仓并换入新标的 U0 键。
        """
        pf = self._empty_pf(okx_cash=4200.0)
        pf["us_rot_last_rebalance_date"] = "2026-12-28"
        pf["okx"]["positions"] = {
            "META-USDT-SWAP": self._make_us_pos("META-USDT-SWAP", "META", entry_price=700.0, last_price=700.0, margin=1400.0, entry_time="2026-12-28T23:15:00+08:00"),
            "AMZN-USDT-SWAP": self._make_us_pos("AMZN-USDT-SWAP", "AMZN", entry_price=270.0, last_price=270.0, margin=1400.0, entry_time="2026-12-28T23:15:00+08:00"),
        }
        # 总权益 7000 -> max_total_margin=4200, max_single_margin=1400, slot_margin=700
        series_day5 = {
            "SPY": (_make_daily_df(_trend_series(80, 500.0, 0.002, 0.001)), 600.0),
            "META": (_make_daily_df(_trend_series(80, 500.0, 0.007, 0.001)), 700.0),  # Top1 (历史满额 1400)
            "AMZN": (_make_daily_df(_trend_series(80, 200.0, 0.006, 0.001)), 270.0),  # Top2 (历史满额 1400)
            "NVDA": (_make_daily_df(_trend_series(80, 100.0, 0.005, 0.001)), 150.0),  # Top3 (新标的)
            "AVGO": (_make_daily_df(_trend_series(80, 100.0, 0.002, 0.003)), 130.0),
            "MSFT": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 100.0),
            "AAPL": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 100.0),
        }

        def _fake_1h_d5(inst_id, bar="1H", limit=5):
            ticker = monitor.extract_okx_base(inst_id)
            return _make_1h_df([series_day5[ticker][1]])

        # Day +3 trading days (2026-12-31): 未满 5 td，维持原历史持仓
        dt_d3_ny = datetime(2026, 12, 31, 11, 0, tzinfo=monitor.NY_TZ)
        dt_d3_bj = datetime(2027, 1, 1, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=lambda inst, t: series_day5[t]),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_1h_d5),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_d3_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_d3_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_d3,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, self._us_targets(), self.cfg, set())

        self.assertEqual(set(pf["okx"]["positions"].keys()), {"META-USDT-SWAP", "AMZN-USDT-SWAP"})
        mock_push_d3.assert_not_called()

        # Day +5 trading days (2027-01-05，扣除元旦 2027-01-01): U1 首次激活
        dt_d5_ny = datetime(2027, 1, 5, 11, 0, tzinfo=monitor.NY_TZ)
        dt_d5_bj = datetime(2027, 1, 6, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=lambda inst, t: series_day5[t]),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_1h_d5),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_d5_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_d5_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, self._us_targets(), self.cfg, set())

        # 不得对历史满额 META/AMZN 重复加倍开仓，也不得误清仓历史持仓；仅新开 NVDA[U1]
        self.assertIn("META-USDT-SWAP", pf["okx"]["positions"])
        self.assertIn("AMZN-USDT-SWAP", pf["okx"]["positions"])
        self.assertNotIn("US:META-USDT-SWAP:U1", pf["okx"]["positions"])
        self.assertNotIn("US:AMZN-USDT-SWAP:U1", pf["okx"]["positions"])
        self.assertIn("US:NVDA-USDT-SWAP:U1", pf["okx"]["positions"])
        self.assertEqual(pf["us_rot_u1_last_rebalance_date"], "2027-01-05")
        self.assertLessEqual(
            sum(p["margin_used"] for p in pf["okx"]["positions"].values()),
            7000.0 * 0.60 + 1e-6,
        )

        # Day +10 trading days (2027-01-12): U0 到期调仓，AMZN 跌出 Top3、META 留任、AVGO 新进
        series_day10 = dict(series_day5)
        series_day10["AMZN"] = (_make_daily_df(_trend_series(80, 270.0, -0.004, 0.001)), 250.0)
        series_day10["AVGO"] = (_make_daily_df(_trend_series(80, 100.0, 0.006, 0.001)), 145.0)
        dt_d10_ny = datetime(2027, 1, 12, 11, 0, tzinfo=monitor.NY_TZ)
        dt_d10_bj = datetime(2027, 1, 13, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=lambda inst, t: series_day10[t]),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=lambda inst, bar="1H", limit=5: _make_1h_df([series_day10[monitor.extract_okx_base(inst)][1]])),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_d10_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_d10_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, self._us_targets(), self.cfg, set())

        pos_d10 = pf["okx"]["positions"]
        self.assertIn("META-USDT-SWAP", pos_d10)            # 历史裸键留任
        self.assertNotIn("US:META-USDT-SWAP:U0", pos_d10)   # 绝不重复开仓
        self.assertNotIn("AMZN-USDT-SWAP", pos_d10)         # 跌出正常平仓
        self.assertIn("US:NVDA-USDT-SWAP:U1", pos_d10)      # U1 持仓不受 U0 换仓干扰
        self.assertIn("US:AVGO-USDT-SWAP:U0", pos_d10)      # U0 按新余量顺畅补位

    # ==================== 5. 大盘防守态统一安全清仓 + trade_id 去重防碰撞 ====================
    def test_bear_defense_clears_u0_u1_with_unique_trade_ids_and_preserves_crypto(self) -> None:
        """
        SPY <= EMA60 时：
        - 即便仅 U0 到期、U1 未到期，仍统一安全清仓 U0 + U1 全部美股持仓，不动币圈 BTC；
        - 同标的 NVDA 在 U0/U1 同分钟双平仓时 trade_id 含 pos_key 无碰撞，CSV 完整写入 3 笔且重复刷盘幂等去重；
        - 非调仓日 SPY 连续 2 日跌破 EMA60 同样统一清仓 U0 + U1 且不推进调仓日期。
        """
        pf = self._empty_pf(okx_cash=4250.0)
        pf["us_rot_last_rebalance_date"] = "2026-11-02"
        pf["us_rot_u0_last_rebalance_date"] = "2026-11-02"  # 到 11-16 满 10 td (U0 到期)
        pf["us_rot_u1_last_rebalance_date"] = "2026-11-09"  # 到 11-16 仅 5 td (U1 未到期)
        # 故意让 U0 和 U1 的 NVDA 拥有完全相同的 entry_time，校验 trade_id 依赖 pos_key 防碰撞
        pf["okx"]["positions"] = {
            "US:NVDA-USDT-SWAP:U0": self._make_us_pos("NVDA-USDT-SWAP", "NVDA", tranche_id="U0", entry_price=150.0, last_price=145.0, margin=750.0, entry_time="2026-11-09T23:30:00+08:00"),
            "US:NVDA-USDT-SWAP:U1": self._make_us_pos("NVDA-USDT-SWAP", "NVDA", tranche_id="U1", entry_price=150.0, last_price=145.0, margin=750.0, entry_time="2026-11-09T23:30:00+08:00"),
            "US:AVGO-USDT-SWAP:U1": self._make_us_pos("AVGO-USDT-SWAP", "AVGO", tranche_id="U1", entry_price=140.0, last_price=135.0, margin=750.0, entry_time="2026-11-09T23:30:00+08:00"),
            "BTC-USDT-SWAP": {
                "market": "okx_crypto",
                "symbol": "BTC-USDT-SWAP",
                "name": "BTC",
                "asset_type": "perp",
                "side": "long",
                "entry_tag": "买点B-放量突破",
                "entry_time": "2026-11-10T10:00:00+08:00",
                "entry_price": 90000.0,
                "last_price": 91000.0,
                "leverage": 2.0,
                "notional": 2000.0,
                "margin_used": 1000.0,
                "unrealized_pnl": 22.22,
            },
        }
        spy_bear = _make_daily_df(_trend_series(80, 600.0, -0.004, 0.001))
        dt_ny = datetime(2026, 11, 16, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 11, 17, 0, 0, tzinfo=monitor.BJ_TZ)
        closed = set()
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", return_value=(spy_bear, 440.0)),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=lambda inst, bar="1H", limit=5: _make_1h_df([142.0 if "NVDA" in inst else 132.0])),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, self._us_targets(), self.cfg, closed)

        # U0/U1 全部清空，BTC 币圈仓完好保留
        self.assertEqual(set(pf["okx"]["positions"].keys()), {"BTC-USDT-SWAP"})
        self.assertEqual(closed, {"US:NVDA-USDT-SWAP:U0", "US:NVDA-USDT-SWAP:U1", "US:AVGO-USDT-SWAP:U1"})
        self.assertEqual(mock_push.call_count, 3)

        # CSV 落盘 3 笔且 NVDA 占 2 笔，trade_id 全部唯一
        with open(monitor.TRADES_CSV_PATH, "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["symbol"] for r in rows].count("NVDA-USDT-SWAP"), 2)
        tids = {r["trade_id"] for r in rows}
        self.assertEqual(len(tids), 3)
        self.assertTrue(any(tid.startswith("US:NVDA-USDT-SWAP:U0|") for tid in tids))
        self.assertTrue(any(tid.startswith("US:NVDA-USDT-SWAP:U1|") for tid in tids))

        # 幂等去重校验：重复写入同一行不会产生重复记录
        monitor.append_trade_history(rows[0])
        with open(monitor.TRADES_CSV_PATH, "r", encoding="utf-8-sig") as f:
            rows_after = list(csv.DictReader(f))
        self.assertEqual(len(rows_after), 3)

        # 非调仓日（U0 距 11-02 仅 7 td，U1 距 11-09 仅 2 td）SPY 连续 2 日跌破 EMA60 提前防守统一清仓
        pf_early = self._empty_pf(okx_cash=6000.0)
        pf_early["us_rot_last_rebalance_date"] = "2026-11-02"
        pf_early["us_rot_u0_last_rebalance_date"] = "2026-11-02"
        pf_early["us_rot_u1_last_rebalance_date"] = "2026-11-09"
        pf_early["okx"]["positions"] = {
            "US:NVDA-USDT-SWAP:U0": self._make_us_pos("NVDA-USDT-SWAP", "NVDA", tranche_id="U0", entry_price=150.0, margin=750.0),
            "US:NVDA-USDT-SWAP:U1": self._make_us_pos("NVDA-USDT-SWAP", "NVDA", tranche_id="U1", entry_price=152.0, margin=750.0),
        }
        spy_2d_break = _make_daily_df(_trend_series(78, 500.0, 0.002, 0.0005) + [485.0, 480.0])
        dt_early_ny = datetime(2026, 11, 11, 11, 0, tzinfo=monitor.NY_TZ)
        dt_early_bj = datetime(2026, 11, 12, 0, 0, tzinfo=monitor.BJ_TZ)
        closed_early = set()
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", return_value=(spy_2d_break, 480.0)),
            mock.patch.object(monitor, "fetch_okx_candles", return_value=_make_1h_df([140.0])),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_early_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_early_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf_early, self._us_targets(), self.cfg, closed_early)

        self.assertEqual(pf_early["okx"]["positions"], {})
        self.assertEqual(closed_early, {"US:NVDA-USDT-SWAP:U0", "US:NVDA-USDT-SWAP:U1"})
        self.assertEqual(pf_early["us_rot_u0_last_rebalance_date"], "2026-11-02")
        self.assertEqual(pf_early["us_rot_u1_last_rebalance_date"], "2026-11-09")

    # ==================== 6. 关闭错峰开关退回原 v5 单槽位 ====================
    def test_staggered_disabled_reverts_to_v5_single_slot(self) -> None:
        """us_rot_staggered_enabled=false 时 100% 退回原 v5 单槽位（无后缀键、1500 USDT/槽、无 U1）。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["us_rot_staggered_enabled"] = False
        pf = self._empty_pf(okx_cash=7500.0)
        series_map = {
            "SPY": (_make_daily_df(_trend_series(80, 500.0, 0.002, 0.001)), 590.0),
            "NVDA": (_make_daily_df(_trend_series(80, 100.0, 0.006, 0.001)), 150.0),
            "AVGO": (_make_daily_df(_trend_series(80, 100.0, 0.005, 0.001)), 140.0),
            "MSFT": (_make_daily_df(_trend_series(80, 100.0, 0.004, 0.001)), 130.0),
            "AAPL": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 110.0),
            "META": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 90.0),
            "AMZN": (_make_daily_df(_trend_series(80, 100.0, -0.002, 0.002)), 85.0),
        }
        dt_ny = datetime(2026, 11, 2, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 11, 3, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=lambda inst, t: series_map[t]),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, self._us_targets(), cfg, set())

        pos = pf["okx"]["positions"]
        self.assertEqual(set(pos.keys()), {"NVDA-USDT-SWAP", "AVGO-USDT-SWAP", "MSFT-USDT-SWAP"})
        for v in pos.values():
            self.assertNotIn("tranche_id", v)
            self.assertEqual(v["entry_tag"], monitor.US_ROT_ENTRY)
            self.assertAlmostEqual(v["margin_used"], 1500.0, places=2)
        self.assertEqual(pf["us_rot_last_rebalance_date"], "2026-11-02")
        self.assertNotIn("us_rot_u1_last_rebalance_date", pf)

    # ==================== 7. dashboard_data.json 向后兼容导出与前端 JS 校验 ====================
    def test_dashboard_exports_us_u0_u1_backward_compat_and_app_js_valid(self) -> None:
        """校验 dashboard.py 导出 U0/U1 进度与倒计时、保留上游兼容字段，且 docs/assets/app.js 语法与转义无误。"""
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "docs").mkdir(parents=True, exist_ok=True)

        # Case A: 冷启动等待期（U0 已在 2026-12-18 激活，2026-12-22 为第 2/5 个美股交易日，余 3 日激活 U1）
        pf_cold = self._empty_pf(okx_cash=6750.0)
        pf_cold["updated_at"] = "2026-12-23T00:00:00+08:00"
        pf_cold["us_rot_last_rebalance_date"] = "2026-12-18"
        pf_cold["us_rot_u0_last_rebalance_date"] = "2026-12-18"
        pf_cold["okx"]["positions"] = {
            "US:NVDA-USDT-SWAP:U0": self._make_us_pos(
                "NVDA-USDT-SWAP", "NVDA", tranche_id="U0", entry_price=140.0, last_price=145.0, margin=750.0
            ),
        }
        payload_cold = dashboard.refresh_dashboard(pf_cold, base_dir=self.tmp, fetch_tracks=False)
        us_cold = payload_cold["strategy_status"]["us_stock"]
        self.assertTrue(us_cold["staggered_enabled"])
        self.assertEqual(us_cold["tranche_offset_td"], 5)
        self.assertIn("双槽位错峰（50%×2）", us_cold["arch_badge"])
        self.assertIn("U0/U1 错峰 5 交易日", us_cold["subtitle"])
        # 向上游 my-invest-app 兼容保留旧顶层和 rebalance 字段
        self.assertEqual(payload_cold["us_rot_last_rebalance_date"], "2026-12-18")
        self.assertEqual(payload_cold["us_rot_u0_last_rebalance_date"], "2026-12-18")
        self.assertEqual(payload_cold["us_rot_u1_last_rebalance_date"], "")
        self.assertEqual(us_cold["rebalance"]["last_date"], "2026-12-18")
        self.assertEqual(us_cold["rebalance_u0"]["last_date"], "2026-12-18")
        self.assertEqual(us_cold["rebalance_u1"]["state"], "cold_start_wait")
        self.assertFalse(us_cold["rebalance_u1"]["due_now"])
        self.assertEqual(us_cold["rebalance_u1"]["elapsed_td"], 2)
        self.assertEqual(us_cold["rebalance_u1"]["remaining_td"], 3)

        # Case B: U0 与 U1 均已激活且同时持有 NVDA-USDT-SWAP
        pf_both = self._empty_pf(okx_cash=6000.0)
        pf_both["updated_at"] = "2026-12-23T00:00:00+08:00"
        pf_both["us_rot_last_rebalance_date"] = "2026-12-11"
        pf_both["us_rot_u0_last_rebalance_date"] = "2026-12-11"
        pf_both["us_rot_u1_last_rebalance_date"] = "2026-12-18"
        pf_both["okx"]["positions"] = {
            "US:NVDA-USDT-SWAP:U0": self._make_us_pos(
                "NVDA-USDT-SWAP", "NVDA", tranche_id="U0", entry_price=135.0, last_price=145.0, margin=750.0
            ),
            "US:NVDA-USDT-SWAP:U1": self._make_us_pos(
                "NVDA-USDT-SWAP", "NVDA", tranche_id="U1", entry_price=140.0, last_price=145.0, margin=750.0
            ),
        }
        payload_both = dashboard.refresh_dashboard(pf_both, base_dir=self.tmp, fetch_tracks=False)
        us_both = payload_both["strategy_status"]["us_stock"]
        self.assertEqual(payload_both["us_rot_last_rebalance_date"], "2026-12-11")
        self.assertEqual(payload_both["us_rot_u0_last_rebalance_date"], "2026-12-11")
        self.assertEqual(payload_both["us_rot_u1_last_rebalance_date"], "2026-12-18")
        self.assertEqual(us_both["open_positions"], 2)
        self.assertEqual(us_both["u0_open_positions"], 1)
        self.assertEqual(us_both["u1_open_positions"], 1)
        self.assertEqual(us_both["rebalance_u0"]["last_date"], "2026-12-11")
        self.assertEqual(us_both["rebalance_u1"]["last_date"], "2026-12-18")
        self.assertEqual(len(payload_both["positions"]), 2)
        self.assertEqual(
            {p["pos_key"] for p in payload_both["positions"]},
            {"US:NVDA-USDT-SWAP:U0", "US:NVDA-USDT-SWAP:U1"},
        )
        self.assertEqual({p["tranche_id"] for p in payload_both["positions"]}, {"U0", "U1"})
        self.assertTrue(all(p["symbol"] == "NVDA-USDT-SWAP" for p in payload_both["positions"]))
        self.assertTrue(all(p["rotation_type"] == "us_mom_rot" for p in payload_both["positions"]))

        # 前端 JS 语法检查与 XSS 转义检查
        app_js = Path(monitor.__file__).resolve().parent / "docs" / "assets" / "app.js"
        res = subprocess.run(["node", "--check", str(app_js)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        js_text = app_js.read_text(encoding="utf-8")
        self.assertIn("rebalance_u0", js_text)
        self.assertIn("rebalance_u1", js_text)
        self.assertIn("us_rot_u1_last_rebalance_date", js_text)
        self.assertIn("esc(p.tranche_id)", js_text)
        self.assertIn("esc(usU0Date", js_text)
        self.assertIn("esc(usU1Date", js_text)


if __name__ == "__main__":
    unittest.main()
