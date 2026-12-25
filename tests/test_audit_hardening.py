"""全仓生产级代码与实盘边界条件审计回归测试。"""

import contextlib
import copy
import io
import json
import math
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import check_holdings as ch
import dashboard
import monitor


def _make_daily(closes, end_date: str = "2026-12-21") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(closes))
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        c_f = float(c)
        o_f = float(closes[i - 1]) if i > 0 else c_f
        rows.append(
            {
                "ts": d.strftime("%Y-%m-%d"),
                "open": o_f,
                "high": max(o_f, c_f) * 1.005,
                "low": min(o_f, c_f) * 0.995,
                "close": c_f,
                "volume": 1e6,
            }
        )
    return pd.DataFrame(rows)


def _make_okx_df(closes, confirm_last: int = 0) -> pd.DataFrame:
    base_ms = int(datetime(2026, 12, 1, 0, 0, tzinfo=monitor.BJ_TZ).timestamp() * 1000)
    rows = []
    for i, c in enumerate(closes):
        c_f = float(c)
        rows.append(
            {
                "ts": base_ms + i * 3600_000,
                "open": c_f,
                "high": c_f * 1.005,
                "low": c_f * 0.995,
                "close": c_f,
                "volume": 1000.0,
                "confirm": confirm_last if i == len(closes) - 1 else 1,
            }
        )
    return pd.DataFrame(rows)


class TestAuditHardening(unittest.TestCase):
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

    def _base_portfolio(self, a_cash: float = 300000.0, okx_cash: float = 7500.0) -> dict:
        return {
            "created_at": "2026-12-01T00:00:00+08:00",
            "updated_at": "2026-12-22T10:00:00+08:00",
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
                "cash": okx_cash,
                "realized_pnl": 0.0,
                "positions": {},
            },
        }

    # ==================== 1. OKX 小 limit 拉取 & 脏数据防御 ====================
    def test_fetch_okx_candles_small_limit_and_malformed_nan_rows(self) -> None:
        now_ms = int(time.time() * 1000)
        # 模拟 OKX 1H limit=5（含 1 条畸形 NaN 行 + 4 条有效行）
        raw_5 = [
            [str(now_ms), "140.0", "142.0", "139.0", "141.5", "500", "0", "0", "0"],
            [str(now_ms - 3600_000), "NaN", "141.0", "138.0", "140.0", "500", "0", "0", "1"],
            [str(now_ms - 7200_000), "138.0", "140.0", "137.0", "139.0", "500", "0", "0", "1"],
            [str(now_ms - 10800_000), "0", "139.0", "136.0", "138.0", "500", "0", "0", "1"],
            [str(now_ms - 14400_000), "136.0", "138.0", "135.0", "137.0", "-5", "0", "0", "1"],
        ]
        with mock.patch.object(monitor, "okx_get", return_value=raw_5):
            df_5 = monitor.fetch_okx_candles("NVDA-USDT-SWAP", bar="1H", limit=5)
        self.assertIsNotNone(df_5)
        self.assertEqual(len(df_5), 3)
        self.assertAlmostEqual(float(df_5.iloc[-1]["close"]), 141.5, places=4)
        self.assertEqual(float(df_5.iloc[0]["volume"]), 0.0)

        # limit=2 也应成功返回（供美股轮动平仓取现价）
        raw_2 = raw_5[:2]
        with mock.patch.object(monitor, "okx_get", return_value=raw_2):
            df_2 = monitor.fetch_okx_candles("NVDA-USDT-SWAP", bar="1H", limit=2)
        self.assertIsNotNone(df_2)
        self.assertEqual(len(df_2), 1)

        # limit=100 但仅返回 10 条历史：仍应按 >=30 门槛返回 None
        with mock.patch.object(monitor, "okx_get", return_value=raw_5 * 2):
            df_short = monitor.fetch_okx_candles("NEW-USDT-SWAP", bar="1H", limit=100)
        self.assertIsNone(df_short)

        # discover_okx_targets 遇单条 NaN / 非数字 ticker 不得中断全市场扫描
        bad_and_good_tickers = [
            {"instId": "BAD-USDT-SWAP", "last": "NaN", "open24h": "abc", "volCcy24h": "inf"},
            "not-a-dict",
            {"instId": "BTC-USDT-SWAP", "last": "90000", "open24h": "88000", "volCcy24h": "5000"},
            {"instId": "NVDA-USDT-SWAP", "last": "140", "open24h": "138", "volCcy24h": "2000"},
        ]
        with mock.patch.object(monitor, "okx_get", return_value=bad_and_good_tickers):
            us_list, crypto_list = monitor.discover_okx_targets(self.cfg)
        self.assertIn("NVDA-USDT-SWAP", [x[0] for x in us_list])
        self.assertIn("BTC-USDT-SWAP", [x[0] for x in crypto_list])

    # ==================== 2. A股轮动停牌/次日缺价兜底与资金守恒 ====================
    def test_a_share_pending_rot_exit_defers_when_halted_and_closes_on_resume(self) -> None:
        pf = self._base_portfolio(a_cash=225000.0)
        pf["a_rot_etf_last_rebalance_date"] = "2026-12-01"
        pf["a_rot_stock_last_rebalance_date"] = "2026-12-01"
        pf["a_share"]["positions"]["300308"] = {
            "market": "a_share",
            "symbol": "300308",
            "name": "中际旭创",
            "asset_type": "stock",
            "sector": "光通信",
            "side": "long",
            "entry_tag": monitor.A_ROT_SAT_ENTRY,
            "source_tag": monitor.A_ROT_SAT_SOURCE,
            "entry_time": "2026-12-01T10:00:00+08:00",
            "entry_price": 100.0,
            "last_price": 105.0,
            "leverage": 1.0,
            "notional": 75000.0,
            "margin_used": 75000.0,
            "unrealized_pnl": 3750.0,
        }
        bear_bench = _make_daily([5.0 - i * 0.015 for i in range(80)])

        # Day 1: 大盘跌破 EMA60 触发防守，但 300308 停牌（返回 None, None）
        def _fetch_halted(code, asset_type):
            if code == "510300":
                return bear_bench, float(bear_bench.iloc[-1]["close"])
            return None, None

        dt_d1 = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_a_share_daily_for_rotation", side_effect=_fetch_halted),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_d1),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_d1,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, self.cfg, set())

        # 不得按陈旧 last_price=105 虚假平仓，必须保留持仓并写入 pending_rot_exit
        self.assertIn("300308", pf["a_share"]["positions"])
        self.assertIn("510300跌破EMA60", pf["a_share"]["positions"]["300308"]["pending_rot_exit"])
        self.assertAlmostEqual(pf["a_share"]["cash"], 225000.0, places=2)
        self.assertFalse(monitor.TRADES_CSV_PATH.exists())
        mock_push_d1.assert_not_called()

        # Day 2: 依旧停牌 -> 继续顺延，不平仓
        dt_d2 = datetime(2026, 12, 23, 10, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_a_share_daily_for_rotation", side_effect=_fetch_halted),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_d2),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_d2,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, self.cfg, set())

        self.assertIn("300308", pf["a_share"]["positions"])
        self.assertFalse(monitor.TRADES_CSV_PATH.exists())
        mock_push_d2.assert_not_called()

        # Day 3: 复牌恢复有效行情 90.0 -> 按真实复牌价平仓，资金严格守恒
        def _fetch_resumed(code, asset_type):
            if code == "510300":
                return bear_bench, float(bear_bench.iloc[-1]["close"])
            return _make_daily([100.0] * 79 + [90.0]), 90.0

        dt_d3 = datetime(2026, 12, 24, 10, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_a_share_daily_for_rotation", side_effect=_fetch_resumed),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_d3),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_d3,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, self.cfg, set())

        self.assertEqual(pf["a_share"]["positions"], {})
        # gross = -7500, fee = 75000*0.00025 + 67500*0.00075 = 18.75 + 50.625 = 69.375
        expected_net = round(-7500.0 - 69.375, 2)
        self.assertAlmostEqual(pf["a_share"]["realized_pnl"], expected_net, places=2)
        # 资金守恒：initial_capital + realized_pnl == cash + sum(margin_used)
        self.assertAlmostEqual(
            pf["a_share"]["initial_capital"] + pf["a_share"]["realized_pnl"],
            pf["a_share"]["cash"],
            places=2,
        )
        mock_push_d3.assert_called_once()

    def test_nan_inf_prices_never_corrupt_cash_or_fmt_price(self) -> None:
        self.assertEqual(monitor.fmt_price(float("nan")), "N/A")
        self.assertEqual(monitor.fmt_price(float("inf")), "N/A")
        self.assertEqual(dashboard._fmt_price(float("nan")), "N/A")

        pf = self._base_portfolio(a_cash=200000.0, okx_cash=6000.0)
        pf["a_share"]["positions"]["512480"] = {
            "market": "a_share", "name": "半导体ETF", "asset_type": "etf", "side": "long",
            "entry_tag": monitor.A_ROT_CORE_ENTRY, "source_tag": monitor.A_ROT_CORE_SOURCE,
            "entry_time": "2026-12-10T10:00:00+08:00", "entry_price": 1.0, "last_price": 1.0,
            "init_stop": 0.85, "trail_stop": 0.85, "init_risk": 0.15, "extreme_price": 1.0,
            "be_moved": False, "partial_tp_done": False, "step_lock_level": 0,
            "leverage": 1.0, "notional": 100000.0, "margin_used": 100000.0, "unrealized_pnl": 0.0,
        }
        pf["okx"]["positions"]["NVDA-USDT-SWAP"] = {
            "market": "okx_us_stock", "name": "NVDA", "asset_type": "perp", "side": "long",
            "entry_tag": "US-D4双周动量轮动", "source_tag": "US-D4-MomRot",
            "entry_time": "2026-12-10T23:00:00+08:00", "entry_price": 100.0, "last_price": 100.0,
            "init_stop": 85.0, "trail_stop": 85.0, "init_risk": 15.0, "extreme_price": 100.0,
            "be_moved": False, "partial_tp_done": False, "step_lock_level": 0,
            "leverage": 1.0, "notional": 1500.0, "margin_used": 1500.0, "unrealized_pnl": 0.0,
        }
        for bad_px in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
            self.assertFalse(monitor._close_a_share_rotation_position(pf, "512480", bad_px, "test", self.cfg, set()))
            monitor._close_us_rotation_position(pf, "NVDA-USDT-SWAP", bad_px, "test", self.cfg, set())

        self.assertIn("512480", pf["a_share"]["positions"])
        self.assertIn("NVDA-USDT-SWAP", pf["okx"]["positions"])
        self.assertTrue(math.isfinite(pf["a_share"]["cash"]))
        self.assertTrue(math.isfinite(pf["okx"]["cash"]))

        # manage_open_position 遇 NaN 实时价直接跳过不污染持仓
        df_nan = _make_okx_df([100.0] * 35 + [float("nan")])
        monitor.manage_open_position(pf, "okx", "NVDA-USDT-SWAP", df_nan, self.cfg, set())
        self.assertEqual(pf["okx"]["positions"]["NVDA-USDT-SWAP"]["last_price"], 100.0)
        self.assertEqual(pf["okx"]["positions"]["NVDA-USDT-SWAP"]["unrealized_pnl"], 0.0)

    # ==================== 3. CSV 幂等去重与原子写入 ====================
    def test_append_trade_history_structured_dedup_partial_vs_full_and_legacy_header(self) -> None:
        base_row = {
            "close_time": "2026-12-23 10:00",
            "market": "okx_crypto",
            "symbol": "BTC-USDT-SWAP",
            "name": "BTC",
            "side": "long",
            "entry_tag": "买点A-顺势回踩",
            "entry_time": "2026-12-22 10:00",
            "entry_price": 90000.0,
            "exit_price": 92000.0,
            "leverage": 3.0,
            "notional": 1500.0,
            "margin_used": 500.0,
            "hold_hours": 24.0,
            "exit_category": "分批止盈",
            "exit_reason": "分批止盈(1.2R平50%)",
            "gross_pnl": 33.33,
            "fee": 1.5,
            "net_pnl": 31.83,
            "return_on_margin_pct": 6.37,
            "entry_rr": "2.0",
        }
        # 1) 同分钟先分批止盈(|partial)，再全仓平仓(无|partial)：不得因 trade_id 子串包含误杀全仓单
        partial_row = {**base_row, "trade_id": "BTC-USDT-SWAP|2026-12-22 10:00|2026-12-23 10:00|partial"}
        full_row = {
            **base_row,
            "trade_id": "BTC-USDT-SWAP|2026-12-22 10:00|2026-12-23 10:00",
            "exit_category": "吊灯移动止盈",
            "exit_reason": "吊灯移动止盈",
        }
        monitor.append_trade_history(partial_row)
        monitor.append_trade_history(partial_row)  # 精确重复应去重
        monitor.append_trade_history(full_row)
        monitor.append_trade_history(full_row)     # 精确重复应去重

        df = pd.read_csv(monitor.TRADES_CSV_PATH)
        self.assertEqual(len(df), 2)
        self.assertEqual(set(df["trade_id"]), {partial_row["trade_id"], full_row["trade_id"]})

        # 2) 兼容线上 19 列无 trade_id 旧表头，且末尾缺少换行符 + 含逗号字段
        legacy_header = (
            "close_time,market,symbol,name,side,entry_tag,entry_time,entry_price,exit_price,"
            "leverage,notional,margin_used,hold_hours,exit_reason,gross_pnl,fee,net_pnl,return_on_margin_pct,entry_rr\n"
            '2026-12-23 10:00,okx_crypto,BTC-USDT-SWAP,"BTC,Perp",long,买点A-顺势回踩,2026-12-22 10:00,'
            "90000.0,92000.0,3.0,1500.0,500.0,24.0,分批止盈(1.2R平50%),33.33,1.5,31.83,6.37,2.0"
        )  # 故意不带末尾换行
        monitor.TRADES_CSV_PATH.write_text(legacy_header, encoding="utf-8-sig")

        dup_legacy = {**partial_row, "name": "BTC,Perp"}
        monitor.append_trade_history(dup_legacy)  # 应被精确元组识别为重复
        self.assertEqual(len(pd.read_csv(monitor.TRADES_CSV_PATH)), 1)

        new_legacy_full = {**full_row, "name": "BTC,Perp"}
        monitor.append_trade_history(new_legacy_full)  # 同分钟不同 exit_reason 应正常追加且补齐换行
        df_leg = pd.read_csv(monitor.TRADES_CSV_PATH)
        self.assertEqual(len(df_leg), 2)
        self.assertEqual(list(df_leg["exit_reason"]), ["分批止盈(1.2R平50%)", "吊灯移动止盈"])

    # ==================== 4. 时区、跨午夜、跨年与长假边界 ====================
    def test_timezone_cross_midnight_cross_year_and_post_holiday_halt_check(self) -> None:
        # 1) 美股北京时间跨午夜 1 小时仍属美东同一交易日 -> 0 交易日
        bj_open = datetime(2026, 12, 21, 23, 30, tzinfo=monitor.BJ_TZ)   # Mon 10:30 NY
        bj_later = datetime(2026, 12, 22, 0, 30, tzinfo=monitor.BJ_TZ)   # Mon 11:30 NY
        self.assertEqual(monitor.count_trading_days(bj_open, bj_later, market="okx_us_stock"), 0)
        self.assertEqual(dashboard._count_trading_days(bj_open, bj_later, market="okx_us_stock"), 0)

        # 2) 美股圣诞休市 (2026-12-25 NY)：12-24 11:00 NY -> 12-25 11:00 NY 应为 0 交易日
        bj_eve = datetime(2026, 12, 25, 0, 0, tzinfo=monitor.BJ_TZ)      # 2026-12-24 11:00 NY
        bj_xmas = datetime(2026, 12, 26, 0, 0, tzinfo=monitor.BJ_TZ)     # 2026-12-25 11:00 NY (Holiday)
        self.assertEqual(monitor.count_trading_days(bj_eve, bj_xmas, market="okx_us_stock"), 0)

        # 3) 跨年 (2026-12-31 -> 2027-01-04)：1/1 元旦 + 1/2-1/3 周末 -> 1 个交易日
        ny_y1 = datetime(2026, 12, 31, 15, 0, tzinfo=monitor.NY_TZ)
        ny_y2 = datetime(2027, 1, 4, 15, 0, tzinfo=monitor.NY_TZ)
        self.assertEqual(monitor.count_trading_days(ny_y1, ny_y2, market="okx_us_stock"), 1)
        bj_y1 = datetime(2026, 12, 31, 15, 0, tzinfo=monitor.BJ_TZ)
        bj_y2 = datetime(2027, 1, 4, 15, 0, tzinfo=monitor.BJ_TZ)
        self.assertEqual(monitor.count_trading_days(bj_y1, bj_y2, market="a_share"), 1)

        # 4) A 股春节 (2026-02-13 -> 2026-02-23，10 个自然日仅 1 个交易日) 与国庆首日不得误判停牌
        df_pre_cny = _make_daily([10.0 + i * 0.05 for i in range(40)], end_date="2026-02-13")
        df_60m = _make_okx_df([12.0] * 40)
        with (
            mock.patch.object(monitor, "_fetch_a_share_tencent", return_value=(df_pre_cny, df_60m)),
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 2, 23, 10, 0, tzinfo=monitor.BJ_TZ)),
            mock.patch.dict("os.environ", {"FORCE_ASHARE": "false"}),
        ):
            d_ok, m_ok = monitor.fetch_a_share_klines("510300", "etf")
        self.assertIsNotNone(d_ok)
        self.assertIsNotNone(m_ok)

        # 真正连续停牌 5 个交易日（2026-06-01 -> 2026-06-08）必须被拦截跳过
        df_halted = _make_daily([10.0 + i * 0.05 for i in range(40)], end_date="2026-06-01")
        with (
            mock.patch.object(monitor, "_fetch_a_share_tencent", return_value=(df_halted, df_60m)),
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 6, 8, 10, 0, tzinfo=monitor.BJ_TZ)),
            mock.patch.dict("os.environ", {"FORCE_ASHARE": "false"}),
        ):
            d_skip, m_skip = monitor.fetch_a_share_klines("000001", "stock")
        self.assertIsNone(d_skip)
        self.assertIsNone(m_skip)

        # 5) dashboard 美股调仓进度在跨北京午夜（NY 前一日晚间）准确对齐美东日期
        now_bj_early = datetime(2026, 12, 24, 8, 0, tzinfo=dashboard.BJ_TZ)  # NY 2026-12-23 19:00
        prog = dashboard._build_rebalance_progress("美股双周轮动", "2026-12-10", 10, now_bj_early, "okx_us_stock")
        self.assertEqual(prog["elapsed_td"], 9)
        self.assertFalse(prog["due_now"])

    # ==================== 5. Yahoo/腾讯/基准 NaN 防御与 Fail-Safe ====================
    def test_yahoo_short_volume_array_and_macro_benchmark_nan_failsafe(self) -> None:
        # 1) Yahoo 返回 volume 数组长度短于 timestamp 且含 NaN 行 -> 不得 IndexError，且过滤脏行
        n = 75
        base_ts = 1750000000
        yahoo_payload = {
            "chart": {
                "result": [
                    {
                        "timestamp": [base_ts + i * 86400 for i in range(n)],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [100.0 + i if i != 10 else float("nan") for i in range(n)],
                                    "high": [102.0 + i for i in range(n)],
                                    "low": [99.0 + i for i in range(n)],
                                    "close": [101.0 + i for i in range(n)],
                                    "volume": [1000.0],  # 明显短于 timestamp 长度
                                }
                            ]
                        },
                    }
                ]
            }
        }
        fake_resp = mock.Mock(status_code=200)
        fake_resp.json.return_value = yahoo_payload
        with mock.patch.object(monitor.requests, "get", return_value=fake_resp):
            df_yf = monitor._fetch_yahoo_daily_fallback("NVDA")
        self.assertIsNotNone(df_yf)
        self.assertEqual(len(df_yf), n - 1)
        self.assertTrue(np.isfinite(df_yf["close"]).all())

        # 2) is_htf_above_ema 遇到 NaN 必须返回 None 以触发 Fail-Safe（禁空）
        df_htf_nan = _make_okx_df([100.0] * 35 + [float("nan"), float("nan")])
        self.assertIsNone(monitor.is_htf_above_ema(df_htf_nan, self.cfg))
        with mock.patch.object(monitor, "fetch_okx_candles", return_value=df_htf_nan):
            spy_blk, btc_blk = monitor.get_macro_bull_flags(self.cfg)
        self.assertTrue(spy_blk)
        self.assertTrue(btc_blk)

        # 3) A股双桶轮动基准 510300 含 NaN 时必须 Fail-Safe 跳过，严禁误触发全仓防守清仓
        pf = self._base_portfolio(a_cash=225000.0)
        pf["a_share"]["positions"]["515880"] = {
            "market": "a_share", "symbol": "515880", "name": "通信ETF", "asset_type": "etf",
            "sector": "光通信", "side": "long", "entry_tag": monitor.A_ROT_CORE_ENTRY,
            "source_tag": monitor.A_ROT_CORE_SOURCE, "entry_time": "2026-12-01T10:00:00+08:00",
            "entry_price": 1.5, "last_price": 1.6, "leverage": 1.0,
            "notional": 75000.0, "margin_used": 75000.0, "unrealized_pnl": 5000.0,
        }
        nan_bench = _make_daily([4.0] * 79 + [float("nan")])
        with (
            mock.patch.object(monitor, "_fetch_a_share_daily_for_rotation", return_value=(nan_bench, 4.0)),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, self.cfg, set())
        self.assertIn("515880", pf["a_share"]["positions"])

    # ==================== 6. 并发原子写入不碰撞不残留临时文件 ====================
    def test_concurrent_atomic_writes_no_collision_and_no_tmp_leak(self) -> None:
        errors = []
        pf = self._base_portfolio()

        def _worker(idx: int) -> None:
            try:
                for j in range(5):
                    p_copy = copy.deepcopy(pf)
                    p_copy["okx"]["cash"] = 7500.0 + idx * 10 + j
                    monitor.save_portfolio(p_copy)
                    dashboard.export_dashboard_json({"worker": idx, "step": j}, self.tmp / "dash.json")
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        loaded_pf = json.loads(monitor.PORTFOLIO_PATH.read_text(encoding="utf-8"))
        self.assertIn("okx", loaded_pf)
        loaded_dash = json.loads((self.tmp / "dash.json").read_text(encoding="utf-8"))
        self.assertIn("worker", loaded_dash)
        leftover_tmps = list(self.tmp.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    # ==================== 7. Dashboard 单市场空仓 / 首次运行 / 历史曲线断档 ====================
    def test_dashboard_single_market_missing_first_run_and_curve_gap_recovery(self) -> None:
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "docs").mkdir(parents=True, exist_ok=True)

        # 1) 单市场账本（完全缺少 a_share 键，仅有 okx）
        okx_only_pf = {
            "created_at": "",
            "updated_at": "2026-12-24T12:00:00+08:00",
            "okx": {"initial_capital": 7500.0, "cash": 7800.0, "realized_pnl": 300.0, "positions": {}},
        }
        payload = dashboard.refresh_dashboard(okx_only_pf, base_dir=self.tmp, fetch_tracks=False, fetch_macro=False)
        a_svg = (self.tmp / "data" / "charts" / "equity_a_share.svg").read_text(encoding="utf-8")
        # 绝不能用硬编码 300000 作为初始本金把 0 渲染成 -100.00%
        self.assertNotIn("-100.00%", a_svg)
        self.assertIn("+0.00%", a_svg)
        ET.fromstring(a_svg)
        self.assertEqual(payload["accounts"]["a_share"]["return_pct"], 0.0)

        # 2) 首次运行 created_at 为空但已有历史平仓 -> 起点时间不得晚于首笔交易
        trades_csv = self.tmp / "data" / "trades_history.csv"
        trades_csv.write_text(
            "trade_id,close_time,market,symbol,name,side,entry_tag,entry_time,entry_price,exit_price,leverage,notional,margin_used,hold_hours,exit_category,exit_reason,gross_pnl,fee,net_pnl,return_on_margin_pct,entry_rr\n"
            "t1,2026-12-19 10:00,okx_crypto,BTC-USDT-SWAP,BTC,long,买点A,2026-12-18 10:00,90000,91000,2,2000,1000,24,吊灯移动止盈,吊灯移动止盈,202,2,200,20.0,2.0\n"
            "t2,2026-12-21 10:00,okx_crypto,ETH-USDT-SWAP,ETH,long,买点A,2026-12-20 10:00,3000,2850,2,2000,1000,24,初始硬止损,初始硬止损,-98,2,-100,-10.0,2.0\n",
            encoding="utf-8-sig",
        )
        trades = dashboard.load_trades(trades_csv)
        eq_first = self.tmp / "data" / "eq_first.csv"
        rows_first = dashboard.sync_equity_history(okx_only_pf, trades, eq_first)
        self.assertLessEqual(rows_first[0]["timestamp"], rows_first[1]["timestamp"])

        # 3) 历史曲线断档：eq_gap.csv 停在 12-19 且含缺失字段（不应回退 initial_capital 制造假回撤），
        #    断档期间 (12-21) 新增平仓应自动补点
        eq_gap = self.tmp / "data" / "eq_gap.csv"
        eq_gap.write_text(
            "timestamp,a_share_equity,a_share_realized,a_share_unrealized,a_share_positions,okx_equity,okx_realized,okx_unrealized,okx_positions\n"
            "2026-12-18 10:00,350000.0,50000.0,0.0,0,7500.0,0.0,0.0,0\n"
            "2026-12-19 10:00,,50000.0,0.0,0,7700.0,200.0,0.0,0\n",
            encoding="utf-8",
        )
        pf_gap = self._base_portfolio(a_cash=350000.0, okx_cash=7600.0)
        pf_gap["a_share"]["realized_pnl"] = 50000.0
        pf_gap["okx"]["realized_pnl"] = 100.0
        pf_gap["updated_at"] = "2026-12-24T12:00:00+08:00"
        rows_gap = dashboard.sync_equity_history(pf_gap, trades, eq_gap)
        # 第 2 行 a_share_equity 缺失应前向填充为 350000.0 而非回退 300000.0
        self.assertEqual(rows_gap[1]["a_share_equity"], 350000.0)
        # 应补入 2026-12-21 10:00 断档期平仓拐点（okx 7700 - 100 = 7600）
        ts_list = [r["timestamp"] for r in rows_gap]
        self.assertIn("2026-12-21 10:00", ts_list)

        # 4) 空 equity_rows / NaN 水下回撤 / 残缺 max_dd_pct 均不崩溃且可严格 JSON 序列化
        payload_empty_eq = dashboard.build_dashboard_payload(pf_gap, trades, [])
        self.assertEqual(payload_empty_eq["accounts"]["a_share"]["peak_equity"], 350000.0)
        dd_nan = dashboard.compute_underwater_drawdown(
            ["2026-12-20 10:00", "2026-12-21 10:00", "2026-12-22 10:00"],
            [100.0, float("nan"), 90.0],
        )
        json.dumps(dd_nan, allow_nan=False)
        self.assertAlmostEqual(dd_nan["max_drawdown_pct"], 10.0, places=2)

        payload_partial_track = copy.deepcopy(payload_empty_eq)
        payload_partial_track["trades"][0]["max_dd_pnl"] = 12.0
        payload_partial_track["trades"][0]["max_dd_pct"] = None
        md = dashboard.render_readme_section(payload_partial_track)
        self.assertIn("最近 15 笔已平仓记录", md)

    # ==================== 8. check_holdings 极端输入健壮性 ====================
    def test_check_holdings_halted_zero_shares_single_holding_and_benchmark_exception(self) -> None:
        # 1) normalize_daily_df 过滤 Inf，不穿透到 EMA/ATR
        df_inf = _make_daily([10.0 + i * 0.1 for i in range(30)], end_date="2026-12-24")
        df_inf.loc[5, "high"] = float("inf")
        df_inf.loc[6, "close"] = float("nan")
        ind_clean = ch.compute_daily_indicators(df_inf)
        self.assertTrue(math.isfinite(ind_clean.ema20))
        self.assertTrue(math.isfinite(ind_clean.atr14))

        # 2) 停牌标的（日线截止日滞后大盘 5 个交易日）应打出疑似停牌标签
        df_bench = _make_daily([4.0 + i * 0.01 for i in range(70)], end_date="2026-12-24")
        df_halted_stock = _make_daily([20.0 + i * 0.05 for i in range(70)], end_date="2026-12-17")
        book_halt = ch.parse_holdings_data(
            {
                "cash": 0.0,
                "holdings": [{"code": "600519", "name": "贵州茅台", "shares": 100, "cost": 20.0}],
            }
        )
        report_halt = ch.analyze_holdings_report(
            book_halt,
            fetcher=lambda c, t, b: (df_bench if c == "510300" else df_halted_stock, "mock"),
            sleep_sec=0.0,
        )
        # 单只持仓 cash=0 -> 100% 仓位且检出疑似停牌(行情滞后5交易日)
        self.assertEqual(len(report_halt.holdings), 1)
        self.assertAlmostEqual(report_halt.holdings[0].weight_pct, 100.0, places=2)
        self.assertTrue(any("疑似停牌" in tag for tag in report_halt.holdings[0].risk_tags))
        self.assertIn("单票仓位>25%", report_halt.holdings[0].risk_tags)

        # 3) 直接构造 0 股 / 0 成本 HoldingInput 不除零且文本/Markdown 渲染正常
        book_zero = ch.HoldingsBook(
            cash=0.0,
            holdings=[ch.HoldingInput(code="510300", name="沪深300ETF", shares=0.0, cost=0.0, asset_type="etf")],
        )
        report_zero = ch.analyze_holdings_report(
            book_zero,
            fetcher=lambda c, t, b: (df_bench, "mock"),
            sleep_sec=0.0,
        )
        self.assertEqual(report_zero.holdings[0].pnl_pct, 0.0)
        self.assertIn("510300", ch.format_text_report(report_zero))
        self.assertIn("510300", ch.format_markdown_report(report_zero))

        # 4) 大盘拉取器直接抛异常时优雅降级为 UNKNOWN 并给出组合级大盘缺失告警
        def _bench_boom(code: str, asset_type: str, bars: int):
            if code == "510300":
                raise RuntimeError("network reset")
            return df_bench, "mock"

        book_single = ch.parse_holdings_data(
            {"cash": 10000.0, "holdings": [{"code": "600519", "name": "贵州茅台", "shares": 100, "cost": 4.0}]}
        )
        report_no_bench = ch.analyze_holdings_report(book_single, fetcher=_bench_boom, sleep_sec=0.0)
        self.assertEqual(report_no_bench.benchmark.trend_code, "UNKNOWN")
        self.assertTrue(any("大盘基准" in t for t in report_no_bench.portfolio_risk_tags))
        self.assertIn("行情缺失", ch.format_text_report(report_no_bench))
        self.assertIn("行情缺失", ch.format_markdown_report(report_no_bench))

        # 5) CLI 传入非法 --benchmark 应返回退出码 2 而非抛出未捕获异常
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = ch.main(["--file", "holdings.example.json", "--benchmark", "BADCODE", "--offline-mock"])
        self.assertEqual(rc, 2)
        self.assertIn("输入错误", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
