import copy
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import monitor


def _make_daily_df(
    closes,
    start_ts_ms: int = 1750000000000,
    as_date_str: bool = False,
    with_confirm: bool = True,
    live_close: float = None,
) -> pd.DataFrame:
    """构造确定性日线 DataFrame（OKX 1Dutc 或 A 股日线）。"""
    rows = []
    step_ms = 24 * 3600 * 1000
    base_date = pd.Timestamp("2026-06-01")
    for i, c in enumerate(closes):
        c = float(c)
        o = float(closes[i - 1]) if i > 0 else c
        h = max(o, c) * 1.005
        l = min(o, c) * 0.995
        ts_val = (base_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") if as_date_str else (start_ts_ms + i * step_ms)
        row = {"ts": ts_val, "open": o, "high": h, "low": l, "close": c, "volume": 10000.0}
        if with_confirm:
            row["confirm"] = 1
        rows.append(row)
    if live_close is not None:
        i = len(closes)
        c = float(live_close)
        o = float(closes[-1])
        ts_val = (base_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") if as_date_str else (start_ts_ms + i * step_ms)
        row = {"ts": ts_val, "open": o, "high": max(o, c) * 1.002, "low": min(o, c) * 0.998, "close": c, "volume": 5000.0}
        if with_confirm:
            row["confirm"] = 0
        rows.append(row)
    return pd.DataFrame(rows)


def _make_ltf_df(closes, step_ms: int = 3600_000, start_ts_ms: int = 1766000000000, with_confirm: bool = True) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(closes):
        c = float(c)
        row = {
            "ts": start_ts_ms + i * step_ms,
            "open": c,
            "high": c * 1.003,
            "low": c * 0.997,
            "close": c,
            "volume": 5000.0,
        }
        if with_confirm:
            row["confirm"] = 1 if i < len(closes) - 1 else 0
        rows.append(row)
    return pd.DataFrame(rows)


def _build_trend_series(n: int, start: float, daily_ret: float, noise_amp: float = 0.0) -> list:
    """构造给定趋势与确定性交替波动的价格序列，便于精确控制 ret60 / vol20。"""
    vals = [float(start)]
    for i in range(1, n):
        jitter = noise_amp if (i % 2 == 0) else -noise_amp
        vals.append(vals[-1] * (1.0 + daily_ret + jitter))
    return vals


class TestV5Monitor(unittest.TestCase):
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

    def _empty_portfolio(self, okx_cash: float = 7500.0, a_cash: float = 300000.0) -> dict:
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
                "cash": okx_cash,
                "realized_pnl": 0.0,
                "positions": {},
            },
        }

    # ==================== 1. 美股双周日线动量轮动 ====================
    def test_us_rotation_normal_rebalance_selects_top3_1x_and_writes_date(self) -> None:
        """SPY > EMA60 时，按 ret60 / vol20 严格选 Top 3、1x 保证金建仓并写入 us_rot_last_rebalance_date（v5 单槽位回归）。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["us_rot_staggered_enabled"] = False
        pf = self._empty_portfolio(okx_cash=7500.0)
        closed = set()
        us_targets = [
            ("SPY-USDT-SWAP", "Core"),
            ("QQQ-USDT-SWAP", "Core"),
            ("NVDA-USDT-SWAP", "Core"),
            ("AVGO-USDT-SWAP", "Hot"),
            ("MSFT-USDT-SWAP", "Hot"),
            ("AAPL-USDT-SWAP", "Hot"),
            ("TSLA-USDT-SWAP", "Hot"),
            ("AMD-USDT-SWAP", "Hot"),
        ]

        # 80 根已收盘日线：控制 ret60/vol20 排序为 NVDA > AVGO > MSFT > AAPL；TSLA 负收益、AMD 跌破 EMA20
        series_map = {
            "SPY-USDT-SWAP": (_build_trend_series(80, 500.0, 0.002, 0.001), 590.0),
            "QQQ-USDT-SWAP": (_build_trend_series(80, 420.0, 0.005, 0.0005), 620.0),  # 指数应被跳过
            "NVDA-USDT-SWAP": (_build_trend_series(80, 100.0, 0.0050, 0.0010), 150.5),  # Rank 1 (高收益极低波)
            "AVGO-USDT-SWAP": (_build_trend_series(80, 100.0, 0.0040, 0.0015), 140.2),  # Rank 2
            "MSFT-USDT-SWAP": (_build_trend_series(80, 100.0, 0.0030, 0.0020), 130.1),  # Rank 3
            "AAPL-USDT-SWAP": (_build_trend_series(80, 100.0, 0.0020, 0.0040), 118.0),  # Rank 4 (落选)
            "TSLA-USDT-SWAP": (_build_trend_series(80, 200.0, -0.003, 0.0020), 155.0),  # ret60 < 0 (剔除)
            "AMD-USDT-SWAP": (_build_trend_series(70, 100.0, 0.0060, 0.0010) + [132.0 - i * 1.5 for i in range(10)], 116.0),  # close < EMA20 (剔除)
        }

        def _fake_fetch_okx(inst_id, bar="1Dutc", limit=100):
            closes, live_px = series_map[inst_id]
            return _make_daily_df(closes, live_close=live_px)

        dt_ny = datetime(2026, 12, 22, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 12, 23, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_fetch_okx),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, us_targets, cfg, closed)

        positions = pf["okx"]["positions"]
        self.assertEqual(set(positions.keys()), {"NVDA-USDT-SWAP", "AVGO-USDT-SWAP", "MSFT-USDT-SWAP"})
        self.assertEqual(pf["us_rot_last_rebalance_date"], "2026-12-22")

        # 7500 * min(20%, 60%/3) = 1500 USDT 每仓，1x 保证金
        expected_live = {"NVDA-USDT-SWAP": 150.5, "AVGO-USDT-SWAP": 140.2, "MSFT-USDT-SWAP": 130.1}
        for sym, pos in positions.items():
            self.assertEqual(pos["leverage"], 1.0)
            self.assertAlmostEqual(pos["margin_used"], 1500.0, places=2)
            self.assertAlmostEqual(pos["notional"], 1500.0, places=2)
            self.assertEqual(pos["side"], "long")
            self.assertEqual(pos["source_tag"], "US-D4-MomRot")
            self.assertEqual(pos["entry_tag"], "US-D4双周动量轮动")
            self.assertAlmostEqual(pos["entry_price"], expected_live[sym], places=4)

        self.assertAlmostEqual(pf["okx"]["cash"], 7500.0 - 4500.0, places=2)
        self.assertEqual(mock_push.call_count, 3)
        self.assertTrue(monitor.PORTFOLIO_PATH.exists())

    def test_us_rotation_non_rebalance_day_updates_pnl_only_and_avoids_1h_stop(self) -> None:
        """非调仓日（不足 10 个美股交易日）：仅刷新浮盈浮亏、不换仓，且 main() 不对美股轮动仓跑 1H manage_open_position 止损。"""
        import dashboard

        pf = self._empty_portfolio(okx_cash=4500.0)
        pf["us_rot_last_rebalance_date"] = "2026-12-15"  # 到 12-22 仅 5 个交易日 < 10
        pf["okx"]["positions"] = {
            "NVDA-USDT-SWAP": {
                "market": "okx_us_stock",
                "symbol": "NVDA-USDT-SWAP",
                "name": "NVDA",
                "asset_type": "perp",
                "side": "long",
                "entry_tag": "US-D4双周动量轮动",
                "source_tag": "US-D4-MomRot",
                "entry_time": "2026-12-15T23:30:00+08:00",
                "entry_price": 100.0,
                "last_price": 100.0,
                "init_stop": 85.0,
                "trail_stop": 85.0,
                "init_risk": 15.0,
                "extreme_price": 100.0,
                "be_moved": False,
                "partial_tp_done": True,
                "step_lock_level": 0,
                "leverage": 1.0,
                "notional": 1500.0,
                "margin_used": 1500.0,
                "unrealized_pnl": 0.0,
                "last_checked_ts": 0,
            },
            "BTC-USDT-SWAP": {
                "market": "okx_crypto",
                "symbol": "BTC-USDT-SWAP",
                "name": "BTC",
                "asset_type": "perp",
                "side": "long",
                "entry_tag": "买点B-放量突破",
                "source_tag": "Core",
                "entry_time": "2026-12-20T10:00:00+08:00",
                "entry_price": 90000.0,
                "last_price": 90000.0,
                "init_stop": 87000.0,
                "trail_stop": 87000.0,
                "init_risk": 3000.0,
                "extreme_price": 90000.0,
                "be_moved": False,
                "partial_tp_done": False,
                "step_lock_level": 0,
                "leverage": 2.0,
                "notional": 3000.0,
                "margin_used": 1500.0,
                "unrealized_pnl": 0.0,
                "last_checked_ts": 0,
            },
        }

        managed_syms = []
        fetch_calls = []

        def _fake_fetch_okx(inst_id, bar="1H", limit=100):
            fetch_calls.append((inst_id, bar, limit))
            if inst_id == "NVDA-USDT-SWAP":
                # 故意暴跌到 80（低于 trail_stop=85），验证不会被 1H manage_open_position 误止损
                return _make_ltf_df([100.0, 95.0, 90.0, 82.0, 80.0])
            return _make_ltf_df([90000.0] * 40, step_ms=4 * 3600_000)

        def _spy_manage(portfolio, acc_key, sym, df_ltf, cfg, closed_set):
            managed_syms.append((acc_key, sym))

        dt_ny = datetime(2026, 12, 22, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 12, 23, 0, 0, tzinfo=monitor.BJ_TZ)
        healthy_spy_df = _make_daily_df(_build_trend_series(80, 500.0, 0.002, 0.001))
        with (
            mock.patch.object(monitor, "init_or_load_portfolio", return_value=pf),
            mock.patch.object(monitor, "discover_okx_targets", return_value=([("SPY-USDT-SWAP", "Core"), ("NVDA-USDT-SWAP", "Core")], [])),
            mock.patch.object(monitor, "get_macro_bull_flags", return_value=(False, False)),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_fetch_okx),
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", return_value=(healthy_spy_df, 590.0)),
            mock.patch.object(monitor, "manage_open_position", side_effect=_spy_manage),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "is_a_share_trading_time", return_value=False),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push,
            mock.patch.object(dashboard, "refresh_dashboard"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.main()

        # NVDA 不被 manage_open_position 触碰，也不换仓，仅更新浮盈亏
        self.assertEqual(managed_syms, [("okx", "BTC-USDT-SWAP")])
        self.assertIn("NVDA-USDT-SWAP", pf["okx"]["positions"])
        self.assertAlmostEqual(pf["okx"]["positions"]["NVDA-USDT-SWAP"]["last_price"], 80.0, places=2)
        self.assertAlmostEqual(pf["okx"]["positions"]["NVDA-USDT-SWAP"]["unrealized_pnl"], -300.0, places=2)
        self.assertEqual(pf["us_rot_last_rebalance_date"], "2026-12-15")
        # 不应发起 1Dutc 换仓评估请求，也不应发调仓推送
        self.assertFalse(any(bar == "1Dutc" for _, bar, _ in fetch_calls))
        self.assertEqual(mock_push.call_count, 0)

    def test_us_rotation_defensive_cash_exit_when_spy_below_ema60(self) -> None:
        """SPY <= EMA60 时，清空全部美股轮动仓、正确扣费并写入 pending_trades 与 CSV、触发微信推送，且不动币圈持仓。"""
        pf = self._empty_portfolio(okx_cash=3000.0)
        pf["us_rot_last_rebalance_date"] = "2026-12-01"  # 超过 10 个交易日
        pf["okx"]["positions"] = {
            "NVDA-USDT-SWAP": {
                "market": "okx_us_stock",
                "symbol": "NVDA-USDT-SWAP",
                "name": "NVDA",
                "asset_type": "perp",
                "side": "long",
                "entry_tag": "US-D4双周动量轮动",
                "source_tag": "US-D4-MomRot",
                "entry_time": "2026-12-01T23:30:00+08:00",
                "entry_price": 100.0,
                "last_price": 100.0,
                "leverage": 1.0,
                "notional": 1500.0,
                "margin_used": 1500.0,
                "unrealized_pnl": 0.0,
            },
            "MSFT-USDT-SWAP": {
                "market": "okx_us_stock",
                "symbol": "MSFT-USDT-SWAP",
                "name": "MSFT",
                "asset_type": "perp",
                "side": "long",
                "entry_tag": "US-D4双周动量轮动",
                "source_tag": "US-D4-MomRot",
                "entry_time": "2026-12-01T23:30:00+08:00",
                "entry_price": 200.0,
                "last_price": 200.0,
                "leverage": 1.0,
                "notional": 1500.0,
                "margin_used": 1500.0,
                "unrealized_pnl": 0.0,
            },
            "BTC-USDT-SWAP": {
                "market": "okx_crypto",
                "symbol": "BTC-USDT-SWAP",
                "name": "BTC",
                "asset_type": "perp",
                "side": "long",
                "entry_tag": "买点B-放量突破",
                "entry_time": "2026-12-18T10:00:00+08:00",
                "entry_price": 90000.0,
                "last_price": 91000.0,
                "leverage": 2.0,
                "notional": 3000.0,
                "margin_used": 1500.0,
                "unrealized_pnl": 33.33,
            },
        }
        closed = set()
        us_targets = [("SPY-USDT-SWAP", "Core"), ("NVDA-USDT-SWAP", "Core"), ("MSFT-USDT-SWAP", "Hot")]

        spy_bear_closes = _build_trend_series(80, 600.0, -0.003, 0.001)  # close 明显 < EMA60

        def _fake_fetch_okx(inst_id, bar="1H", limit=100):
            if inst_id == "SPY-USDT-SWAP" and bar == "1Dutc":
                return _make_daily_df(spy_bear_closes, live_close=spy_bear_closes[-1] * 0.99)
            if inst_id == "NVDA-USDT-SWAP" and bar == "1H":
                return _make_ltf_df([108.0, 109.0, 110.0])  # +10%
            if inst_id == "MSFT-USDT-SWAP" and bar == "1H":
                return _make_ltf_df([192.0, 191.0, 190.0])  # -5%
            return None

        observed_pending = []
        orig_flush = monitor.flush_pending_trades

        def _spy_flush(portfolio):
            observed_pending.extend(copy.deepcopy(portfolio.get("pending_trades", [])))
            orig_flush(portfolio)

        dt_ny = datetime(2026, 12, 22, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 12, 23, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_fetch_okx),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "flush_pending_trades", side_effect=_spy_flush),
            mock.patch.object(monitor, "send_wechat_push") as mock_push,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, us_targets, self.cfg, closed)

        # 美股轮动仓全部清空，BTC 币圈仓保留
        self.assertEqual(set(pf["okx"]["positions"].keys()), {"BTC-USDT-SWAP"})
        self.assertEqual(closed, {"NVDA-USDT-SWAP", "MSFT-USDT-SWAP"})
        self.assertEqual(pf["us_rot_last_rebalance_date"], "2026-12-22")

        # 精确验算：fee_rate=0.0005 双边 0.001 -> 每笔 fee = 1500 * 0.001 = 1.50
        # NVDA: gross +150.0, fee 1.5 -> net +148.5; MSFT: gross -75.0, fee 1.5 -> net -76.5; 合计 +72.0
        self.assertAlmostEqual(pf["okx"]["realized_pnl"], 72.0, places=2)
        self.assertAlmostEqual(pf["okx"]["cash"], 3000.0 + 3000.0 + 72.0, places=2)

        # pending_trades 正确记录并在 flush 后落盘到 CSV
        self.assertEqual(len(observed_pending), 2)
        self.assertTrue(all(r["exit_category"] == "动量轮动换仓" for r in observed_pending))
        self.assertTrue(all("SPY跌破EMA60" in r["exit_reason"] for r in observed_pending))
        self.assertEqual(pf["pending_trades"], [])

        df_csv = pd.read_csv(monitor.TRADES_CSV_PATH)
        self.assertEqual(len(df_csv), 2)
        self.assertEqual(set(df_csv["symbol"]), {"NVDA-USDT-SWAP", "MSFT-USDT-SWAP"})
        self.assertEqual(mock_push.call_count, 2)

    def test_us_rotation_yahoo_fallback_preserves_okx_live_price(self) -> None:
        """OKX 1Dutc 历史不足 65 根时，回退 _fetch_yahoo_daily_fallback 并保留 OKX 最新价作为建仓价。"""
        short_okx_closes = _build_trend_series(20, 130.0, 0.002)
        okx_live_price = 148.75
        yf_closes = _build_trend_series(90, 100.0, 0.005, 0.001)  # 末尾与 OKX 实时价明显不同
        df_yf_mock = _make_daily_df(yf_closes, with_confirm=True)

        with (
            mock.patch.object(monitor, "fetch_okx_candles", return_value=_make_daily_df(short_okx_closes, live_close=okx_live_price)),
            mock.patch.object(monitor, "_fetch_yahoo_daily_fallback", return_value=df_yf_mock) as mock_yf,
        ):
            df_daily, live_px = monitor._fetch_us_daily_for_rotation("NVDA-USDT-SWAP", "NVDA")

        mock_yf.assert_called_once_with("NVDA")
        self.assertIsNotNone(df_daily)
        self.assertEqual(len(df_daily), 89)  # 剔除最后一根未收盘/当日 Yahoo K 线
        self.assertAlmostEqual(live_px, okx_live_price, places=4)

        # 端到端验证建仓成交价严格采用 OKX 实时价而非 Yahoo 收盘价（v5 单槽位回归）
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["us_rot_staggered_enabled"] = False
        pf = self._empty_portfolio(okx_cash=7500.0)
        spy_closes = _build_trend_series(80, 500.0, 0.002, 0.001)

        def _fake_okx(inst_id, bar="1Dutc", limit=100):
            if inst_id == "SPY-USDT-SWAP":
                return _make_daily_df(spy_closes, live_close=590.0)
            return _make_daily_df(short_okx_closes, live_close=okx_live_price)

        dt_ny = datetime(2026, 12, 22, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 12, 23, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_okx),
            mock.patch.object(monitor, "_fetch_yahoo_daily_fallback", return_value=df_yf_mock) as mock_yf2,
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, [("SPY-USDT-SWAP", "Core"), ("NVDA-USDT-SWAP", "Core")], cfg, set())

        mock_yf2.assert_called_once_with("NVDA")
        self.assertIn("NVDA-USDT-SWAP", pf["okx"]["positions"])
        self.assertAlmostEqual(pf["okx"]["positions"]["NVDA-USDT-SWAP"]["entry_price"], okx_live_price, places=4)

    # ==================== 2. A 股大盘防守门控与 RS 筛选 ====================
    def test_a_share_gate_blocks_when_bench_or_breadth_fails_and_keeps_stop_mgmt(self) -> None:
        """510300 <= EMA20 或宽度 < 40% 时返回 False 并拦下新开仓，但已有持仓止损管理不受影响。"""
        import dashboard

        targets = [
            {"code": f"60000{i}", "name": f"标的{i}", "asset_type": "stock", "source_tag": "Hot"}
            for i in range(5)
        ]
        bull_daily = _make_daily_df(_build_trend_series(50, 10.0, 0.005), as_date_str=True, with_confirm=False)
        bear_daily = _make_daily_df(_build_trend_series(50, 10.0, -0.005), as_date_str=True, with_confirm=False)
        dummy_60m = _make_ltf_df([10.0] * 40, with_confirm=False)

        # 场景 A：510300 <= EMA20（即便池内宽度 100% 也必须拦截）
        def _fetch_bench_bear(code, asset_type):
            if code == "510300":
                return bear_daily.copy(), dummy_60m.copy()
            return bull_daily.copy(), dummy_60m.copy()

        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fetch_bench_bear),
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 12, 22, 16, 0, tzinfo=monitor.BJ_TZ)),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            ok_a, sel_a = monitor.evaluate_a_share_market_gate_and_rs(targets, self.cfg)
        self.assertFalse(ok_a)
        self.assertEqual(sel_a, [])

        # 场景 B：510300 > EMA20，但池内仅 1/5 (20% < 40%) 站上 EMA20 -> 拦截
        def _fetch_low_breadth(code, asset_type):
            if code in ("510300", "600000"):
                return bull_daily.copy(), dummy_60m.copy()
            return bear_daily.copy(), dummy_60m.copy()

        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=_fetch_low_breadth),
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 12, 22, 16, 0, tzinfo=monitor.BJ_TZ)),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            ok_b, sel_b = monitor.evaluate_a_share_market_gate_and_rs(targets, self.cfg)
        self.assertFalse(ok_b)
        self.assertEqual(sel_b, [])

        # 场景 C：main() 中门控拦截全部新开仓，但已有 A 股持仓仍照常执行止损管理
        pf = self._empty_portfolio(a_cash=250000.0)
        pf["a_share"]["positions"]["002281"] = {
            "market": "a_share",
            "symbol": "002281",
            "name": "光迅科技",
            "asset_type": "stock",
            "side": "long",
            "entry_tag": "买点A-顺势回踩",
            "entry_time": "2026-12-18T10:30:00+08:00",
            "entry_price": 50.0,
            "last_price": 50.0,
            "init_stop": 47.0,
            "trail_stop": 47.0,
            "init_risk": 3.0,
            "extreme_price": 50.0,
            "be_moved": False,
            "partial_tp_done": False,
            "step_lock_level": 0,
            "leverage": 1.0,
            "notional": 50000.0,
            "margin_used": 50000.0,
            "unrealized_pnl": 0.0,
            "last_checked_ts": 0,
        }
        managed_a = []

        def _spy_manage(portfolio, acc_key, sym, df_ltf, cfg, closed_set):
            managed_a.append((acc_key, sym))

        v5_a_cfg = copy.deepcopy(self.cfg)
        v5_a_cfg["strategy"]["a_share_strategy_mode"] = "intraday_60m"
        with (
            mock.patch.object(monitor, "load_config", return_value=v5_a_cfg),
            mock.patch.object(monitor, "init_or_load_portfolio", return_value=pf),
            mock.patch.object(monitor, "discover_okx_targets", return_value=([], [])),
            mock.patch.object(monitor, "get_macro_bull_flags", return_value=(False, False)),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=False),
            mock.patch.object(monitor, "is_a_share_trading_time", return_value=True),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "discover_a_share_targets", return_value=targets),
            mock.patch.object(monitor, "fetch_a_share_klines", return_value=(bear_daily.copy(), dummy_60m.copy())),
            mock.patch.object(monitor, "evaluate_a_share_market_gate_and_rs", return_value=(False, [])),
            mock.patch.object(monitor, "manage_open_position", side_effect=_spy_manage),
            mock.patch.object(monitor, "evaluate_entry_signal") as mock_eval_entry,
            mock.patch.object(dashboard, "refresh_dashboard"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.main()

        self.assertEqual(managed_a, [("a_share", "002281")])
        mock_eval_entry.assert_not_called()

    def test_a_share_gate_pass_filters_positive_excess_top30_descending(self) -> None:
        """门控通过时，严格筛选 20 日超额收益 > 0 且排名前 30% 的标的，并按超额收益降序返回。"""
        # 基准 510300: 稳定上涨，20 日涨幅约 (1.003^20 - 1) ≈ +6.17%
        bench_daily = _make_daily_df(_build_trend_series(50, 4.0, 0.003), as_date_str=True, with_confirm=False)
        dummy_60m = _make_ltf_df([10.0] * 40, with_confirm=False)

        # 10 只池内标的：6 只站上 EMA20 (宽度 60% >= 40%)
        # 超额收益排序：S01 (+0.008/d) > S02 (+0.006/d) > S03 (+0.005/d) > S04 (+0.004/d) > S05 (=bench) > S06..S10 (<bench)
        specs = [
            ("600001", 0.004),   # 正超额 Rank 4 (落出 Top 30%)
            ("600002", 0.008),   # 正超额 Rank 1
            ("600003", -0.002),  # 负超额
            ("600004", 0.006),   # 正超额 Rank 2
            ("600005", 0.003),   # 0 超额
            ("600006", 0.005),   # 正超额 Rank 3
            ("600007", 0.001),   # 站上 EMA20 但跑输基准
            ("600008", -0.003),
            ("600009", -0.004),
            ("600010", -0.005),
        ]
        targets = [{"code": c, "name": f"N{c}", "asset_type": "stock", "source_tag": "Hot"} for c, _ in specs]
        daily_map = {"510300": bench_daily}
        for code, rate in specs:
            daily_map[code] = _make_daily_df(_build_trend_series(50, 10.0, rate), as_date_str=True, with_confirm=False)

        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (daily_map[c].copy(), dummy_60m.copy())),
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 12, 22, 16, 0, tzinfo=monitor.BJ_TZ)),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            gate_ok, selected = monitor.evaluate_a_share_market_gate_and_rs(targets, self.cfg)

        self.assertTrue(gate_ok)
        self.assertEqual([item["code"] for item, _, _ in selected], ["600002", "600004", "600006"])

        # 边界验证：若 Top 30% 中只有 1 只真正跑赢基准（超额 > 0），其余为负超额 -> 只保留正超额那 1 只
        daily_map_few = {"510300": _make_daily_df(_build_trend_series(50, 4.0, 0.006), as_date_str=True, with_confirm=False)}
        for idx, (code, _) in enumerate(specs):
            # 6 只站上 EMA20，但仅 600002 (0.009) 跑赢基准 0.006
            rate = 0.009 if code == "600002" else (0.002 if idx < 6 else -0.002)
            daily_map_few[code] = _make_daily_df(_build_trend_series(50, 10.0, rate), as_date_str=True, with_confirm=False)

        with (
            mock.patch.object(monitor, "fetch_a_share_klines", side_effect=lambda c, t: (daily_map_few[c].copy(), dummy_60m.copy())),
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 12, 22, 16, 0, tzinfo=monitor.BJ_TZ)),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            gate_ok2, selected2 = monitor.evaluate_a_share_market_gate_and_rs(targets, self.cfg)

        self.assertTrue(gate_ok2)
        self.assertEqual([item["code"] for item, _, _ in selected2], ["600002"])

    # ==================== 3. 混合账本与周报兼容性 ====================
    def test_mixed_legacy_and_v5_rotation_portfolio_csv_and_weekly_report(self) -> None:
        """验证旧版短线单与新版 US-D4-MomRot 轮动单混合时的 portfolio.json / trades.csv 读写及周报统计不报错。"""
        mixed_pf = self._empty_portfolio(okx_cash=4500.0, a_cash=250000.0)
        mixed_pf["us_rot_last_rebalance_date"] = "2026-12-22"
        mixed_pf["a_share"]["positions"]["002281"] = {
            "market": "a_share",
            "symbol": "002281",
            "name": "光迅科技",
            "side": "long",
            "entry_tag": "买点A-顺势回踩",
            "entry_time": "2026-12-20T10:30:00+08:00",
            "entry_price": 45.0,
            "last_price": 46.5,
            "init_stop": 43.0,
            "trail_stop": 43.0,
            "margin_used": 50000.0,
            "notional": 50000.0,
            "unrealized_pnl": 1666.67,
        }
        mixed_pf["okx"]["positions"]["BTC-USDT-SWAP"] = {
            "market": "okx_crypto",
            "symbol": "BTC-USDT-SWAP",
            "name": "BTC",
            "side": "short",
            "entry_tag": "空点B-放量跌破",
            "entry_time": "2026-12-21T08:00:00+08:00",
            "entry_price": 95000.0,
            "last_price": 93500.0,
            "init_stop": 97500.0,
            "trail_stop": 97500.0,
            "leverage": 2.0,
            "margin_used": 1500.0,
            "notional": 3000.0,
            "unrealized_pnl": 47.37,
        }
        mixed_pf["okx"]["positions"]["NVDA-USDT-SWAP"] = {
            "market": "okx_us_stock",
            "symbol": "NVDA-USDT-SWAP",
            "name": "NVDA",
            "asset_type": "perp",
            "side": "long",
            "entry_tag": "US-D4双周动量轮动",
            "source_tag": "US-D4-MomRot",
            "entry_time": "2026-12-22T23:30:00+08:00",
            "entry_price": 140.0,
            "last_price": 145.0,
            "stop_price": 119.0,
            "trail_stop": 119.0,
            "init_risk": 21.0,
            "extreme_price": 145.0,
            "be_moved": False,
            "partial_tp_done": True,
            "step_lock_level": 0,
            "leverage": 1.0,
            "notional": 1500.0,
            "margin_used": 1500.0,
            "unrealized_pnl": 53.57,
            "entry_rr": "Score:14.2",
        }

        monitor.save_portfolio(mixed_pf)
        reloaded = monitor.init_or_load_portfolio(self.cfg)
        self.assertEqual(reloaded["us_rot_last_rebalance_date"], "2026-12-22")
        self.assertIn("NVDA-USDT-SWAP", reloaded["okx"]["positions"])
        self.assertIn("BTC-USDT-SWAP", reloaded["okx"]["positions"])
        self.assertIn("002281", reloaded["a_share"]["positions"])

        # 混合写入旧版短线平仓记录 + 新版 US-D4-MomRot 轮动平仓记录
        reloaded["pending_trades"] = [
            {
                "trade_id": "BTC-USDT-SWAP|2026-12-18 08:00|2026-12-19 16:00",
                "close_time": "2026-12-19 16:00",
                "market": "okx_crypto",
                "symbol": "BTC-USDT-SWAP",
                "name": "BTC",
                "side": "long",
                "entry_tag": "买点B-放量突破",
                "entry_time": "2026-12-18 08:00",
                "entry_price": 90000.0,
                "exit_price": 88000.0,
                "leverage": 2.0,
                "notional": 3000.0,
                "margin_used": 1500.0,
                "hold_hours": 32.0,
                "exit_category": "初始硬止损",
                "exit_reason": "初始硬止损(跌破88000)",
                "gross_pnl": -66.67,
                "fee": 3.0,
                "net_pnl": -69.67,
                "return_on_margin_pct": -4.64,
                "entry_rr": "2.1",
            },
            {
                "trade_id": "NVDA-USDT-SWAP|2026-12-08 23:30|2026-12-22 23:30|rot",
                "close_time": "2026-12-22 23:30",
                "market": "okx_us_stock",
                "symbol": "NVDA-USDT-SWAP",
                "name": "NVDA",
                "side": "long",
                "entry_tag": "US-D4双周动量轮动",
                "entry_time": "2026-12-08 23:30",
                "entry_price": 130.0,
                "exit_price": 143.0,
                "leverage": 1.0,
                "notional": 1500.0,
                "margin_used": 1500.0,
                "hold_hours": 336.0,
                "exit_category": "动量轮动换仓",
                "exit_reason": "双周动量排名跌出Top3",
                "gross_pnl": 150.0,
                "fee": 1.5,
                "net_pnl": 148.5,
                "return_on_margin_pct": 9.9,
                "entry_rr": "",
            },
            {
                "trade_id": "588000|2026-12-17 10:30|2026-12-21 14:30",
                "close_time": "2026-12-21 14:30",
                "market": "a_share",
                "symbol": "588000",
                "name": "科创50ETF",
                "side": "long",
                "entry_tag": "买点A-顺势回踩",
                "entry_time": "2026-12-17 10:30",
                "entry_price": 1.0,
                "exit_price": 1.05,
                "leverage": 1.0,
                "notional": 50000.0,
                "margin_used": 50000.0,
                "hold_hours": 100.0,
                "exit_category": "吊灯移动止盈",
                "exit_reason": "吊灯移动止盈(锁盈)",
                "gross_pnl": 2500.0,
                "fee": 25.0,
                "net_pnl": 2475.0,
                "return_on_margin_pct": 4.95,
                "entry_rr": "2.4",
            },
        ]
        monitor.flush_pending_trades(reloaded)
        self.assertEqual(reloaded["pending_trades"], [])
        df_saved = pd.read_csv(monitor.TRADES_CSV_PATH)
        self.assertEqual(len(df_saved), 3)

        # 生成周报不报错且正确包含新旧分类
        with (
            mock.patch.object(monitor, "now_bj", return_value=datetime(2026, 12, 23, 20, 30, tzinfo=monitor.BJ_TZ)),
            mock.patch.object(monitor, "send_wechat_push") as mock_push,
        ):
            monitor.generate_weekly_report(reloaded)

        mock_push.assert_called_once()
        report_text = monitor.WEEKLY_REPORT_PATH.read_text(encoding="utf-8")
        self.assertIn("okx_us_stock", report_text)
        self.assertIn("okx_crypto", report_text)
        self.assertIn("a_share", report_text)
        self.assertIn("US-D4双周动量轮动", report_text)
        self.assertIn("动量轮动换仓", report_text)
        self.assertIn("初始硬止损", report_text)

    def test_v5_config_schema_present(self) -> None:
        s = self.cfg["strategy"]
        self.assertEqual(s["us_stock_strategy_mode"], "daily_momentum_rotation")
        self.assertEqual(s["us_rot_top_k"], 3)
        self.assertEqual(s["us_rot_rebalance_trading_days"], 10)
        self.assertEqual(s["us_rot_leverage"], 1.0)
        self.assertEqual(s["crypto_ltf_bar"], "4H")
        self.assertTrue(s["enable_a_share_market_gate"])
        self.assertTrue(s["enable_a_share_rs_filter"])
        self.assertEqual(s["a_share_benchmark_code"], "510300")


if __name__ == "__main__":
    unittest.main()
