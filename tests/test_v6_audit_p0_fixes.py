import copy
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

import monitor


def _make_daily_df(closes, start_ts_ms: int = 1750000000000, as_date_str: bool = False) -> pd.DataFrame:
    rows = []
    step_ms = 24 * 3600 * 1000
    base_date = pd.Timestamp("2026-06-01")
    for i, c in enumerate(closes):
        c = float(c)
        o = float(closes[i - 1]) if i > 0 else c
        ts_val = (base_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") if as_date_str else (start_ts_ms + i * step_ms)
        rows.append(
            {
                "ts": ts_val,
                "open": o,
                "high": max(o, c) * 1.005,
                "low": min(o, c) * 0.995,
                "close": c,
                "volume": 10000.0,
                "confirm": 1,
            }
        )
    return pd.DataFrame(rows)


def _make_1h_df(closes) -> pd.DataFrame:
    rows = []
    start_ts_ms = 1766000000000
    for i, c in enumerate(closes):
        c = float(c)
        rows.append(
            {
                "ts": start_ts_ms + i * 3600_000,
                "open": c,
                "high": c * 1.002,
                "low": c * 0.998,
                "close": c,
                "volume": 5000.0,
                "confirm": 1 if i < len(closes) - 1 else 0,
            }
        )
    return pd.DataFrame(rows)


def _build_trend_series(n: int, start: float, daily_ret: float, noise_amp: float = 0.001) -> list:
    vals = [float(start)]
    for i in range(1, n):
        jitter = noise_amp if (i % 2 == 0) else -noise_amp
        vals.append(vals[-1] * (1.0 + daily_ret + jitter))
    return vals


class TestV6AuditP0Fixes(unittest.TestCase):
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

    def _make_us_pos(self, symbol: str, ticker: str, entry_price: float = 100.0, margin: float = 1500.0) -> dict:
        return {
            "market": "okx_us_stock",
            "symbol": symbol,
            "name": ticker,
            "asset_type": "perp",
            "side": "long",
            "entry_tag": "US-D4双周动量轮动",
            "source_tag": "US-D4-MomRot",
            "entry_time": "2026-12-01T23:30:00+08:00",
            "entry_price": entry_price,
            "last_price": entry_price,
            "init_stop": entry_price * 0.85,
            "trail_stop": entry_price * 0.85,
            "init_risk": entry_price * 0.15,
            "extreme_price": entry_price,
            "adverse_price": entry_price,
            "be_moved": False,
            "partial_tp_done": True,
            "step_lock_level": 0,
            "leverage": 1.0,
            "notional": margin,
            "margin_used": margin,
            "unrealized_pnl": 0.0,
            "last_checked_ts": 0,
        }

    # ==================== 1. 杠杆 ETF / Pre-IPO 拦截 ====================
    def test_discover_okx_targets_excludes_non_crypto_prefixes(self) -> None:
        """SOXS、ANTHROPIC 等杠杆 ETF / Pre-IPO / 商品指数永续必须被挡出币圈池。"""
        tickers = [
            {"instId": "BTC-USDT-SWAP", "last": "95000", "open24h": "94000", "volCcy24h": "10000"},
            {"instId": "ETH-USDT-SWAP", "last": "3500", "open24h": "3400", "volCcy24h": "50000"},
            {"instId": "SOL-USDT-SWAP", "last": "200", "open24h": "180", "volCcy24h": "200000"},
            {"instId": "SOXS-USDT-SWAP", "last": "20", "open24h": "10", "volCcy24h": "5000000"},
            {"instId": "ANTHROPIC-USDT-SWAP", "last": "50", "open24h": "25", "volCcy24h": "5000000"},
            {"instId": "XAU-USDT-SWAP", "last": "2700", "open24h": "2500", "volCcy24h": "500000"},
            {"instId": "NVDA-USDT-SWAP", "last": "140", "open24h": "135", "volCcy24h": "100000"},
        ]
        with mock.patch.object(monitor, "okx_get", return_value=tickers):
            us_list, crypto_list = monitor.discover_okx_targets(self.cfg)

        us_ids = {inst for inst, _ in us_list}
        crypto_ids = {inst for inst, _ in crypto_list}
        self.assertIn("NVDA-USDT-SWAP", us_ids)
        self.assertIn("BTC-USDT-SWAP", crypto_ids)
        self.assertIn("ETH-USDT-SWAP", crypto_ids)
        self.assertIn("SOL-USDT-SWAP", crypto_ids)
        self.assertNotIn("SOXS-USDT-SWAP", crypto_ids)
        self.assertNotIn("ANTHROPIC-USDT-SWAP", crypto_ids)
        self.assertNotIn("XAU-USDT-SWAP", crypto_ids)

    # ==================== 2. 美股非调仓日 SPY 连续 2 日破 EMA60 提前清仓 ====================
    def test_us_rotation_non_rebalance_day_early_defense_on_2_day_spy_break(self) -> None:
        """非调仓日 SPY 连续 2 个收盘日跌破 EMA60 时立即清仓所有美股仓位，且仅 1 日跌破时不触发（v5 单槽位回归）。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["us_rot_staggered_enabled"] = False
        us_targets = [("SPY-USDT-SWAP", "Core"), ("NVDA-USDT-SWAP", "Core")]
        dt_ny = datetime(2026, 12, 22, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 12, 23, 0, 0, tzinfo=monitor.BJ_TZ)

        # 场景 A：仅最后 1 天跌破 EMA60，倒数第 2 天仍在 EMA60 上方 -> 不触发提前清仓
        pf_one_day = self._empty_portfolio(okx_cash=6000.0)
        pf_one_day["us_rot_last_rebalance_date"] = "2026-12-15"
        pf_one_day["okx"]["positions"]["NVDA-USDT-SWAP"] = self._make_us_pos("NVDA-USDT-SWAP", "NVDA", 100.0, 1500.0)
        spy_1day_break = _build_trend_series(78, 500.0, 0.002, 0.0005) + [590.0, 480.0]
        df_spy_1day = _make_daily_df(spy_1day_break)

        with (
            mock.patch.object(monitor, "fetch_okx_candles", return_value=_make_1h_df([102.0, 103.0])),
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", return_value=(df_spy_1day, 480.0)),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_1d,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf_one_day, us_targets, cfg, set())

        self.assertIn("NVDA-USDT-SWAP", pf_one_day["okx"]["positions"])
        mock_push_1d.assert_not_called()

        # 场景 B：连续 2 个收盘日跌破 EMA60 -> 立即清仓并落盘，不更新调仓日期，不重开新仓
        pf_two_days = self._empty_portfolio(okx_cash=6000.0)
        pf_two_days["us_rot_last_rebalance_date"] = "2026-12-15"
        pf_two_days["okx"]["positions"]["NVDA-USDT-SWAP"] = self._make_us_pos("NVDA-USDT-SWAP", "NVDA", 100.0, 1500.0)
        spy_2day_break = _build_trend_series(78, 500.0, 0.002, 0.0005) + [485.0, 480.0]
        df_spy_2day = _make_daily_df(spy_2day_break)
        closed = set()

        with (
            mock.patch.object(monitor, "fetch_okx_candles", return_value=_make_1h_df([95.0, 96.0])),
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", return_value=(df_spy_2day, 480.0)),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push") as mock_push_2d,
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf_two_days, us_targets, cfg, closed)

        self.assertNotIn("NVDA-USDT-SWAP", pf_two_days["okx"]["positions"])
        self.assertEqual(closed, {"NVDA-USDT-SWAP"})
        self.assertEqual(pf_two_days["us_rot_last_rebalance_date"], "2026-12-15")
        self.assertEqual(mock_push_2d.call_count, 1)
        self.assertTrue(monitor.PORTFOLIO_PATH.exists())

    # ==================== 3. 美股抓数超时不误杀 + 缺新鲜现价拒绝假平仓 ====================
    def test_us_rotation_fetch_failure_protects_holding_and_missing_fresh_px_blocks_stale_close(self) -> None:
        """
        - SPY 健康时，NVDA 日线抓数失败 -> 只读保护不误杀；
        - MSFT 日线正常但跌出 Top3，且 1H 盯市与补拉均失败 -> 禁止用陈旧 last_price 假平仓，且不更新 us_rot_last_rebalance_date。
        """
        pf = self._empty_portfolio(okx_cash=4500.0)
        pf["us_rot_last_rebalance_date"] = "2026-12-01"
        pf["okx"]["positions"] = {
            "NVDA-USDT-SWAP": self._make_us_pos("NVDA-USDT-SWAP", "NVDA", 100.0, 1500.0),
            "MSFT-USDT-SWAP": self._make_us_pos("MSFT-USDT-SWAP", "MSFT", 200.0, 1500.0),
        }
        us_targets = [
            ("SPY-USDT-SWAP", "Core"),
            ("NVDA-USDT-SWAP", "Core"),
            ("MSFT-USDT-SWAP", "Hot"),
            ("AVGO-USDT-SWAP", "Hot"),
        ]
        spy_bull = _make_daily_df(_build_trend_series(80, 500.0, 0.002, 0.001))
        avgo_bull = _make_daily_df(_build_trend_series(80, 100.0, 0.005, 0.001))
        msft_bear = _make_daily_df(_build_trend_series(80, 200.0, -0.003, 0.001))

        def _fake_us_daily(inst_id, ticker):
            if ticker == "SPY":
                return spy_bull, 590.0
            if ticker == "NVDA":
                return None, None  # 模拟超时/抓数失败
            if ticker == "MSFT":
                return msft_bear, 160.0  # 跌出目标，应尝试平仓
            if ticker == "AVGO":
                return avgo_bull, 150.0
            return None, None

        def _fake_okx_1h(inst_id, bar="1H", limit=5):
            if inst_id == "NVDA-USDT-SWAP":
                return _make_1h_df([105.0, 106.0])
            # MSFT 盯市和补拉都失败，返回 None
            return None

        dt_ny = datetime(2026, 12, 22, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 12, 23, 0, 0, tzinfo=monitor.BJ_TZ)
        closed = set()
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=_fake_us_daily),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_okx_1h),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, us_targets, self.cfg, closed)

        # NVDA 因抓数失败被只读保护保留；MSFT 因缺新鲜现价拒绝用 last_price 假平仓而保留
        self.assertIn("NVDA-USDT-SWAP", pf["okx"]["positions"])
        self.assertIn("MSFT-USDT-SWAP", pf["okx"]["positions"])
        self.assertEqual(closed, set())
        # 因为 MSFT 平仓未完成，不得推进 us_rot_last_rebalance_date
        self.assertEqual(pf["us_rot_last_rebalance_date"], "2026-12-01")

    # ==================== 4. 美股建仓受账户 60% 总保证金硬上限拦截 ====================
    def test_us_rotation_entry_respects_okx_account_60pct_total_margin_cap(self) -> None:
        """账户总权益 7500 USDT，已有币圈仓位占用 3000 USDT（40%），60% 硬上限（4500 USDT）下美股最多新开 1 笔（1500 USDT，v5 单槽位回归）。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["us_rot_staggered_enabled"] = False
        pf = self._empty_portfolio(okx_cash=4500.0)
        pf["okx"]["positions"]["BTC-USDT-SWAP"] = {
            "market": "okx_crypto",
            "symbol": "BTC-USDT-SWAP",
            "name": "BTC",
            "asset_type": "perp",
            "side": "long",
            "entry_tag": "买点B-放量突破",
            "entry_time": "2026-12-20T10:00:00+08:00",
            "entry_price": 90000.0,
            "last_price": 90000.0,
            "leverage": 2.0,
            "notional": 6000.0,
            "margin_used": 3000.0,
            "unrealized_pnl": 0.0,
        }
        us_targets = [
            ("SPY-USDT-SWAP", "Core"),
            ("NVDA-USDT-SWAP", "Core"),
            ("AVGO-USDT-SWAP", "Hot"),
            ("MSFT-USDT-SWAP", "Hot"),
        ]
        series_map = {
            "SPY": (_make_daily_df(_build_trend_series(80, 500.0, 0.002, 0.001)), 590.0),
            "NVDA": (_make_daily_df(_build_trend_series(80, 100.0, 0.005, 0.001)), 150.0),
            "AVGO": (_make_daily_df(_build_trend_series(80, 100.0, 0.004, 0.0015)), 140.0),
            "MSFT": (_make_daily_df(_build_trend_series(80, 100.0, 0.003, 0.002)), 130.0),
        }

        dt_ny = datetime(2026, 12, 22, 11, 0, tzinfo=monitor.NY_TZ)
        dt_bj = datetime(2026, 12, 23, 0, 0, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_us_daily_for_rotation", side_effect=lambda inst, t: series_map[t]),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=True),
            mock.patch.object(monitor, "now_ny", return_value=dt_ny),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_us_stock_daily_rotation(pf, us_targets, cfg, set())

        # 总权益 7500，60% 硬上限 = 4500；BTC 已占 3000，仅允许再开 1 笔 1500 USDT 的 Rank 1 (NVDA)
        us_positions = [sym for sym, p in pf["okx"]["positions"].items() if p["market"] == "okx_us_stock"]
        self.assertEqual(us_positions, ["NVDA-USDT-SWAP"])
        total_margin = sum(float(p["margin_used"]) for p in pf["okx"]["positions"].values())
        self.assertLessEqual(total_margin, 7500.0 * 0.60 + 1e-6)

    # ==================== 5. A 股抓数失败只读保护 ====================
    def test_a_share_dual_rotation_fetch_failure_protects_holding_when_bench_healthy(self) -> None:
        """大盘 510300 > EMA60 健康时，持仓核心 ETF/卫星个股抓数超时不得写入 pending_rot_exit 强卖。"""
        cfg = copy.deepcopy(self.cfg)
        cfg["a_share_rotation_pools"] = {
            "core_etfs": [
                {"code": "512480", "name": "半导体ETF", "asset_type": "etf", "sector": "半导体"},
                {"code": "515880", "name": "通信ETF", "asset_type": "etf", "sector": "光通信"},
            ],
            "sat_stocks": [
                {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信"},
                {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体"},
            ],
        }
        pf = self._empty_portfolio(a_cash=200000.0)
        pf["a_share"]["positions"] = {
            "512480": {
                "market": "a_share",
                "symbol": "512480",
                "name": "半导体ETF",
                "asset_type": "etf",
                "side": "long",
                "entry_tag": monitor.A_ROT_CORE_ENTRY,
                "source_tag": monitor.A_ROT_CORE_SOURCE,
                "entry_time": "2026-12-01T10:30:00+08:00",
                "entry_price": 1.0,
                "last_price": 1.05,
                "leverage": 1.0,
                "notional": 50000.0,
                "margin_used": 50000.0,
                "unrealized_pnl": 2500.0,
            },
            "300308": {
                "market": "a_share",
                "symbol": "300308",
                "name": "中际旭创",
                "asset_type": "stock",
                "side": "long",
                "entry_tag": monitor.A_ROT_SAT_ENTRY,
                "source_tag": monitor.A_ROT_SAT_SOURCE,
                "entry_time": "2026-12-01T10:30:00+08:00",
                "entry_price": 100.0,
                "last_price": 110.0,
                "leverage": 1.0,
                "notional": 50000.0,
                "margin_used": 50000.0,
                "unrealized_pnl": 5000.0,
            },
        }
        bull_df = _make_daily_df(_build_trend_series(80, 10.0, 0.004, 0.001), as_date_str=True)

        def _fake_a_daily(code, asset_type):
            if code in ("512480", "300308"):
                return None, None  # 模拟单股/ETF超时抓数失败
            return bull_df, 13.5

        dt_bj = datetime(2026, 12, 22, 10, 30, tzinfo=monitor.BJ_TZ)
        with (
            mock.patch.object(monitor, "_fetch_a_share_daily_for_rotation", side_effect=_fake_a_daily),
            mock.patch.object(monitor, "is_a_share_entry_time", return_value=True),
            mock.patch.object(monitor, "now_bj", return_value=dt_bj),
            mock.patch.object(monitor, "send_wechat_push"),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.run_a_share_dual_daily_rotation(pf, cfg, set())

        self.assertIn("512480", pf["a_share"]["positions"])
        self.assertIn("300308", pf["a_share"]["positions"])
        self.assertNotIn("pending_rot_exit", pf["a_share"]["positions"]["512480"])
        self.assertNotIn("pending_rot_exit", pf["a_share"]["positions"]["300308"])


if __name__ == "__main__":
    unittest.main()
