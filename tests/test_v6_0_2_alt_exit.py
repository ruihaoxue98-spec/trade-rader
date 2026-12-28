import copy
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

import monitor


STEP_4H_MS = 4 * 3600_000


def _make_4h_df(bars, start_dt=None) -> pd.DataFrame:
    """构造带 confirm 列的 OKX 4H K 线 DataFrame。

    bars 中每个元素为 dict，可包含 open/high/low/close/volume/confirm，
    未提供字段将按 close 和默认波动填充。
    """
    if start_dt is None:
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
    start_ms = int(start_dt.timestamp() * 1000)
    rows = []
    for i, item in enumerate(bars):
        c = float(item["close"])
        o = float(item.get("open", c))
        spread = float(item.get("spread", c * 0.002))
        h = float(item.get("high", max(o, c) + spread * 0.5))
        l = float(item.get("low", min(o, c) - spread * 0.5))
        v = float(item.get("volume", 1000.0))
        confirm = int(item.get("confirm", 0 if i == len(bars) - 1 else 1))
        rows.append(
            {
                "ts": start_ms + i * STEP_4H_MS,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "confirm": confirm,
            }
        )
    return pd.DataFrame(rows)


class TestV602AltExitAndStopTs(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = monitor.load_config()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.pf_patch = mock.patch.object(monitor, "PORTFOLIO_PATH", self.tmp_path / "paper_portfolio.json")
        self.csv_patch = mock.patch.object(monitor, "TRADES_CSV_PATH", self.tmp_path / "trades_history.csv")
        self.push_patch = mock.patch.object(monitor, "send_wechat_push")
        self.pf_patch.start()
        self.csv_patch.start()
        self.mock_push = self.push_patch.start()

    def tearDown(self) -> None:
        self.pf_patch.stop()
        self.csv_patch.stop()
        self.push_patch.stop()
        self.tmpdir.cleanup()

    def _make_crypto_portfolio(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        init_stop: float,
        entry_dt: datetime,
        last_checked_ts: int,
        stop_updated_ts=None,
        notional: float = 3000.0,
        margin: float = 1000.0,
    ) -> dict:
        pos = {
            "market": "okx_crypto",
            "name": symbol.split("-")[0],
            "asset_type": "perp",
            "side": side,
            "entry_tag": "买点A-顺势回踩" if side == "long" else "空点B-放量破位",
            "entry_time": entry_dt.isoformat(),
            "last_checked_ts": last_checked_ts,
            "entry_price": entry_price,
            "last_price": entry_price,
            "extreme_price": entry_price,
            "adverse_price": entry_price,
            "init_stop": init_stop,
            "trail_stop": init_stop,
            "init_risk": abs(entry_price - init_stop),
            "be_moved": False,
            "partial_tp_done": False,
            "step_lock_level": 0,
            "notional": notional,
            "margin_used": margin,
            "leverage": 3.0,
            "unrealized_pnl": 0.0,
            "entry_rr": 2.0,
        }
        if stop_updated_ts is not None:
            pos["stop_updated_ts"] = stop_updated_ts
        return {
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
                "positions": {symbol: pos},
            },
        }

    def test_config_contains_v6_0_2_altcoin_peak_dd_keys(self) -> None:
        s = self.cfg["strategy"]
        self.assertEqual(s["crypto_alt_peak_dd_trigger_pct"], 15.0)
        self.assertEqual(s["crypto_alt_peak_dd_lock_pct"], 10.0)
        self.assertEqual(s["crypto_alt_peak_dd_exclude_symbols"], ["BTC-USDT-SWAP", "ETH-USDT-SWAP"])

    # ==================== 1. 复现 HOME 场景：同根 4H 不得回溯误平仓 ====================
    def test_home_same_bar_raise_stop_does_not_backtrack_on_bar_close(self) -> None:
        """
        复现 HOME 误杀根因：
        4H K 线先探底 0.009331，盘中冲高 0.011797 把止损抬至 0.009576 并记录 stop_updated_ts；
        随后该根 4H 收盘、现价仍在 0.011748 时，断言不触发 intrabar_hit 误平仓。
        """
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        # 35 根已收盘 4H K 线（index 0..34），第 36 根（index 35）为正在运行的 4H K 线
        bar34_ts = start_ms + 34 * STEP_4H_MS
        bar35_ts = start_ms + 35 * STEP_4H_MS

        # 入场 0.009000，init_stop = 0.008712（init_risk = 0.000288）
        # 3R 阶梯锁盈 = 0.009000 + 2.0 * 0.000288 = 0.009576；设较宽 ATR 令吊灯低于 0.009576
        # 关闭山寨回撤锁以精确还原 HOME 止损抬至 0.009576 的场景
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["crypto_alt_peak_dd_trigger_pct"] = 999.0

        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)  # 位于 Bar 33 内，早于 Bar 34/35
        pf = self._make_crypto_portfolio(
            symbol="HOME-USDT-SWAP",
            side="long",
            entry_price=0.009000,
            init_stop=0.008712,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
        )
        closed = set()

        # 阶段 A：Bar 35 盘中先探底 0.009331，随后冲高至 0.011797（尚未收盘 confirm=0）
        base_bars = [{"close": 0.0095, "open": 0.0095, "spread": 0.0011, "confirm": 1} for _ in range(35)]
        bars_mid_35 = base_bars + [
            {
                "open": 0.0095,
                "low": 0.009331,
                "high": 0.011797,
                "close": 0.011797,
                "confirm": 0,
            }
        ]
        df_mid_35 = _make_4h_df(bars_mid_35, start_dt=start_dt)
        now_mid_35 = start_dt + timedelta(hours=35 * 4 + 2)

        with mock.patch.object(monitor, "now_bj", return_value=now_mid_35):
            monitor.manage_open_position(pf, "okx", "HOME-USDT-SWAP", df_mid_35, cfg, closed)

        self.assertIn("HOME-USDT-SWAP", pf["okx"]["positions"])
        pos = pf["okx"]["positions"]["HOME-USDT-SWAP"]
        self.assertTrue(pos["be_moved"])
        self.assertAlmostEqual(pos["trail_stop"], 0.009576, places=6)
        self.assertEqual(pos["stop_updated_ts"], bar35_ts)

        # 阶段 B：Bar 35 正式收盘（confirm=1，low 仍是早前探底的 0.009331 < 0.009576），
        # Bar 36 开盘且现价稳定在 0.011748 -> 绝不回溯误平仓
        bars_after_35 = base_bars + [
            {
                "open": 0.0095,
                "low": 0.009331,
                "high": 0.011797,
                "close": 0.011748,
                "confirm": 1,
            },
            {
                "open": 0.011748,
                "low": 0.011700,
                "high": 0.011760,
                "close": 0.011748,
                "confirm": 0,
            },
        ]
        df_after_35 = _make_4h_df(bars_after_35, start_dt=start_dt)
        now_after_35 = start_dt + timedelta(hours=36 * 4 + 0.1)

        with mock.patch.object(monitor, "now_bj", return_value=now_after_35):
            monitor.manage_open_position(pf, "okx", "HOME-USDT-SWAP", df_after_35, cfg, closed)

        self.assertIn("HOME-USDT-SWAP", pf["okx"]["positions"])
        self.assertNotIn("HOME-USDT-SWAP", closed)
        self.assertEqual(pf["okx"]["positions"]["HOME-USDT-SWAP"]["last_checked_ts"], bar35_ts)

    def test_home_with_default_alt_peak_dd_lock_also_blocks_same_bar_backtrack(self) -> None:
        """默认 v6.0.2 配置下山寨峰值回撤锁将止损进一步抬高时，同样记录 stop_updated_ts 且不回溯同根 K 线。"""
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        bar35_ts = start_ms + 35 * STEP_4H_MS

        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)
        pf = self._make_crypto_portfolio(
            symbol="HOME-USDT-SWAP",
            side="long",
            entry_price=0.009000,
            init_stop=0.008712,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
        )
        closed = set()
        base_bars = [{"close": 0.0095, "open": 0.0095, "spread": 0.0011, "confirm": 1} for _ in range(35)]

        df_mid_35 = _make_4h_df(
            base_bars + [{"open": 0.0095, "low": 0.009331, "high": 0.011797, "close": 0.011797, "confirm": 0}],
            start_dt=start_dt,
        )
        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=35 * 4 + 2)):
            monitor.manage_open_position(pf, "okx", "HOME-USDT-SWAP", df_mid_35, self.cfg, closed)

        pos = pf["okx"]["positions"]["HOME-USDT-SWAP"]
        self.assertAlmostEqual(pos["trail_stop"], 0.011797 * 0.90, places=6)
        self.assertEqual(pos["stop_updated_ts"], bar35_ts)

        df_after_35 = _make_4h_df(
            base_bars
            + [
                {"open": 0.0095, "low": 0.009331, "high": 0.011797, "close": 0.011748, "confirm": 1},
                {"open": 0.011748, "low": 0.011700, "high": 0.011760, "close": 0.011748, "confirm": 0},
            ],
            start_dt=start_dt,
        )
        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=36 * 4 + 0.1)):
            monitor.manage_open_position(pf, "okx", "HOME-USDT-SWAP", df_after_35, self.cfg, closed)

        self.assertIn("HOME-USDT-SWAP", pf["okx"]["positions"])
        self.assertNotIn("HOME-USDT-SWAP", closed)

    # ==================== 2. 真实破位场景：下一根全新 4H K 线跌破止损正常触发 ====================
    def test_next_new_4h_bar_breakdown_triggers_intrabar_hit_trailing_tp(self) -> None:
        """
        下一根全新开盘的 4H K 线（bar_open_ts > stop_updated_ts）最低价跌破 0.009576，
        即便收盘反弹，也必须正常触发 intrabar_hit 吊灯移动止盈并按 0.009576 结算。
        """
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar35_ts = start_ms + 35 * STEP_4H_MS

        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["crypto_alt_peak_dd_trigger_pct"] = 999.0

        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)
        pf = self._make_crypto_portfolio(
            symbol="HOME-USDT-SWAP",
            side="long",
            entry_price=0.009000,
            init_stop=0.008712,
            entry_dt=entry_dt,
            last_checked_ts=bar35_ts,
            stop_updated_ts=bar35_ts,
        )
        pos = pf["okx"]["positions"]["HOME-USDT-SWAP"]
        pos["be_moved"] = True
        pos["step_lock_level"] = 3
        pos["extreme_price"] = 0.011797
        pos["trail_stop"] = 0.009576

        base_bars = [{"close": 0.0095, "open": 0.0095, "spread": 0.0011, "confirm": 1} for _ in range(35)]
        # Bar 35（旧 K 线）、Bar 36（全新开盘 K 线，盘中跌破 0.009576 触及 0.009500 后反弹至 0.0102）、Bar 37（实时）
        bars = base_bars + [
            {"open": 0.0095, "low": 0.009331, "high": 0.011797, "close": 0.011748, "confirm": 1},
            {"open": 0.011748, "low": 0.009500, "high": 0.011748, "close": 0.010200, "confirm": 1},
            {"open": 0.010200, "low": 0.010150, "high": 0.010300, "close": 0.010200, "confirm": 0},
        ]
        df = _make_4h_df(bars, start_dt=start_dt)
        closed = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=37 * 4 + 0.1)):
            monitor.manage_open_position(pf, "okx", "HOME-USDT-SWAP", df, cfg, closed)

        self.assertNotIn("HOME-USDT-SWAP", pf["okx"]["positions"])
        self.assertIn("HOME-USDT-SWAP", closed)
        csv_text = (self.tmp_path / "trades_history.csv").read_text(encoding="utf-8-sig")
        self.assertIn("吊灯移动止盈", csv_text)
        self.assertIn("0.009576", csv_text)

    def test_same_bar_realtime_price_drop_still_triggers_stop(self) -> None:
        """同根 K 线抬高止损后，若现价本身直接跌破新止损，仍须实时触发平仓，不漏掉真破位。"""
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        bar35_ts = start_ms + 35 * STEP_4H_MS

        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"]["crypto_alt_peak_dd_trigger_pct"] = 999.0

        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)
        pf = self._make_crypto_portfolio(
            symbol="HOME-USDT-SWAP",
            side="long",
            entry_price=0.009000,
            init_stop=0.008712,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
            stop_updated_ts=bar35_ts,
        )
        pos = pf["okx"]["positions"]["HOME-USDT-SWAP"]
        pos["be_moved"] = True
        pos["extreme_price"] = 0.011797
        pos["trail_stop"] = 0.009576

        base_bars = [{"close": 0.0095, "open": 0.0095, "spread": 0.0011, "confirm": 1} for _ in range(35)]
        # 仍在 Bar 35（confirm=0），现价实打实跌到 0.009500 <= 0.009576
        df = _make_4h_df(
            base_bars + [{"open": 0.0095, "low": 0.009331, "high": 0.011797, "close": 0.009500, "confirm": 0}],
            start_dt=start_dt,
        )
        closed = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=35 * 4 + 3)):
            monitor.manage_open_position(pf, "okx", "HOME-USDT-SWAP", df, cfg, closed)

        self.assertNotIn("HOME-USDT-SWAP", pf["okx"]["positions"])
        self.assertIn("HOME-USDT-SWAP", closed)

    # ==================== 3. 山寨币做多：+20% 且宽 ATR 触发 10% 峰值回撤锁 ====================
    def test_altcoin_long_peak_drawdown_lock_with_wide_atr(self) -> None:
        """SOL-USDT-SWAP 做多浮盈达 +20%（>=15%）且 ATR 极宽时，trail_stop >= extreme_price * 0.90。"""
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        bar35_ts = start_ms + 35 * STEP_4H_MS

        # 入场 100，init_stop = 85（init_risk = 15），宽 ATR = 15 -> 3.0*ATR = 45
        # 涨至 120（+20%，仅 1.33R < 2R）：BE 止损仅 103.75，吊灯 120-45=75，但山寨峰值回撤锁必须抬到 >= 108.0
        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)
        pf = self._make_crypto_portfolio(
            symbol="SOL-USDT-SWAP",
            side="long",
            entry_price=100.0,
            init_stop=85.0,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
        )
        base_bars = [{"close": 100.0, "open": 100.0, "spread": 15.0, "confirm": 1} for _ in range(35)]
        df = _make_4h_df(base_bars + [{"close": 120.0, "open": 100.0, "spread": 15.0, "confirm": 0}], start_dt=start_dt)
        closed = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=35 * 4 + 2)):
            monitor.manage_open_position(pf, "okx", "SOL-USDT-SWAP", df, self.cfg, closed)

        self.assertIn("SOL-USDT-SWAP", pf["okx"]["positions"])
        pos = pf["okx"]["positions"]["SOL-USDT-SWAP"]
        self.assertTrue(pos["be_moved"])
        self.assertAlmostEqual(pos["extreme_price"], 120.0, places=6)
        self.assertGreaterEqual(pos["trail_stop"], pos["extreme_price"] * 0.90)
        self.assertAlmostEqual(pos["trail_stop"], 108.0, places=6)
        self.assertEqual(pos["stop_updated_ts"], bar35_ts)

    # ==================== 4. 山寨币做空：+20% 且宽 ATR 触发 10% 峰值回撤锁 ====================
    def test_altcoin_short_peak_drawdown_lock_with_wide_atr(self) -> None:
        """SOL-USDT-SWAP 做空浮盈达 +20%（>=15%）且 ATR 极宽时，trail_stop <= extreme_price * 1.10。"""
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        bar35_ts = start_ms + 35 * STEP_4H_MS

        # 入场 100，init_stop = 115（init_risk = 15），宽 ATR = 15 -> 3.0*ATR = 45
        # 跌至 80（+20%，1.33R < 2R）：BE 止损 96.25，吊灯 80+45=125，但山寨峰值回撤锁必须压低到 <= 88.0
        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)
        pf = self._make_crypto_portfolio(
            symbol="SOL-USDT-SWAP",
            side="short",
            entry_price=100.0,
            init_stop=115.0,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
        )
        base_bars = [{"close": 100.0, "open": 100.0, "spread": 15.0, "confirm": 1} for _ in range(35)]
        df = _make_4h_df(base_bars + [{"close": 80.0, "open": 100.0, "spread": 15.0, "confirm": 0}], start_dt=start_dt)
        closed = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=35 * 4 + 2)):
            monitor.manage_open_position(pf, "okx", "SOL-USDT-SWAP", df, self.cfg, closed)

        self.assertIn("SOL-USDT-SWAP", pf["okx"]["positions"])
        pos = pf["okx"]["positions"]["SOL-USDT-SWAP"]
        self.assertTrue(pos["be_moved"])
        self.assertAlmostEqual(pos["extreme_price"], 80.0, places=6)
        self.assertLessEqual(pos["trail_stop"], pos["extreme_price"] * 1.10)
        self.assertAlmostEqual(pos["trail_stop"], 88.0, places=6)
        self.assertEqual(pos["stop_updated_ts"], bar35_ts)

    # ==================== 5. 排除列表验证：BTC / ETH 不受 10% 峰值回撤上限约束 ====================
    def test_btc_and_eth_excluded_from_altcoin_peak_drawdown_lock(self) -> None:
        """BTC-USDT-SWAP 与 ETH-USDT-SWAP 浮盈 +20% 时，不受 10% 峰值回撤上限约束，仅按原 R 倍数与 ATR 吊灯运行。"""
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)
        base_bars = [{"close": 100.0, "open": 100.0, "spread": 15.0, "confirm": 1} for _ in range(35)]
        now_dt = start_dt + timedelta(hours=35 * 4 + 2)

        for symbol in ("BTC-USDT-SWAP", "ETH-USDT-SWAP"):
            # 做多 +20%：原逻辑仅抬至 BE（100 + 0.25 * 15 = 103.75），不会抬至 120 * 0.90 = 108.0
            pf_long = self._make_crypto_portfolio(
                symbol=symbol,
                side="long",
                entry_price=100.0,
                init_stop=85.0,
                entry_dt=entry_dt,
                last_checked_ts=bar34_ts,
            )
            df_long = _make_4h_df(base_bars + [{"close": 120.0, "open": 100.0, "spread": 15.0, "confirm": 0}], start_dt=start_dt)
            with mock.patch.object(monitor, "now_bj", return_value=now_dt):
                monitor.manage_open_position(pf_long, "okx", symbol, df_long, self.cfg, set())

            pos_long = pf_long["okx"]["positions"][symbol]
            self.assertAlmostEqual(pos_long["trail_stop"], 103.75, places=6)
            self.assertLess(pos_long["trail_stop"], pos_long["extreme_price"] * 0.90)

            # 做空 +20%：原逻辑仅压至 BE（100 - 0.25 * 15 = 96.25），不会压至 80 * 1.10 = 88.0
            pf_short = self._make_crypto_portfolio(
                symbol=symbol,
                side="short",
                entry_price=100.0,
                init_stop=115.0,
                entry_dt=entry_dt,
                last_checked_ts=bar34_ts,
            )
            df_short = _make_4h_df(base_bars + [{"close": 80.0, "open": 100.0, "spread": 15.0, "confirm": 0}], start_dt=start_dt)
            with mock.patch.object(monitor, "now_bj", return_value=now_dt):
                monitor.manage_open_position(pf_short, "okx", symbol, df_short, self.cfg, set())

            pos_short = pf_short["okx"]["positions"][symbol]
            self.assertAlmostEqual(pos_short["trail_stop"], 96.25, places=6)
            self.assertGreater(pos_short["trail_stop"], pos_short["extreme_price"] * 1.10)


if __name__ == "__main__":
    unittest.main()
