import copy
import json
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import monitor


def _make_htf_df(closes, step_ms: int = 86400_000):
    """按给定收盘序列构造严格已收盘的 OKX HTF K 线。"""
    base_ms = 1760000000000
    rows = []
    for i, c in enumerate(closes):
        op = closes[i - 1] if i > 0 else c
        hi = max(op, c) * 1.005
        lo = min(op, c) * 0.995
        rows.append(
            {
                "ts": base_ms + i * step_ms,
                "open": float(op),
                "high": float(hi),
                "low": float(lo),
                "close": float(c),
                "volume": 1000.0,
                "confirm": 1,
            }
        )
    return pd.DataFrame(rows)


def _make_ltf_signal_df(
    side: str = "long",
    breakout_jump_pct: float = 0.008,
    base_range_pct: float = 0.004,
    step_ms: int = 3600_000,
    resistance_pad_pct: float = 0.08,
    n_bars: int = 65,
    osc_pct: float = None,
):
    """
    构造可控的 LTF K 线序列（最后 1 根为 confirm=0 实时价，倒数第 2 根为已收盘放量突破信号棒）：
    - breakout_jump_pct 可精确调节 (sig_close - EMA10) / ATR 偏离倍数；
    - base_range_pct 可精确控制 ATR 幅度（用于验证 min_stop_pct 保底）；
    - 前置 K 线采用对称震荡幅度确保信号棒 RSI 稳落在有效区间（多单 55~72 / 空单 28~45）。
    """
    base_ms = 1770000000000
    rows = []
    px = 100.0
    osc = float(osc_pct) if osc_pct is not None else max(base_range_pct * 0.9, breakout_jump_pct * 0.45)
    for i in range(n_bars - 2):
        # 在前半段（20根突破窗口之外、60根S/R窗口之内）埋入远期极值以提供充足盈亏比空间
        if i == 10:
            op = px
            cl = px
            hi = px * (1.0 + resistance_pad_pct) if side == "long" else px * (1.0 + base_range_pct)
            lo = px * (1.0 - base_range_pct) if side == "long" else px * (1.0 - resistance_pad_pct)
        else:
            op = px
            # 交替涨跌保持均价围绕 100 震荡且 avg_gain / avg_loss 量级与信号棒匹配，使 RSI 落在 55~70 / 30~45
            step = osc if (i % 2 == 0) else -osc
            cl = 100.0 * (1.0 + step * 0.5)
            hi = max(op, cl) * (1.0 + base_range_pct * 0.35)
            lo = min(op, cl) * (1.0 - base_range_pct * 0.35)
        rows.append(
            {
                "ts": base_ms + i * step_ms,
                "open": float(op),
                "high": float(hi),
                "low": float(lo),
                "close": float(cl),
                "volume": 1000.0,
                "confirm": 1,
            }
        )
        px = cl

    # 倒数第 2 根：已收盘强放量突破/破位信号 K 线
    if side == "long":
        sig_op = px
        sig_cl = max(r["high"] for r in rows[-20:]) + 100.0 * breakout_jump_pct * 0.6
        sig_cl = max(sig_cl, 100.0 * (1.0 + breakout_jump_pct))
        sig_hi = sig_cl * 1.0005
        sig_lo = sig_op * 0.9995
    else:
        sig_op = px
        sig_cl = min(r["low"] for r in rows[-20:]) - 100.0 * breakout_jump_pct * 0.6
        sig_cl = min(sig_cl, 100.0 * (1.0 - breakout_jump_pct))
        sig_hi = sig_op * 1.0005
        sig_lo = sig_cl * 0.9995

    rows.append(
        {
            "ts": base_ms + (n_bars - 2) * step_ms,
            "open": float(sig_op),
            "high": float(sig_hi),
            "low": float(sig_lo),
            "close": float(sig_cl),
            "volume": 3200.0,
            "confirm": 1,
        }
    )
    rows.append(
        {
            "ts": base_ms + (n_bars - 1) * step_ms,
            "open": float(sig_cl),
            "high": float(sig_cl),
            "low": float(sig_cl),
            "close": float(sig_cl),
            "volume": 100.0,
            "confirm": 0,
        }
    )
    return pd.DataFrame(rows)


class TestV4OptFilters(unittest.TestCase):
    def setUp(self):
        self.cfg = monitor.load_config()

    # ==================== (a) 1D/2H 新鲜度校验 & limit>=100 & EMA60 ====================
    def test_okx_bar_max_age_and_1d_limit_freshness(self):
        self.assertEqual(monitor._okx_bar_max_age_ms("1H"), 3 * 3600 * 1000)
        self.assertEqual(monitor._okx_bar_max_age_ms("2H"), 6 * 3600 * 1000)
        self.assertEqual(monitor._okx_bar_max_age_ms("4H"), 12 * 3600 * 1000)
        self.assertEqual(monitor._okx_bar_max_age_ms("1D"), 48 * 3600 * 1000)
        self.assertEqual(monitor._okx_bar_max_age_ms("1Dutc"), 48 * 3600 * 1000)

        now_ms = int(time.time() * 1000)

        def _fake_raw(age_ms: int, step_ms: int, n: int = 100):
            # OKX 接口按时间倒序返回：[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
            return [
                [str(now_ms - age_ms - i * step_ms), "100", "101", "99", "100.5", "500", "0", "0", "1"]
                for i in range(n)
            ]

        captured_params = []

        def _mock_okx_get(_path, params=None):
            captured_params.append(dict(params or {}))
            bar = (params or {}).get("bar", "1H")
            if bar == "1Dutc":
                # 25 小时前的正常 1D K 线（在 48h 阈值内应放行）
                return _fake_raw(age_ms=25 * 3600 * 1000, step_ms=24 * 3600 * 1000, n=100)
            if bar == "1D":
                # 49 小时前的过期 1D K 线（超过 48h 应拦截）
                return _fake_raw(age_ms=49 * 3600 * 1000, step_ms=24 * 3600 * 1000, n=100)
            if bar == "2H":
                # 5 小时前的正常 2H K 线（在 6h 阈值内应放行）
                return _fake_raw(age_ms=5 * 3600 * 1000, step_ms=2 * 3600 * 1000, n=100)
            return _fake_raw(age_ms=1 * 3600 * 1000, step_ms=3600 * 1000, n=100)

        with mock.patch.object(monitor, "okx_get", side_effect=_mock_okx_get):
            # 传入较小的 limit=60 请求 1Dutc 时，应自动强制提升到至少 100 以保证 EMA60 预热
            df_1d = monitor.fetch_okx_candles("BTC-USDT-SWAP", bar="1Dutc", limit=60)
            self.assertIsNotNone(df_1d)
            self.assertEqual(len(df_1d), 100)
            self.assertEqual(captured_params[-1]["limit"], "100")

            # 超过 48h 的 1D K 线应被判定为过期跳过
            df_1d_stale = monitor.fetch_okx_candles("BTC-USDT-SWAP", bar="1D", limit=100)
            self.assertIsNone(df_1d_stale)

            # 5h 内的 2H K 线应正常放行
            df_2h = monitor.fetch_okx_candles("BTC-USDT-SWAP", bar="2H", limit=100)
            self.assertIsNotNone(df_2h)
            self.assertEqual(len(df_2h), 100)

        # 验证 compute_indicators 正确计算 EMA60（ema_slow）
        ind = monitor.compute_indicators(df_1d, self.cfg)
        self.assertIn("ema_slow", ind.columns)
        expected_ema60 = df_1d["close"].ewm(span=60, adjust=False).mean()
        np.testing.assert_allclose(ind["ema_slow"].values, expected_ema60.values, rtol=1e-10)

    # ==================== (b) 币圈 1D EMA10/20/60 顺排过滤 ====================
    def test_crypto_htf_ema_align_bull_bear_and_chop(self):
        # 1) 明确多头顺排：连续 100 天单边上涨 -> EMA10 > EMA20 > EMA60
        bull_closes = [100.0 * (1.006 ** i) for i in range(100)]
        df_htf_bull = _make_htf_df(bull_closes)
        df_ltf_long = _make_ltf_signal_df(side="long", breakout_jump_pct=0.012, base_range_pct=0.005)
        sig_bull = monitor.evaluate_entry_signal(
            df_ltf_long, df_htf_bull, allow_short=True, cfg=self.cfg,
            min_stop_pct=2.0, require_htf_ema_align=True,
        )
        self.assertIsNotNone(sig_bull)
        self.assertEqual(sig_bull["side"], "long")

        # 2) 明确空头顺排：连续 100 天单边下跌 -> EMA10 < EMA20 < EMA60
        bear_closes = [200.0 * (0.994 ** i) for i in range(100)]
        df_htf_bear = _make_htf_df(bear_closes)
        df_ltf_short = _make_ltf_signal_df(side="short", breakout_jump_pct=0.012, base_range_pct=0.005)
        sig_bear = monitor.evaluate_entry_signal(
            df_ltf_short, df_htf_bear, allow_short=True, cfg=self.cfg,
            min_stop_pct=2.0, require_htf_ema_align=True,
        )
        self.assertIsNotNone(sig_bear)
        self.assertEqual(sig_bear["side"], "short")

        # 3) 震荡/熊市弱反弹：前 85 天大跌后最近 15 天小幅反弹，收盘站上 EMA20 且 EMA20 微拐向上，但 EMA20 < EMA60
        chop_closes = [200.0 * (0.992 ** i) for i in range(85)]
        low_base = chop_closes[-1]
        for j in range(1, 16):
            chop_closes.append(low_base * (1.0 + 0.006 * j))
        df_htf_chop = _make_htf_df(chop_closes)
        h_ind = monitor.compute_indicators(df_htf_chop, self.cfg)
        # 确认该构造确实满足旧版 htf_bull（close > ema_mid 且 ema_mid 向上），但不满足 EMA10 > EMA20 > EMA60
        self.assertGreater(float(h_ind["close"].iloc[-1]), float(h_ind["ema_mid"].iloc[-1]))
        self.assertGreater(float(h_ind["ema_mid"].iloc[-1]), float(h_ind["ema_mid"].iloc[-2]))
        self.assertLess(float(h_ind["ema_mid"].iloc[-1]), float(h_ind["ema_slow"].iloc[-1]))

        sig_chop_no_align = monitor.evaluate_entry_signal(
            df_ltf_long, df_htf_chop, allow_short=True, cfg=self.cfg,
            min_stop_pct=2.0, require_htf_ema_align=False,
        )
        self.assertIsNotNone(sig_chop_no_align, "关闭顺排开关时应放行")

        sig_chop_aligned = monitor.evaluate_entry_signal(
            df_ltf_long, df_htf_chop, allow_short=True, cfg=self.cfg,
            min_stop_pct=2.0, require_htf_ema_align=True,
        )
        self.assertIsNone(sig_chop_aligned, "开启 1D EMA10/20/60 顺排过滤后应拦截震荡弱反弹")

    # ==================== (c) 币圈 2.0% 最小止损下限 ====================
    def test_crypto_min_stop_pct_2_percent_floor(self):
        bull_closes = [100.0 * (1.006 ** i) for i in range(100)]
        df_htf_bull = _make_htf_df(bull_closes)
        # 极低波动（base_range_pct=0.002 -> ATR ~0.4% -> 1.5*ATR ~0.6% < 2.0%）
        df_ltf_tight = _make_ltf_signal_df(
            side="long", breakout_jump_pct=0.006, base_range_pct=0.002, resistance_pad_pct=0.10
        )

        sig_no_floor = monitor.evaluate_entry_signal(
            df_ltf_tight, df_htf_bull, allow_short=False, cfg=self.cfg, min_stop_pct=0.0
        )
        self.assertIsNotNone(sig_no_floor)
        self.assertLess(sig_no_floor["stop_pct"], 1.5)

        sig_with_floor = monitor.evaluate_entry_signal(
            df_ltf_tight, df_htf_bull, allow_short=False, cfg=self.cfg, min_stop_pct=2.0
        )
        self.assertIsNotNone(sig_with_floor)
        self.assertAlmostEqual(sig_with_floor["stop_pct"], 2.0, places=4)

        # 空单对称验证 2.0% 下限
        bear_closes = [200.0 * (0.994 ** i) for i in range(100)]
        df_htf_bear = _make_htf_df(bear_closes)
        df_ltf_tight_s = _make_ltf_signal_df(
            side="short", breakout_jump_pct=0.006, base_range_pct=0.002, resistance_pad_pct=0.10
        )
        sig_short_floor = monitor.evaluate_entry_signal(
            df_ltf_tight_s, df_htf_bear, allow_short=True, cfg=self.cfg, min_stop_pct=2.0
        )
        self.assertIsNotNone(sig_short_floor)
        self.assertAlmostEqual(sig_short_floor["stop_pct"], 2.0, places=4)

    # ==================== (d) 美股 1.5 ATR 与 A 股 1.2 ATR 防追高拦截 ====================
    def test_anti_chasing_ema10_atr_dist_us_stock_and_a_share(self):
        bull_closes = [100.0 * (1.005 ** i) for i in range(100)]
        df_htf_bull = _make_htf_df(bull_closes)
        bear_closes = [200.0 * (0.995 ** i) for i in range(100)]
        df_htf_bear = _make_htf_df(bear_closes)

        # 构造一根显著拉升的追高突破 K 线，并实测其 (sig_close - ema_fast) / atr > 1.5
        df_ltf_chase = _make_ltf_signal_df(
            side="long", breakout_jump_pct=0.022, base_range_pct=0.004, resistance_pad_pct=0.12, osc_pct=0.008
        )
        ind_c = monitor.compute_indicators(df_ltf_chase, self.cfg)
        sig_bar = ind_c.iloc[-2]
        dist_long = (float(sig_bar["close"]) - float(sig_bar["ema_fast"])) / float(sig_bar["atr"])
        self.assertGreater(dist_long, 1.5, f"期望构造追高样本 > 1.5 ATR，实际为 {dist_long:.2f}")

        # 不设上限时信号有效；设为美股 1.5 ATR 与 A 股 1.2 ATR 时均被拦截
        self.assertIsNotNone(
            monitor.evaluate_entry_signal(df_ltf_chase, df_htf_bull, False, self.cfg, min_stop_pct=1.8, max_ema10_atr_dist=None)
        )
        self.assertIsNone(
            monitor.evaluate_entry_signal(df_ltf_chase, df_htf_bull, False, self.cfg, min_stop_pct=1.8, max_ema10_atr_dist=1.5)
        )
        self.assertIsNone(
            monitor.evaluate_entry_signal(df_ltf_chase, df_htf_bull, False, self.cfg, min_stop_pct=0.0, max_ema10_atr_dist=1.2)
        )

        # 构造温和突破（偏离落在 (1.2, 1.5) 之间）：美股 1.5 ATR 放行，A 股 1.2 ATR 拦截
        df_ltf_mid = _make_ltf_signal_df(
            side="long", breakout_jump_pct=0.018, base_range_pct=0.004, resistance_pad_pct=0.12, osc_pct=0.008
        )
        ind_m = monitor.compute_indicators(df_ltf_mid, self.cfg)
        sig_m = ind_m.iloc[-2]
        dist_mid = (float(sig_m["close"]) - float(sig_m["ema_fast"])) / float(sig_m["atr"])
        self.assertGreater(dist_mid, 1.2)
        self.assertLess(dist_mid, 1.5)
        self.assertIsNotNone(
            monitor.evaluate_entry_signal(df_ltf_mid, df_htf_bull, False, self.cfg, min_stop_pct=1.8, max_ema10_atr_dist=1.5)
        )
        self.assertIsNone(
            monitor.evaluate_entry_signal(df_ltf_mid, df_htf_bull, False, self.cfg, min_stop_pct=0.0, max_ema10_atr_dist=1.2)
        )

        # 对称验证空单防追空（美股 1.5 ATR）
        df_ltf_chase_s = _make_ltf_signal_df(
            side="short", breakout_jump_pct=0.022, base_range_pct=0.004, resistance_pad_pct=0.12, osc_pct=0.008
        )
        self.assertIsNotNone(
            monitor.evaluate_entry_signal(df_ltf_chase_s, df_htf_bear, True, self.cfg, min_stop_pct=1.8, max_ema10_atr_dist=None)
        )
        self.assertIsNone(
            monitor.evaluate_entry_signal(df_ltf_chase_s, df_htf_bear, True, self.cfg, min_stop_pct=1.8, max_ema10_atr_dist=1.5)
        )

    # ==================== (e) 配置项、大盘共振周期与现有账本向后兼容 ====================
    def test_v4_config_and_portfolio_backward_compatibility(self):
        s = self.cfg["strategy"]
        self.assertEqual(s["ema_slow"], 60)
        self.assertIn(s["crypto_ltf_bar"], ("2H", "4H"))
        self.assertEqual(s["crypto_htf_bar"], "1Dutc")
        self.assertEqual(s["min_stop_pct_okx_crypto"], 2.0)
        self.assertEqual(s["min_stop_pct_okx_us_stock"], 1.8)
        self.assertTrue(s["enable_crypto_htf_ema_align"])
        self.assertEqual(s["max_entry_ema10_atr_dist_okx_us_stock"], 1.5)
        self.assertEqual(s["max_entry_ema10_atr_dist_a_share"], 1.2)
        self.assertEqual(s["partial_tp_r_mult"], 1.2)
        self.assertIn(s["partial_tp_ratio"], (0.0, 0.5))

        # 验证现有 data/paper_portfolio.json 加载向后兼容
        pf_path = Path(monitor.PORTFOLIO_PATH)
        if pf_path.exists():
            raw_pf = json.loads(pf_path.read_text(encoding="utf-8"))
            norm_pf = monitor.normalize_portfolio(copy.deepcopy(raw_pf), self.cfg)
            self.assertEqual(set(norm_pf["a_share"]["positions"].keys()), set(raw_pf["a_share"]["positions"].keys()))
            self.assertEqual(set(norm_pf["okx"]["positions"].keys()), set(raw_pf["okx"]["positions"].keys()))

        # 验证 get_macro_bull_flags 对 SPY 用 4H、对 BTC 用 1Dutc(limit=100)
        calls = []

        def _fake_fetch(inst_id, bar="1H", limit=100):
            calls.append((inst_id, bar, limit))
            return _make_htf_df([100.0 * (1.005 ** i) for i in range(100)])

        with mock.patch.object(monitor, "fetch_okx_candles", side_effect=_fake_fetch):
            spy_b, btc_b = monitor.get_macro_bull_flags(self.cfg)
            self.assertTrue(spy_b)
            self.assertTrue(btc_b)
            self.assertIn(("SPY-USDT-SWAP", "4H", 60), calls)
            self.assertIn(("BTC-USDT-SWAP", "1Dutc", 100), calls)

    def test_main_uses_2h_for_crypto_and_1h_for_us_stock_positions(self):
        """验证在 v4 短线模式下 main() 对币圈持仓拉取 2H K 线、对美股持仓拉取 1H K 线。"""
        import dashboard

        v4_cfg = copy.deepcopy(self.cfg)
        v4_cfg["strategy"]["crypto_ltf_bar"] = "2H"
        v4_cfg["strategy"]["us_stock_strategy_mode"] = "intraday_breakout"

        fake_pf = {
            "created_at": "2026-12-20T00:00:00+08:00",
            "updated_at": "2026-12-25T00:00:00+08:00",
            "last_weekly_report_week": "2026-W52",
            "pending_trades": [],
            "signal_history": {},
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {
                "initial_capital": 7500.0,
                "cash": 5000.0,
                "realized_pnl": 0.0,
                "positions": {
                    "BTC-USDT-SWAP": {"market": "okx_crypto", "name": "BTC", "side": "long", "margin_used": 1000.0, "notional": 2000.0, "entry_price": 90000.0, "init_stop": 88000.0, "trail_stop": 88000.0, "init_risk": 2000.0, "entry_time": "2026-12-24T10:00:00+08:00", "be_moved": False},
                    "NVDA-USDT-SWAP": {"market": "okx_us_stock", "name": "NVDA", "side": "long", "margin_used": 1000.0, "notional": 2000.0, "entry_price": 130.0, "init_stop": 127.0, "trail_stop": 127.0, "init_risk": 3.0, "entry_time": "2026-12-24T23:00:00+08:00", "be_moved": False},
                },
            },
        }
        fetch_calls = []

        def _spy_fetch(inst_id, bar="1H", limit=100):
            fetch_calls.append((inst_id, bar, limit))
            return None  # 返回 None 避免触发真实管理写盘，仅验证请求周期与 limit

        with (
            mock.patch.object(monitor, "load_config", return_value=v4_cfg),
            mock.patch.object(monitor, "init_or_load_portfolio", return_value=fake_pf),
            mock.patch.object(monitor, "flush_pending_trades"),
            mock.patch.object(monitor, "save_portfolio"),
            mock.patch.object(dashboard, "refresh_dashboard"),
            mock.patch.object(monitor, "discover_okx_targets", return_value=([], [])),
            mock.patch.object(monitor, "get_macro_bull_flags", return_value=(False, False)),
            mock.patch.object(monitor, "fetch_okx_candles", side_effect=_spy_fetch),
            mock.patch.object(monitor, "is_us_stock_entry_time", return_value=False),
            mock.patch.object(monitor, "is_a_share_trading_time", return_value=False),
            mock.patch.object(monitor.time, "sleep", return_value=None),
        ):
            monitor.main()

        self.assertIn(("BTC-USDT-SWAP", "2H", 100), fetch_calls)
        self.assertIn(("NVDA-USDT-SWAP", "1H", 100), fetch_calls)


if __name__ == "__main__":
    unittest.main()
