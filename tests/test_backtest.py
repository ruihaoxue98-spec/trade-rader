import copy
import unittest
from datetime import datetime, timedelta
from typing import Dict, Any

import numpy as np
import pandas as pd

import backtest
import monitor


def _make_synthetic_okx_pair(n_1h: int = 240, base_price: float = 100.0, start_ms: int = 1751328000000):
    """生成一段带明显趋势与放量回踩/突破的合成 OKX 1H + 4H 数据（纯离线测试用）。"""
    rows_1h = []
    price = base_price
    for i in range(n_1h):
        ts = start_ms + i * 3600_000
        # 前 80 根温和上涨建多头，80~140 根造回调与突破，140~240 根震荡走高/回落
        if i < 80:
            drift = 0.0025
            vol = 1000.0
        elif 80 <= i < 86:
            drift = -0.0055
            vol = 900.0
        elif i == 86:
            # 强放量阳线回踩/突破信号 K 线
            drift = 0.018
            vol = 3500.0
        elif 87 <= i < 120:
            drift = 0.0035
            vol = 1200.0
        elif i == 120:
            drift = -0.045
            vol = 2800.0
        else:
            drift = 0.001 * math.sin(i / 6.0)
            vol = 1100.0

        op = price
        cl = max(1.0, op * (1.0 + drift))
        hi = max(op, cl) * 1.003
        lo = min(op, cl) * 0.997
        rows_1h.append(
            {
                "ts": ts,
                "open": round(op, 4),
                "high": round(hi, 4),
                "low": round(lo, 4),
                "close": round(cl, 4),
                "volume": vol,
                "confirm": 1,
            }
        )
        price = cl

    df_1h = pd.DataFrame(rows_1h)
    # 按 4 根 1H 聚合出严格一致的 4H K 线
    rows_4h = []
    for j in range(0, len(df_1h) - 3, 4):
        grp = df_1h.iloc[j : j + 4]
        rows_4h.append(
            {
                "ts": int(grp["ts"].iloc[0]),
                "open": float(grp["open"].iloc[0]),
                "high": float(grp["high"].max()),
                "low": float(grp["low"].min()),
                "close": float(grp["close"].iloc[-1]),
                "volume": float(grp["volume"].sum()),
                "confirm": 1,
            }
        )
    df_4h = pd.DataFrame(rows_4h)
    return df_1h, df_4h


import math


class TestBacktestIntegrity(unittest.TestCase):
    def setUp(self):
        self.cfg = monitor.load_config()

    def test_zero_lookahead_future_mutation(self):
        """篡改 t_split 之后所有未来 K 线（以及 t_split+1 的 high/low/close/volume）不得影响 t_split 及之前的任何信号与权益。"""
        df_1h, df_4h = _make_synthetic_okx_pair(n_1h=240)
        bench_daily = backtest.okx_4h_to_daily(df_4h)

        # 原版回测
        res_orig = backtest.run_market_backtest(
            market="okx_crypto",
            symbol_data={"BTC-USDT-SWAP": {"name": "BTC", "asset_type": "perp", "role": "测试", "df_ltf": df_1h, "df_htf": df_4h}},
            cfg=self.cfg,
            benchmark_daily=bench_daily,
            macro_4h_map={"BTC": df_4h},
            slippage_bps=5.0,
        )

        # 截断点设在第 110 根（位于 86 根信号之后、120 根暴跌之前）
        split_idx = 110
        split_close_ms = int(df_1h["ts"].iloc[split_idx]) + 3600_000

        df_1h_mut = df_1h.copy()
        # 仅保留 split_idx+1 的 open 不变，剧烈篡改其 high/low/close/volume 及之后全部 K 线
        df_1h_mut.loc[split_idx + 1, "high"] *= 1.8
        df_1h_mut.loc[split_idx + 1, "low"] *= 0.4
        df_1h_mut.loc[split_idx + 1, "close"] *= 0.5
        df_1h_mut.loc[split_idx + 1, "volume"] *= 20.0
        for j in range(split_idx + 2, len(df_1h_mut)):
            df_1h_mut.loc[j, ["open", "high", "low", "close"]] *= 0.3

        # 同样篡改所有在 split_close_ms 之后才收盘的 4H K 线
        df_4h_mut = df_4h.copy()
        for j in range(len(df_4h_mut)):
            if int(df_4h_mut.loc[j, "ts"]) + 4 * 3600_000 > split_close_ms:
                df_4h_mut.loc[j, ["open", "high", "low", "close"]] *= 0.3

        res_mut = backtest.run_market_backtest(
            market="okx_crypto",
            symbol_data={"BTC-USDT-SWAP": {"name": "BTC", "asset_type": "perp", "role": "测试", "df_ltf": df_1h_mut, "df_htf": df_4h_mut}},
            cfg=self.cfg,
            benchmark_daily=backtest.okx_4h_to_daily(df_4h_mut),
            macro_4h_map={"BTC": df_4h_mut},
            slippage_bps=5.0,
        )

        eq_orig_pre = [(x["ts_ms"], x["equity"]) for x in res_orig.equity_curve if x["ts_ms"] <= split_close_ms]
        eq_mut_pre = [(x["ts_ms"], x["equity"]) for x in res_mut.equity_curve if x["ts_ms"] <= split_close_ms]
        self.assertEqual(eq_orig_pre, eq_mut_pre, "未来 K 线篡改影响了历史权益曲线，疑似存在未来函数！")

        tr_orig_pre = [
            (t["entry_time"], t["entry_price"], t["entry_tag"], t["ema10_atr_dist"])
            for t in res_orig.trades
            if int(t["exit_close_ms"]) <= split_close_ms
        ]
        tr_mut_pre = [
            (t["entry_time"], t["entry_price"], t["entry_tag"], t["ema10_atr_dist"])
            for t in res_mut.trades
            if int(t["exit_close_ms"]) <= split_close_ms
        ]
        self.assertEqual(tr_orig_pre, tr_mut_pre, "未来 K 线篡改影响了历史成交记录！")

    def test_a_share_t1_strict_enforcement(self):
        """A 股普通个股买入当日暴跌跌破止损位，严禁当日卖出，且次日若高开站回止损上方不应被买入当日盘中低点回溯止损。"""
        # 构造 40 个交易日日线（稳定多头）+ 对应的 160 根 60m K 线
        start_day = datetime(2026, 3, 2, tzinfo=monitor.BJ_TZ)
        days = []
        d = start_day
        while len(days) < 40:
            if d.weekday() < 5 and d.date().isoformat() not in monitor.CN_HOLIDAYS:
                days.append(d)
            d += timedelta(days=1)

        daily_rows = []
        m60_rows = []
        px = 50.0
        slots = [(10, 30), (11, 30), (14, 0), (15, 0)]
        for idx, day_dt in enumerate(days):
            day_open = px
            day_hi = px
            day_lo = px
            for s_i, (hh, mm) in enumerate(slots):
                bar_dt = day_dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
                ts_ms = int(bar_dt.timestamp() * 1000)
                ts_str = bar_dt.strftime("%Y-%m-%d %H:%M:%S")
                op = px
                vol = 10000.0
                if idx < 28:
                    cl = op * 1.002
                    hi = max(op, cl) * 1.002
                    lo = min(op, cl) * 0.998
                elif idx == 28 and s_i == 0:
                    # 第 29 个交易日 10:30 放量突破信号 K 线
                    cl = op * 1.022
                    hi = cl * 1.002
                    lo = op * 0.998
                    vol = 45000.0
                elif idx == 28 and s_i == 1:
                    # 11:30 开盘成交，随后盘中正常波动
                    cl = op * 1.001
                    hi = cl * 1.002
                    lo = op * 0.995
                elif idx == 28 and s_i == 2:
                    # 买入当日 14:00 暴跌击穿硬止损，但受 T+1 限制绝不可卖出
                    cl = op * 0.95
                    hi = op * 1.001
                    lo = op * 0.91
                    vol = 20000.0
                elif idx == 28 and s_i == 3:
                    # 当日 15:00 V 型拉回原位
                    cl = op * 1.055
                    hi = cl * 1.002
                    lo = op * 0.99
                elif idx == 29 and s_i == 0:
                    # 次日 10:30 继续平稳高于止损，不应被昨日 14:00 低点回溯止损
                    cl = op * 1.005
                    hi = cl * 1.003
                    lo = op * 0.998
                else:
                    cl = op * 1.001
                    hi = max(op, cl) * 1.002
                    lo = min(op, cl) * 0.998

                m60_rows.append(
                    {
                        "ts": ts_ms,
                        "ts_str": ts_str,
                        "open": round(op, 4),
                        "high": round(hi, 4),
                        "low": round(lo, 4),
                        "close": round(cl, 4),
                        "volume": vol,
                    }
                )
                px = cl
                day_hi = max(day_hi, hi)
                day_lo = min(day_lo, lo)

            daily_rows.append(
                {
                    "ts": day_dt.strftime("%Y-%m-%d"),
                    "open": round(day_open, 4),
                    "high": round(day_hi, 4),
                    "low": round(day_lo, 4),
                    "close": round(px, 4),
                    "volume": 40000.0,
                }
            )

        df_d = pd.DataFrame(daily_rows)
        df_m = pd.DataFrame(m60_rows)

        res = backtest.run_market_backtest(
            market="a_share",
            symbol_data={"002281": {"name": "光迅科技", "asset_type": "stock", "role": "核心自选", "df_ltf": df_m, "df_htf": df_d}},
            cfg=self.cfg,
            benchmark_daily=df_d,
            slippage_bps=5.0,
        )

        # 确认所有已平仓单都严格遵守 T+1（close_date > entry_date）
        for tr in res.trades:
            self.assertGreater(
                tr["close_time"][:10],
                tr["entry_time"][:10],
                f"违反 A 股 T+1 规则！买入 {tr['entry_time']} 当日即卖出 {tr['close_time']}",
            )
            # 确认次日没有因为买入当日 14:00 的低点被误标为初始硬止损
            if tr["entry_time"][:10] == days[28].strftime("%Y-%m-%d"):
                self.assertNotEqual(tr["exit_category"], "初始硬止损", "买入当日盘中低点不应在次日被回溯触发硬止损")

    def test_24h_rebound_diagnostic(self):
        """验证 24h 内反弹回入场价的诊断函数对多单与空单均精确生效，且不越界统计超过 24h 的反弹。"""
        base_ms = 1751328000000
        rows = []
        for i in range(40):
            ts = base_ms + i * 3600_000
            hi, lo = 97.0, 95.0
            if i == 15:
                # 止损在 i=5，i=15 位于 +10h（<=24h）内，拉回 101 >= entry 100
                hi = 101.0
            rows.append({"ts": ts, "open": 96.0, "high": hi, "low": lo, "close": 96.0, "volume": 100.0})
        df = pd.DataFrame(rows)

        reb_in = backtest._compute_24h_rebound(
            df_ltf=df,
            exit_bar_idx=5,
            exit_close_ms=base_ms + 6 * 3600_000,
            entry_price=100.0,
            init_risk=2.0,
            side="long",
            is_a_share=False,
        )
        self.assertTrue(reb_in["rebounded_24h"])
        self.assertFalse(reb_in["reached_1r_24h"])  # 101 < 102

        # 把反弹移到 i=35（+30h > 24h），应判定为 False
        df.loc[15, "high"] = 97.0
        df.loc[35, "high"] = 105.0
        reb_out = backtest._compute_24h_rebound(
            df_ltf=df,
            exit_bar_idx=5,
            exit_close_ms=base_ms + 6 * 3600_000,
            entry_price=100.0,
            init_risk=2.0,
            side="long",
            is_a_share=False,
        )
        self.assertFalse(reb_out["rebounded_24h"])

    def test_merge_positions_level(self):
        """验证同一开仓单的分批止盈 + 剩余平仓能准确合并为单笔独立开仓统计。"""
        df = pd.DataFrame(
            [
                {
                    "entry_seq_id": "BTC|2026-01-01 08:00",
                    "market": "okx_crypto",
                    "symbol": "BTC-USDT-SWAP",
                    "side": "long",
                    "entry_tag": "买点A-顺势回踩",
                    "entry_quarter": "2026Q1",
                    "entry_regime": "单边上涨",
                    "ema10_atr_dist": 0.65,
                    "net_pnl": 60.0,
                    "margin_used": 500.0,
                    "return_on_margin_pct": 12.0,
                    "exit_category": "分批止盈",
                },
                {
                    "entry_seq_id": "BTC|2026-01-01 08:00",
                    "market": "okx_crypto",
                    "symbol": "BTC-USDT-SWAP",
                    "side": "long",
                    "entry_tag": "买点A-顺势回踩",
                    "entry_quarter": "2026Q1",
                    "entry_regime": "单边上涨",
                    "ema10_atr_dist": 0.65,
                    "net_pnl": 40.0,
                    "margin_used": 500.0,
                    "return_on_margin_pct": 8.0,
                    "exit_category": "吊灯移动止盈",
                },
            ]
        )
        merged = backtest.merge_positions_level(df)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(float(merged.iloc[0]["net_pnl"]), 100.0)
        self.assertAlmostEqual(float(merged.iloc[0]["return_on_margin_pct"]), 10.0)
        self.assertTrue(bool(merged.iloc[0]["had_partial_tp"]))

    def test_normalized_pf_eliminates_currency_bias(self):
        """验证跨市场合并计算 PF 时，按初始资金占比归一化能消除 CNY(30万) 与 USDT(7500) 的量级偏差。"""
        df = pd.DataFrame(
            [
                # A股赚 1% 本金 (+3000 元)
                {"net_pnl": 3000.0, "pnl_cap_pct": 1.0, "return_on_margin_pct": 5.0, "exit_category": "鱼尾止盈"},
                # OKX 亏 2% 本金 (-150 USDT)
                {"net_pnl": -150.0, "pnl_cap_pct": -2.0, "return_on_margin_pct": -6.0, "exit_category": "初始硬止损"},
            ]
        )
        raw_st = backtest.calc_trade_stats(df, normalized_pf=False)
        norm_st = backtest.calc_trade_stats(df, normalized_pf=True)
        self.assertAlmostEqual(raw_st["pf_num"], 20.0, places=4)   # 未归一化会被人民币金额扭曲为 20.0
        self.assertAlmostEqual(norm_st["pf_num"], 0.50, places=4)  # 归一化后为 1% / 2% = 0.50

    def test_group_b_smooth_tp_08r_narrow_and_15r_true_be(self):
        """验证组B：0.8R平25%并将止损收窄至-0.5R(未真保本)；1.5R再平25%(余50%)并推真保本；2R/3R阶梯与组A一致。"""
        base_ms = 1751328000000

        def _make_df(last_close: float, last_low: float, last_high: float, n: int = 35):
            rows = []
            for i in range(n):
                ts = base_ms + i * 3600_000
                op = 100.0
                cl = 100.0 if i < n - 1 else last_close
                lo = 99.6 if i < n - 1 else last_low
                hi = 100.4 if i < n - 1 else last_high
                rows.append({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": 1000.0, "confirm": 1})
            return pd.DataFrame(rows)

        entry_dt = datetime.fromtimestamp((base_ms + 33 * 3600_000) / 1000.0, tz=monitor.BJ_TZ)
        clock_box = {"bj": entry_dt + timedelta(hours=1)}
        portfolio = backtest._make_empty_portfolio(self.cfg, entry_dt)
        portfolio["okx"]["cash"] = 6500.0
        # 入场 100，初始止损 98（init_risk = 2.0），初始仓位 notional=2000, margin=1000
        portfolio["okx"]["positions"]["ETH-USDT-SWAP"] = {
            "market": "okx_crypto", "name": "ETH", "asset_type": "perp", "side": "long",
            "entry_tag": "买点A-顺势回踩", "entry_time": entry_dt.isoformat(),
            "last_checked_ts": base_ms + 33 * 3600_000, "entry_price": 100.0, "last_price": 100.0,
            "extreme_price": 100.0, "adverse_price": 100.0, "init_stop": 98.0, "trail_stop": 98.0,
            "init_risk": 2.0, "be_moved": False, "partial_tp_done": False, "step_lock_level": 0,
            "notional": 2000.0, "margin_used": 1000.0, "init_notional": 2000.0, "init_margin": 1000.0,
            "partial_1_done": False, "partial_2_done": False, "stop_tightened_08r": False,
            "leverage": 2.0, "unrealized_pnl": 0.0, "entry_rr": 2.0,
        }

        closed_set = set()
        with backtest.patched_monitor_runtime(clock_box):
            # Step 1: 涨至 101.7 (+0.85R) -> 应平 25% (notional=500, margin=250)，止损收窄至 99.0 (-0.5R)，be_moved 仍为 False
            df1 = _make_df(last_close=101.7, last_low=100.2, last_high=101.8, n=35)
            backtest.manage_open_position_smooth_tp(portfolio, "okx", "ETH-USDT-SWAP", df1, self.cfg, closed_set)

            pos = portfolio["okx"]["positions"]["ETH-USDT-SWAP"]
            self.assertTrue(pos["partial_1_done"])
            self.assertFalse(pos["partial_2_done"])
            self.assertFalse(pos["be_moved"])
            self.assertTrue(pos["stop_tightened_08r"])
            self.assertAlmostEqual(pos["trail_stop"], 99.0, places=4)
            self.assertAlmostEqual(pos["notional"], 1500.0, places=2)
            self.assertAlmostEqual(pos["margin_used"], 750.0, places=2)
            self.assertEqual(len(portfolio["pending_trades"]), 1)
            self.assertEqual(portfolio["pending_trades"][0]["exit_reason"], "分批止盈(0.8R平25%)")

            # Step 2: 继续涨至 103.2 (+1.6R) -> 应再平 25% (剩 50%: notional=1000, margin=500)，be_moved=True，真保本 >= 100.5
            clock_box["bj"] = entry_dt + timedelta(hours=2)
            df2 = _make_df(last_close=103.2, last_low=101.5, last_high=103.3, n=36)
            backtest.manage_open_position_smooth_tp(portfolio, "okx", "ETH-USDT-SWAP", df2, self.cfg, closed_set)

            pos = portfolio["okx"]["positions"]["ETH-USDT-SWAP"]
            self.assertTrue(pos["partial_2_done"])
            self.assertTrue(pos["partial_tp_done"])
            self.assertTrue(pos["be_moved"])
            self.assertGreaterEqual(pos["trail_stop"], 100.5)  # max(0.35%, 0.25R=0.5)
            self.assertAlmostEqual(pos["notional"], 1000.0, places=2)
            self.assertAlmostEqual(pos["margin_used"], 500.0, places=2)
            self.assertEqual(len(portfolio["pending_trades"]), 2)
            self.assertEqual(portfolio["pending_trades"][1]["exit_reason"], "分批止盈(1.5R平25%)")

    def test_group_b_narrowed_stop_exit_at_minus_05r(self):
        """验证组B在 0.8R 收窄止损至 -0.5R 后若反手下跌击穿 -0.5R，应在 -0.5R 止损剩余 75% 仓位。"""
        base_ms = 1751328000000
        entry_dt = datetime.fromtimestamp((base_ms + 33 * 3600_000) / 1000.0, tz=monitor.BJ_TZ)
        clock_box = {"bj": entry_dt + timedelta(hours=1)}
        portfolio = backtest._make_empty_portfolio(self.cfg, entry_dt)
        portfolio["okx"]["positions"]["BTC-USDT-SWAP"] = {
            "market": "okx_crypto", "name": "BTC", "asset_type": "perp", "side": "long",
            "entry_tag": "买点B-放量突破", "entry_time": entry_dt.isoformat(),
            "last_checked_ts": base_ms + 33 * 3600_000, "entry_price": 100.0, "last_price": 100.0,
            "extreme_price": 100.0, "adverse_price": 100.0, "init_stop": 98.0, "trail_stop": 98.0,
            "init_risk": 2.0, "be_moved": False, "partial_tp_done": False, "step_lock_level": 0,
            "notional": 2000.0, "margin_used": 1000.0, "init_notional": 2000.0, "init_margin": 1000.0,
            "partial_1_done": False, "partial_2_done": False, "stop_tightened_08r": False,
            "leverage": 2.0, "unrealized_pnl": 0.0, "entry_rr": 2.0,
        }

        def _make_df(n: int, c: float, lo: float, hi: float):
            rows = [{"ts": base_ms + i * 3600_000, "open": 100.0, "high": 100.3, "low": 99.7, "close": 100.0, "volume": 1000.0, "confirm": 1} for i in range(n - 1)]
            rows.append({"ts": base_ms + (n - 1) * 3600_000, "open": 100.0, "high": hi, "low": lo, "close": c, "volume": 1000.0, "confirm": 1})
            return pd.DataFrame(rows)

        closed_set = set()
        with backtest.patched_monitor_runtime(clock_box):
            # 1) 触及 0.85R -> 平 25% 且止损上移至 99.0 (-0.5R)
            backtest.manage_open_position_smooth_tp(portfolio, "okx", "BTC-USDT-SWAP", _make_df(35, 101.7, 100.1, 101.8), self.cfg, closed_set)
            # 2) 下一根回落击穿 99.0 (low=98.8, close=99.2) -> 应按 99.0 收窄硬止损平掉剩余 75%
            clock_box["bj"] = entry_dt + timedelta(hours=2)
            backtest.manage_open_position_smooth_tp(portfolio, "okx", "BTC-USDT-SWAP", _make_df(36, 99.2, 98.8, 101.0), self.cfg, closed_set)

        self.assertNotIn("BTC-USDT-SWAP", portfolio["okx"]["positions"])
        self.assertEqual(len(portfolio["pending_trades"]), 2)
        stop_row = portfolio["pending_trades"][1]
        self.assertEqual(stop_row["exit_category"], "初始硬止损")
        self.assertEqual(stop_row["exit_reason"], "收窄硬止损(-0.5R)")
        self.assertAlmostEqual(stop_row["exit_price"], 99.0, places=4)
        self.assertAlmostEqual(stop_row["notional"], 1500.0, places=2)


if __name__ == "__main__":
    unittest.main()
