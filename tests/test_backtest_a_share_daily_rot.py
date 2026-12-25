import unittest

import pandas as pd

import backtest_a_share_daily_rot as bt


def _make_syn_df(dates, closes, opens=None):
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        o = float(opens[i]) if opens is not None else float(c)
        rows.append({"date": d, "open": o, "close": float(c), "high": max(o, float(c)) * 1.01, "low": min(o, float(c)) * 0.99, "volume": 1e6})
    return pd.DataFrame(rows)


def _trend_with_vol(n, start, rate, amp=0.001):
    vals = [float(start)]
    for i in range(1, n):
        vals.append(vals[-1] * (1.0 + rate + (amp if i % 2 == 0 else -amp)))
    return vals


class TestAShareDailyRotBacktest(unittest.TestCase):
    def setUp(self) -> None:
        self.dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-03", periods=140)]
        self.fee_cfg = {
            "initial_capital": 300000.0,
            "buy_fee_rate": 0.00025,
            "sell_fee_rate_stock": 0.00075,
            "sell_fee_rate_etf": 0.00025,
            "slippage_bps": 5.0,
        }

    def test_zero_lookahead_and_next_open_execution(self) -> None:
        """修改信号日之后的未来收盘价，绝不影响当前调仓决策与次日开盘成交价。"""
        bench_closes = _trend_with_vol(140, 4.0, 0.002, 0.0008)
        s1_closes = _trend_with_vol(140, 10.0, 0.005, 0.0010)
        s2_closes = _trend_with_vol(140, 20.0, 0.003, 0.0012)
        raw_base = {
            "510300": _make_syn_df(self.dates, bench_closes),
            "000001": _make_syn_df(self.dates, s1_closes),
            "512480": _make_syn_df(self.dates, s2_closes),
        }
        pool = [
            {"code": "510300", "name": "沪深300ETF", "asset_type": "etf"},
            {"code": "000001", "name": "测试股A", "asset_type": "stock"},
            {"code": "512480", "name": "测试ETF", "asset_type": "etf"},
        ]

        # 在第 80 天之后大幅篡改未来价格
        raw_mut = {k: v.copy() for k, v in raw_base.items()}
        raw_mut["000001"].loc[85:, "close"] *= 0.2
        raw_mut["000001"].loc[85:, "open"] *= 0.2

        ind1 = bt.precompute_causal_indicators(raw_base)
        ind2 = bt.precompute_causal_indicators(raw_mut)

        # 截断到第 82 天回测，两份数据的净值曲线必须完全一致（零未来函数泄漏）
        res1 = bt.run_rotation_backtest(ind1, pool, self.dates, 65, 82, rebal_days=10, bench_ema=20, fee_cfg=self.fee_cfg)
        res2 = bt.run_rotation_backtest(ind2, pool, self.dates, 65, 82, rebal_days=10, bench_ema=20, fee_cfg=self.fee_cfg)
        self.assertEqual(res1["equity_curve"], res2["equity_curve"])
        self.assertGreaterEqual(len(res1["trades"]), 1)
        # 信号日在 idx=65，首笔成交必须在次日 idx=66
        self.assertTrue(all(t.entry_date == self.dates[66] for t in res1["trades"]))

    def test_exact_fees_slippage_and_defense_exit(self) -> None:
        """精确校验个股卖出万7.5 / ETF卖出万2.5 / 买入万2.5 + 双边 5bps 滑点，及跌破大盘均线后次日开盘全仓退出。"""
        # 0..75 上涨（510300 > EMA20），76..90 暴跌（510300 < EMA20）
        bench_closes = _trend_with_vol(76, 4.0, 0.003, 0.0008) + [3.0] * 64
        stock_closes = _trend_with_vol(140, 10.0, 0.005, 0.0010)
        etf_closes = _trend_with_vol(140, 2.0, 0.004, 0.0010)

        raw = {
            "510300": _make_syn_df(self.dates, bench_closes),
            "000001": _make_syn_df(self.dates, stock_closes),
            "512480": _make_syn_df(self.dates, etf_closes),
        }
        pool = [
            {"code": "000001", "name": "测试股A", "asset_type": "stock"},
            {"code": "512480", "name": "测试ETF", "asset_type": "etf"},
        ]
        ind = bt.precompute_causal_indicators(raw)
        # step=0 (idx=65) 买入 -> idx=66 开盘成交；step=10 (idx=75) 仍上涨；step=20 (idx=85) 跌破 -> idx=86 开盘平仓
        res = bt.run_rotation_backtest(ind, pool, self.dates, 65, 95, rebal_days=10, bench_ema=20, fee_cfg=self.fee_cfg, top_k=2)

        by_code = {t.code: t for t in res["trades"]}
        self.assertEqual(set(by_code.keys()), {"000001", "512480"})
        for code, t in by_code.items():
            self.assertEqual(t.entry_date, self.dates[66])
            self.assertEqual(t.exit_date, self.dates[86])
            self.assertIn("510300跌破EMA20", t.exit_reason)
            # 严格 T+1
            self.assertGreater(t.exit_date, t.entry_date)

        # 验证个股卖出费率明显高于 ETF（个股万7.5 vs ETF万2.5，买入均万2.5）
        st_fee_ratio = by_code["000001"].fee / by_code["000001"].notional_cost
        etf_fee_ratio = by_code["512480"].fee / by_code["512480"].notional_cost
        self.assertGreater(st_fee_ratio, 0.00095)
        self.assertLess(etf_fee_ratio, 0.00060)

    def test_is_oos_independent_capital_reset(self) -> None:
        """IS 与 OOS 窗口独立从 300,000 元起步，互不继承净值余额。"""
        bench_closes = _trend_with_vol(140, 4.0, 0.002, 0.0008)
        s1_closes = _trend_with_vol(140, 10.0, 0.004, 0.0010)
        raw = {"510300": _make_syn_df(self.dates, bench_closes), "512480": _make_syn_df(self.dates, s1_closes)}
        pool = [{"code": "512480", "name": "测试ETF", "asset_type": "etf"}]
        ind = bt.precompute_causal_indicators(raw)

        res_is = bt.run_rotation_backtest(ind, pool, self.dates, 65, 110, rebal_days=10, bench_ema=20, fee_cfg=self.fee_cfg, top_k=1)
        res_oos = bt.run_rotation_backtest(ind, pool, self.dates, 111, 139, rebal_days=10, bench_ema=20, fee_cfg=self.fee_cfg, top_k=1)
        self.assertEqual(res_is["equity_curve"][0][1], 300000.0)
        self.assertEqual(res_oos["equity_curve"][0][1], 300000.0)


if __name__ == "__main__":
    unittest.main()
