import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

import backtest_us_8y_stress as bt

NY_TZ = ZoneInfo("America/New_York")


def _trend_with_vol(n: int, start: float, rate: float, amp: float = 0.003) -> list[float]:
    vals = [float(start)]
    for i in range(1, n):
        vals.append(vals[-1] * (1.0 + rate + (amp if i % 2 == 0 else -amp)))
    return vals


def _make_us_daily(dates, closes, opens=None) -> pd.DataFrame:
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        c = float(c)
        o = float(opens[i]) if opens is not None else c
        h = max(o, c) * 1.01
        l = min(o, c) * 0.99
        rows.append(
            {
                "date": d,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "raw_close": c,
                "volume": 1e6,
            }
        )
    return pd.DataFrame(rows)


class TestUS8YStressBacktest(unittest.TestCase):
    def setUp(self) -> None:
        self.dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-02", periods=320)]
        self.fee_cfg = {"initial_capital": 7500.0, "fee_rate": 0.0005, "slippage_bps": 5.0}

    def test_zero_lookahead_and_next_day_open_execution(self) -> None:
        """修改窗口之后的未来价格绝不影响当前净值与成交；成交价严格取 t+1 复权开盘价而非 t/t+1 收盘价。"""
        spy_c = _trend_with_vol(320, 300.0, 0.0015)
        s1_c = _trend_with_vol(320, 50.0, 0.0040)
        s2_c = _trend_with_vol(320, 80.0, 0.0025)
        # 构造与收盘价明显不同的开盘价，精确校验次日开盘成交
        s1_o = [c * 1.03 for c in s1_c]
        s2_o = [c * 0.98 for c in s2_c]

        raw = {
            "SPY": _make_us_daily(self.dates, spy_c),
            "NVDA": _make_us_daily(self.dates, s1_c, opens=s1_o),
            "AAPL": _make_us_daily(self.dates, s2_c, opens=s2_o),
        }
        raw_mut = {k: v.copy() for k, v in raw.items()}
        # 篡改窗口结束日（idx=230）之后的全部未来数据
        raw_mut["NVDA"].loc[231:, ["open", "high", "low", "close"]] *= 0.1
        raw_mut["SPY"].loc[231:, ["open", "high", "low", "close"]] *= 0.1

        ind1 = bt.precompute_causal_us_indicators(raw)
        ind2 = bt.precompute_causal_us_indicators(raw_mut)

        r1 = bt.run_us_rotation_backtest(
            ind1, ["NVDA", "AAPL"], self.dates, 205, 230, top_k=2, rebal_days=10, spy_ema_len=60, fee_cfg=self.fee_cfg
        )
        r2 = bt.run_us_rotation_backtest(
            ind2, ["NVDA", "AAPL"], self.dates, 205, 230, top_k=2, rebal_days=10, spy_ema_len=60, fee_cfg=self.fee_cfg
        )
        self.assertEqual(r1["equity_curve"], r2["equity_curve"])
        self.assertEqual(len(r1["trades"]), 2)
        by_tk = {t.ticker: t for t in r1["trades"]}
        # 信号在 idx=205 收盘产生 -> 严格于 idx=206 开盘价 + 5bps 滑点成交
        self.assertEqual(by_tk["NVDA"].entry_date, self.dates[206])
        expected_nvda_entry = round(s1_o[206] * (1.0 + 0.0005), 6)
        self.assertAlmostEqual(by_tk["NVDA"].entry_price, expected_nvda_entry, places=4)

    def test_causal_ipo_65_trading_days_eligibility(self) -> None:
        """新上市/分拆标的未满 65 个已收盘交易日严禁入选；满 65 日当日收盘触发信号、第 66 日开盘成交。"""
        spy_c = _trend_with_vol(320, 300.0, 0.0015)
        old_c = _trend_with_vol(320, 100.0, 0.0012)
        # IPO 股在 idx=180 上市，涨幅远超老股，其第 65 个交易日为 idx = 180 + 64 = 244
        ipo_dates = self.dates[180:]
        ipo_c = _trend_with_vol(len(ipo_dates), 20.0, 0.015, amp=0.002)

        raw = {
            "SPY": _make_us_daily(self.dates, spy_c),
            "MSFT": _make_us_daily(self.dates, old_c),
            "NEWIPO": _make_us_daily(ipo_dates, ipo_c),
        }
        ind = bt.precompute_causal_us_indicators(raw, min_listed_days=65)

        # 上市第 64 个交易日（idx=243）：严格不可入选
        self.assertFalse(bool(ind["NEWIPO"].loc[self.dates[243], "eligible_ipo"]))
        self.assertFalse(bool(ind["NEWIPO"].loc[self.dates[243], "valid_signal"]))
        # 上市第 65 个交易日（idx=244）：严格因果解锁
        self.assertTrue(bool(ind["NEWIPO"].loc[self.dates[244], "eligible_ipo"]))
        self.assertTrue(bool(ind["NEWIPO"].loc[self.dates[244], "valid_signal"]))

        # 从 idx=234 起每 10 天调仓：step=0(idx=234, 未满65日 -> 买MSFT), step=10(idx=244, 恰好满65日 -> 换入NEWIPO于idx=245开盘)
        res = bt.run_us_rotation_backtest(
            ind, ["MSFT", "NEWIPO"], self.dates, 234, 260, top_k=1, rebal_days=10, spy_ema_len=60, fee_cfg=self.fee_cfg
        )
        ipo_trades = [t for t in res["trades"] if t.ticker == "NEWIPO"]
        self.assertEqual(len(ipo_trades), 1)
        self.assertEqual(ipo_trades[0].entry_date, self.dates[245])
        msft_trades = [t for t in res["trades"] if t.ticker == "MSFT"]
        self.assertEqual(len(msft_trades), 1)
        self.assertEqual(msft_trades[0].entry_date, self.dates[235])
        self.assertEqual(msft_trades[0].exit_date, self.dates[245])

    def test_spy_ema_defense_gate_excludes_etfs_and_exact_fees(self) -> None:
        """SPY 跌破 EMA60 后次日开盘全空仓防守；排除 SPY/QQQ 候选；精确校验双边 5bps 滑点 + 0.05% OKX 费率。"""
        spy_c = _trend_with_vol(214, 300.0, 0.002) + [220.0] * 106
        qqq_c = _trend_with_vol(320, 250.0, 0.008)  # 即使 QQQ 动量最强也不得入选股票仓
        nvda_c = _trend_with_vol(320, 50.0, 0.004)
        raw = {
            "SPY": _make_us_daily(self.dates, spy_c),
            "QQQ": _make_us_daily(self.dates, qqq_c),
            "NVDA": _make_us_daily(self.dates, nvda_c),
        }
        ind = bt.precompute_causal_us_indicators(raw)
        res = bt.run_us_rotation_backtest(
            ind, ["SPY", "QQQ", "NVDA"], self.dates, 205, 235, top_k=1, rebal_days=10, spy_ema_len=60, fee_cfg=self.fee_cfg
        )
        self.assertEqual(len(res["trades"]), 1)
        t = res["trades"][0]
        self.assertEqual(t.ticker, "NVDA")
        self.assertEqual(t.entry_date, self.dates[206])
        self.assertEqual(t.exit_date, self.dates[216])  # step=10(idx=215) SPY < EMA60 -> idx=216 开盘全平
        self.assertIn("SPY跌破EMA60", t.exit_reason)

        # 精确验算：买入 0.05% + 卖出 0.05%，总手续费 / 名义本金约 0.10%+
        expected_entry = nvda_c[206] * 1.0005
        expected_exit = nvda_c[216] * 0.9995
        self.assertAlmostEqual(t.entry_price, expected_entry, places=4)
        self.assertAlmostEqual(t.exit_price, expected_exit, places=4)
        fee_ratio = t.fee / t.notional_cost
        self.assertGreater(fee_ratio, 0.00095)
        self.assertLess(fee_ratio, 0.00125)

    def test_is_oos_independent_7500_usdt_reset(self) -> None:
        """IS（前 65%）与 OOS（后 35%）互不重叠且各自独立从 7,500 USDT 本金起步。"""
        is_s, is_e, oos_s, oos_e = bt.split_is_oos_indices(205, 319, 0.65)
        self.assertEqual(is_s, 205)
        self.assertEqual(oos_s, is_e + 1)
        self.assertEqual(oos_e, 319)

        raw = {
            "SPY": _make_us_daily(self.dates, _trend_with_vol(320, 300.0, 0.002)),
            "NVDA": _make_us_daily(self.dates, _trend_with_vol(320, 50.0, 0.005)),
        }
        ind = bt.precompute_causal_us_indicators(raw)
        r_is = bt.run_us_rotation_backtest(ind, ["NVDA"], self.dates, is_s, is_e, top_k=1, rebal_days=10, spy_ema_len=60, fee_cfg=self.fee_cfg)
        r_oos = bt.run_us_rotation_backtest(ind, ["NVDA"], self.dates, oos_s, oos_e, top_k=1, rebal_days=10, spy_ema_len=60, fee_cfg=self.fee_cfg)
        self.assertEqual(r_is["equity_curve"][0][1], 7500.0)
        self.assertEqual(r_oos["equity_curve"][0][1], 7500.0)

    def test_ten_phase_audit_offsets_and_summary(self) -> None:
        """10 相位审计遍历 offset=0..9，首笔成交日严格顺延 offset 个交易日，汇总指标完整一致。"""
        raw = {
            "SPY": _make_us_daily(self.dates, _trend_with_vol(320, 300.0, 0.002)),
            "NVDA": _make_us_daily(self.dates, _trend_with_vol(320, 50.0, 0.005)),
            "AVGO": _make_us_daily(self.dates, _trend_with_vol(320, 120.0, 0.004)),
        }
        ind = bt.precompute_causal_us_indicators(raw)
        runs, summary = bt.run_phase_audit(
            ind, ["NVDA", "AVGO"], self.dates, 205, 290, top_k=2, rebal_days=10, spy_ema_len=60, fee_cfg=self.fee_cfg
        )
        self.assertEqual(len(runs), 10)
        self.assertEqual(summary["n_phases"], 10)
        for off in range(10):
            self.assertEqual(runs[off]["phase_offset"], off)
            self.assertGreaterEqual(len(runs[off]["trades"]), 2)
            # 信号在 step=off (cal_idx=205+off) -> 首笔成交在 cal_idx=206+off
            self.assertEqual(runs[off]["trades"][0].entry_date, self.dates[206 + off])
        self.assertLessEqual(summary["min_return_pct"], summary["median_return_pct"])
        self.assertLessEqual(summary["median_return_pct"], summary["max_return_pct"])
        self.assertLessEqual(summary["min_pf"], summary["median_pf"])
        self.assertLessEqual(summary["median_pf"], summary["max_pf"])

    def test_yearly_breakdown_and_subperiod_metrics(self) -> None:
        """逐年拆解精确衔接上年末收盘净值，并准确计算年内最大回撤与压力子窗口回撤。"""
        eq_curve = [
            ("2019-01-02", 7500.0),
            ("2019-06-03", 9000.0),
            ("2019-12-31", 8100.0),  # 2019: +8.0%, intra-year DD = 10% (9000->8100)
            ("2020-02-19", 10000.0),
            ("2020-03-23", 8000.0),  # 2020 crash DD = 20%
            ("2020-12-31", 12150.0), # 2020: 12150/8100 - 1 = +50.0%
        ]
        yr_rows = bt.compute_yearly_breakdown(eq_curve, [], initial_capital=7500.0, years=(2019, 2020))
        self.assertEqual(len(yr_rows), 2)
        self.assertAlmostEqual(yr_rows[0]["return_pct"], 8.0, places=2)
        self.assertAlmostEqual(yr_rows[0]["max_drawdown_pct"], 10.0, places=2)
        self.assertEqual(yr_rows[1]["start_eq"], 8100.0)
        self.assertAlmostEqual(yr_rows[1]["return_pct"], 50.0, places=2)
        self.assertAlmostEqual(yr_rows[1]["max_drawdown_pct"], 20.0, places=2)

        sub = bt.compute_subperiod_metrics(eq_curve, "2020-02-19", "2020-03-23")
        # anchor_eq = 8100 (2019-12-31), peak = 10000, trough = 8000 -> DD = 20.0%
        self.assertAlmostEqual(sub["max_drawdown_pct"], 20.0, places=2)

    def test_unclosed_ny_bar_filter_prevents_intraday_leak(self) -> None:
        """美股盘中 16:30 ET 前严格排除当日未收盘日线，收盘结算后才纳入。"""
        midday = datetime(2026, 12, 24, 14, 0, tzinfo=NY_TZ)
        after_close = datetime(2026, 12, 24, 17, 0, tzinfo=NY_TZ)
        self.assertEqual(bt._last_closed_ny_date_limit(midday), "2026-12-24")
        self.assertEqual(bt._last_closed_ny_date_limit(after_close), "2026-12-25")


if __name__ == "__main__":
    unittest.main()
