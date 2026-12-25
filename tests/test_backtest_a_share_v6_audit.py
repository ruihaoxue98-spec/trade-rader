import unittest

import pandas as pd

import backtest_a_share_daily_rot as base
import backtest_a_share_v6_audit as audit


def _trend_with_vol(n: int, start: float, rate: float, amp: float = 0.0012) -> list[float]:
    vals = [float(start)]
    for i in range(1, n):
        vals.append(vals[-1] * (1.0 + rate + (amp if i % 2 == 0 else -amp)))
    return vals


def _make_df(dates, closes, opens=None) -> pd.DataFrame:
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        c = float(c)
        o = float(opens[i]) if opens is not None else c
        rows.append(
            {
                "date": d,
                "open": o,
                "close": c,
                "high": max(o, c) * 1.01,
                "low": min(o, c) * 0.99,
                "volume": 1e6,
            }
        )
    return pd.DataFrame(rows)


class TestAShareV6Audit(unittest.TestCase):
    def setUp(self) -> None:
        self.dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-04", periods=160)]
        self.fee_cfg = {
            "initial_capital": 300000.0,
            "buy_fee_rate": 0.00025,
            "sell_fee_rate_stock": 0.00075,
            "sell_fee_rate_etf": 0.00025,
            "slippage_bps": 5.0,
        }
        self.core_meta = [
            {"code": "512480", "name": "半导体ETF", "asset_type": "etf", "sector": "半导体", "sector_group": "半导体"},
            {"code": "515880", "name": "通信ETF", "asset_type": "etf", "sector": "光通信", "sector_group": "光通信"},
            {"code": "512880", "name": "证券ETF", "asset_type": "etf", "sector": "金融", "sector_group": "金融"},
        ]
        self.sat_meta = [
            {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "sector_group": "光通信"},
            {"code": "002281", "name": "光迅科技", "asset_type": "stock", "sector": "光通信", "sector_group": "光通信"},
            {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体", "sector_group": "半导体"},
        ]
        self.v6_params = {
            "bench_code": "510300",
            "bench_ema": 60,
            "lb_days": 60,
            "vol_days": 20,
            "core_weight": 0.50,
            "core_top_k": 3,
            "core_rebal_days": 10,
            "sat_weight": 0.50,
            "sat_top_k": 2,
            "sat_rebal_days": 20,
            "sat_max_per_sector": 1,
        }

    def _build_bull_raw(self) -> dict[str, pd.DataFrame]:
        return {
            "510300": _make_df(self.dates, _trend_with_vol(160, 4.0, 0.0020)),
            "512480": _make_df(self.dates, _trend_with_vol(160, 1.0, 0.0045)),
            "515880": _make_df(self.dates, _trend_with_vol(160, 1.2, 0.0038)),
            "512880": _make_df(self.dates, _trend_with_vol(160, 0.9, 0.0030)),
            "300308": _make_df(self.dates, _trend_with_vol(160, 50.0, 0.0060)),
            "002281": _make_df(self.dates, _trend_with_vol(160, 30.0, 0.0055)),  # 同行业光通信，应被 max_per_sector=1 拦截
            "688981": _make_df(self.dates, _trend_with_vol(160, 45.0, 0.0042)),
        }

    def test_exact_equivalence_to_base_dual_bucket_engine(self) -> None:
        """默认相位 (0, 0) 且无避险切换时，与 backtest_a_share_daily_rot.run_dual_bucket_rotation_backtest 逐日净值完全一致。"""
        raw = self._build_bull_raw()
        ind = base.precompute_causal_indicators(raw)

        res_base = base.run_dual_bucket_rotation_backtest(
            ind, self.core_meta, self.sat_meta, self.dates, 65, 145, self.fee_cfg,
            core_weight=0.50, core_top_k=3, core_rebal_days=10,
            sat_weight=0.50, sat_top_k=2, sat_rebal_days=20, sat_max_per_sector=1,
            bench_ema=60, bench_code="510300", daily_defense=False,
        )
        res_v6 = audit.run_v6_dual_bucket_backtest(
            ind, self.core_meta, self.sat_meta, self.dates, 65, 145, self.fee_cfg,
            core_weight=0.50, core_top_k=3, core_rebal_days=10,
            sat_weight=0.50, sat_top_k=2, sat_rebal_days=20, sat_max_per_sector=1,
            bench_ema=60, bench_code="510300", core_offset=0, sat_offset=0, defensive_meta=None,
        )
        self.assertEqual(res_v6["equity_curve"], res_base["equity_curve"])
        self.assertEqual(len(res_v6["trades"]), len(res_base["trades"]))
        # 校验卫星桶同行业限 1：002281 与 300308 同属光通信，300308 得分更高，002281 不得入选
        sat_codes_traded = {t.code for t in res_v6["trades"] if t.asset_type == "stock"}
        self.assertEqual(sat_codes_traded, {"300308", "688981"})

    def test_zero_lookahead_next_open_and_t_plus_1(self) -> None:
        """篡改窗口之后的未来行情绝不影响当前净值，所有成交严格 t+1 开盘且满足 T+1。"""
        raw = self._build_bull_raw()
        raw_mut = {k: v.copy() for k, v in raw.items()}
        raw_mut["300308"].loc[110:, ["open", "high", "low", "close"]] *= 0.1
        raw_mut["510300"].loc[110:, ["open", "high", "low", "close"]] *= 0.2

        ind1 = base.precompute_causal_indicators(raw)
        ind2 = base.precompute_causal_indicators(raw_mut)

        r1 = audit.run_v6_dual_bucket_backtest(ind1, self.core_meta, self.sat_meta, self.dates, 65, 105, self.fee_cfg)
        r2 = audit.run_v6_dual_bucket_backtest(ind2, self.core_meta, self.sat_meta, self.dates, 65, 105, self.fee_cfg)
        self.assertEqual(r1["equity_curve"], r2["equity_curve"])
        self.assertGreaterEqual(len(r1["trades"]), 4)
        self.assertTrue(all(t.entry_date == self.dates[66] for t in r1["trades"]))
        self.assertTrue(all(t.exit_date > t.entry_date for t in r1["trades"]))

    def test_independent_core_and_sat_phase_offsets_and_40_grid(self) -> None:
        """核心桶 offset=3 与卫星桶 offset=7 分别顺延首笔建仓日，40 组分层网格返回完整统计。"""
        raw = self._build_bull_raw()
        ind = base.precompute_causal_indicators(raw)

        res = audit.run_v6_dual_bucket_backtest(
            ind, self.core_meta, self.sat_meta, self.dates, 65, 130, self.fee_cfg,
            core_offset=3, sat_offset=7,
        )
        etf_entries = sorted({t.entry_date for t in res["trades"] if t.asset_type == "etf"})
        stk_entries = sorted({t.entry_date for t in res["trades"] if t.asset_type == "stock"})
        self.assertEqual(etf_entries[0], self.dates[65 + 3 + 1])
        self.assertEqual(stk_entries[0], self.dates[65 + 7 + 1])

        runs40, summary40 = audit.run_phase_grid_audit(
            ind, self.core_meta, self.sat_meta, self.dates, 65, 130, self.fee_cfg,
            self.v6_params, phase_pairs=audit.STRATIFIED_40_PHASES,
        )
        self.assertEqual(len(runs40), 40)
        self.assertEqual(summary40["n_phases"], 40)
        self.assertLessEqual(summary40["min_return_pct"], summary40["median_return_pct"])
        self.assertLessEqual(summary40["median_return_pct"], summary40["max_return_pct"])

    def test_bear_market_defensive_etf_switch_and_own_ema60_gate(self) -> None:
        """510300<=EMA60 时卫星个股严格空仓，核心桶仅切入站上自身 EMA60 的黄金 ETF，不买跌破 EMA60 的红利 ETF。"""
        # 510300: 0..79 上涨 (>EMA60)，80..159 暴跌 (<EMA60)
        bench_c = _trend_with_vol(80, 4.0, 0.0025) + [2.8] * 80
        # 黄金 ETF 518880: 0..109 持续上涨 (>EMA60)，110..159 暴跌 (<EMA60)
        gold_c = _trend_with_vol(110, 4.0, 0.0030) + [2.5] * 50
        # 红利 ETF 510880: 0..79 上涨，80..159 同步暴跌 (<EMA60) -> 熊市严禁买入
        div_c = _trend_with_vol(80, 3.0, 0.0020) + [1.8] * 80

        raw = {
            "510300": _make_df(self.dates, bench_c),
            "512480": _make_df(self.dates, _trend_with_vol(160, 1.0, 0.0040)),
            "300308": _make_df(self.dates, _trend_with_vol(160, 50.0, 0.0050)),
            "518880": _make_df(self.dates, gold_c),
            "510880": _make_df(self.dates, div_c),
        }
        def_meta = [
            {"code": "518880", "name": "黄金ETF", "asset_type": "etf", "sector": "避险黄金", "sector_group": "避险黄金"},
            {"code": "510880", "name": "红利ETF", "asset_type": "etf", "sector": "红利防御", "sector_group": "红利防御"},
        ]
        ind = base.precompute_causal_indicators(raw)

        # step=0(idx=65) 牛市买 512480 & 300308；step=20(idx=85) 510300<EMA60 -> 300308空仓、核心切入518880(不买510880)；
        # step=50(idx=115) 518880<EMA60 -> 518880于idx=116平仓退出防守
        res = audit.run_v6_dual_bucket_backtest(
            ind,
            [self.core_meta[0]],
            [self.sat_meta[0]],
            self.dates,
            65,
            135,
            self.fee_cfg,
            core_top_k=1,
            sat_top_k=1,
            defensive_meta=def_meta,
            defensive_ema=60,
        )
        codes_traded = {t.code for t in res["trades"]}
        self.assertIn("518880", codes_traded)
        self.assertNotIn("510880", codes_traded)

        gold_trades = [t for t in res["trades"] if t.code == "518880"]
        self.assertEqual(len(gold_trades), 1)
        self.assertEqual(gold_trades[0].entry_date, self.dates[86])   # idx=85 信号 -> idx=86 开盘切入
        self.assertEqual(gold_trades[0].exit_date, self.dates[116])   # idx=115 跌破EMA60 -> idx=116 开盘退出
        self.assertIn("空仓防守", gold_trades[0].exit_reason)

        stk_trades = [t for t in res["trades"] if t.code == "300308"]
        self.assertEqual(len(stk_trades), 1)
        self.assertEqual(stk_trades[0].exit_date, self.dates[86])
        self.assertIn("510300跌破EMA60", stk_trades[0].exit_reason)

    def test_is_oos_independent_300k_and_yearly_pf_breakdown(self) -> None:
        """IS 与 OOS 独立从 300,000 元起算，且逐年拆解准确输出年度收益、最大回撤、PF 与持仓占比。"""
        raw = self._build_bull_raw()
        ind = base.precompute_causal_indicators(raw)
        r_is = audit.run_v6_dual_bucket_backtest(ind, self.core_meta, self.sat_meta, self.dates, 65, 125, self.fee_cfg)
        r_oos = audit.run_v6_dual_bucket_backtest(ind, self.core_meta, self.sat_meta, self.dates, 126, 159, self.fee_cfg)
        self.assertEqual(r_is["equity_curve"][0][1], 300000.0)
        self.assertEqual(r_oos["equity_curve"][0][1], 300000.0)

        eq = [
            ("2021-04-13", 300000.0),
            ("2021-08-02", 360000.0),
            ("2021-12-31", 324000.0),  # +8.0%, DD=10.0%
            ("2022-06-01", 291600.0),  # DD=10.0%
            ("2022-12-30", 356400.0),  # +10.0%
        ]
        trades = [
            base.ClosedTrade("512480", "ETF", "etf", "2021-04-14", "2021-08-02", 1.0, 1.2, 100000.0, 20000.0, 50.0, 19950.0, 19.95, 60, "test"),
            base.ClosedTrade("515880", "ETF2", "etf", "2021-08-03", "2021-11-01", 1.0, 0.9, 100000.0, -10000.0, 50.0, -10050.0, -10.05, 50, "test"),
        ]
        yr = audit.compute_yearly_breakdown_with_pf(
            eq, trades, 300000.0, years=(2021, 2022), invested_dates={"2021-08-02", "2021-12-31", "2022-12-30"}
        )
        self.assertEqual(len(yr), 2)
        self.assertAlmostEqual(yr[0]["return_pct"], 8.0, places=2)
        self.assertAlmostEqual(yr[0]["max_drawdown_pct"], 10.0, places=2)
        self.assertAlmostEqual(yr[0]["profit_factor"], round(19950.0 / 10050.0, 2), places=2)
        self.assertAlmostEqual(yr[0]["invested_ratio_pct"], round(2 / 3 * 100.0, 1), places=1)
        self.assertAlmostEqual(yr[1]["return_pct"], 10.0, places=2)
        self.assertEqual(yr[1]["profit_factor_str"], "—")


if __name__ == "__main__":
    unittest.main()
