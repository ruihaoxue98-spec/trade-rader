import unittest
import numpy as np
import pandas as pd

import backtest
import backtest_opt
import monitor
from tests.test_backtest import _make_synthetic_okx_pair


class TestBacktestOpt(unittest.TestCase):
    def setUp(self):
        self.cfg = monitor.load_config()

    def test_baseline_parity_with_backtest_py(self):
        """验证 backtest_opt.run_variant_backtest 默认 Baseline 与 backtest.run_market_backtest 结果完全一致。"""
        df_1h, df_4h = _make_synthetic_okx_pair(n_1h=240)
        bench_daily = backtest.okx_4h_to_daily(df_4h)
        sym_data = {"BTC-USDT-SWAP": {"name": "BTC", "asset_type": "perp", "role": "测试", "df_ltf": df_1h, "df_htf": df_4h}}

        res_ref = backtest.run_market_backtest(
            market="okx_crypto", symbol_data=sym_data, cfg=self.cfg,
            benchmark_daily=bench_daily, macro_4h_map={"BTC": df_4h}, slippage_bps=5.0,
        )
        spec = backtest_opt.ExperimentSpec("Baseline", "基准", "okx_crypto", "基准")
        res_opt = backtest_opt.run_variant_backtest(
            spec=spec, symbol_data=sym_data, base_cfg=self.cfg,
            benchmark_daily=bench_daily, macro_htf_map={"BTC": df_4h}, slippage_bps=5.0,
        )
        self.assertAlmostEqual(res_ref.final_equity, res_opt.final_equity, places=2)
        self.assertEqual(len(res_ref.trades), len(res_opt.trades))

    def test_causal_adx_and_ema60_zero_lookahead(self):
        """验证 ADX(14) 与 EMA60 严格因果：篡改未来 K 线不影响历史值。"""
        df_1h, _ = _make_synthetic_okx_pair(n_1h=160)
        ind_orig = backtest_opt.enrich_htf_indicators(df_1h, self.cfg)

        df_mut = df_1h.copy()
        df_mut.loc[101:, ["open", "high", "low", "close"]] *= 2.5
        ind_mut = backtest_opt.enrich_htf_indicators(df_mut, self.cfg)

        np.testing.assert_allclose(ind_orig["adx_14"].iloc[:101].values, ind_mut["adx_14"].iloc[:101].values, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ind_orig["ema_60"].iloc[:101].values, ind_mut["ema_60"].iloc[:101].values, rtol=1e-10, atol=1e-10)

    def test_resample_okx_bars_drops_incomplete_bucket(self):
        """验证 1H -> 2H 聚合精确还原 OHLCV 并自动剔除残缺尾棒。"""
        base_ms = 1751328000000  # 整 2H 对齐
        rows = []
        for i in range(5):  # 5 根 1H -> 2 根完整 2H，第 5 根残缺应丢弃
            rows.append({
                "ts": base_ms + i * 3600_000,
                "open": 100.0 + i,
                "high": 105.0 + i,
                "low": 95.0 + i,
                "close": 101.0 + i,
                "volume": 10.0 * (i + 1),
                "confirm": 1,
            })
        df_2h = backtest_opt.resample_okx_bars(pd.DataFrame(rows), 2 * 3600_000, expected_sub_bars=2)
        self.assertEqual(len(df_2h), 2)
        self.assertAlmostEqual(float(df_2h.iloc[0]["open"]), 100.0)
        self.assertAlmostEqual(float(df_2h.iloc[0]["close"]), 102.0)
        self.assertAlmostEqual(float(df_2h.iloc[0]["high"]), 106.0)
        self.assertAlmostEqual(float(df_2h.iloc[0]["low"]), 95.0)
        self.assertAlmostEqual(float(df_2h.iloc[0]["volume"]), 30.0)

    def test_is_oos_strict_boundary_isolation(self):
        """验证 IS 与 OOS 严格隔离：IS 无任何 >= t_split 交易，OOS 无任何 < t_split 交易且从初始资金起步。"""
        df_1h, df_4h = _make_synthetic_okx_pair(n_1h=240)
        bench_daily = backtest.okx_4h_to_daily(df_4h)
        sym_data = {"BTC-USDT-SWAP": {"name": "BTC", "asset_type": "perp", "role": "测试", "df_ltf": df_1h, "df_htf": df_4h}}
        t0, t_sp, _ = backtest_opt.compute_split_timestamp(sym_data, is_a_share=False, is_ratio=0.65)
        spec = backtest_opt.ExperimentSpec("Baseline", "基准", "okx_crypto", "基准")

        res_is = backtest_opt.run_variant_backtest(spec, sym_data, self.cfg, bench_daily, {"BTC": df_4h}, start_ts_ms=t0, end_ts_ms=t_sp)
        res_oos = backtest_opt.run_variant_backtest(spec, sym_data, self.cfg, bench_daily, {"BTC": df_4h}, start_ts_ms=t_sp, end_ts_ms=None)

        for eq in res_is.equity_curve:
            self.assertLess(eq["ts_ms"], t_sp)
        for eq in res_oos.equity_curve:
            self.assertGreaterEqual(eq["ts_ms"], t_sp)
        self.assertEqual(res_oos.initial_capital, 7500.0)

    def test_overfit_warning_and_readiness_rules(self):
        """验证过拟合预警（IS PF>1.3 & OOS PF<1.1 / 样本外单数不足）与上线硬标准判定。"""
        base_oos = {"pf_num": 0.80, "pf_str": "0.80", "pos_count": 30, "max_dd_pct": 20.0, "total_ret_pct": -10.0}

        # 1) 过拟合衰减预警
        ev_overfit = backtest_opt.evaluate_overfit_and_readiness(
            "okx_crypto",
            is_m={"pf_num": 1.60, "pf_str": "1.60", "pos_count": 50},
            oos_m={"pf_num": 1.05, "pf_str": "1.05", "pos_count": 30, "max_dd_pct": 12.0, "total_ret_pct": 2.0},
            base_oos_m=base_oos,
        )
        self.assertTrue(ev_overfit["has_warning"])
        self.assertFalse(ev_overfit["ready_for_prod"])

        # 2) 样本外单数不足预警（股票 < 8 笔）
        ev_small = backtest_opt.evaluate_overfit_and_readiness(
            "a_share",
            is_m={"pf_num": 1.50, "pf_str": "1.50", "pos_count": 15},
            oos_m={"pf_num": 2.10, "pf_str": "2.10", "pos_count": 6, "max_dd_pct": 5.0, "total_ret_pct": 4.0},
            base_oos_m={"pf_num": 0.70, "pf_str": "0.70", "pos_count": 12, "max_dd_pct": 12.0, "total_ret_pct": -5.0},
        )
        self.assertTrue(ev_small["has_warning"])
        self.assertFalse(ev_small["ready_for_prod"])

        # 3) 完全达标案例
        ev_pass = backtest_opt.evaluate_overfit_and_readiness(
            "a_share",
            is_m={"pf_num": 1.40, "pf_str": "1.40", "pos_count": 20},
            oos_m={"pf_num": 1.55, "pf_str": "1.55", "pos_count": 10, "max_dd_pct": 6.0, "total_ret_pct": 5.5},
            base_oos_m={"pf_num": 0.70, "pf_str": "0.70", "pos_count": 12, "max_dd_pct": 12.0, "total_ret_pct": -5.0},
        )
        self.assertFalse(ev_pass["has_warning"])
        self.assertTrue(ev_pass["ready_for_prod"])


if __name__ == "__main__":
    unittest.main()
