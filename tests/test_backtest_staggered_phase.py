import unittest

import pandas as pd

import backtest_a_share_daily_rot as a_base
import backtest_a_share_v6_audit as a_v6
import backtest_staggered_phase_study as stg
import backtest_us_8y_stress as us_bt


def _trend_with_vol(n: int, start: float, rate: float, amp: float = 0.002) -> list[float]:
    vals = [float(start)]
    for i in range(1, n):
        vals.append(vals[-1] * (1.0 + rate + (amp if i % 2 == 0 else -amp)))
    return vals


def _make_us_df(dates, closes, opens=None) -> pd.DataFrame:
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        c = float(c)
        o = float(opens[i]) if opens is not None else c
        rows.append(
            {
                "date": d,
                "open": o,
                "high": max(o, c) * 1.01,
                "low": min(o, c) * 0.99,
                "close": c,
                "raw_close": c,
                "volume": 1e6,
            }
        )
    return pd.DataFrame(rows)


def _make_a_df(dates, closes, opens=None, drop_indices=None) -> pd.DataFrame:
    drop_set = set(drop_indices or [])
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        if i in drop_set:
            continue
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


class TestBacktestStaggeredPhase(unittest.TestCase):
    def test_merge_tranche_weights_overlap_and_validation(self) -> None:
        """错峰子桶持仓权重合并：重叠标的权重精确累加，非重叠标的按子桶份额折算，非法负权重报错。"""
        merged_us = stg.merge_tranche_weights(
            [
                (0.5, {"NVDA": 1.0 / 3.0, "MSFT": 1.0 / 3.0, "AAPL": 1.0 / 3.0}),
                (0.5, {"NVDA": 1.0 / 3.0, "GOOGL": 1.0 / 3.0, "AVGO": 1.0 / 3.0}),
            ]
        )
        self.assertAlmostEqual(merged_us["NVDA"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(merged_us["MSFT"], 1.0 / 6.0, places=6)
        self.assertAlmostEqual(merged_us["AAPL"], 1.0 / 6.0, places=6)
        self.assertAlmostEqual(merged_us["GOOGL"], 1.0 / 6.0, places=6)
        self.assertAlmostEqual(merged_us["AVGO"], 1.0 / 6.0, places=6)
        self.assertAlmostEqual(sum(merged_us.values()), 1.0, places=6)

        # A 股四子桶（25% 核A + 25% 核B + 25% 卫A + 25% 卫B）合并校验
        merged_a = stg.merge_tranche_weights(
            [
                (0.25, {"512480": 0.5, "515880": 0.5}),
                (0.25, {"512480": 0.5, "510300": 0.5}),
                (0.25, {"300308": 0.5, "688981": 0.5}),
                (0.25, {"300308": 0.5, "002371": 0.0}),
            ]
        )
        self.assertAlmostEqual(merged_a["512480"], 0.25, places=6)
        self.assertAlmostEqual(merged_a["515880"], 0.125, places=6)
        self.assertAlmostEqual(merged_a["510300"], 0.125, places=6)
        self.assertAlmostEqual(merged_a["300308"], 0.25, places=6)
        self.assertAlmostEqual(merged_a["688981"], 0.125, places=6)
        self.assertNotIn("002371", merged_a)

        with self.assertRaises(ValueError):
            stg.merge_tranche_weights([(-0.5, {"NVDA": 1.0})])
        with self.assertRaises(ValueError):
            stg.merge_tranche_weights([(0.5, {"NVDA": -0.2})])

    def test_combine_tranche_nav_curves_weighting_symmetry_and_dd_compression(self) -> None:
        """净值加权合成：精确验证归一化加权、交换子桶顺序对称性、日期错位报错与错峰回撤压缩。"""
        # 构造两条不同时回撤的净值曲线（A 在第 2 天回撤 20%，B 在第 4 天回撤 20%）
        curve_a = [
            ("2024-01-01", 3750.0),
            ("2024-01-02", 3000.0),  # -20%
            ("2024-01-03", 3750.0),
            ("2024-01-04", 3750.0),
            ("2024-01-05", 4500.0),  # +20%
        ]
        curve_b = [
            ("2024-01-01", 3750.0),
            ("2024-01-02", 3750.0),
            ("2024-01-03", 3750.0),
            ("2024-01-04", 3000.0),  # -20%
            ("2024-01-05", 4500.0),  # +20%
        ]

        comb_ab = stg.combine_tranche_nav_curves([(0.5, curve_a), (0.5, curve_b)], initial_capital=7500.0)
        comb_ba = stg.combine_tranche_nav_curves([(0.5, curve_b), (0.5, curve_a)], initial_capital=7500.0)
        self.assertEqual(comb_ab, comb_ba)
        self.assertEqual(
            [eq for _, eq in comb_ab],
            [7500.0, 6750.0, 7500.0, 6750.0, 9000.0],
        )

        # 回撤凸性验证：单子桶 MaxDD 均为 20%，错峰合成后 MaxDD 严格压缩至 10%
        risk_a = stg.compute_curve_return_and_risk(3750.0, curve_a)
        risk_comb = stg.compute_curve_return_and_risk(7500.0, comb_ab)
        self.assertAlmostEqual(risk_a["max_drawdown_pct"], 20.0, places=2)
        self.assertAlmostEqual(risk_comb["max_drawdown_pct"], 10.0, places=2)
        self.assertAlmostEqual(risk_comb["total_return_pct"], 20.0, places=2)

        # 不等权（60/40）验证：即使两条曲线初始本金不同，归一化加权仍精确
        curve_c = [("2024-01-01", 100.0), ("2024-01-02", 110.0)]
        curve_d = [("2024-01-01", 1000.0), ("2024-01-02", 900.0)]
        comb_cd = stg.combine_tranche_nav_curves([(0.6, curve_c), (0.4, curve_d)], initial_capital=10000.0)
        # 0.6 * 1.1 + 0.4 * 0.9 = 0.66 + 0.36 = 1.02 -> 10200.0
        self.assertEqual(comb_cd[1][1], 10200.0)

        # 日期不对齐必须报错
        with self.assertRaises(ValueError):
            stg.combine_tranche_nav_curves(
                [(0.5, [("2024-01-01", 100.0), ("2024-01-02", 101.0)]), (0.5, [("2024-01-01", 100.0), ("2024-01-03", 101.0)])],
                initial_capital=100.0,
            )

    def test_compute_turnover_and_cost_stats_exact_and_compounding_invariant(self) -> None:
        """换手率与费用统计：精确核对复利无关口径、期末虚拟结算剔除逻辑与下单天数计数。"""
        # 构造 126 个交易日（恰好 0.5 年，年化系数 = 252 / 126 = 2.0）
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-02", periods=126)]
        # 前半段净值 10,000，后半段翻倍至 20,000（验证复利无关换手口径）
        eq_curve = [(d, 10000.0 if i < 63 else 20000.0) for i, d in enumerate(dates)]

        trades = [
            # 交易 1：买入 5,000 / 10,000 = 0.5x，卖出 5,000 / 10,000 = 0.5x（共双边 1.0x），手续费买 2.5 + 卖 2.5 = 5.0
            us_bt.ClosedTrade(
                ticker="NVDA",
                side="long",
                entry_date=dates[5],
                exit_date=dates[25],
                entry_price=100.0,
                exit_price=100.0,
                notional_cost=5000.0,
                gross_pnl=0.0,
                fee=5.0,
                net_pnl=-5.0,
                return_pct=-0.1,
                hold_days=20.0,
                exit_reason="双周动量排名跌出Top3",
            ),
            # 交易 2：在净值翻倍（20,000）时买入 10,000 (= 0.5x)，期末虚拟结算（应排除卖出腿）
            us_bt.ClosedTrade(
                ticker="MSFT",
                side="long",
                entry_date=dates[80],
                exit_date=dates[-1],
                entry_price=200.0,
                exit_price=200.0,
                notional_cost=10000.0,
                gross_pnl=0.0,
                fee=10.0,
                net_pnl=-10.0,
                return_pct=-0.1,
                hold_days=45.0,
                exit_reason="期末按收盘结算",
            ),
        ]

        stats_excl = stg.compute_turnover_and_cost_stats(
            trades=trades,
            equity_curve=eq_curve,
            slippage_bps=5.0,
            buy_fee_rate=0.0005,
            exclude_virtual_end_exit=True,
        )
        # 剔除期末虚拟卖出：买 0.5 + 卖 0.5 + 买 0.5 = 1.5x；年化(×2) = 3.0x 双边 / 1.5x 单边
        self.assertAlmostEqual(stats_excl["annual_two_way_turnover_x"], 3.0, places=2)
        self.assertAlmostEqual(stats_excl["annual_one_way_turnover_x"], 1.5, places=2)
        # 实际执行费率：(2.5/10000 + 2.5/10000 + 5.0/20000) * 2 * 100% = 0.00075 * 2 * 100% = 0.150%
        self.assertAlmostEqual(stats_excl["annual_fee_drag_pct"], 0.15, places=3)
        # 滑点拖累：3.0 * 5bps = 0.150%
        self.assertAlmostEqual(stats_excl["annual_slippage_drag_pct"], 0.15, places=3)
        self.assertAlmostEqual(stats_excl["annual_total_friction_pct"], 0.30, places=3)
        self.assertEqual(stats_excl["rebal_exec_days"], 3)  # dates[5], dates[25], dates[80]
        self.assertAlmostEqual(stats_excl["rebal_exec_days_per_year"], 6.0, places=1)
        self.assertAlmostEqual(stats_excl["total_fee"], 15.0, places=2)

        stats_incl = stg.compute_turnover_and_cost_stats(
            trades=trades,
            equity_curve=eq_curve,
            slippage_bps=5.0,
            buy_fee_rate=0.0005,
            exclude_virtual_end_exit=False,
        )
        # 包含期末虚拟卖出后，总双边 = 2.0x -> 年化 4.0x
        self.assertAlmostEqual(stats_incl["annual_two_way_turnover_x"], 4.0, places=2)
        self.assertEqual(stats_incl["rebal_exec_days"], 4)

    def test_us_staggered_complementary_symmetry_and_unified_equivalence(self) -> None:
        """美股实验 A：验证全部 5 组互补对 (k, (k+5)%10) 与 ((k+5)%10, k) 严格对称，且单相位与原引擎完全一致。"""
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-02", periods=310)]
        # 构造带轮动切换的合成行情（前段 NVDA 领先，中段 SPY 回调破均线，后段 AAPL 反超）
        spy_c = _trend_with_vol(240, 300.0, 0.0018) + _trend_with_vol(25, 420.0, -0.009)[1:] + _trend_with_vol(46, 340.0, 0.005)[1:]
        nvda_c = _trend_with_vol(255, 50.0, 0.0045) + _trend_with_vol(56, 150.0, -0.002)[1:]
        aapl_c = _trend_with_vol(245, 80.0, 0.0020) + _trend_with_vol(66, 130.0, 0.0065)[1:]
        msft_c = _trend_with_vol(310, 120.0, 0.0028)
        googl_c = _trend_with_vol(310, 90.0, 0.0015)

        raw = {
            "SPY": _make_us_df(dates, spy_c),
            "NVDA": _make_us_df(dates, nvda_c),
            "AAPL": _make_us_df(dates, aapl_c),
            "MSFT": _make_us_df(dates, msft_c),
            "GOOGL": _make_us_df(dates, googl_c),
        }
        ind = us_bt.precompute_causal_us_indicators(raw, min_listed_days=65)
        fee_cfg = {"initial_capital": 7500.0, "fee_rate": 0.0005, "slippage_bps": 5.0}
        live_params = {"top_k": 3, "rebal_days": 10, "leverage": 1.0, "spy_ema_len": 60}
        cands = ["NVDA", "AAPL", "MSFT", "GOOGL"]

        exp = stg.run_experiment_a_us_window(ind, cands, dates, 205, 309, fee_cfg, live_params)
        self.assertEqual(len(exp["baseline_runs"]), 10)
        self.assertEqual(len(exp["staggered_all10"]), 10)
        self.assertEqual(len(exp["staggered_5pairs"]), 5)

        # 1) 互补相位严格对称性：(k, k+5) 与 (k+5, k) 逐日净值、绩效、换手、费用完全一致
        for k in range(5):
            r_fwd = exp["staggered_all10"][k]
            r_rev = exp["staggered_all10"][k + 5]
            self.assertEqual(r_fwd["canonical_pair"], r_rev["canonical_pair"])
            self.assertEqual(r_fwd["equity_curve"], r_rev["equity_curve"])
            self.assertEqual(r_fwd["total_return_pct"], r_rev["total_return_pct"])
            self.assertEqual(r_fwd["max_drawdown_pct"], r_rev["max_drawdown_pct"])
            self.assertEqual(r_fwd["profit_factor"], r_rev["profit_factor"])
            self.assertEqual(r_fwd["turnover_stats"], r_rev["turnover_stats"])

        # 2) 单账户多子桶引擎在单相位 [3] 下与原 run_us_rotation_backtest 逐日净值 100% 一致
        orig_3 = us_bt.run_us_rotation_backtest(
            ind, cands, dates, 205, 309, top_k=3, rebal_days=10, spy_ema_len=60, fee_cfg=fee_cfg, phase_offset=3
        )
        uni_3 = stg.run_us_unified_staggered_backtest(
            ind, cands, dates, 205, 309, fee_cfg, live_params, offsets=[3], weights=[1.0]
        )
        self.assertEqual(uni_3["equity_curve"], orig_3["equity_curve"])

        # 3) 单账户多子桶引擎在双相位 [2, 7] 与 [7, 2] 下完全对称
        uni_27 = stg.run_us_unified_staggered_backtest(
            ind, cands, dates, 205, 309, fee_cfg, live_params, offsets=[2, 7], weights=[0.5, 0.5]
        )
        uni_72 = stg.run_us_unified_staggered_backtest(
            ind, cands, dates, 205, 309, fee_cfg, live_params, offsets=[7, 2], weights=[0.5, 0.5]
        )
        self.assertEqual(uni_27["equity_curve"], uni_72["equity_curve"])
        self.assertEqual(uni_27["turnover_stats"], uni_72["turnover_stats"])

    def test_a_share_multi_tranche_equivalence_symmetry_t_plus_1_and_zero_lookahead(self) -> None:
        """A 股实验 B：验证与 run_v6_dual_bucket_backtest 逐分一致、零未来函数、T+1/停牌顺延、以及双方案互补对称性。"""
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-04", periods=190)]
        fee_cfg = {
            "initial_capital": 300000.0,
            "buy_fee_rate": 0.00025,
            "sell_fee_rate_stock": 0.00075,
            "sell_fee_rate_etf": 0.00025,
            "slippage_bps": 5.0,
        }
        core_meta = [
            {"code": "512480", "name": "半导体ETF", "asset_type": "etf", "sector": "半导体", "sector_group": "半导体"},
            {"code": "515880", "name": "通信ETF", "asset_type": "etf", "sector": "光通信", "sector_group": "光通信"},
            {"code": "512880", "name": "证券ETF", "asset_type": "etf", "sector": "金融", "sector_group": "金融"},
        ]
        sat_meta = [
            {"code": "300308", "name": "中际旭创", "asset_type": "stock", "sector": "光通信", "sector_group": "光通信"},
            {"code": "002281", "name": "光迅科技", "asset_type": "stock", "sector": "光通信", "sector_group": "光通信"},
            {"code": "688981", "name": "中芯国际", "asset_type": "stock", "sector": "半导体", "sector_group": "半导体"},
            {"code": "300750", "name": "宁德时代", "asset_type": "stock", "sector": "新能源", "sector_group": "新能源"},
        ]
        v6_params = {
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

        # 构造带中途转弱与单日停牌的合成行情
        bench_c = _trend_with_vol(135, 4.0, 0.0022) + _trend_with_vol(25, 5.2, -0.011)[1:] + _trend_with_vol(32, 4.0, 0.006)[1:]
        raw = {
            "510300": _make_a_df(dates, bench_c),
            "512480": _make_a_df(dates, _trend_with_vol(190, 1.0, 0.0042)),
            "515880": _make_a_df(dates, _trend_with_vol(190, 1.2, 0.0036)),
            "512880": _make_a_df(dates, _trend_with_vol(190, 0.9, 0.0025)),
            "300308": _make_a_df(dates, _trend_with_vol(190, 50.0, 0.0058), drop_indices=[146]),  # 模拟 1 天停牌
            "002281": _make_a_df(dates, _trend_with_vol(190, 30.0, 0.0050)),
            "688981": _make_a_df(dates, _trend_with_vol(190, 45.0, 0.0044)),
            "300750": _make_a_df(dates, _trend_with_vol(190, 180.0, 0.0030)),
        }
        ind = a_base.precompute_causal_indicators(raw)

        # 1) 基线配置与 backtest_a_share_v6_audit.run_v6_dual_bucket_backtest 逐分完全等价
        ref_v6 = a_v6.run_v6_dual_bucket_backtest(
            ind, core_meta, sat_meta, dates, 65, 175, fee_cfg,
            core_weight=0.50, core_top_k=3, core_rebal_days=10,
            sat_weight=0.50, sat_top_k=2, sat_rebal_days=20, sat_max_per_sector=1,
            bench_ema=60, bench_code="510300", core_offset=2, sat_offset=5, defensive_meta=None,
        )
        base_tranches = stg.build_a_share_scheme_tranches("baseline", 2, 5, v6_params)
        multi_base = stg.run_a_share_multi_tranche_backtest(
            ind, core_meta, sat_meta, dates, 65, 175, fee_cfg, base_tranches, bench_ema=60, bench_code="510300"
        )
        self.assertEqual(multi_base["equity_curve"], ref_v6["equity_curve"])
        self.assertEqual(len(multi_base["trades"]), len(ref_v6["trades"]))
        self.assertAlmostEqual(multi_base["total_fee"], ref_v6["total_fee"], places=2)
        self.assertTrue(all(t.exit_date > t.entry_date for t in multi_base["trades"]))  # 严格 T+1

        # 2) 零未来函数校验：篡改窗口末日（idx=155）后的行情，多子桶错峰净值完全不变
        raw_mut = {k: v.copy() for k, v in raw.items()}
        raw_mut["300308"].loc[raw_mut["300308"]["date"] > dates[155], ["open", "high", "low", "close"]] *= 0.1
        raw_mut["510300"].loc[raw_mut["510300"]["date"] > dates[155], ["open", "high", "low", "close"]] *= 0.2
        ind_mut = a_base.precompute_causal_indicators(raw_mut)

        p2_tr = stg.build_a_share_scheme_tranches("dual_staggered", 0, 2, v6_params)
        r_clean = stg.run_a_share_multi_tranche_backtest(ind, core_meta, sat_meta, dates, 65, 155, fee_cfg, p2_tr)
        r_mut = stg.run_a_share_multi_tranche_backtest(ind_mut, core_meta, sat_meta, dates, 65, 155, fee_cfg, p2_tr)
        self.assertEqual(r_clean["equity_curve"], r_mut["equity_curve"])

        # 3) 方案 1（仅卫星错峰）互补对称性：(c=2, s=5) 与 (c=2, s=15) 完全一致
        p1_a = stg.run_a_share_multi_tranche_backtest(
            ind, core_meta, sat_meta, dates, 65, 175, fee_cfg,
            stg.build_a_share_scheme_tranches("sat_staggered", 2, 5, v6_params),
        )
        p1_b = stg.run_a_share_multi_tranche_backtest(
            ind, core_meta, sat_meta, dates, 65, 175, fee_cfg,
            stg.build_a_share_scheme_tranches("sat_staggered", 2, 15, v6_params),
        )
        self.assertEqual(p1_a["equity_curve"], p1_b["equity_curve"])
        self.assertEqual(p1_a["turnover_stats"], p1_b["turnover_stats"])

        # 4) 方案 2（双桶均错峰）四重互补对称性：(2,5), (7,5), (2,15), (7,15) 全部完全一致
        p2_runs = [
            stg.run_a_share_multi_tranche_backtest(
                ind, core_meta, sat_meta, dates, 65, 175, fee_cfg,
                stg.build_a_share_scheme_tranches("dual_staggered", c_off, s_off, v6_params),
            )
            for c_off in (2, 7)
            for s_off in (5, 15)
        ]
        for other in p2_runs[1:]:
            self.assertEqual(p2_runs[0]["equity_curve"], other["equity_curve"])
            self.assertEqual(p2_runs[0]["turnover_stats"], other["turnover_stats"])

        # 5) 合并持仓权重快照校验：每日合并总仓位权重严格落在 [0, 1.01]
        for _, w_map in p2_runs[0]["merged_weight_snapshots"]:
            self.assertGreaterEqual(sum(w_map.values()), 0.0)
            self.assertLessEqual(sum(w_map.values()), 1.01)

    def test_summarize_phase_distribution_and_compression(self) -> None:
        """分布汇总与离散度压缩率计算：精确校验 Max-Min、IQR、最差 MaxDD 与压缩比例。"""
        def _fake_run(label: str, ret: float, dd: float, calmar: float, pf: float) -> dict:
            return {
                "phase_label": label,
                "total_return_pct": ret,
                "cagr_pct": ret / 2.0,
                "max_drawdown_pct": dd,
                "calmar": calmar,
                "profit_factor": pf,
                "sharpe": 1.0,
                "avg_unique_holdings": 3.0,
                "max_unique_holdings": 4,
                "turnover_stats": {
                    "annual_one_way_turnover_x": 4.0,
                    "annual_two_way_turnover_x": 8.0,
                    "annual_fee_drag_pct": 0.4,
                    "annual_total_friction_pct": 0.8,
                    "total_fee": 100.0,
                    "trade_count": 20,
                    "rebal_exec_days_per_year": 25.0,
                },
            }

        runs = [
            _fake_run("p0", 10.0, 20.0, 0.5, 1.2),
            _fake_run("p1", 20.0, 30.0, 0.7, 1.5),
            _fake_run("p2", 30.0, 40.0, 0.8, 1.8),
            _fake_run("p3", 40.0, 50.0, 0.9, 2.0),
        ]
        s = stg.summarize_phase_distribution(runs)
        self.assertEqual(s["worst_dd_pct"], 50.0)
        self.assertEqual(s["best_dd_pct"], 20.0)
        self.assertEqual(s["dd_range_pct"], 30.0)
        # numpy linear percentiles for [20, 30, 40, 50]: P25=27.5, P75=42.5 -> IQR=15.0
        self.assertAlmostEqual(s["dd_iqr_pct"], 15.0, places=2)
        self.assertAlmostEqual(stg.compression_pct(30.0, 15.0), 50.0, places=1)


if __name__ == "__main__":
    unittest.main()
