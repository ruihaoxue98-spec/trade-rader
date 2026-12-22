import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

import monitor


class TestAShareEnhancements(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = monitor.load_config()

    def test_filter_hot_stocks_quality_and_anti_junk_rules(self) -> None:
        targets = {
            "002281": {
                "code": "002281",
                "name": "光迅科技",
                "asset_type": "stock",
                "source_tag": "核心自选",
            }
        }
        rows = [
            # 合法高成长科技龙头（高 PE 应保留）
            {
                "code": "688256",
                "name": "寒武纪",
                "trade": "922.90",
                "amount": "2185000000",
                "mktcap": "58040000",  # 5804 亿
                "per": "187.2",
                "changepercent": "0.85",
            },
            # 合法大盘白马（成交额最高应排第一）
            {
                "code": "300750",
                "name": "宁德时代",
                "trade": "210.77",
                "amount": "3076000000",
                "mktcap": "97530000",
                "per": "13.1",
                "changepercent": "1.20",
            },
            # 已在核心自选里，不应覆盖
            {
                "code": "002281",
                "name": "光迅科技",
                "trade": "105.00",
                "amount": "5000000000",
                "mktcap": "8000000",
                "per": "40.0",
                "changepercent": "2.00",
            },
            # 亏损股（PE <= 0）应剔除
            {
                "code": "600588",
                "name": "用友网络",
                "trade": "12.00",
                "amount": "741600000",
                "mktcap": "3078700",
                "per": "-21.97",
                "changepercent": "2.50",
            },
            # 市值不足 300 亿应剔除
            {
                "code": "600606",
                "name": "小盘样例",
                "trade": "10.00",
                "amount": "500000000",
                "mktcap": "2500000",  # 250 亿
                "per": "18.0",
                "changepercent": "2.00",
            },
            # ST 垃圾股应剔除
            {
                "code": "600001",
                "name": "*ST样例",
                "trade": "5.00",
                "amount": "500000000",
                "mktcap": "5000000",
                "per": "15.0",
                "changepercent": "2.00",
            },
            # 追高 > 6% 应剔除
            {
                "code": "300450",
                "name": "先导智能",
                "trade": "32.00",
                "amount": "1500000000",
                "mktcap": "5160000",
                "per": "30.5",
                "changepercent": "7.80",
            },
            # 跌幅/涨幅不足 0.5% 应剔除
            {
                "code": "002371",
                "name": "北方华创",
                "trade": "548.00",
                "amount": "1682000000",
                "mktcap": "39940000",
                "per": "71.8",
                "changepercent": "0.10",
            },
            # 北交所应剔除
            {
                "code": "920001",
                "name": "北交样例",
                "trade": "20.00",
                "amount": "500000000",
                "mktcap": "4000000",
                "per": "20.0",
                "changepercent": "2.00",
            },
            # 成交额不足 1 亿应剔除
            {
                "code": "600938",
                "name": "低成交样例",
                "trade": "30.00",
                "amount": "50000000",
                "mktcap": "143110000",
                "per": "11.7",
                "changepercent": "1.50",
            },
        ]

        added = monitor._filter_hot_stocks(rows, self.cfg, targets)
        self.assertEqual(added, 2)
        self.assertEqual(targets["002281"]["source_tag"], "核心自选")
        self.assertIn("300750", targets)
        self.assertIn("688256", targets)
        self.assertEqual(targets["300750"]["asset_type"], "stock")
        self.assertIn("沪深300活跃龙头", targets["300750"]["source_tag"])
        # 验证按成交额排序，300750 先于 688256 插入
        keys = list(targets.keys())
        self.assertLess(keys.index("300750"), keys.index("688256"))
        for bad in ("600588", "600606", "600001", "300450", "002371", "920001", "600938"):
            self.assertNotIn(bad, targets)

    def test_same_slot_volume_eliminates_first_hour_skew(self) -> None:
        # 构造 15 个交易日 × 4 根 60m K 线（10:30=3000, 11:30/14:00/15:00=1000）
        rows = []
        base_day = datetime(2026, 11, 2, tzinfo=monitor.BJ_TZ)
        slots = [(10, 30, 3000.0), (11, 30, 1000.0), (14, 0, 1000.0), (15, 0, 1000.0)]
        price = 100.0
        for d in range(15):
            day = base_day + timedelta(days=d)
            for hh, mm, vol in slots:
                ts_ms = int(day.replace(hour=hh, minute=mm).timestamp() * 1000)
                price += 0.1
                rows.append(
                    {
                        "ts": ts_ms,
                        "open": price - 0.1,
                        "high": price + 0.2,
                        "low": price - 0.2,
                        "close": price,
                        "volume": vol,
                    }
                )
        # 最后一日 10:30 保持平常量 3000；14:00 显著放量至 1600（相对同时段 1.6x，但低于混算全天均量 ~1500 的 1.2x）
        rows[-4]["volume"] = 3000.0
        rows[-2]["volume"] = 1600.0
        df = pd.DataFrame(rows)

        ind_mixed = monitor.compute_indicators(df, self.cfg, same_slot_vol=False)
        ind_slot = monitor.compute_indicators(df, self.cfg, same_slot_vol=True)

        # 混算均量下：10:30 虚高 (~2.0x)，14:00 被压制 (< 1.2x)
        mixed_1030_ratio = ind_mixed.iloc[-4]["volume"] / ind_mixed.iloc[-4]["vol_sma"]
        mixed_1400_ratio = ind_mixed.iloc[-2]["volume"] / ind_mixed.iloc[-2]["vol_sma"]
        self.assertGreater(mixed_1030_ratio, 1.8)
        self.assertLess(mixed_1400_ratio, 1.2)

        # 同时段均量下：平量 10:30 回归 ~1.0x，放量 14:00 准确识别为 > 1.4x
        slot_1030_ratio = ind_slot.iloc[-4]["volume"] / ind_slot.iloc[-4]["vol_sma"]
        slot_1400_ratio = ind_slot.iloc[-2]["volume"] / ind_slot.iloc[-2]["vol_sma"]
        self.assertAlmostEqual(slot_1030_ratio, 1.0, places=2)
        self.assertGreater(slot_1400_ratio, 1.4)

    def test_calc_support_resistance_filters_micro_noise_symmetrically(self) -> None:
        # 构造 40 根 K 线：price=100, atr=1.5
        # 放置一个距现价仅 +0.4% (100.4) 的毛刺高点和一个距现价 -0.4% (99.6) 的毛刺低点，
        # 以及真正的波段压力位 103.5 (+2.33 ATR) 和波段支撑位 96.5 (-2.33 ATR)
        n = 40
        highs = np.full(n, 100.0)
        lows = np.full(n, 100.0)
        highs[10] = 103.5  # 真压力位 (> 1.0 ATR)
        highs[25] = 100.4  # 毛刺高点 (< 1.0 ATR)
        lows[15] = 96.5    # 真支撑位 (> 1.0 ATR)
        lows[30] = 99.6    # 毛刺低点 (< 1.0 ATR)
        df = pd.DataFrame({"high": highs, "low": lows})

        sup, res = monitor.calc_support_resistance(df, price=100.0, atr=1.5, min_atr_dist=1.0)
        self.assertEqual(res, 103.5)
        self.assertEqual(sup, 96.5)

        # 确认若上方确实存在 >= 1.0 ATR 的近压力位 (101.8)，仍会被识别用于 RR 约束
        highs2 = np.full(n, 100.0)
        lows2 = np.full(n, 100.0)
        highs2[12] = 101.8  # +1.2 ATR
        lows2[18] = 98.2    # -1.2 ATR
        df2 = pd.DataFrame({"high": highs2, "low": lows2})
        sup2, res2 = monitor.calc_support_resistance(df2, price=100.0, atr=1.5, min_atr_dist=1.0)
        self.assertEqual(res2, 101.8)
        self.assertEqual(sup2, 98.2)

    def test_discover_a_share_targets_graceful_degradation(self) -> None:
        mock_hs300 = [
            {
                "code": "300750",
                "name": "宁德时代",
                "trade": "210.0",
                "amount": "3000000000",
                "mktcap": "97000000",
                "per": "13.0",
                "changepercent": "1.5",
            }
        ]
        with patch.object(monitor, "_fetch_hs300_spot_sina", return_value=mock_hs300), \
             patch.object(monitor, "run_with_timeout", side_effect=RuntimeError("etf mock fail")):
            targets = monitor.discover_a_share_targets(self.cfg)
        codes = {t["code"] for t in targets}
        self.assertIn("002281", codes)
        self.assertIn("300750", codes)


if __name__ == "__main__":
    unittest.main()
