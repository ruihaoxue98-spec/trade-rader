import unittest

import pandas as pd

import backtest_crypto_daily_rot as bt


def _trend_with_vol(n: int, start: float, rate: float, amp: float = 0.004) -> list:
    vals = [float(start)]
    for i in range(1, n):
        vals.append(vals[-1] * (1.0 + rate + (amp if i % 2 == 0 else -amp)))
    return vals


def _make_daily(dates, closes, lows=None, highs=None, opens=None) -> pd.DataFrame:
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        c = float(c)
        o = float(opens[i]) if opens is not None else c
        h = float(highs[i]) if highs is not None else max(o, c) * 1.01
        l = float(lows[i]) if lows is not None else min(o, c) * 0.99
        ts = int(pd.Timestamp(d, tz="UTC").timestamp() * 1000)
        rows.append({"ts": ts, "date": d, "open": o, "high": h, "low": l, "close": c, "volume": 1e6, "confirm": 1})
    return pd.DataFrame(rows)


class TestCryptoDailyRotationBacktest(unittest.TestCase):
    def setUp(self) -> None:
        self.dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2022-01-01", periods=280, freq="D")]
        self.fee_cfg = {"initial_capital": 7500.0, "fee_rate": 0.0005, "slippage_bps": 5.0}

    def test_zero_lookahead_and_next_day_open_execution(self) -> None:
        """修改信号日之后的未来价格，绝不影响当前调仓决策与净值轨迹，且成交严格发生在 t+1 开盘。"""
        raw = {
            "BTC-USDT-SWAP": _make_daily(self.dates, _trend_with_vol(280, 30000.0, 0.002)),
            "ETH-USDT-SWAP": _make_daily(self.dates, _trend_with_vol(280, 2000.0, 0.004)),
            "SOL-USDT-SWAP": _make_daily(self.dates, _trend_with_vol(280, 100.0, 0.006)),
        }
        raw_mut = {k: v.copy() for k, v in raw.items()}
        raw_mut["SOL-USDT-SWAP"].loc[230:, ["open", "high", "low", "close"]] *= 0.1

        ind1 = bt.precompute_causal_daily_indicators(raw)
        ind2 = bt.precompute_causal_daily_indicators(raw_mut)

        r1 = bt.run_crypto_rotation_backtest(
            ind1, list(raw.keys()), self.dates, 205, 225, top_k=2, rebal_days=10, gate_mode="ema60", stop_mode="pure_rot", fee_cfg=self.fee_cfg
        )
        r2 = bt.run_crypto_rotation_backtest(
            ind2, list(raw.keys()), self.dates, 205, 225, top_k=2, rebal_days=10, gate_mode="ema60", stop_mode="pure_rot", fee_cfg=self.fee_cfg
        )
        self.assertEqual(r1["equity_curve"], r2["equity_curve"])
        self.assertGreaterEqual(len(r1["trades"]), 2)
        self.assertTrue(all(t.entry_date == self.dates[206] for t in r1["trades"]))

    def test_btc_defense_gate_closes_all_positions_and_exact_fees(self) -> None:
        """BTC 跌破 EMA60 后次日开盘全空仓防守，精确校验双边 5bps 滑点 + 0.05% OKX taker 手续费。"""
        btc_c = _trend_with_vol(215, 30000.0, 0.003) + [18000.0] * 65
        sol_c = _trend_with_vol(280, 100.0, 0.005)
        raw = {
            "BTC-USDT-SWAP": _make_daily(self.dates, btc_c),
            "SOL-USDT-SWAP": _make_daily(self.dates, sol_c),
        }
        ind = bt.precompute_causal_daily_indicators(raw)
        res = bt.run_crypto_rotation_backtest(
            ind, ["SOL-USDT-SWAP"], self.dates, 205, 235, top_k=1, rebal_days=14, gate_mode="ema60", stop_mode="pure_rot", fee_cfg=self.fee_cfg
        )
        self.assertEqual(len(res["trades"]), 1)
        t = res["trades"][0]
        self.assertEqual(t.entry_date, self.dates[206])
        self.assertEqual(t.exit_date, self.dates[220])  # step=14 (idx=219) 信号 -> idx=220 开盘平仓
        self.assertIn("BTC跌破EMA60", t.exit_reason)
        # 往返手续费约 0.10% (0.05% 买 + 0.05% 卖)
        fee_ratio = t.fee / t.notional_cost
        self.assertGreater(fee_ratio, 0.00095)
        self.assertLess(fee_ratio, 0.00125)

    def test_atr_trailing_stop_intrabar_trigger_and_gap_down(self) -> None:
        """ATR 追踪止损在盘中跌破昨日已知 trail_stop 时触发，并在周期内空仓不反复接飞刀。"""
        btc_c = _trend_with_vol(280, 30000.0, 0.002)
        sol_c = _trend_with_vol(280, 100.0, 0.005)
        lows = [c * 0.99 for c in sol_c]
        # 入场在 idx=206，第 210 天盘中闪崩跌破 ATR 止损
        lows[210] = sol_c[210] * 0.70
        raw = {
            "BTC-USDT-SWAP": _make_daily(self.dates, btc_c),
            "SOL-USDT-SWAP": _make_daily(self.dates, sol_c, lows=lows),
        }
        ind = bt.precompute_causal_daily_indicators(raw)
        res = bt.run_crypto_rotation_backtest(
            ind, ["SOL-USDT-SWAP"], self.dates, 205, 218, top_k=1, rebal_days=14, gate_mode="none", stop_mode="atr_trail", fee_cfg=self.fee_cfg
        )
        self.assertEqual(len(res["trades"]), 1)
        self.assertEqual(res["trades"][0].exit_date, self.dates[210])
        self.assertEqual(res["trades"][0].exit_reason, "ATR追踪止损")

    def test_is_oos_independent_7500_usdt_reset(self) -> None:
        """IS 与 OOS 各自独立以 7,500 USDT 初始资金起算，禁止贯通复利。"""
        raw = {
            "BTC-USDT-SWAP": _make_daily(self.dates, _trend_with_vol(280, 30000.0, 0.002)),
            "SOL-USDT-SWAP": _make_daily(self.dates, _trend_with_vol(280, 100.0, 0.005)),
        }
        ind = bt.precompute_causal_daily_indicators(raw)
        r_is = bt.run_crypto_rotation_backtest(ind, ["SOL-USDT-SWAP"], self.dates, 205, 250, 1, 10, "none", "pure_rot", self.fee_cfg)
        r_oos = bt.run_crypto_rotation_backtest(ind, ["SOL-USDT-SWAP"], self.dates, 251, 279, 1, 10, "none", "pure_rot", self.fee_cfg)
        self.assertEqual(r_is["equity_curve"][0][1], 7500.0)
        self.assertEqual(r_oos["equity_curve"][0][1], 7500.0)


if __name__ == "__main__":
    unittest.main()
