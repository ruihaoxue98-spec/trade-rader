import json
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import research.crypto_stress_test as st


def _make_4h_df(
    start_iso: str,
    n_bars: int,
    base_price: float = 100.0,
    drift: float = 0.0005,
    amp: float = 0.006,
    volume: float = 1000.0,
) -> pd.DataFrame:
    ts0 = int(pd.Timestamp(start_iso, tz="UTC").timestamp() * 1000)
    rows = []
    px = float(base_price)
    for i in range(n_bars):
        ts = ts0 + i * 4 * 3600_000
        d_str = pd.Timestamp(ts, unit="ms", tz="UTC").strftime("%Y-%m-%d")
        o = px
        c = px * (1.0 + drift + (amp if i % 2 == 0 else -amp * 0.4))
        h = max(o, c) * 1.008
        l = min(o, c) * 0.992
        rows.append(
            {
                "ts": ts,
                "date": d_str,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": float(volume),
                "confirm": 1,
            }
        )
        px = c
    return pd.DataFrame(rows)


def _resample_4h_to_1d(df4: pd.DataFrame) -> pd.DataFrame:
    d = df4.copy()
    g = d.groupby("date", sort=True)
    rows = []
    for dt_str, grp in g:
        rows.append(
            {
                "ts": int(pd.Timestamp(dt_str, tz="UTC").timestamp() * 1000),
                "date": dt_str,
                "open": float(grp["open"].iloc[0]),
                "high": float(grp["high"].max()),
                "low": float(grp["low"].min()),
                "close": float(grp["close"].iloc[-1]),
                "volume": float(grp["volume"].sum()),
                "confirm": 1,
            }
        )
    return pd.DataFrame(rows)


def _make_1h_from_4h(df4: pd.DataFrame, spike_idx: int = -1, drop_pct: float = 0.0) -> pd.DataFrame:
    rows = []
    for i, r in df4.iterrows():
        base_ts = int(r["ts"])
        for h in range(4):
            ts = base_ts + h * 3600_000
            o = float(r["open"])
            c = float(r["close"])
            vol = float(r["volume"]) / 4.0
            if i == spike_idx and h == 3 and drop_pct < 0:
                c = o * (1.0 + drop_pct)
                vol = float(r["volume"]) * 2.0
            rows.append(
                {
                    "ts": ts,
                    "open": o,
                    "high": max(o, c) * 1.002,
                    "low": min(o, c) * 0.998,
                    "close": c,
                    "volume": vol,
                }
            )
    return pd.DataFrame(rows)


def _make_funding(start_iso: str, n_periods: int, rate: float = 0.0001) -> pd.DataFrame:
    ts0 = int(pd.Timestamp(start_iso, tz="UTC").timestamp() * 1000)
    return pd.DataFrame(
        [
            {"funding_ts": ts0 + i * 8 * 3600_000, "funding_rate": float(rate)}
            for i in range(n_periods)
        ]
    )


class TestCryptoStressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = json.loads((Path(__file__).resolve().parent.parent / "config.json").read_text(encoding="utf-8"))

    def _build_synthetic_mkt(self, funding_rate: float = 0.0001) -> st.PrecomputedMarketData:
        btc4 = _make_4h_df("2024-01-01", 600, base_price=40000.0, drift=0.0010, amp=0.004, volume=5000.0)
        eth4 = _make_4h_df("2024-01-01", 600, base_price=2200.0, drift=0.0012, amp=0.005, volume=4000.0)
        # 在若干已预热柱子上制造放量阳线突破，确保稳定触发真实 monitor.evaluate_entry_signal
        for df4 in (btc4, eth4):
            for idx in (460, 490, 520, 550):
                prev_hi = float(df4.loc[idx - 20 : idx - 1, "high"].max())
                df4.loc[idx, "open"] = prev_hi * 0.998
                df4.loc[idx, "close"] = prev_hi * 1.022
                df4.loc[idx, "high"] = prev_hi * 1.024
                df4.loc[idx, "low"] = prev_hi * 0.995
                df4.loc[idx, "volume"] = float(df4["volume"].iloc[0]) * 3.0
                df4.loc[idx + 1, "open"] = prev_hi * 1.023
                # 若干根后制造止损触发，便于测试滑点与止损成本
                df4.loc[idx + 4, "low"] = prev_hi * 0.92
                df4.loc[idx + 4, "close"] = prev_hi * 0.95

        raw_4h = {"BTC-USDT-SWAP": btc4, "ETH-USDT-SWAP": eth4}
        raw_1d = {k: _resample_4h_to_1d(v) for k, v in raw_4h.items()}
        raw_1h = {k: _make_1h_from_4h(v, spike_idx=459, drop_pct=-0.05) for k, v in raw_4h.items()}
        funding = {k: _make_funding("2024-01-01", 400, rate=funding_rate) for k in raw_4h.keys()}
        return st.build_precomputed_market_data(
            raw_1d,
            raw_4h,
            raw_1h,
            funding,
            self.cfg,
            start_date_str="2024-03-10",
            end_date_str="2024-04-09",
        )

    def test_zero_lookahead_future_mutation_invariant(self) -> None:
        """修改切分日之后的未来行情，绝不影响切分日之前的信号与净值曲线。"""
        mkt1 = self._build_synthetic_mkt()
        btc4_mut = mkt1.ind_4h["BTC-USDT-SWAP"][["ts", "date", "open", "high", "low", "close", "volume", "confirm"]].copy()
        eth4_mut = mkt1.ind_4h["ETH-USDT-SWAP"][["ts", "date", "open", "high", "low", "close", "volume", "confirm"]].copy()
        cut_ts = int(pd.Timestamp("2024-03-28", tz="UTC").timestamp() * 1000)
        for dfm in (btc4_mut, eth4_mut):
            mask = dfm["ts"] >= cut_ts
            dfm.loc[mask, ["open", "high", "low", "close"]] *= 0.25

        raw_4h_m = {"BTC-USDT-SWAP": btc4_mut, "ETH-USDT-SWAP": eth4_mut}
        raw_1d_m = {k: _resample_4h_to_1d(v) for k, v in raw_4h_m.items()}
        raw_1h_m = {k: _make_1h_from_4h(v) for k, v in raw_4h_m.items()}
        funding_m = {k: _make_funding("2024-01-01", 400, rate=0.0001) for k in raw_4h_m.keys()}
        mkt2 = st.build_precomputed_market_data(
            raw_1d_m, raw_4h_m, raw_1h_m, funding_m, self.cfg,
            start_date_str="2024-03-10", end_date_str="2024-04-09",
        )

        r1 = st.run_crypto_stress_backtest(mkt1, st.StressParams(), "2024-03-10", "2024-03-26")
        r2 = st.run_crypto_stress_backtest(mkt2, st.StressParams(), "2024-03-10", "2024-03-26")
        self.assertEqual(r1["equity_curve"], r2["equity_curve"])
        self.assertEqual(r1["trade_count"], r2["trade_count"])

    def test_1h_circuit_breaker_blocks_entries_during_cooldown(self) -> None:
        """1H 放量急跌发生后，冷却窗口内因果屏蔽新多单，且熔断计数 > 0。"""
        mkt = self._build_synthetic_mkt()
        base = st.run_crypto_stress_backtest(mkt, st.StressParams(), "2024-03-10", "2024-04-09")
        cb_p = st.StressParams(
            name="cb_1h",
            cb_tf="1H",
            cb_scope="symbol",
            cb_block_side="long",
            cb_drop_pct=3.0,
            cb_vol_mult=2.0,
            cb_cooldown_hours=24,
        )
        cb_res = st.run_crypto_stress_backtest(mkt, cb_p, "2024-03-10", "2024-04-09")
        self.assertGreater(cb_res["cb_triggers"], 0)
        self.assertLessEqual(cb_res["trade_count"], base["trade_count"])

    def test_funding_filter_blocks_crowded_longs(self) -> None:
        """极端正资金费率下启用多单拥挤过滤应准确拦截多单入场。"""
        mkt_hot = self._build_synthetic_mkt(funding_rate=0.0008)  # +8 bps / 8h 极端正费率
        base = st.run_crypto_stress_backtest(mkt_hot, st.StressParams(), "2024-03-10", "2024-04-09")
        fr_p = st.StressParams(name="fr_cap", funding_mode="abs", funding_max_long=0.0003)
        fr_res = st.run_crypto_stress_backtest(mkt_hot, fr_p, "2024-03-10", "2024-04-09")
        self.assertEqual(fr_res["long_count"], 0)
        if base["long_count"] > 0:
            self.assertGreater(fr_res["filtered_by_funding"], 0)

    def test_vol_scaling_never_exceeds_one_and_respects_floor(self) -> None:
        """高波动缩放仅降仓不加杠杆（<= 1.0），且受底限 floor 保护。"""
        mkt = self._build_synthetic_mkt()
        mkt.btc_vol20_4h[:] = 1.20  # 120% 极端年化波动率
        vs_p = st.StressParams(name="vs", vol_scale_mode="btc_ann", vol_target=0.60, vol_floor=0.50)
        res = st.run_crypto_stress_backtest(mkt, vs_p, "2024-03-10", "2024-04-09")
        self.assertLessEqual(res["avg_vol_scale"], 1.0)
        self.assertGreaterEqual(res["avg_vol_scale"], 0.50)
        if res["trade_count"] > 0:
            self.assertAlmostEqual(res["avg_vol_scale"], 0.50, places=2)

    def test_stop_slippage_monotonic_cost(self) -> None:
        """止损滑点从 0.05% -> 0.30% -> 0.50% 升高时，止损滑点成本单调不减且净收益不增。"""
        mkt = self._build_synthetic_mkt()
        r05 = st.run_crypto_stress_backtest(mkt, st.StressParams(stop_slippage_pct=0.05), "2024-03-10", "2024-04-09")
        r30 = st.run_crypto_stress_backtest(mkt, st.StressParams(stop_slippage_pct=0.30), "2024-03-10", "2024-04-09")
        r50 = st.run_crypto_stress_backtest(mkt, st.StressParams(stop_slippage_pct=0.50), "2024-03-10", "2024-04-09")
        self.assertGreaterEqual(r30["total_stop_slip_cost"], r05["total_stop_slip_cost"])
        self.assertGreaterEqual(r50["total_stop_slip_cost"], r30["total_stop_slip_cost"])
        self.assertLessEqual(r50["final_equity"], r05["final_equity"] + 1e-6)

    def test_metrics_sharpe_and_spearman(self) -> None:
        eq = [(f"2024-01-{i+1:02d}", 7500.0 * (1.005 ** i)) for i in range(20)]
        m = st.compute_stress_metrics(7500.0, eq, [])
        self.assertGreater(m["cagr_pct"], 0.0)
        self.assertEqual(m["max_drawdown_pct"], 0.0)
        self.assertTrue(math.isfinite(m["sharpe"]))
        self.assertAlmostEqual(st.spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=5)
        self.assertAlmostEqual(st.spearman_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=5)


if __name__ == "__main__":
    unittest.main()
