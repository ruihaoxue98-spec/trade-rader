import copy
import csv
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

import dashboard
import monitor


STEP_4H_MS = 4 * 3600_000
REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_4h_df(bars, start_dt=None) -> pd.DataFrame:
    if start_dt is None:
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
    start_ms = int(start_dt.timestamp() * 1000)
    rows = []
    for i, item in enumerate(bars):
        c = float(item["close"])
        o = float(item.get("open", c))
        spread = float(item.get("spread", c * 0.002))
        h = float(item.get("high", max(o, c) + spread * 0.5))
        l = float(item.get("low", min(o, c) - spread * 0.5))
        v = float(item.get("volume", 1000.0))
        confirm = int(item.get("confirm", 0 if i == len(bars) - 1 else 1))
        rows.append(
            {
                "ts": start_ms + i * STEP_4H_MS,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "confirm": confirm,
            }
        )
    return pd.DataFrame(rows)


class TestV603StopAuditFixes(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = monitor.load_config()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.pf_patch = mock.patch.object(monitor, "PORTFOLIO_PATH", self.tmp_path / "paper_portfolio.json")
        self.csv_patch = mock.patch.object(monitor, "TRADES_CSV_PATH", self.tmp_path / "trades_history.csv")
        self.push_patch = mock.patch.object(monitor, "send_wechat_push")
        self.pf_patch.start()
        self.csv_patch.start()
        self.mock_push = self.push_patch.start()

    def tearDown(self) -> None:
        self.pf_patch.stop()
        self.csv_patch.stop()
        self.push_patch.stop()
        self.tmpdir.cleanup()

    def _make_crypto_portfolio(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        init_stop: float,
        entry_dt: datetime,
        last_checked_ts: int,
        stop_updated_ts=None,
        be_moved: bool = False,
        trail_stop=None,
        notional: float = 3000.0,
        margin: float = 1000.0,
    ) -> dict:
        eff_stop = init_stop if trail_stop is None else trail_stop
        pos = {
            "market": "okx_crypto",
            "name": symbol.split("-")[0],
            "asset_type": "perp",
            "side": side,
            "entry_tag": "买点A-顺势回踩" if side == "long" else "空点B-放量破位",
            "entry_time": entry_dt.isoformat(),
            "last_checked_ts": last_checked_ts,
            "entry_price": entry_price,
            "last_price": entry_price,
            "extreme_price": entry_price,
            "adverse_price": entry_price,
            "init_stop": init_stop,
            "trail_stop": eff_stop,
            "init_risk": abs(entry_price - init_stop),
            "be_moved": be_moved,
            "partial_tp_done": False,
            "step_lock_level": 0,
            "notional": notional,
            "margin_used": margin,
            "leverage": 3.0,
            "unrealized_pnl": 0.0,
            "entry_rr": 2.0,
        }
        if stop_updated_ts is not None:
            pos["stop_updated_ts"] = stop_updated_ts
        return {
            "created_at": entry_dt.isoformat(),
            "updated_at": entry_dt.isoformat(),
            "last_weekly_report_week": "",
            "pending_trades": [],
            "signal_history": {},
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {
                "initial_capital": 7500.0,
                "cash": 6500.0,
                "realized_pnl": 0.0,
                "positions": {symbol: pos},
            },
        }

    def _read_trades(self):
        csv_path = self.tmp_path / "trades_history.csv"
        self.assertTrue(csv_path.exists(), "trades_history.csv should be written on close")
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    # ==================== 1. 跳空穿过止损后反弹按触发棒开盘价结算（多空对称） ====================
    def test_gap_through_stop_then_bounce_fills_at_hit_bar_open_long(self) -> None:
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)

        pf = self._make_crypto_portfolio(
            symbol="SOL-USDT-SWAP",
            side="long",
            entry_price=100.0,
            init_stop=95.0,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
            stop_updated_ts=bar34_ts,
        )
        base_bars = [{"close": 100.0, "open": 100.0, "spread": 1.0, "confirm": 1} for _ in range(35)]
        # Bar 35（第一根击穿棒）：跳空低开 91.0 < 95.0，盘中探底 90.0 后反弹收 97.5
        # Bar 36（第二根击穿棒）：开盘 93.0 < 95.0（应忽略，以第一根击穿棒 open=91.0 为准）
        # Bar 37（实时）：反弹至 98.5 > 95.0
        bars = base_bars + [
            {"open": 91.0, "low": 90.0, "high": 98.0, "close": 97.5, "confirm": 1},
            {"open": 93.0, "low": 92.0, "high": 99.0, "close": 98.0, "confirm": 1},
            {"open": 98.0, "low": 97.8, "high": 99.0, "close": 98.5, "confirm": 0},
        ]
        df = _make_4h_df(bars, start_dt=start_dt)
        closed = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=37 * 4 + 1)):
            monitor.manage_open_position(pf, "okx", "SOL-USDT-SWAP", df, self.cfg, closed)

        self.assertNotIn("SOL-USDT-SWAP", pf["okx"]["positions"])
        self.assertIn("SOL-USDT-SWAP", closed)
        trades = self._read_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["exit_category"], "初始硬止损")
        self.assertAlmostEqual(float(trades[0]["exit_price"]), 91.0, places=6)

    def test_gap_through_stop_then_pullback_fills_at_hit_bar_open_short(self) -> None:
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)

        pf = self._make_crypto_portfolio(
            symbol="SOL-USDT-SWAP",
            side="short",
            entry_price=100.0,
            init_stop=105.0,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
            stop_updated_ts=bar34_ts,
        )
        base_bars = [{"close": 100.0, "open": 100.0, "spread": 1.0, "confirm": 1} for _ in range(35)]
        # Bar 35（第一根击穿棒）：跳空高开 109.0 > 105.0，冲高 110.0 后回落收 103.0
        # Bar 36（第二根击穿棒）：开盘 107.0 > 105.0（应以第一根 open=109.0 为准）
        # Bar 37（实时）：回落至 102.0 < 105.0
        bars = base_bars + [
            {"open": 109.0, "high": 110.0, "low": 102.0, "close": 103.0, "confirm": 1},
            {"open": 107.0, "high": 108.0, "low": 101.0, "close": 102.5, "confirm": 1},
            {"open": 102.5, "high": 103.0, "low": 101.5, "close": 102.0, "confirm": 0},
        ]
        df = _make_4h_df(bars, start_dt=start_dt)
        closed = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=37 * 4 + 1)):
            monitor.manage_open_position(pf, "okx", "SOL-USDT-SWAP", df, self.cfg, closed)

        self.assertNotIn("SOL-USDT-SWAP", pf["okx"]["positions"])
        self.assertIn("SOL-USDT-SWAP", closed)
        trades = self._read_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["exit_category"], "初始硬止损")
        self.assertAlmostEqual(float(trades[0]["exit_price"]), 109.0, places=6)

    # ==================== 2. 止损优先于鱼尾止盈 ====================
    def test_stop_hit_takes_priority_over_fishtail_exit(self) -> None:
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)

        # 场景 A：盘中已击穿硬止损 95.0 后反弹到 103.0（+3% > 1.5% 鱼尾门槛），同棒满足 fishtail_exit
        pf = self._make_crypto_portfolio(
            symbol="BTC-USDT-SWAP",
            side="long",
            entry_price=100.0,
            init_stop=95.0,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
            stop_updated_ts=bar34_ts,
        )
        base_bars = [{"close": 100.0, "open": 100.0, "spread": 1.0, "confirm": 1} for _ in range(35)]
        bars = base_bars + [
            {"open": 99.0, "low": 94.0, "high": 104.0, "close": 103.0, "confirm": 1},
            {"open": 103.0, "low": 102.5, "high": 103.5, "close": 103.0, "confirm": 0},
        ]
        df = _make_4h_df(bars, start_dt=start_dt)
        closed = set()

        with (
            mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=36 * 4 + 1)),
            mock.patch.object(monitor, "check_fishtail", return_value=(True, "高位放量长上影")),
        ):
            monitor.manage_open_position(pf, "okx", "BTC-USDT-SWAP", df, self.cfg, closed)

        self.assertNotIn("BTC-USDT-SWAP", pf["okx"]["positions"])
        trades = self._read_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["exit_category"], "初始硬止损")
        self.assertEqual(trades[0]["exit_reason"], "初始硬止损")
        self.assertAlmostEqual(float(trades[0]["exit_price"]), 95.0, places=6)

        # 场景 B：已移动锁盈至 104.0，现价回落至 103.5（仍盈利 +3.5% > 1.5%）且同棒触发鱼尾 -> 仍须按吊灯移动止盈平仓
        pf_trail = self._make_crypto_portfolio(
            symbol="ETH-USDT-SWAP",
            side="long",
            entry_price=100.0,
            init_stop=95.0,
            trail_stop=104.0,
            be_moved=True,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
            stop_updated_ts=bar34_ts,
        )
        bars_b = base_bars + [
            {"open": 104.5, "low": 103.0, "high": 105.0, "close": 103.5, "confirm": 0},
        ]
        df_b = _make_4h_df(bars_b, start_dt=start_dt)
        closed_b = set()

        with (
            mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=35 * 4 + 1)),
            mock.patch.object(monitor, "check_fishtail", return_value=(True, "极端超买滞涨")),
        ):
            monitor.manage_open_position(pf_trail, "okx", "ETH-USDT-SWAP", df_b, self.cfg, closed_b)

        self.assertNotIn("ETH-USDT-SWAP", pf_trail["okx"]["positions"])
        trades_after = self._read_trades()
        self.assertEqual(len(trades_after), 2)
        self.assertEqual(trades_after[-1]["exit_category"], "吊灯移动止盈")
        self.assertEqual(trades_after[-1]["exit_reason"], "吊灯移动止盈")

    # ==================== 3. 新已完成 K 线真实 high/low 纳入 extreme_price 并激活山寨回撤锁 ====================
    def test_new_closed_bar_high_low_updates_extreme_price_and_activates_alt_lock(self) -> None:
        start_dt = datetime(2026, 12, 10, 0, 0, tzinfo=monitor.BJ_TZ)
        start_ms = int(start_dt.timestamp() * 1000)
        bar34_ts = start_ms + 34 * STEP_4H_MS
        entry_dt = start_dt + timedelta(hours=33 * 4 + 1)
        base_bars = [{"close": 100.0, "open": 100.0, "spread": 15.0, "confirm": 1} for _ in range(35)]

        # 多单：Bar 35 收盘回落到 110.0（+10% < 15%），但盘中 high 触及 120.0（+20% >= 15%）
        # 现价 110.0 仍高于新锁利线 120.0 * 0.90 = 108.0 -> 必须更新 extreme_price=120.0 并激活 trail_stop=108.0
        pf_long = self._make_crypto_portfolio(
            symbol="SOL-USDT-SWAP",
            side="long",
            entry_price=100.0,
            init_stop=85.0,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
            stop_updated_ts=bar34_ts,
        )
        bars_long = base_bars + [
            {"open": 102.0, "low": 101.0, "high": 120.0, "close": 110.0, "confirm": 1},
            {"open": 110.0, "low": 109.5, "high": 111.0, "close": 110.0, "confirm": 0},
        ]
        df_long = _make_4h_df(bars_long, start_dt=start_dt)
        closed_long = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=36 * 4 + 1)):
            monitor.manage_open_position(pf_long, "okx", "SOL-USDT-SWAP", df_long, self.cfg, closed_long)

        self.assertIn("SOL-USDT-SWAP", pf_long["okx"]["positions"])
        pos_l = pf_long["okx"]["positions"]["SOL-USDT-SWAP"]
        self.assertAlmostEqual(pos_l["extreme_price"], 120.0, places=6)
        self.assertTrue(pos_l["be_moved"])
        self.assertAlmostEqual(pos_l["trail_stop"], 108.0, places=6)

        # 空单对称：Bar 35 收盘反弹到 87.0（+13% < 15%），但盘中 low 触及 80.0（+20% >= 15%）
        # 现价 87.0 仍低于新锁利线 80.0 * 1.10 = 88.0 -> 必须更新 extreme_price=80.0 并激活 trail_stop=88.0
        pf_short = self._make_crypto_portfolio(
            symbol="SOL-USDT-SWAP",
            side="short",
            entry_price=100.0,
            init_stop=115.0,
            entry_dt=entry_dt,
            last_checked_ts=bar34_ts,
            stop_updated_ts=bar34_ts,
        )
        bars_short = base_bars + [
            {"open": 98.0, "high": 99.0, "low": 80.0, "close": 87.0, "confirm": 1},
            {"open": 87.0, "high": 87.5, "low": 86.5, "close": 87.0, "confirm": 0},
        ]
        df_short = _make_4h_df(bars_short, start_dt=start_dt)
        closed_short = set()

        with mock.patch.object(monitor, "now_bj", return_value=start_dt + timedelta(hours=36 * 4 + 1)):
            monitor.manage_open_position(pf_short, "okx", "SOL-USDT-SWAP", df_short, self.cfg, closed_short)

        self.assertIn("SOL-USDT-SWAP", pf_short["okx"]["positions"])
        pos_s = pf_short["okx"]["positions"]["SOL-USDT-SWAP"]
        self.assertAlmostEqual(pos_s["extreme_price"], 80.0, places=6)
        self.assertTrue(pos_s["be_moved"])
        self.assertAlmostEqual(pos_s["trail_stop"], 88.0, places=6)

    # ==================== 4. 前端挂单弹窗安全/一致性 & README 口径校验 ====================
    def test_order_guide_html_rotation_and_crypto_guardrails(self) -> None:
        docs_dir = REPO_ROOT / "docs"
        html_text = (docs_dir / "index.html").read_text(encoding="utf-8")
        css_path = docs_dir / "assets" / "app.css"
        js_path = docs_dir / "assets" / "app.js"
        self.assertTrue(css_path.is_file(), "缺少 docs/assets/app.css")
        self.assertTrue(js_path.is_file(), "缺少 docs/assets/app.js")
        self.assertIn('<link rel="stylesheet" href="assets/app.css">', html_text)
        self.assertIn('<script src="assets/app.js"></script>', html_text)
        inline_styles = [
            b for b in re.findall(r"<style[^>]*>(.*?)</style>", html_text, flags=re.DOTALL | re.I) if b.strip()
        ]
        inline_scripts = [
            b for b in re.findall(r"<script[^>]*>(.*?)</script>", html_text, flags=re.DOTALL | re.I) if b.strip()
        ]
        self.assertEqual(inline_styles, [], "docs/index.html 不应包含残余内联 <style> 样式块")
        self.assertEqual(inline_scripts, [], "docs/index.html 不应包含残余内联 <script> 脚本块")

        css_text = css_path.read_text(encoding="utf-8")
        js_code = js_path.read_text(encoding="utf-8")
        combined = "\n".join([html_text, css_text, js_code])

        # 1) 静态校验：关键防呆与轮动退出说明
        for token in (
            "策略主循环不对美股/A股轮动仓执行盘中 -15% 机械止损",
            "SPY 连续 2 日跌破 EMA60",
            "A 股现货严格 T+1",
            "OKX 原生移动单不回看激活前历史高点，补挂请直接将当前保护线设为普通止损单",
            "逐仓模式",
            "卖出平多",
            "买入平空",
            "Reduce-Only",
            "只减仓",
            "任一触发后需及时撤销另一单",
        ):
            self.assertIn(token, combined, f"前端静态文件缺少预期文案: {token}")

        # 2) 使用 Node.js 真实执行 openOrderGuideModal，验证 4 种典型仓位的渲染输出
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "需要 node 用于 JS 语法与弹窗渲染校验")

        pf = {
            "created_at": "2026-12-18T14:00:00+08:00",
            "updated_at": "2026-12-29T09:00:00+08:00",
            "a_share": {
                "initial_capital": 300000.0,
                "cash": 250000.0,
                "realized_pnl": 0.0,
                "positions": {
                    "512480": {
                        "market": "a_share",
                        "name": "半导体ETF",
                        "side": "long",
                        "entry_tag": "A-核心ETF双周轮动",
                        "source_tag": "A-Core-ETF-Rot",
                        "entry_price": 1.0,
                        "last_price": 1.06,
                        "init_stop": 0.85,
                        "trail_stop": 0.85,
                        "margin_used": 50000.0,
                        "notional": 50000.0,
                        "unrealized_pnl": 3000.0,
                    }
                },
            },
            "okx": {
                "initial_capital": 7500.0,
                "cash": 2500.0,
                "realized_pnl": 0.0,
                "positions": {
                    "NVDA-USDT-SWAP": {
                        "market": "okx_us_stock",
                        "name": "NVDA",
                        "side": "long",
                        "entry_tag": "US-D4双周动量轮动",
                        "source_tag": "US-D4-MomRot",
                        "entry_price": 150.0,
                        "last_price": 156.0,
                        "init_stop": 127.5,
                        "trail_stop": 127.5,
                        "leverage": 1.0,
                        "margin_used": 1200.0,
                        "notional": 1200.0,
                        "unrealized_pnl": 48.0,
                    },
                    "DOGE-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "DOGE",
                        "side": "long",
                        "entry_tag": "买点B-放量突破",
                        "entry_price": 0.2,
                        "last_price": 0.24,
                        "extreme_price": 0.25,
                        "init_stop": 0.18,
                        "trail_stop": 0.225,
                        "init_risk": 0.02,
                        "last_atr": 0.008,
                        "be_moved": True,
                        "step_lock_level": 2,
                        "leverage": 3.0,
                        "margin_used": 600.0,
                        "notional": 1800.0,
                        "unrealized_pnl": 360.0,
                    },
                    "BTC-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "BTC",
                        "side": "short",
                        "entry_tag": "空点B-放量破位",
                        "entry_price": 80000.0,
                        "last_price": 76000.0,
                        "extreme_price": 75000.0,
                        "init_stop": 82000.0,
                        "trail_stop": 78000.0,
                        "init_risk": 2000.0,
                        "last_atr": 1200.0,
                        "be_moved": True,
                        "step_lock_level": 2,
                        "leverage": 3.0,
                        "margin_used": 1000.0,
                        "notional": 3000.0,
                        "unrealized_pnl": 150.0,
                    },
                },
            },
        }
        payload = dashboard.build_dashboard_payload(pf, [], [])
        pos_map = {p["symbol"]: p for p in payload["positions"]}

        # 先直接对 docs/assets/app.js 做 node --check
        chk = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, timeout=15)
        self.assertEqual(chk.returncode, 0, f"node --check failed:\n{chk.stderr}")

        # 在沙箱 VM 中加载脚本并运行 openOrderGuideModal
        runner = self.tmp_path / "render_check.js"
        runner.write_text(
            """
            const fs = require('fs');
            const vm = require('vm');
            const code = fs.readFileSync(process.argv[2], 'utf8');
            const positions = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
            const elements = {};
            function makeEl(id) {
              return {
                id,
                innerHTML: '',
                textContent: '',
                style: {},
                dataset: {},
                classList: { add() {}, remove() {} },
                addEventListener() {},
                querySelectorAll() { return []; },
                querySelector() { return null; },
              };
            }
            const sandbox = {
              console,
              Math,
              Number,
              String,
              Boolean,
              Array,
              Object,
              Set,
              Date,
              JSON,
              RegExp,
              Promise,
              setTimeout: () => 0,
              clearTimeout: () => {},
              location: { hostname: 'localhost' },
              localStorage: { getItem: () => null, setItem: () => {} },
              navigator: {},
              window: { matchMedia: () => ({ matches: false }) },
              getComputedStyle: () => ({ getPropertyValue: () => '#000' }),
              document: {
                documentElement: { getAttribute: () => 'light', setAttribute: () => {} },
                getElementById(id) {
                  if (!elements[id]) elements[id] = makeEl(id);
                  return elements[id];
                },
                querySelectorAll() { return []; },
                addEventListener() {},
              },
              fetch: () => Promise.resolve({ ok: false, status: 404 }),
            };
            // Replace auto bootstrap call loadAll() so script loads cleanly
            const safeCode = code.replace(/loadAll\\(\\);\\s*$/, '');
            vm.createContext(sandbox);
            vm.runInContext(safeCode, sandbox);
            const out = {};
            for (const [sym, pos] of Object.entries(positions)) {
              sandbox.openOrderGuideModal(pos);
              out[sym] = {
                title: elements['og-title'].innerHTML,
                body: elements['og-body'].innerHTML,
              };
            }
            process.stdout.write(JSON.stringify(out));
            """,
            encoding="utf-8",
        )
        pos_json = self.tmp_path / "positions.json"
        pos_json.write_text(json.dumps(pos_map, ensure_ascii=False), encoding="utf-8")
        run_res = subprocess.run(
            [node_bin, str(runner), str(js_path), str(pos_json)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(run_res.returncode, 0, f"node render_check failed:\n{run_res.stderr}")
        rendered = json.loads(run_res.stdout)

        # A 股轮动：不得出现 OKX 实盘挂单操作步骤、不得诱导挂 -15% 止损单、不显示 R 倍数阶梯参考表
        a_body = rendered["512480"]["body"]
        self.assertNotIn("OKX 实盘挂单操作步骤", a_body)
        self.assertIn("A 股现货轮动管理与退出说明", a_body)
        self.assertIn("策略主循环不对美股/A股轮动仓执行盘中 -15% 机械止损", a_body)
        self.assertIn("A 股现货严格 T+1", a_body)
        self.assertNotIn("普通止损单", a_body)
        self.assertNotIn("R 倍数阶梯参考表", a_body)

        # 美股轮动：明确说明不挂 -15% 止损、含 SPY 连续 2 日跌破 EMA60 提前防守、防周末薄盘插针
        us_body = rendered["NVDA-USDT-SWAP"]["body"]
        self.assertIn("策略主循环不对美股/A股轮动仓执行盘中 -15% 机械止损", us_body)
        self.assertIn("SPY 连续 2 日跌破 EMA60", us_body)
        self.assertIn("薄盘插针扫损", us_body)
        self.assertNotIn("普通止损单", us_body)
        self.assertNotIn("R 倍数阶梯参考表", us_body)

        # 山寨币做多（已激活 alt_activated=True）：含 1.2R/2R/3R 参考价、OKX 不回看高点提示、逐仓/卖出平多/Reduce-Only/双单撤销提示
        alt_body = rendered["DOGE-USDT-SWAP"]["body"]
        self.assertIn("OKX 实盘挂单操作步骤", alt_body)
        self.assertIn("1.2R 保本", alt_body)
        self.assertIn("2R 锁 1R", alt_body)
        self.assertIn("3R 锁 2R", alt_body)
        self.assertIn("OKX 原生移动单不回看激活前历史高点，补挂请直接将当前保护线设为普通止损单", alt_body)
        self.assertIn("逐仓模式", alt_body)
        self.assertIn("卖出平多", alt_body)
        self.assertIn("Reduce-Only", alt_body)
        self.assertIn("只减仓", alt_body)
        self.assertIn("任一触发后需及时撤销另一单", alt_body)

        # 主流币做空：含 逐仓模式、买入平空、Reduce-Only、只减仓、双单撤销提示
        btc_body = rendered["BTC-USDT-SWAP"]["body"]
        self.assertIn("OKX 实盘挂单操作步骤", btc_body)
        self.assertIn("逐仓模式", btc_body)
        self.assertIn("买入平空", btc_body)
        self.assertIn("Reduce-Only", btc_body)
        self.assertIn("只减仓", btc_body)
        self.assertIn("任一触发后需及时撤销另一单", btc_body)

    def test_readme_okx_margin_cap_and_altcoin_exit_consistency(self) -> None:
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("共享总保证金上限 `60%`", readme_text)
        self.assertNotIn("共享总保证金上限 `85%`", readme_text)
        self.assertIn("浮盈 >= 15% 后 10% 回撤锁利", readme_text)


if __name__ == "__main__":
    unittest.main()
