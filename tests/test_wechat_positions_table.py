import json
import unittest
from pathlib import Path
from unittest.mock import patch

import monitor


class TestWeChatPositionsTable(unittest.TestCase):
    def test_snapshot_table_with_live_portfolio(self) -> None:
        pf = {
            "a_share": {
                "initial_capital": 300000.0,
                "cash": 1800.0,
                "realized_pnl": 0.0,
                "positions": {
                    "000333": {
                        "market": "a_share", "name": "美的集团", "side": "long",
                        "entry_price": 94.57, "last_price": 94.2, "trail_stop": 93.39,
                        "be_moved": False, "partial_tp_done": False,
                        "margin_used": 105000.0, "leverage": 1.0, "unrealized_pnl": -410.81,
                    },
                    "000858": {
                        "market": "a_share", "name": "五 粮 液", "side": "long",
                        "entry_price": 77.5, "last_price": 76.5, "trail_stop": 76.55,
                        "be_moved": False, "partial_tp_done": False,
                        "margin_used": 88200.0, "leverage": 1.0, "unrealized_pnl": -1138.06,
                    },
                },
            },
            "okx": {
                "initial_capital": 7500.0,
                "cash": 6251.35,
                "realized_pnl": -524.25,
                "positions": {
                    "META-USDT-SWAP": {
                        "market": "okx_us_stock", "name": "META", "side": "long",
                        "entry_price": 727.74, "last_price": 733.26, "trail_stop": 730.53,
                        "be_moved": True, "partial_tp_done": True,
                        "margin_used": 724.4, "leverage": 5.0, "unrealized_pnl": 27.47,
                    },
                },
            },
        }
        lines = monitor.format_positions_snapshot_lines(pf)
        text = "\n".join(lines)
        self.assertIn("### 当前持仓与盈亏明细", text)
        self.assertIn("| 市场 | 标的(方向) | 成本 → 现价 | 止损位 | 浮盈亏(收益%) |", text)
        # 名称中的空格应被清洗（如 "五 粮 液" -> "五粮液"）
        self.assertIn("五粮液(多)", text)
        self.assertIn("美的集团(多)", text)
        # OKX 半仓锁盈标记
        self.assertIn("META(多5x·余半)", text)
        self.assertIn("🔒", text)

    def test_snapshot_table_when_empty_positions(self) -> None:
        pf = {
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {"initial_capital": 7500.0, "cash": 7500.0, "realized_pnl": 0.0, "positions": {}},
        }
        text = "\n".join(monitor.format_positions_snapshot_lines(pf))
        self.assertIn("当前空仓", text)
        self.assertNotIn("| 市场 |", text)

    def test_send_wechat_push_appends_table_without_mutating_caller_lines(self) -> None:
        pf = {
            "a_share": {"initial_capital": 300000.0, "cash": 300000.0, "realized_pnl": 0.0, "positions": {}},
            "okx": {
                "initial_capital": 7500.0,
                "cash": 6500.0,
                "realized_pnl": 100.0,
                "positions": {
                    "BTC-USDT-SWAP": {
                        "market": "okx_crypto",
                        "name": "BTC",
                        "side": "short",
                        "entry_price": 50000.0,
                        "last_price": 49000.0,
                        "trail_stop": 49800.0,
                        "be_moved": True,
                        "partial_tp_done": True,
                        "margin_used": 1000.0,
                        "leverage": 3.0,
                        "unrealized_pnl": 60.0,
                    }
                },
            },
        }
        orig_lines = ["- 测试正文"]
        captured = {}

        def fake_post(url, json=None, timeout=10):
            captured["payload"] = json

            class DummyResp:
                status_code = 200

                @staticmethod
                def json():
                    return {"code": 200}

            return DummyResp()

        with patch.dict("os.environ", {"PUSHPLUS_TOKEN": "dummy-token"}), \
             patch.object(monitor.requests, "post", side_effect=fake_post):
            monitor.send_wechat_push("测试标题", orig_lines, portfolio=pf)

        # 不得修改调用方传入的 lines 列表（防止污染 weekly_report.md）
        self.assertEqual(orig_lines, ["- 测试正文"])
        content = captured["payload"]["content"]
        self.assertIn("- 测试正文", content)
        self.assertIn("BTC(空3x·余半)", content)
        self.assertIn("+60.00 U (+6.00%)", content)
        self.assertIn("🔒", content)


if __name__ == "__main__":
    unittest.main()
