import unittest

from .v8_tick_workload import AttentionFoldSlope, decode_kv_length, simulate
from ..tick_e2e.inventory import Quantity


class V8AttentionTest(unittest.TestCase):
    def test_decode_prices_current_row_and_holds_old_entry_point(self):
        plan = {
            "schema": "tick-packed-reader-plan-v1", "layer": 1, "position_ids": [0],
            "experts": [], "combine_predecessor": "route_and_prepare",
        }
        model = AttentionFoldSlope(26, 36, 1_704_924, "fixture")
        anchor = Quantity(200_000, "cp0_tick", "fixture", "single-layer fold")
        live = decode_kv_length(25, 11)
        self.assertEqual(live, 36)
        self.assertEqual(model.delta_ticks(live, 26), 1_704_924)

        def price(operation, binding):
            if operation == "attention_fold":
                return model.price_layer(binding, 26, anchor)
            return Quantity(1, "cp0_tick", "fixture", "test")

        result = simulate(plan, price, identity="test", decode_position=live - 1,
                          resource_attribution=True)
        fold = result["timeline"][0]
        self.assertEqual(fold["binding"]["kv_length"], 36)
        self.assertEqual(fold["binding"]["logical_kv_read_bytes"], 36 * 1024)
        self.assertEqual(fold["end"], 342_077)
        self.assertEqual(result["timeline"][1]["start"], fold["end"])
        self.assertEqual(result["resource_attribution"]["overlap"], 0)
        self.assertEqual(simulate(plan, price, identity="legacy")["makespan_ticks"], 2)


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
