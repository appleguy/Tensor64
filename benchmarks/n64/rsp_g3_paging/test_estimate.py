"""Focused decision-model checks; no hardware, emulator or assembler required."""
import argparse
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimate


def source_fixture():
    rows = []
    for mode, scalar, taken in (("generic", (0, 0, 0), (0, 0, 0)),
                                ("cached", (4, 4, 1), (0, 0, 1)),
                                ("wide", (3, 1, 2), (2, 1, 0))):
        row = {"mode": mode, "delay_slot_accounting": "fixture includes the source-accounted delay slots"}
        for unit, n, b in zip(estimate.UNITS, scalar, taken):
            row[f"removed_scalar_instructions_per_{unit}"] = n
            row[f"removed_taken_branches_per_{unit}"] = b
        rows.append(row)
    return {"schema_version": 1, "source_sha256": "0" * 64,
            "generated_sha256": "1" * 64, "branch_elision": rows}


def layout_fixture():
    return {"schema_version": 1, "abi_version": 1,
            "window": {"offset": 512, "size": 3584}, "resident": {"reserved_bytes": 512},
            "pages": [{"section": ".page_" + mode, "bytes": size} for mode, size in
                      (("generic", 2392), ("cached", 2328), ("wide", 2320))]}


class EstimateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.capture = json.loads(estimate.CAPTURE.read_text())
        cls.order, cls.counts, cls.enqueues = estimate.command_order(cls.capture)

    def test_captured_order_not_aggregate_shape_order(self):
        self.assertEqual((self.enqueues, len(self.order)), (180, 183))
        self.assertEqual(self.counts, {
            "cached": {"command": 143, "32row_chunk": 2948, "K64_group": 20512},
            "wide": {"command": 40, "32row_chunk": 640, "K64_group": 6720}})
        self.assertEqual(self.order[10]["matrix"], 12)  # sync Engram between layers
        self.assertEqual([r["matrix"] for r in self.order[-2:]], [10, 11])
        self.assertEqual([len(estimate.scheduled_loads(self.order, p))
                          for p in ("steady", "cold", "every_command")], [40, 41, 183])

    def test_attention_invalidates_both_baselines_without_double_counting(self):
        sites = estimate.attention_sites(self.order)
        self.assertEqual(len(sites), 20)
        loads = estimate.scheduled_loads(self.order, "steady", sites)
        self.assertEqual(len(loads), 60)
        self.assertEqual(sum(r["mode"] == "cached" for r in loads), 40)
        self.assertEqual(len(estimate.scheduled_loads(self.order, "every_command", sites)), 183)
        prices = {"generic": {"count_ticks": 100, "low_count_ticks": 90, "high_count_ticks": 110},
                  "cached": {"count_ticks": 80, "low_count_ticks": 70, "high_count_ticks": 90}}
        pair = [{"mode": "cached"}, {"mode": "cached"}]
        self.assertEqual(estimate.transfer_cost(prices, pair, 2, 0, 0),
                         {"count_ticks": -40, "low_count_ticks": -80, "high_count_ticks": 0})
        self.assertEqual(set(estimate.transfer_cost(prices, pair, 2, 1000, 0).values()), {0})

    def test_missing_enqueue_fails_instead_of_inventing_work(self):
        record = copy.deepcopy(self.capture)
        events = record["instrumented"]["timestamped_events"]
        events.pop(next(i for i, e in enumerate(events) if int(e["event"]) == 120))
        with self.assertRaises(ValueError):
            estimate.command_order(record)

    def test_lost_capture_and_geometry_mismatch_fail(self):
        for change in ("lost", "geometry"):
            record = copy.deepcopy(self.capture)
            if change == "lost":
                record["instrumented"]["group_meta"]["lost"] = "1"
            else:
                record["instrumented"]["matrix_counts"][0]["groups"] = "255"
            with self.assertRaises(ValueError):
                estimate.command_order(record)

    def test_same_unroll_counts_include_delay_slots_once(self):
        totals = estimate.elision(source_fixture(), self.counts)
        self.assertEqual(sum(t["scalar_instructions"] for t in totals.values()), 47076)
        self.assertEqual(sum(t["taken_branches"] for t in totals.values()), 21232)
        source = source_fixture()
        source["branch_elision"][0]["removed_scalar_instructions_per_command"] = 1
        with self.assertRaises(ValueError):
            estimate.elision(source, self.counts)

    def test_layout_fails_on_overflow_and_wrong_resident(self):
        self.assertEqual(estimate.page_sizes(layout_fixture())["cached"], 2328)
        for size in (3585, 3583, 0):
            layout = layout_fixture()
            layout["pages"][1]["bytes"] = size
            with self.assertRaises(ValueError):
                estimate.page_sizes(layout)
        layout = layout_fixture()
        layout["resident"]["reserved_bytes"] = 768
        with self.assertRaises(ValueError):
            estimate.page_sizes(layout)

    def test_v4_keeps_larger_apparatus_and_clock_domain(self):
        receipt = json.loads(estimate.V4.read_text())
        point = estimate.v4_price(receipt, 2304)
        self.assertEqual(point["count_ticks"], 511.5)  # median of two order-cell medians
        self.assertEqual((point["low_count_ticks"], point["high_count_ticks"]), (464, 559))
        self.assertEqual(estimate.v4_price(receipt, 2328)["bracketing_bytes"], [2304, 4096])
        receipt["tick_rate_hz"] = 62_500_000
        with self.assertRaises(ValueError):
            estimate.v4_price(receipt, 2304)

    def test_no_nonfinite_or_negative_sensitivity(self):
        for value in ("nan", "inf", "-1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                estimate.nonnegative(value)
        self.assertEqual(estimate.nonnegative("0"), 0)


if __name__ == "__main__":
    unittest.main()
