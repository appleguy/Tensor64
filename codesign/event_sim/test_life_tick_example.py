"""LifeTick sample: dependency correctness, double-buffer lifetime, provenance."""
import unittest

from .life_tick_example import build_life_tasks, example_spec
from .resource_dag_cli import evaluate_spec


class LifeExampleTests(unittest.TestCase):
    def test_overlap_versus_serial(self):
        serial, _ = evaluate_spec(example_spec(8, overlap=False))
        overlap, _ = evaluate_spec(example_spec(8, overlap=True))
        self.assertEqual(serial["makespan_ticks"], 336)
        self.assertEqual(overlap["makespan_ticks"], 280)
        self.assertLess(overlap["makespan_ticks"], serial["makespan_ticks"])
        self.assertEqual(overlap["evidence"], "SIM-UNVALIDATED")
        self.assertIn("have not been independently calibrated", " ".join(
            overlap["assumptions"]).lower())

    def test_packet_lifetime_and_join_order(self):
        result, _ = evaluate_spec(example_spec(30))
        by_name = {t["name"]: t for t in result["task_spans"]}
        for i in range(30):
            pack = by_name[f"pack:{i}"]
            dma_in = by_name[f"dma_in:{i}"]
            rsp = by_name[f"rsp:{i}"]
            dma_out = by_name[f"dma_out:{i}"]
            scatter = by_name[f"scatter:{i}"]
            self.assertLessEqual(pack["end"], dma_in["start"])
            self.assertLessEqual(dma_in["end"], rsp["start"])
            self.assertLessEqual(rsp["end"], dma_out["start"])
            self.assertLessEqual(dma_out["end"], scatter["start"])
            if i:
                previous = by_name[f"scatter:{i-1}"]
                self.assertLessEqual(previous["end"], dma_in["start"])
            if i >= 2:
                # Buffer slot i%2 can be reused after tile i-2 scatters.
                previous_slot = by_name[f"scatter:{i-2}"]
                self.assertLessEqual(previous_slot["end"], pack["start"])
        self.assertTrue(all(0 <= frac <= 1 for frac
                            in result["resource_utilization"].values()))

    def test_invalid_timings_rejected(self):
        for count in (0, -1, 3.5, True):
            with self.assertRaises(ValueError):
                build_life_tasks(count, 1, 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            build_life_tasks(4, -1, 1, 1, 1, 1)

    def test_no_extra_buffers_or_rdp_in_first_client(self):
        src = example_spec(4)
        self.assertEqual(set(src["capacities"]),
                         {"cpu", "rsp", "sp_dma", "rdram"})
        self.assertEqual(len(src["tasks"]), 20)
        self.assertTrue(all(s["name"].startswith((
            "pack:", "dma_in:", "rsp:", "dma_out:", "scatter:"))
            for s in src["tasks"]))


if __name__ == "__main__":
    unittest.main()
