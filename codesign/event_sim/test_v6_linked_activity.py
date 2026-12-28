"""Small independent clocks for PI occupancy and successor checks."""
import unittest

from .v6_linked_activity import MS, inspect, next_state, service_rates


class ActivityTests(unittest.TestCase):
    def test_partition_without_assuming_head_wire(self):
        # Deliberately interleave out-of-order events.
        data = dict(wall=20, wall_terms={"body": 10, "packet_head": 10},
                    events=[dict(kind="pi", start=14, end=18, bytes=6),
                            dict(kind="pi", start=3, end=10, bytes=5, wire_bytes=4,
                                 wire_start=4, wire_end=8),
                            dict(kind="sd_service", start=6, end=11),
                            dict(kind="embedding", start=0, end=1)])
        result = inspect(data)
        self.assertEqual(result["pi_bytes"], 10)
        lanes = result["lanes"]
        for name, count in (("pi_wire", 4), ("pi_setup", 1), ("pi_held", 2),
                            ("pi_service_unknown", 4), ("pi_unlocated", 1),
                            ("pi_outside", 8), ("pi_idle_known", 11),
                            ("pi_wire_in_sd_envelope", 2)):
            self.assertAlmostEqual(lanes[name]["ms"], count * MS)
        self.assertEqual(lanes["pi_idle_known"]["runs"], 3)
        self.assertEqual(result["modeled_service"]["body_16"]["payload_bytes"], 4)
        data["events"][0]["start"] = 9
        with self.assertRaisesRegex(ValueError, "overlapping"):
            inspect(data)

    def test_slot_and_observed_source(self):
        p = dict(layer=2, band=1, head=8, wire_end=4)
        nxt = dict(layer=2, rank=1, band=2, slot=0, head_required=9)
        users = {(2, 0): dict(band=0, end=5)}
        self.assertEqual(next_state(p, nxt, users), "needs_observation")
        nxt["head_required"] = 8
        self.assertEqual(next_state(p, nxt, users), "slot_held")
        p["wire_end"] = 5
        self.assertEqual(next_state(p, nxt, users), "source_and_slot")
        nxt["layer"] = 3
        self.assertEqual(next_state(p, nxt, users), "boundary")
        self.assertEqual(next_state(p, None, users), "boundary")

    def test_split_same_slot_is_one_band(self):
        base = dict(kind="pi", bytes=10, slot=0, rank=0, layer=0, band=0,
                    head_required=3, head=3)
        result = inspect(dict(wall=10, wall_terms={"sync_pi":10}, events=[
            dict(base, start=5, end=8, wire_start=5, wire_end=8, part=0),
            dict(base, start=0, end=5, wire_start=0, wire_end=2, part=1),
            dict(kind="expert_consumer", layer=0, band=0, start=8, end=10)]))
        self.assertEqual(result["next_counts"], {"source_and_slot":1, "same_band":1})

    def test_rate_charges_wire_and_counts_payload_once(self):
        arms = [dict(wire_start=2, wire_end=2+n, bytes=1000, wire_bytes=500, rank=0)
                for n in (250, 500)]
        row = service_rates(arms)["expert_16"]
        self.assertAlmostEqual(row["MBps"], 1 / (750 * MS))
        self.assertAlmostEqual(row["median_MBps"], 0.75 / (500 * MS))


if __name__ == "__main__":
    unittest.main()
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.20.7
