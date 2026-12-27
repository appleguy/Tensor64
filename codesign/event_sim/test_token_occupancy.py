"""Small hand-computable schedules for intervals and source ownership."""
import unittest

from .token_occupancy import analyze, disjoint, gaps, intersect, owners, peak, union


def page():
    live = dict(kind="temp_lease", start=1, end=10, cart=0, bytes=131072)
    job = dict(kind="sd_job_envelope", start=1, end=4, layer=0, key=4, cart=0,
               file_sector=0, sectors=256, visible_by=5, job=8, useful=True)
    pi = dict(kind="pi", start=6, end=10, wire_start=7, wire_end=9, layer=0,
              rank=0, band=0, slot=0, key=4, cart=0, file_sector=0, bytes=52224,
              weight_sector=0, ack_sectors=102, head=9, head_required=9,
              rdram_slot_offset=0, overlap="sync")
    consume = dict(kind="expert_consumer", start=10, end=14, layer=0, rank=0, key=4,
                   band=0, local_band=0, slot=0)
    return [live, job, pi, consume]


class OccupancyTest(unittest.TestCase):
    def test_empty_touching_and_overlapping_intervals(self):
        self.assertEqual(union([(3, 5), (5, 7), (2, 2), (4, 6)]), [(3, 7)])
        self.assertEqual(gaps([(0, 4), (9, 15)], 2, 11), [(4, 9)])
        self.assertEqual(intersect([(1, 4), (9, 15)], [(4, 7), (8, 10)]), [(9, 10)])
        self.assertEqual(peak([(1, 4, 5), (4, 6, 3), (4, 4, 30)]), 5)
        with self.assertRaises(ValueError):
            disjoint([(1, 4), (3, 8)])

    def test_reservation_is_not_service(self):
        events = page() + [dict(kind="host_gap", start=0, end=14, additive=True)]
        result = analyze(dict(clock_hz=1000, runs={"a": dict(wall=14, events=events,
            layers=[dict(demand_start=5, demand_count=9)])}))["metrics"]
        self.assertEqual(result["a_pi_reserved_ms"], 4)
        self.assertEqual(result["a_pi_service_known_ms"], 2)
        self.assertEqual(result["a_pi_after_service_ms"], 1)
        self.assertEqual(result["a_pi_free_host_gap_ms"], 5)
        self.assertEqual(result["a_destination_peak"], 1)
        self.assertEqual(result["a_pi_source_sd_job_envelope_bytes"], 52224)

    def test_reused_slot_and_unobserved_job(self):
        for i, updates in [(0, dict(end=9)), (1, dict(job=9)), (1, dict(visible_by=7)),
                           (2, dict(cart=512)), (2, dict(head_required=10)),
                           (2, dict(rdram_slot_offset=512)), (3, dict(slot=1)),
                           (3, dict(start=9))]:
            events = page()
            events[i].update(updates)
            with self.subTest(update=updates), self.assertRaises(ValueError):
                owners(events)

    def test_upper_join_never_advances_a_hole(self):
        live, job, pi, consumer = page()
        high = dict(pi, start=6, end=7, weight_sector=2, cart=1024, file_sector=2,
                    rdram_slot_offset=1024, bytes=51200, ack_sectors=0, overlap="high")
        low = dict(pi, start=8, bytes=1024)
        events = [live, job, low, high, consumer]
        self.assertEqual(owners(events)["high_first"], 1)
        high["ack_sectors"] = 102
        with self.assertRaisesRegex(ValueError, "ACK"):
            owners(events)

    def test_publish_cannot_overwrite_unjoined_scratch(self):
        _, job, pi, consume = page()
        previous = dict(job, kind="sd_service", job=63, rank=0, start=1, end=3, sectors=144)
        new = dict(previous, job=64, rank=1, key=2, start=11, end=14)
        first = dict(kind="demand_publish", start=0, end=1, tail=64, ring_cuts=[[63,1]])
        second = dict(first, start=8, end=10, tail=65, ring_cuts=[[0,1]])
        events = [first, previous, dict(pi, head=64, head_required=64), consume, second, new]
        self.assertEqual(owners(events)["checked_scratch_jobs"], 2)
        second["end"] = 9
        with self.assertRaisesRegex(ValueError, "still live"):
            owners(events)
        second.update(end=10, ring_cuts=[[64,1]])
        with self.assertRaisesRegex(ValueError, "ring wrap"):
            owners(events)


if __name__ == "__main__":
    unittest.main()
