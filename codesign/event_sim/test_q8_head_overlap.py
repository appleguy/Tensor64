import unittest

from .q8_head_overlap import BAND_BYTES, PAGE_BYTES, layout, page_fragments, schedule


class HeadOverlap(unittest.TestCase):
    def test_startup_pairing_and_final_compute_keep_control_once_per_fill(self):
        serial = schedule(8, 90, 120, overlap=False, launch=2, join=3)
        concurrent = schedule(8, 90, 120, overlap=True, launch=2, join=3)
        self.assertEqual(serial["wall"], 8 * (90 + 120 + 2 + 3))
        self.assertEqual(concurrent["wall"], serial["wall"] - 7 * 90)
        fills = concurrent["fills"]
        self.assertEqual([row["slot"] for row in fills], [0, 1] * 4)
        self.assertEqual([row["exposed_wait"] for row in fills], [90] + [0] * 7)
        for current, following in zip(fills, fills[1:]):
            self.assertEqual(following["launch"] + 2, current["compute_start"])
            self.assertGreaterEqual(following["acknowledged"], current["compute_end"])
        self.assertEqual(fills[-1]["compute_end"], concurrent["wall"])

    def test_slower_join_and_uncontended_final_drain(self):
        run = schedule(2, 90, 120, overlap=True,
                       concurrent_pi_extra=70, concurrent_compute_extra=10)
        self.assertEqual(run["fills"][-1]["exposed_wait"], 30)
        self.assertEqual(run["wall"], 90 + 160 + 120)
        self.assertEqual(schedule(1, 90, 120, overlap=True, concurrent_pi_extra=70)["wall"], 210)

    def test_dense_layout_pays_page_crossings_only_in_requests(self):
        head = layout(250)
        self.assertEqual(head["padded_requests"], 250)
        self.assertEqual(head["dense_requests"], 446)
        self.assertEqual(head["padding_bytes"], 6_656_000)
        self.assertEqual(head["payload_bytes"], 26_112_000)
        for band in range(250):
            parts = page_fragments(band, aligned=False)
            self.assertEqual(sum(parts), BAND_BYTES)
            self.assertLessEqual((band * BAND_BYTES) % PAGE_BYTES + parts[0], PAGE_BYTES)
            self.assertTrue(all(part % 2048 == 0 for part in parts))
        self.assertEqual(page_fragments(1, aligned=False), (26_624, 77_824))
