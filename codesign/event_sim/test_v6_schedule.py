import unittest

from .image_c_sd import EXPERT_BYTES, PI_PAGE_BYTES
from .v6_schedule import BUNDLE, K144, PAGE, Service, fragments, memory, replay


class PrefixReplay(unittest.TestCase):
    def setUp(self):
        self.service = Service("fixture", tuple(900 * n for n in K144) * 4, (103,) * 40,
                               (60_000,) * 112, (71_000,) * 4, (1600,) * 7, {}, 159, 51)

    def test_logical_bytes_and_page_cuts(self):
        for prefix in (0, PAGE, 2 * PAGE, BUNDLE):
            hot = PI_PAGE_BYTES * 10 + (512 if prefix == BUNDLE else 0)
            consumed = 0
            for band in fragments(prefix, hot, 0):
                for address, size, fence in band:
                    pinned = consumed < prefix * 512
                    self.assertEqual(address, (hot if pinned else 0) + consumed)
                    self.assertEqual(fence == 0, pinned)
                    self.assertLessEqual(address % PI_PAGE_BYTES + size, PI_PAGE_BYTES)
                    consumed += size
            self.assertEqual(consumed, EXPERT_BYTES)

    def test_prefix_fence_and_scratch_reuse(self):
        for prefix in (0, PAGE, 2 * PAGE):
            sources = [(prefix, PI_PAGE_BYTES * 10)] + [(0, 0)] * 3
            for partial in (False, True):
                plan = replay(self.service, sources, 0, partial=partial, detail=True)
                events = plan["events"]
                posts = [e for e in events if e["kind"] == "post"]
                self.assertEqual([p["jobs"] for p in posts], [10-prefix//PAGE, 6, 4, 6, 4, 6, 4])
                self.assertGreaterEqual(posts[1]["head"], 8)
                self.assertGreaterEqual(posts[1]["previous_ack"], 1424)
                self.assertEqual(posts[2]["previous_ack"], BUNDLE)
                sd = [e for e in events if e["kind"] == "sd"]
                self.assertEqual(sd[0]["sector"], prefix)
                self.assertEqual(sd[0]["cart"], prefix * 512)
                self.assertEqual(sum(e["sectors"] for e in sd), 4*BUNDLE - prefix)
                pi_end = 0
                for event in events:
                    if event["kind"] in ("head", "post", "pi"):
                        self.assertGreaterEqual(event["start"], pi_end)
                        pi_end = event["end"]
                    if event["kind"] == "pi":
                        self.assertGreaterEqual(event["head"], event["required"])
                    if event["kind"] == "head" and event["after"]:
                        self.assertLessEqual(sd[event["after"] - 1]["visible"],
                                             (event["start"] + event["end"]) // 2)

    def test_alternating_hot_ranks_and_no_sd(self):
        for mask in range(16):
            sources = [(BUNDLE if mask & (1 << i) else 0, (i + 1) * EXPERT_BYTES)
                       for i in range(4)]
            counts = replay(self.service, sources, 0)["count"]
            self.assertEqual(counts["descriptors"], (4 - mask.bit_count()) * 10)
        self.assertEqual(counts["last_head"], 0)

    def test_discontiguous_ab_prefix_and_observed_handoff(self):
        p = PI_PAGE_BYTES
        sources = [(2*PAGE, (12*p, 14*p)), (2*PAGE, (13*p, 15*p)), (0,0), (0,0)]
        plan = replay(self.service, sources, 0, detail=True)
        by_kind = lambda k: [e for e in plan["events"] if e["kind"] == k]
        posts = by_kind("post")
        self.assertEqual([s["jobs"] for s in posts], [8,4,4,6,4,6,4])
        self.assertEqual([s["first"]+8 for s in posts], [8,16,20,24,30,34,40])
        self.assertEqual([s["sector"] for s in by_kind("sd") if s["rank"]==1],
                         [512,656,912,1168,1424,1680,1936,2192])
        for i, head in zip((1,3,5), (8,16,24)):
            self.assertGreaterEqual(posts[i]["head"], head)
            self.assertGreaterEqual(posts[i]["previous_ack"], 1424)
            self.assertEqual(posts[i+1]["previous_ack"], BUNDLE)
        for rank in (0,1):
            seq = [e for e in by_kind("pi") if e["band"]//28 == rank]
            self.assertEqual([seq[j]["cart"] for j in (0,3,7)],
                             [(12+rank)*p, (14+rank)*p, 2*p])
        with self.assertRaises(ValueError):
            fragments(2*PAGE, (12*p,12*p), 0)

    def test_page_pools_respect_usb_and_save(self):
        for bounded, expected in ((False, 77), (True, 132)):
            layout, pages = memory(bounded)
            self.assertEqual(len(pages), expected)
            for address in pages:
                self.assertGreaterEqual(address, layout["cold_scratch"][1])
                self.assertLessEqual(address + PI_PAGE_BYTES, layout["save"][0])
                self.assertTrue(address + PI_PAGE_BYTES <= layout["usb"][0]
                                or address >= layout["usb"][1])
