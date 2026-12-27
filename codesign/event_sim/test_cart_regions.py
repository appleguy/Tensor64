import unittest

from .cart_regions import PAGE, RESUME, SAVE, SPLIT, USB, assign
from .cart_schedule import InsufficientCartCapacity


class CartRegionsTest(unittest.TestCase):
    def test_slot_order_and_gather_do_not_overlap_resident_slabs(self):
        layout = dict(image_bytes=USB - 3 * PAGE + 512, projection_bytes=1024,
                      sd_bank_bytes=PAGE, gather_sd_bytes=512, cold_bytes=512,
                      cart_bytes=USB - PAGE + 512)
        transfers = {"resident": dict(size=512),
                     "stream": dict(size=512, refill="a", sd_bank=1, sd_bank_offset=PAGE-512)}
        result = assign(layout, transfers, limit=USB, slots=2)
        self.assertEqual(result["gather"], [USB - 2 * PAGE - 512, USB - 2 * PAGE])
        self.assertEqual(result["offsets"]["stream"], USB - 512)
        self.assertEqual(result["low_free"], PAGE - 512)
        self.assertIsNone(result["high"])
        transfers["stream"]["sd_bank_offset"] += 8
        with self.assertRaisesRegex(ValueError, "outside"):
            assign(layout, transfers, limit=USB, slots=2)

    def test_endpoints_are_exclusive_and_neither_hole_is_usable(self):
        # Leave only 512 low bytes, then place one large and one small slab.
        size = SAVE - RESUME
        layout = dict(image_bytes=SPLIT, projection_bytes=size + 512, sd_bank_bytes=0,
                      gather_sd_bytes=0, cold_bytes=0, cart_bytes=SPLIT)
        transfer = {"large": dict(size=size), "small": dict(size=512)}
        result = assign(layout, transfer, limit=SPLIT, slots=0)
        self.assertEqual(result["offsets"], {"large": RESUME, "small": USB - 512})
        self.assertEqual(result["high"], [RESUME, SAVE])
        self.assertEqual(result["low_free"] + result["high_free"], 0)
        # Same bytes and enough aggregate space, but no single region fits.
        with self.assertRaises(InsufficientCartCapacity):
            assign(layout, {"joined": dict(size=size + 512)}, limit=SPLIT, slots=0)
        with self.assertRaisesRegex(ValueError, "bounded-USB"):
            assign(layout, transfer, limit=SPLIT + 512, slots=0)

    def test_page_edges_count_only_when_straddled(self):
        layout = dict(image_bytes=PAGE + 16, projection_bytes=32, sd_bank_bytes=0,
                      gather_sd_bytes=0, cold_bytes=0, cart_bytes=PAGE + 16)
        p = {"a": dict(size=16), "b": dict(size=16)}
        self.assertEqual(assign(layout, p, limit=USB, slots=0)["pi_page_crossings"], 0)
        self.assertEqual(assign(layout, {"a": dict(size=32)}, limit=USB,
                                slots=0)["pi_page_crossings"], 1)
