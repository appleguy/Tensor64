from importlib.util import find_spec
import unittest

from .cart_regions import PAGE, RESUME, SAVE, SPLIT, USB, assign, inspect, placement
from .cart_schedule import EarlySD, InsufficientCartCapacity


class CartRegionsTest(unittest.TestCase):
    def test_scalar_prefix_padding_only_affects_low_pool(self):
        transfers = {"resident": dict(size=512)}
        for prefix, pad in ((8, 0), (12, 4)):
            layout = dict(image_bytes=prefix + 512, projection_bytes=512, sd_bank_bytes=0,
                          gather_sd_bytes=0, cold_bytes=0, cart_bytes=prefix + 512)
            fit = placement(layout, transfers, limit=USB, slots=0, offsets=True)
            self.assertEqual(fit["alignment_bytes"], pad)
            self.assertEqual(fit["fixed_end"], prefix + pad)
            self.assertEqual(fit["offsets"], {"resident": prefix + pad})
            self.assertEqual(fit["placement_bytes"], prefix + pad + 512)
            self.assertEqual(fit["low_free"], USB - fit["placement_bytes"])
            self.assertEqual(layout["cart_bytes"], prefix + 512)
            self.assertEqual(layout["image_bytes"], prefix + 512)
            if not pad:
                original = assign(layout, transfers, limit=USB, slots=0)
                self.assertEqual(original, {key: fit[key] for key in original})

    @unittest.skipUnless(find_spec("onnx") and find_spec("networkx"), "install ONNX and NetworkX")
    def test_inspect_original_rows_and_new_slot_plans(self):
        from .public_tick import compare_early, describe
        rows = [next(compare_early(model, *describe(model, 128, 8), rings=(1024,), banks=(128,),
                                   cart_limits=(USB,), policy=EarlySD(1, 512), slot_counts=(1,)))
                for model in ("smol", "boris")]
        mapped = inspect(rows, offsets=True)
        legacy = [{k: v for k, v in row.items() if k != "slot_plan"} for row in rows]
        self.assertEqual(inspect(legacy, offsets=True), mapped)
        self.assertEqual([fit["alignment_bytes"] for fit in mapped], [0, 4])
        for row, fit in zip(rows, mapped):
            self.assertTrue(fit["placed"])
            self.assertEqual(fit["stage_bases"], row["slot_plan"]["stage_bases"])
            self.assertTrue(all(off % 8 == 0 for off in fit["offsets"].values()))
            self.assertEqual(fit["low_free"] + fit["high_free"] + fit["placement_bytes"], USB)
        rows[0]["slot_plan"]["stage_bases"] = [0]
        with self.assertRaisesRegex(ValueError, "stage_bases"):
            inspect(rows[:1])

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
