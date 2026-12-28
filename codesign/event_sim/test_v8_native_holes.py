import unittest
from types import SimpleNamespace

from .v8_native_holes import Extent, cart_span, layout, plan, validate_bindings
from .v8_native_residency import PAGE
from .v8_sd_answer import SECTOR
from .v8_sd_profile import Callback


def fixed_map():
    return dict(conditional_grant=[0, 5*PAGE], page_B=PAGE, reservations=[],
                scratch=[PAGE, 2*PAGE],
                manifest=[dict(offset=0, sectors=157)])


def prompt_rows():
    def row(i, phase, expert, item, number, sector, width, visits):
        band = SimpleNamespace(layer=0, expert=expert, item=item, jobs=visits,
                               phase=phase, number=number)
        read = Callback(i, i, phase, item, "direct", sector, width, sector*SECTOR,
                        width*SECTOR)
        return read, band

    return [
        row(0, "prefill", 1, "gate", 0, 1000, 204, 9),
        row(1, "prefill", 1, "gate", 1, 1204, 204, 9),
        row(2, "prefill", 1, "gate", 2, 1408, 25, 9),
        row(3, "prefill", 2, "gate", 0, 2000, 204, 1),
        row(4, "decode1", 2, "gate", 0, 2000, 204, 100),
        row(5, "decode2", 1, "gate", 2, 1408, 25, 1),
        row(6, "decode2", 1, "gate", 0, 1000, 204, 1),
    ]


class ExpertHoleTests(unittest.TestCase):
    def evaluate(self, space, mode, inputs=None):
        rows = prompt_rows() if inputs is None else inputs
        return plan([r for r,_ in rows], {r.file_call:b for r,b in rows}, space, mode, 1)

    def test_causal_exact_spans_and_immutable_reader_addresses(self):
        space = layout(fixed_map())
        holes, _ = self.evaluate(space, "holes")
        pages, _ = self.evaluate(space, "pages")
        both, transfers = self.evaluate(space, "both")
        self.assertEqual(holes["whole_pages_used"], 0)
        self.assertEqual(holes["total"]["sd_saved_B"], 25*SECTOR)
        self.assertEqual(pages["whole_pages_used"], 2)
        self.assertEqual(pages["total"]["sd_saved_B"], (204+25)*SECTOR)
        self.assertEqual(both["pools"], {"hole": 1, "page": 2})
        self.assertEqual(both["total"]["extra_pi_pieces"], 0)
        first, second, tail = both["manifest"]
        self.assertEqual([s["offset"] for s in (first, second, tail)],
                         [3*PAGE, 4*PAGE, 157*SECTOR])
        self.assertEqual((first["fill_callback"], first["hit_callbacks"], first["last_callback"]),
                         (0, [6], 6))
        self.assertFalse(transfers[0].resident)
        self.assertTrue(transfers[6].resident)
        self.assertNotIn(4, transfers)
        prompt, _ = self.evaluate(space, "both", prompt_rows()[:4])
        fields = ("expert", "offset", "sectors", "fill_callback")
        self.assertEqual([[s[k] for k in fields] for s in both["manifest"]],
                         [[s[k] for k in fields] for s in prompt["manifest"]])

    def test_move_scratch_invalidates_stale_sources(self):
        before, _ = self.evaluate(layout(fixed_map()), "both")
        moved = layout(fixed_map(), scratch=[3*PAGE, 4*PAGE])
        with self.assertRaises(ValueError):
            validate_bindings(moved, before["manifest"])
        new, _ = self.evaluate(moved, "both")
        self.assertEqual([x["offset"] for x in new["manifest"][:2]], [PAGE, 2*PAGE])
        with self.assertRaises(ValueError):
            layout(fixed_map(), scratch=[0, 4*PAGE])

    def test_one_sector_hold_and_half_open_endpoint(self):
        space = layout(fixed_map())
        before, _ = self.evaluate(space, "both")
        tail = cart_span(before["manifest"][-1])
        held = layout(fixed_map(), holds=[Extent(tail.end-SECTOR, tail.end)])
        with self.assertRaises(ValueError):
            validate_bindings(held, before["manifest"])
        updated, _ = self.evaluate(held, "both")
        self.assertEqual(updated["manifest"][-1]["offset"], tail.end)
        adjacent = layout(fixed_map(), holds=[Extent(tail.end, tail.end+SECTOR)])
        validate_bindings(adjacent, before["manifest"])

    def test_seam_is_rejected_in_an_otherwise_unowned_extent(self):
        space = layout(fixed_map())
        with self.assertRaisesRegex(ValueError, "PI seam"):
            validate_bindings(space, [dict(offset=4*PAGE-SECTOR, sectors=2)])
