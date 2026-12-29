"""Exercise the producer and the emitted reader with no model files or device."""
import unittest

from codesign.tick_e2e.joint_residency import CatalogSpan
from codesign.tick_e2e.model_description import Packet
from codesign.tick_e2e.shape_placement import compile_slots, describe
from joint_placement_reader import compile_placement, layout_c


def shape(dense):
    doc = dict(schema="tick-model-v1", architecture="test", image="tiny", layers=7,
               routing="dense" if dense else "ranked",
               experts=0 if dense else 6, top_k=0 if dense else 2)
    packets = [Packet(key, CatalogSpan(key, "tiny", "weights", size, source),
                      offset, ("use",), "observed")
               for key, size, source, offset in (("a", 16, 128, 0), ("b", 8, 320, 16))]
    return describe(doc, [(5, "weights", 24, packets)],
                    {5: dict(alignment=8, guard_before=8, guard_after=8)})


def grant(lo, capacity):
    return dict(windows=[[lo, lo+capacity]], address_space="rdram",
                publication="admitted_visit", exclusions=[])


class ShapePlacement(unittest.TestCase):
    def test_guards_and_one_byte_shortfall(self):
        for dense in (True, False):
            model = shape(dense)
            for start, size in ((0, 40), (64, 40), (0, 39)):
                with self.subTest(dense=dense, start=start, size=size):
                    memory = grant(start, size)
                    plan, _ = compile_slots(model, memory, {5: [24]})
                    table = compile_placement(plan, model, memory)
                    self.assertEqual(table.covered, (False,)*5 + (True, False))
                    self.assertEqual(len(table.slots), int(size == 40))
                    self.assertIn("mrp_source(", layout_c(table))
                    if size == 40:
                        self.assertEqual(table.slots[0].allocation, (start, start+40))
                        self.assertEqual(plan["slots"][0]["rank"], None if dense else 0)

    def test_dense_has_no_second_rank(self):
        with self.assertRaises(ValueError):
            compile_slots(shape(True), grant(0, 80), {5: [24, 12]})

    def test_reader_rejects_wrong_footprint_and_grant(self):
        model, memory = shape(False), grant(0, 80)
        plan, _ = compile_slots(model, memory, {5: [24, 12]})
        self.assertEqual(len(compile_placement(plan, model, memory).slots), 2)
        with self.assertRaises(ValueError):
            compile_placement(plan, model, grant(0, 79))
        row = plan["slots"][0]
        row["request_extents"] = row["request_extents"][::-1]
        with self.assertRaises(ValueError):
            compile_placement(plan, model, memory)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
