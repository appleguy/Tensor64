import unittest

from .q8_head_band import (
    CPU_TERMS, TARGET_TICKS, layout, linked_cpu_issue_floors, predict, tuned_pi,
)


class Q8HeadBand(unittest.TestCase):
    def test_layout_and_traffic(self):
        band = layout()
        self.assertEqual(band["calls"], 48)
        self.assertEqual(band["dmem"], {
            "activation": (0, 512), "weight": (512, 2048), "output": (2560, 256),
        })
        self.assertEqual(band["band_bytes"], 104448)
        self.assertEqual(band["scale_bytes_per_call"], 128)
        self.assertEqual(band["unique_activation_bytes"], 1536)
        self.assertEqual(band["activation_dma_bytes"], 24576)
        self.assertEqual(band["output_dma_bytes"], 12288)
        self.assertEqual(band["runtime_weight_transposition_bytes"], 0)
        self.assertEqual(band["tied_embedding_raw_row_bytes"], 816)
        self.assertEqual(band["tied_embedding_interleaved_group_bytes"], 6528)

    def test_unpriced_and_cpu_scope(self):
        partial = predict((517, 517))
        self.assertIsNone(partial["complete_resident_ticks"])
        self.assertNotIn("weight_copy", partial["unpriced_cpu"])
        cpu = dict.fromkeys(CPU_TERMS, (0, 0))
        cpu.update(quantize=(11, 11), controller=(3, 3))
        complete = predict((517, 517), cpu)
        self.assertEqual(complete["complete_resident_ticks"],
                         tuple(t + 11 + 48 * 3 for t in partial["resident_subtotal_ticks"]))
        self.assertEqual(complete["unpriced_cpu"], [])

    def test_pi_is_external_and_counts_each_plane_once(self):
        resident = predict((517, 517))
        packed = predict((517, 517), pi=tuned_pi())
        separate = predict((517, 517), pi=tuned_pi(separate_planes=True))
        self.assertEqual(TARGET_TICKS, 70893)
        self.assertEqual(resident["external_pi_ticks"], 0)
        self.assertEqual(packed["resident_subtotal_ticks"], separate["resident_subtotal_ticks"])
        self.assertIn(separate["external_pi_ticks"] - packed["external_pi_ticks"], (75, 76))

    def test_linked_cpu_issue_floors(self):
        floors = linked_cpu_issue_floors()
        self.assertEqual(floors, {"quantize": (8832, 8832),
                                 "scale_and_reduce": (1024, 1024),
                                 "winner": (571, 571)})
        report = predict((517, 517), floors)
        self.assertEqual(report["resident_subtotal_ticks"], (94891, 96763))
        self.assertLess(report["remaining_target_ticks"][1], 0)
        self.assertIsNone(report["complete_resident_ticks"])
        self.assertEqual(report["unpriced_cpu"],
                         ["activation_writeback", "output_cache", "controller"])
