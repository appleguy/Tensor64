"""Exercise all packed backings, with no remote operations."""
import unittest
from unittest.mock import patch

import joint_imem_v8 as imem
import joint_payload_v8 as payload
from test_imem_dma import kernel_source


class PayloadTest(unittest.TestCase):
    def setUp(self):
        self.binding = imem.Binding((), None, strip_backing="scheduled")

    def test_live_kernel(self):
        source = kernel_source()
        for name in ("JPD_Q8_ACTIVATION_BYTES", "JPD_Q4_RAW_ADDR",
                     "JPD_Q4S_RETURN_BYTES", "JPD_STRIP_WEIGHT_ADDR",
                     "JPD_HEAD_SCORES_ADDR", "JPD_Q6_ACTIVATION_ADDR"):
            self.assertGreater(source.count(name), 1, name)
        self.assertNotIn("transfer(0x240, source, 1664", source)

    def test_strip_driver_source(self):
        folder = imem.HERE.parent / "v6_head_pipeline"
        stock = payload.stock_strip_source(folder, imem.Binding((), None))
        scheduled = payload.strip_assembly((folder / "strip.S").read_text(), self.binding)
        for source in (stock, scheduled):
            self.assertIn("#define JPD_STRIP_WEIGHT_LEN 1663", source)
            self.assertIn("xori s3, s3, JPD_STRIP_RAW_PAIR", source)

    def test_q4_drivers(self):
        for tag in ("q", "qi"):
            binding = imem.Binding((), None, q4s_backing=tag)
            asm = payload.q4s_source(imem.HERE.parent / "tinybrain_packed_kernels", binding)
            linked = payload.q4s_assembly(asm, binding)
            self.assertIn("#define JPD_Q4S_WEIGHT_LEN 1151", linked)
            self.assertIn("ori t9, zero, JPD_Q4S_ACT_LEN", linked)

    def test_extent_must_leave_room_for_scales(self):
        def changed(page, width):
            spans = imem.dmem(page, width)
            if page == "q6":
                spans["weight"] = (0x240, 0x8b8)
            return spans
        with patch.object(payload, "dmem", changed), self.assertRaisesRegex(ValueError, "tile stride"):
            payload.geometry(self.binding)
