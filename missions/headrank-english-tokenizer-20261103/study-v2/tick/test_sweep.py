"""Contract tests for actual shape pitfalls and exact incumbent preservation."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep


class HeadShapeTests(unittest.TestCase):
    def test_rank96_padding_erases_most_nominal_saving(self):
        small = sweep.geometry(16384, 96)
        incumbent = sweep.geometry(16384, 128)
        self.assertEqual(small["head_b_storage_cols"], 128)
        self.assertEqual(small["head_bytes"], 1081536)
        self.assertEqual(incumbent["head_bytes"], 1089792)
        self.assertEqual(incumbent["head_bytes"] - small["head_bytes"], 8256)
        self.assertEqual(small["padded_head_macs"], 2146304)
        self.assertGreater(small["padded_head_macs"], small["logical_head_macs"])

    def test_scale_bytes_are_included(self):
        self.assertEqual(sweep.tiled_bytes(16384, 512), 4227072)
        self.assertEqual(sweep.geometry(16384, 192)["head_bytes"], 1634688)
        self.assertEqual(sweep.geometry(16384, 256)["head_bytes"], 2179584)

    def test_dense_is_one_matrix(self):
        g = sweep.geometry(16384, 512)
        self.assertEqual(g["head_a_bytes"], 0)
        self.assertEqual(g["head_bytes"], 4227072)
        self.assertEqual(g["padded_head_macs"], 8388608)

    def test_invalid_tile_shape_is_rejected(self):
        for dims in [(0, 128), (17, 64), (32, 0)]:
            with self.assertRaises(ValueError):
                sweep.tiled_bytes(*dims)

    def test_transform_does_not_mutate_calibration_or_nonhead_timing(self):
        vw = sweep.vw
        cal = vw.calibrate("p5_sd8_hold_steady", capture_root=vw.BROOT, sessions=vw.BSESSIONS)
        original_program = list(cal.program)
        original_rsp = dict(cal.rsp_ticks)
        vw.RANK = 128
        legacy = vw.vocab_transform(16384, "factor128", "linear")(cal)
        candidate = sweep.execution_transform(16384, 128)(cal)
        self.assertEqual(legacy.program, candidate.program)
        self.assertEqual(legacy.rsp_ticks, candidate.rsp_ticks)
        self.assertEqual(cal.program, original_program)
        self.assertEqual(cal.rsp_ticks, original_rsp)
        rank192 = sweep.execution_transform(16384, 192)(cal)
        mask = vw._tail_mask(cal.program)
        for i, active in enumerate(mask):
            if not active:
                self.assertEqual(rank192.program[i], cal.program[i])
        self.assertEqual(vw.RANK, 128)


if __name__ == "__main__":
    unittest.main(verbosity=2)
