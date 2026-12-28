import unittest

from .v8_native_affine import batch, change, verify_shapes
from .v8_native_buffers import Call


class Affine(unittest.TestCase):
    def test_frozen_fixture(self):
        for cols, weights, activation, raw, ceiling in (
                (512, 18432, 1024, 4096, 7680), (768, 27648, 1536, 6144, 11520)):
            x = batch(64, 1, cols)
            for order in ("job", "tile"):
                self.assertEqual(x[order+"_dmas"], 34)
                self.assertEqual(x[order+"_bytes"], 8 + weights + activation + raw)
            self.assertEqual(x["raw_bytes"], raw)
            self.assertEqual(x["covered_count"], 16*ceiling)

    def test_alternating_jobs_keep_last_activation(self):
        x = batch(9, 3, 768)
        self.assertEqual(x["tile_activation_bytes"], 5*1536)
        self.assertEqual(x["tile_weight_bytes"], 2*1728)
        self.assertEqual(x["job_activation_bytes"], 3*1536)
        self.assertEqual(x["job_weight_bytes"], 6*1728)
        self.assertEqual(x["tail_dots"], 3)
        self.assertEqual(x["tail_count"], 8640)

    def test_partial_and_invalid(self):
        for n in range(1, 4):
            x = batch(n, 2, 512)
            self.assertEqual(x["tile_bytes"], 0)
            self.assertEqual(x["job_dmas"], 0)
            self.assertEqual(x["tail_dots"], n*2)
        with self.assertRaises(ValueError):
            batch(4, 1, 1024)

    def test_no_free_tail_or_non_affine_work(self):
        m = batch(241, 23, 768)
        orig = 2*(m["tail_count"]+m["covered_count"])
        parts = {"a": [Call(41, 0, 204, 241, orig, None, ()), Call(42, 0, 5, 1, 3, None, ())]}
        self.assertEqual(change(parts, {41:m}, 100), parts)
        first, second = change(parts, {41:m}, 0)["a"]
        self.assertEqual(first.slots, 2*m["tail_count"])
        self.assertEqual(second, parts["a"][1])

    def test_ignore_emulator_time_but_check_exactness(self):
        cases = [dict(fp_bad=0, guard=0) for _ in range(24)]
        rows = dict(PLAN=[dict(rows=64, batch=4, imem=264)],
                    END=[dict(cases=24, bad=0)], CASE=cases,
                    RAW=[dict(cols=k, fixture=i, groups=k*2, bad=0)
                         for k in [512, 768] for i in range(3)])
        verify_shapes({"rows":rows})
        cases[4]["guard"] = 1
        with self.assertRaises(ValueError):
            verify_shapes({"rows":rows})
