import unittest

from codesign.planner.shape import Obj, transfers
from .image_c_sd import BENCH_SCRATCH_OFFSET, EXPERT_BANDS, EXPERT_BYTES, _bench_parts
from .pi_cuts import pi_cuts


class PICuts(unittest.TestCase):
    def test_page_and_piece_edges_survive_short_requests(self):
        self.assertEqual(list(pi_cuts(13, 25, 16, cap=6, stride=10, origin=3)),
                         [(13, 3), (16, 6), (22, 1), (23, 6), (29, 3), (32, 1), (33, 5)])
        self.assertEqual(list(pi_cuts(0, 0, 16)), [])
        self.assertEqual(list(pi_cuts(16, 32, 16, stride=16)), [(16, 16), (32, 16)])

    def test_invalid_cuts_cannot_stall(self):
        for opts in (dict(cap=0), dict(stride=-1)):
            with self.assertRaises(ValueError):
                list(pi_cuts(0, 4, 8, **opts))
        for args in ((0, 8, 0), (-1, 8, 16), (0, -1, 16)):
            with self.assertRaises(ValueError):
                list(pi_cuts(*args))

    def test_request_cap_belongs_to_the_workload(self):
        for name in ("head.0", "ngram"):
            obj = Obj(name, "dense", 66048, ((0, 66048),))
            self.assertEqual(transfers(obj), [(0, 66048)])
        self.assertEqual(list(_bench_parts(0, 66048)), [(0, 65536), (65536, 512)])

    def test_n1_discontinuous_matrix_keeps_object_origin(self):
        obj = Obj("stem0.QKV", "dense", 33024, ((8, 16), (33024, 33008)))
        self.assertEqual(transfers(obj), [(8, 16), (33024, 8), (33032, 33000)])
        self.assertEqual(transfers(obj, piece=False), list(obj.pieces))

    def test_image_c_band_trace(self):
        pos = BENCH_SCRATCH_OFFSET
        parts = []
        for size in EXPERT_BANDS:
            parts.extend(_bench_parts(pos, size))
            pos += size
        self.assertEqual(len(parts), 37)
        cursor = BENCH_SCRATCH_OFFSET
        for start, size in parts:
            self.assertEqual(start, cursor)
            cursor += size
            self.assertEqual(start // 131072, (cursor - 1) // 131072)
        self.assertEqual(cursor, BENCH_SCRATCH_OFFSET + EXPERT_BYTES)
