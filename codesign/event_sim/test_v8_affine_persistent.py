import unittest
from dataclasses import replace

from .v8_affine_persistent import (Price, compare_band, enumerate_pairs, intersect,
                                   jobs_for_tile, layout, row_words)
from .v8_native_affine import WORDS, batch


class Persistent(unittest.TestCase):
    def test_reference_and_mixed(self):
        for cols, rows, compact, real in ((512,4,3848,3872),(768,2,3656,3680)):
            candidate=layout(cols,(rows,rows))
            self.assertEqual(candidate["end"],compact)
            self.assertEqual(layout(cols,(rows,rows),32)["end"],real)
            self.assertFalse(layout(cols,(rows+1,rows+1))["fits"])
            self.assertEqual(max(b for a,b in enumerate_pairs(cols) if a==b),rows)
            previous=0
            for label,(start,end) in candidate["regions"].items():
                self.assertLessEqual(previous,start)
                self.assertEqual(start%(8 if label=="params" else 16),0)
                self.assertEqual((end-start)%8,0)
                previous=end
        self.assertEqual(layout(768,(4,1))["free"],-88)
        self.assertEqual(layout(768,(3,1))["free"],440)
        self.assertEqual(enumerate_pairs(2048),[])
        with self.assertRaises(ValueError):
            layout(513,(2,2))

    def test_control_charges_and_tail(self):
        for cols, rows in ((768,241),(512,362)):
            for jobs in (1,4,23):
                base=batch(rows,jobs,cols)
                m=compare_band(rows,jobs,cols,Price(),"alternating")
                self.assertEqual(m["sp_B"],base["tile_bytes"])
                self.assertEqual(m["sp_dmas"],base["tile_dmas"])
                self.assertEqual(m["rsp_words"],base["rsp_words"])
                self.assertEqual(m["scalar_dots"],base["tail_dots"])
                self.assertEqual(m["resource_overlap_count"],0)
        for cols in WORDS:
            self.assertEqual(11+4*row_words(cols),WORDS[cols])

    def test_alternating_order_and_same_input_boundary(self):
        seq=[list(jobs_for_tile(tile,3)) for tile in range(4)]
        self.assertEqual(seq,[[0,1,2],[2,1,0],[0,1,2],[2,1,0]])
        for job in range(3):
            rows=[4*t+i for t,order in enumerate(seq) for j in order
                  if j==job for i in range(4)]
            self.assertEqual(rows,list(range(16)))
        self.assertTrue(all(a[-1]==b[0] for a,b in zip(seq,seq[1:])))

    def test_exact_traffic_short_return_and_reuse(self):
        for cols,rows,jobs in ((768,241,23),(512,362,4),(768,3,1),(512,1,1)):
            p=compare_band(rows,jobs,cols,Price(),"persistent")
            self.assertEqual(p["weight_B"],rows*jobs*144*(cols//256))
            self.assertEqual(p["return_B"],rows*jobs*32*(cols//256))
            self.assertEqual(p["activation_B"],jobs*2*cols)
            self.assertEqual(p["shape_B"],jobs*32)
            self.assertEqual(p["launches"],jobs)
            self.assertEqual(p["scalar_dots"],0)
            self.assertEqual(p["outputs"],rows*jobs)
        p=compare_band(3,2,768,Price(),"persistent",sp_tail=False)
        self.assertEqual(p["scalar_dots"],2)
        self.assertEqual(p["return_B"],2*2*96)

    def test_steady_overlap_and_no_overlap_endpoint(self):
        clock=Price()
        steady=compare_band(64,2,512,clock,"persistent")
        blocked=compare_band(64,2,512,replace(clock,sp_overlap=False),"persistent")
        self.assertGreater(steady["dma_rsp_overlap"],0)
        self.assertEqual(blocked["dma_rsp_overlap"],0)
        self.assertGreater(blocked["wall"],steady["wall"])
        self.assertEqual(blocked["dma_count"],steady["dma_count"])
        self.assertGreater(steady["fold_drain_count"],0)
        self.assertGreater(steady["resource_overlap_count"],steady["dma_rsp_overlap"])
        self.assertEqual(intersect([(1,5),(6,7)],[(0,1),(2,5),(5,8)]),4)


if __name__ == "__main__":
    unittest.main()
