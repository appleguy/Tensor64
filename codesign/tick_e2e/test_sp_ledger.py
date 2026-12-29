"""Small SP DMA accounting fixtures independent of model and trace location."""
import unittest
from codesign.tick_e2e.sp_ledger import Ledger


class Ranges(unittest.TestCase):
    def setUp(self):
        self.book = Ledger(2, (5, 60), {3: "weight3"}, {12: 7})
        self.visit = dict(role="down", epoch=12, op=4, request=3, id="kernel")

    def test_directions_and_coverage(self):
        self.book.record(self.visit, "weight", 5, 10, 4088, 8, 8, 0)
        self.book.record(self.visit, "upload", 12, 17, 4096, 24, 32, 0)
        self.book.record(self.visit, "result", 20, 60, 0, 16, 16, 1)
        out = self.book.finish(range(4), 3, 56)
        a,b,c = out["transfers"]
        self.assertEqual((a["pi_parent"], a["layer"], a["sp"]), ("weight3", 7, [4088, 4096]))
        self.assertEqual((b["pi_parent"], b["bank"]), (None, "imem"))
        self.assertEqual((c["direction"], c["start"], c["end"]), ("sp_to_rdram", 20, 60))
        self.assertEqual(out["missing_phases"], [0,1,3])
        self.assertEqual(sum(r["bytes"] for r in out["totals"]), 56)
        self.assertRaises(ValueError, self.book.finish, range(2), 3, 56)
        self.assertRaises(ValueError, self.book.finish, range(4), 3, 64)

    def test_unrepresentable_transfer(self):
        for sp,ram,n in [(0,4,8), (4088,0,16), (8192,0,8), (64,0x7ffff8,16), (0,0,0)]:
            with self.subTest(sp=sp,ram=ram,n=n):
                self.assertRaises(ValueError, self.book.record, self.visit, "weight", 5, 9, sp,ram,n,0)
        self.assertRaises(ValueError, self.book.record, self.visit, "weight", 5, 61, 0,8,8,0)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
