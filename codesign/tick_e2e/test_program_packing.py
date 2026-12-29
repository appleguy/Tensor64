"""Cost reversals, duplicated kernels, ABI limits and a v6 Q4 packing decision."""
import unittest

from codesign.tick_e2e.program_packing import Kernel, Visit, pack


class PackingTest(unittest.TestCase):
    def test_global_variant(self):
        catalog = dict(a=[Kernel("a", 1200, 256, 1)],
                       pair=[Kernel("unrolled", 3000, 2048, 10),
                             Kernel("compact", 2000, 1024, 16)])
        visit = Visit(("a", "pair", "a"), weight=3)
        def run(price):
            return pack(catalog, (visit,), pages=2, swap=price, resident=256)
        self.assertEqual(run(2)["implementations"]["pair"], "unrolled")
        small = run(5)
        self.assertEqual(small["implementations"]["pair"], "compact")
        self.assertEqual(small["ticks"], (1+16+1+5)*3)
        self.assertEqual(small["loads"], 3)

    def test_duplicate_and_wrap(self):
        catalog = {name: [Kernel(name, size, 128, 7)]
                   for name, size in (("a", 2816), ("b", 2809), ("c", 1024))}
        visits = [Visit(("a","c","b","c"), cyclic=True)]
        result = pack(catalog, visits, pages=2, swap=3, resident=256)
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["loads"], 2)
        # Separate visits give the two uses of c incompatible neighbors.
        two = pack(catalog, [Visit(("a","c")), Visit(("b","c"))],
                   pages=2, swap=3, resident=256)
        self.assertTrue(all("c" in page for page in two["pages"]))
        self.assertEqual(two["sizes"], [4096,4096])
        self.assertEqual(two["loads"], 2)
        tight = pack(catalog, visits, pages=2, swap=3, resident=257)
        self.assertEqual(tight["status"], "INFEASIBLE")
        timeout = pack(catalog, visits, pages=2, swap=3, seconds=0)
        self.assertEqual(timeout["status"], "UNKNOWN")

    def test_mixed_v6_q4(self):
        # audit_q4_strip.py and the Dec 29 Q4 Ares fixture. One warm 512
        # project, charging the whole DMEM window to either linked binary.
        # No kernel relocation. Consume the result via --strip NAME.
        options = {"q4":[Kernel("stock",512,4096,16438), Kernel("strip",832,4096,13064)]}
        def build(limit, dmem=4096):
            return pack(options,[Visit(("q4",),cyclic=True)],
                        pages=1, swap=0, imem=limit, dmem=dmem)
        for size, choice in ((832,"strip"), (824,"stock")):
            result = build(size)
            self.assertEqual(result["implementations"]["q4"],choice)
            self.assertEqual(result["pages"],[{"q4":0}])
        self.assertEqual(build(832,4095)["status"],"INFEASIBLE")


if __name__ == "__main__":
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
