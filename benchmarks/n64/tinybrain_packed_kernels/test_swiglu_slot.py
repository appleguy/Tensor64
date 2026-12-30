"""Final sized-symbol diagnostics. No linker, planner or ROM build."""
import json
from pathlib import Path
import runpy
import unittest

from swiglu_slot import diagnose


def layout(start):
    # Linked b10 sizes and callee addresses. Only the caller moves.
    return (f"{start:x} 00000280 t exec_down\n"
            "80000800 000000a0 T expf\n"
            "80000f10 000002f0 T __ieee754_expf\n")


class StaticIndices(unittest.TestCase):
    def test_auto(self):
        d = diagnose(layout(0x800288a0))
        sim = runpy.run_path(str(Path(__file__).resolve().parents[3] /
                                 "codesign/event_sim/icache_placement.py"))
        self.assertEqual((d["line_bytes"], d["cache_lines"]),
                         (sim["LINE_BYTES"], sim["CACHE_LINES"]))
        self.assertEqual(d["status"], "ok")
        self.assertEqual(d["ranges"]["exec_down"], ["0x800288a0", "0x80028b20"])
        self.assertEqual((d["union"], d["count"]), ([], 0))
        self.assertEqual(json.loads(json.dumps(d)), d)

    def test_warm_and_shifted(self):
        for offset in (0, 32):
            with self.subTest(offset=offset):
                d = diagnose(layout(0x80028e40 + offset))
                expected = list(range(120, 134 + offset // 32))
                self.assertEqual(d["union"], expected)
                self.assertEqual(d["count"], len(expected))
                self.assertEqual(d["per_callee"]["expf"]["count"], 0)
                self.assertEqual(d["per_callee"]["__ieee754_expf"]["indices"], expected)

    def test_partial_line_wrap_and_union(self):
        nm = ("ffffffff80007ffc 00000008 t exec_down\n"
              "80003fe0 00000040 T expf\n"
              "8000c000 00000020 T __ieee754_expf")
        d = diagnose(nm)
        self.assertEqual(d["ranges"]["exec_down"], ["0x80007ffc", "0x80008004"])
        self.assertEqual(d["per_callee"]["expf"]["indices"], [0, 511])
        self.assertEqual(d["per_callee"]["__ieee754_expf"]["indices"], [0])
        self.assertEqual((d["union"], d["count"]), ([0, 511], 2))

    def test_partial_observation(self):
        a, b, c = layout(0x80028e40).splitlines()
        for bad in ("", b+"\n"+b, "80000800 T expf", "n/a 10 T expf",
                    "80000800 0 T expf", "a0000010 20 t expf", "80000800 10 D expf",
                    "80000801 10 T expf", "9ffffffc 8 t expf"):
            with self.subTest(bad=bad):
                d = diagnose("\n".join((a, bad, c)))
                self.assertEqual(d["status"], "unknown")
                self.assertIn("expf", d["unknown"])
                self.assertIsNone(d["ranges"]["expf"])
                self.assertIsNone(d["per_callee"]["expf"]["indices"])
                self.assertEqual(d["per_callee"]["__ieee754_expf"]["count"], 14)
                self.assertIsNone(d["union"])
                self.assertIsNone(d["count"])

    def test_no_caller(self):
        for nm in (None, "", layout(0x80028e40).replace("exec_down", "exec_down.cold")):
            d = diagnose(nm)
            self.assertEqual(d["unknown"]["exec_down"], "missing")
            self.assertTrue(all(v["count"] is None for v in d["per_callee"].values()))


if __name__ == "__main__":
    unittest.main()

# Author · rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
