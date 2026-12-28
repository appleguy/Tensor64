"""Small host checks for the fixed-history ranking export."""
from dataclasses import dataclass
import struct
import subprocess
import unittest

from v6_early_router import a12_reader, compare, observe, summarize, value


@dataclass(frozen=True)
class Step:
    next_id: int
    layers: tuple


class EarlyRouter(unittest.TestCase):
    def test_readers_compile(self):
        for transform, a12 in ((value.body_reader, False), (a12_reader, True)):
            base = transform(value.build(free=True, full=True))
            code = observe(transform, a12=a12)
            unchanged = base.split("static void route(", 1)[1].split("static int expert(", 1)[0]
            self.assertIn("static void route(" + unchanged, code)
            self.assertIn("token=tb_step(saved);", code)
            self.assertNotIn("tb_step(token)", code)
            subprocess.run(["cc", "-std=c11", "-fsyntax-only", "-xc", "-"],
                           input=code, text=True, check=True)

    def test_order_and_coverage(self):
        actual = (3, 1, 2, 0)
        layers = (actual,) * 12
        prefill = actual * 12
        saved = (Step(50, layers), Step(1, layers))
        first = struct.pack("<49i", 50, *prefill)

        def replay(route=prefill, ranking=tuple(range(24))):
            return first + struct.pack("<49i288B", 1, *route, *(ranking * 12))

        rows = list(compare("b01", replay(), prefill, saved))
        self.assertEqual(rows[0][:3], ("b01", 1, 0))
        self.assertEqual(rows[-1][:3], ("b01", 1, 11))
        result = summarize(rows)["all"]
        self.assertEqual(result["top1_exact"], 0)
        self.assertEqual(result["top4_order_exact"], 0)
        self.assertEqual(result["topk"][4]["all_four"], 12)
        for malformed in (replay(route=(1, 3, 2, 0) + prefill[4:]),
                          replay(ranking=(1,) + tuple(range(1, 24))), replay()[:-1]):
            with self.assertRaises(ValueError):
                list(compare("b01", malformed, prefill, saved))


if __name__ == "__main__":
    unittest.main()


# Author · codex-01a2b8b2-33da-7662-b757-fa985195b01d · Codex GPT-6 · trial-dlq.12.45.24.64
