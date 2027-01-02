import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import straight

# A load feeding a vector op, an independent scalar update, a store and a loop tail.
SOURCE = """\
loop:
    lqv $v01, 0, 0, a0      # comment
    vmudh $v02, $v01, $v01
    vsar $v03, COP2_ACC_MD
    sqv $v03, 0, 0, a1
    addiu a0, a0, 16
    addiu a1, a1, 16
    addiu t0, t0, -1
    bnez t0, loop
    nop
"""


class TestStraight(unittest.TestCase):
    def test_parses_and_keeps_results_order(self):
        lines = straight.source_lines(SOURCE)
        self.assertEqual(len(lines), 9)
        out, info = straight.solve(lines)
        self.assertEqual(Counter(out), Counter(lines))
        self.assertEqual(info["status"], "OPTIMAL")
        at = {line: n for n, line in enumerate(out)}
        for before, after in zip(lines[:3], lines[1:4]):
            self.assertLess(at[before], at[after])
        self.assertLess(at["sqv $v03, 0, 0, a1"], at["addiu a1, a1, 16"])
        self.assertEqual(out[-2], "bnez t0, loop")
        cycles = lambda x: straight.simulate(straight.parse_listing("\n".join(x))).cycles
        self.assertLessEqual(cycles(out), cycles(lines))

    def test_rejects_inner_branch(self):
        with self.assertRaises(ValueError):
            straight.parse(["bnez t0, x", "nop", "nop"])

    def test_cop2_move_is_no_memory_fence(self):
        lines = ["lqv $v01, 0, 0, t3", "mtc2 t6, $v05.e0",
                 "sqv $v01, 0, 0, t4", "mtc0 t3, COP0_DMA_READ"]
        ops, instructions, _ = straight.parse(lines)
        edges = straight.order_edges(ops, instructions)
        self.assertNotIn((0, 1, 1), edges)
        self.assertNotIn((1, 2, 1), edges)
        self.assertIn((0, 2, 1), edges)
        self.assertIn((2, 3, 1), edges)

    def test_eager_pair_can_stall_the_first_instruction(self):
        lines = ["vmulf $v08, $v01, $v02", "vmadn $v09, $v00, $v00",
                 "sqv $v08, 0, 0, t5", "jr ra", "sqv $v09, 0, 16, t5"]
        self.assertEqual(straight.ares_cycles(lines), 9)
        out, info = straight.solve(lines, tries=4, time_limit_s=1, issue_cost=straight.ares_cycles)
        self.assertEqual(Counter(out), Counter(lines))
        self.assertEqual(info["issued"], 8)


if __name__ == "__main__":
    unittest.main()
