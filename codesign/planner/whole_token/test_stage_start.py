"""Memory rules that share resident and cartridge space without naming a model."""
import unittest

from plan import head_first, stage_start


class StageStart(unittest.TestCase):
    def test_turns_small_then_early(self):
        blocks = [("a0", 0, 64), ("a1", 0, 32), ("a2", 0, 32), ("b0", 1, 32), ("c0", 2, 16), ("c1", 2, 16)]
        order = stage_start(blocks, lambda b: b[1], lambda b: b[2])
        self.assertEqual([b[0] for b in order], ["a1", "b0", "c0", "a2", "c1", "a0"])

    def test_empty(self):
        self.assertEqual(stage_start([], None, None), [])

    def test_every_group_keeps_a_head(self):
        pool = [dict(name=f"{g}{i}", group=g, uses=u) for g, u in (("a", .1), ("b", .5)) for i in range(3)]
        self.assertEqual([b["name"] for b in head_first(pool, 1)], ["b0", "a0", "b1", "b2", "a1", "a2"])
        self.assertEqual([b["name"] for b in head_first(pool, 0)], ["b0", "b1", "b2", "a0", "a1", "a2"])


if __name__ == "__main__":
    unittest.main()
