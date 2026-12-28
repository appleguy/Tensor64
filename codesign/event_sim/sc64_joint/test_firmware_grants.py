"""Original eight-word grant probes at the actual planner launch edges."""
from collections import Counter
from dataclasses import replace
import unittest

from .firmware_grants import BUS, PAGE, replay, vectors, witness
from .firmware_planner import planner
from .firmware_grants_score import debit
from .test_firmware_planner import sample


class GrantProbes(unittest.TestCase):
    def test_fold_only_equivalent_geometry(self):
        sd = [16*PAGE, 210, 230]
        prior = [6*PAGE+204*512, 88, 25, 4010]
        key = witness(sd, [prior])
        self.assertEqual(key, witness([18*PAGE, 8, 230], [[7*PAGE+204*512, 90, 25, 4010]]))
        self.assertNotEqual(key, witness(sd, [[6*PAGE, 88, 25, 4010]]))
        self.assertNotEqual(key, witness(sd, [[6*PAGE+204*512, 88, 25, 4011]]))
        self.assertNotEqual(key, witness(sd, [[128*PAGE+204*512, 88, 25, 4010]]))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            witness(sd, [[16*PAGE, 12, 3, 4010]])

    def test_multiple_pi_share_one_probe(self):
        sd = [0, 101, 230]
        pieces = [[PAGE, 20, 204, 1110], [PAGE+204*512, 224, 25, 511111]]
        key = witness(sd, pieces)
        plan, runs = vectors({key: dict(sd=sd, pieces=pieces)})
        self.assertEqual([r[0] for r in plan], [0, 1, 0, 1, 0, 1, 0, 2, 2, 1])
        self.assertEqual(plan[-2][-2:], (BUS+PAGE+204*512, 511111))
        self.assertEqual(plan[-1][2], 4)
        self.assertEqual(runs[key]["callbacks"], 2)

    def test_positive_excess_only(self):
        s = dict(run=0, lba=101, addr=BUS, width=30, stores=7680, visits=960, start=1,
                 ready=101, returned=110, under=0, stops=0)
        active = dict(s, start=200, ready=332, under=16)
        self.assertEqual(debit(s, active)["count"], 15)
        self.assertEqual(debit(s, dict(active, ready=290))["count"], 0)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            debit(s, dict(active, addr=BUS+PAGE))

    def test_never_debit_an_unseen_launch(self):
        source, manifest, _ = sample()
        fields = dict(source.clocks[13][0]["charges"]["fast"], publish_cache=490)
        calls = [replace(c, costs=((17, 13000, 519, 20),)*2) for c in source.ordered()]
        source = replace(source, clocks={13: [{"charges": {"fast": fields}}]*2},
                         parts={"phase": calls})
        budget = planner.Budget.size_only(PAGE, 16384, 3)
        _, program = next(planner.profiles(source, budget, manifest=manifest, scopes=("chain",)))
        plan = planner.Plan(2, 2, 1, False)
        pending, visits = {}, Counter()
        original = replay(program, plan, {}, pending, visits)
        self.assertGreater(len(pending), 0)
        for a, b in zip(original, planner.replay(program, plan)):
            self.assertEqual(a["io"], b["io"])
            self.assertEqual(a["sd_stretch"], 0)
        missing = {}
        paid = replay(program, plan, {k: 32 for k in pending}, missing, Counter())
        self.assertFalse(missing)
        for a, b in zip(original, paid):
            self.assertEqual(b["sd_stretch"], 32*(b["overlaps"]-b["additional"]))
            self.assertGreater(b["sd_occupied"], a["sd_occupied"])
            self.assertEqual(a["pi_bytes"], b["pi_bytes"])


if __name__ == "__main__":
    unittest.main()
