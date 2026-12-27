import unittest
from types import SimpleNamespace

from .v6_discovery import causal_counts, ranking, select
from .v6_schedule import LAYERS


class Decision(unittest.TestCase):
    def test_never_consults_pending_read(self):
        actions = []
        def complete(step, i, n):
            actions.append(n)
            return n <= 6
        self.assertEqual(causal_counts([8]*4, complete, 2, probe_every=3),
                         [[8,7,6,6],[6,7,6,6]])
        self.assertEqual(actions, [8,7,6,6,6,7,6,6])

    def test_local_limits_and_inactive(self):
        reads = []
        def complete(step,i,n):
            reads.append((step,i,n))
            return False
        plan = causal_counts([0,8,0,3,7], complete, 1)
        self.assertEqual(plan, [[0,8,0,3,2]])
        self.assertEqual(reads, [(0,1,8),(0,3,3),(0,4,2)])

    def test_exclusion_and_fixed_count(self):
        def prompt(first):
            return [None,SimpleNamespace(layers=[(first,4,5,6)]*LAYERS)]
        scores = ranking(SimpleNamespace(prompts=[prompt(0),prompt(1),prompt(2)]),0)
        self.assertEqual([m.bit_count() for m in select(scores,7,uniform=True)], [7]*LAYERS)
        self.assertEqual(sum(m.bit_count() for m in select(scores,69)),69)
        self.assertEqual(select(scores,5,uniform=True), (0b1110110,)*LAYERS)
        self.assertEqual(scores[0],(-2,0,4))
