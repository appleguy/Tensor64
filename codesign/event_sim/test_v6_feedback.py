import unittest

from .buffer_feedback import Limit, after
from .v6_feedback import actions, POLICIES, trace
from .v6_discovery import causal_counts


class Feedback(unittest.TestCase):
    def test_miss_observed_only_after_issuing(self):
        windows = [[[{ "ready":min(n,ready) } for n in range(9)] for _ in range(5)]
                   for ready in (8,6)]
        a = actions(POLICIES["ready2"], [1,0,0,0,0], windows, layers=5)
        self.assertEqual(a, ((8,6,6,7,7),))
        b = actions(POLICIES["ready2"], [0,1,0,0,0], windows, layers=5)
        self.assertEqual(b, ((8,8,6,6,7),))

    def test_reproduces_original(self):
        windows = [[[{ "ready":min(n,ready) } for n in range(9)] for _ in range(12)]
                   for ready in (8,7,6)]
        for mode in ("token","long","burst","alternating","spike"):
            schedule = trace(mode, 3, 36)
            expected = causal_counts([8]*12, lambda s,i,n:
                                      windows[schedule[s*12+i]][i][n]["ready"] == n, 36)
            self.assertEqual([list(r) for r in actions(POLICIES["react8"],schedule,windows)],
                             expected)

    def test_cold_start_and_bounds(self):
        with self.assertRaises(ValueError):
            after(Limit(6),7,8)
        self.assertEqual(after(Limit(8),0,8,direct=True).count,1)
        self.assertEqual(after(Limit(8),4,8).count,7)
        self.assertEqual(after(Limit(8),8,8,probe=1).count,8)

    def test_fixed_never_observes(self):
        self.assertEqual(actions(POLICIES["fixed7"],[2]*3,None,layers=3),((7,7,7),))

    def test_slow_probe_backoff(self):
        state = Limit(8)
        limits = []
        for _ in range(9):
            limits.append(state.count)
            state = after(state,min(7,state.count),8,probe=1,direct=True,backoff=True)
        self.assertEqual(limits,[8,7,7,8,7,7,7,7,8])
        self.assertEqual(after(Limit(8),8,8,probe=1,backoff=True).interval,1)
