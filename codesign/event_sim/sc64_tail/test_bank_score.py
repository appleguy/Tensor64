import unittest

from .bank_score import plan, predict, release_spans, score


class BankScoreTest(unittest.TestCase):
    def test_first_covering_descriptor_not_proportional_interpolation(self):
        for cuts, jobs, expected in ((3, 39, [1, 2, 2, 3]), (4, 51, [1, 2, 3, 4])):
            shape = plan(cuts)
            self.assertEqual((len(shape), sum(shape)), (jobs, 7344))
            edges = [j*1_000_000 for j in range(jobs+1)]
            rows = release_spans(cuts, edges[:-1], edges[1:])
            self.assertEqual(rows, [expected]*12)

    def test_head_can_lag_last_edge(self):
        case = dict(arm="overlap", dense_count=10000000, dense_end=10000100,
                    first_poll=10000200, after_both=100, polls=[dict(hi=10000500)],
                    trace=dict(dat=dict(pulses_ns=[[5000, 7000]]), offset_ns=[-500, 500]))
        base = dict(mode="image_c", timing_usable=True, trace_usable=True,
                    cases=[dict(case, case="overlap1"), dict(case, case="overlap2")])
        prices = dict(rate=24, command_us=225, gap_us=2)
        frozen = predict(base, dict(selected=dict(sectors=[194, 193, 121, 73]),
                                    prices=dict(isolated=prices)))
        a, b = frozen["prior"].values()
        self.assertAlmostEqual(b["raw"] - a["raw"], .227 * 12)
        self.assertEqual(a["wall"], b["wall"])
        self.assertLess(b["raw"], b["observed"])
        with self.assertRaises(ValueError):
            score(dict(base, trace_usable=False), frozen)
