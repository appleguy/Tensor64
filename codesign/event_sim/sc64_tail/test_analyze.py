"""Synthetic event tests. Run as codesign.event_sim.sc64_tail.test_analyze."""
import unittest

from .analyze import TAIL, _arm, _fields, parse, retire
from .calibrate import HYBRID, fit


def sample(index, n, collector=0, response=10, card=7):
    raw = 100*(index+1)
    end = raw+collector
    stop = [end+3, end+4, end+response, end+card] if n > 1 else [-1]*4
    ready = max(end, *stop)
    return _fields(TAIL, [40, 1, 0, index, n, raw-76, raw-80, raw, raw-77, raw-3,
                          end, end, end, 256*n, 16, 0, *stop, ready+1, ready+2, 0])


class RetirementTest(unittest.TestCase):
    def test_only_exposed_card_wait(self):
        self.assertEqual(retire(sample(0, 1))["status_ticks"], 2)
        self.assertEqual(retire(sample(0, 68, 9))["status_ticks"], 21)
        job = retire(sample(0, 68, 9, card=15))
        self.assertEqual((job["collect_ticks"], job["busy_exposed_ticks"], job["status_ticks"]),
                         (9, 5, 26))

    def test_reject_leading_head_or_premature_last_write(self):
        for key in ("head", "status", "last_write", "writes", "cmd_start", "stop"):
            row = sample(1, 16)
            row[key] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                retire(row)

    def test_recorder_clock_relative_to_internal_edges(self):
        plan = dict(jobs=3, sectors=85, busy=40)
        jobs = [sample(i, n) for i, n in enumerate((1, 16, 68))]
        changes = [(j[k]-9, value) for j in jobs for k, value in
                   (("dat_on", 2), ("dma_on", 3), ("dma", 2), ("dat", 0))]
        result = dict(shared=1, pi=0, status=0x80030003, jobs=3, stops=2, commands=5,
                      mismatch=0, reads=0, bad=0, violations=0, minfill=99)
        self.assertEqual(len(_arm(plan, jobs, changes, [16, 12, 2], result)["jobs"]), 3)
        changes[-1] = (changes[-1][0]+1, 0)
        with self.assertRaisesRegex(ValueError, "relative clock"):
            _arm(plan, jobs, changes, [16, 12, 2], result)

    def test_partial_log_rejected(self):
        with self.assertRaisesRegex(ValueError, "terminal"):
            parse(["SDPLAN,40,3000,4,450,3,85,8"])

    def test_effective_delay_is_per_job(self):
        jobs = [dict(job=i, dat_ns=22030+20940*(n-1)+300000, gap_ns=2170 if i else None)
                for i, n in enumerate(HYBRID)]
        estimate = fit(dict(cases=[dict(trace=dict(jobs=jobs))]))
        self.assertEqual((estimate["lat"], estimate["ncr"]), (15000, 5))
