import unittest
from types import SimpleNamespace

from .v6_handoff_decisions import (charge, endpoints, head_bracket, segments,
                                   threshold, visibility, window)


class DecisionTests(unittest.TestCase):
    def test_idle_gap_and_publication_reset(self):
        service = SimpleNamespace(dat=(100,100,100), gaps=(0,5,5), visibility=20)
        jobs = [dict(rank=0,job=i+8,start=0,end=100) for i in range(3)]
        posts = [dict(first=8,end=20),dict(first=10,end=250)]
        release = endpoints(service,jobs,posts)
        self.assertEqual([visibility(r) for r in release.values()],[140,245,370])
        # Slowing DAT eventually activates the earlier train constraint.
        self.assertAlmostEqual(threshold(release[11],410),20.)
        posts[1]["end"] = 200
        self.assertEqual(visibility(endpoints(service,jobs,posts)[11]),350)
        jobs[0]["end"] += 1
        with self.assertRaisesRegex(ValueError,"service"):
            endpoints(service,jobs,posts)

    def test_one_observation_can_cover_two_heads_and_a_later_carry(self):
        polls = [dict(lo=11,hi=14,head=8),dict(lo=21,hi=24,head=10),
                 dict(lo=68,hi=70,head=11)]
        self.assertEqual(head_bracket(polls,9),[11,24])
        self.assertEqual(head_bracket(polls,10),[11,24])
        self.assertEqual(window(polls,23,8)["head"],8)
        self.assertEqual(window(polls,66,8)["head"],10)
        self.assertEqual(window(polls,6,8)["head"],8)

    def test_consumer_never_counted_twice(self):
        ledger = [(10,20,"consume")]
        exposed = charge(ledger,1,True,8,23,[(10,20)])
        self.assertEqual(exposed,5)
        wall = segments(sorted(ledger),24)
        self.assertEqual([wall[k] for k in ("pi_exposed","consume","outside")],[5,10,9])
        self.assertEqual(segments(sorted(ledger),15)["consume"],5)
        with self.assertRaisesRegex(ValueError,"overlap"):
            segments([(0,9,"post"),(5,12,"poll")],12)
