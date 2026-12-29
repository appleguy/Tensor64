"""Fast offline structural regressions. Run with repo root on PYTHONPATH."""
import unittest

import q4_issue as issue


class Q4Issue(unittest.TestCase):
    def test_order_and_issue(self):
        score=issue.analyze()
        self.assertEqual(len(score["order"]),104)
        for kind in ("in_order","conservative"):
            c=score["control"][kind]
            p=score["paired"][kind]
            self.assertEqual(c["instructions"],p["instructions"])
            self.assertEqual(c["stalls_by_cause"],p["stalls_by_cause"])
            self.assertEqual(p["dual_issue_slots"]-c["dual_issue_slots"],136)
            self.assertEqual(c["cycles"]-p["cycles"],136)

    def test_early_refill_and_clobbers(self):
        # Swap a load and its use, two VU ops, a pointer step and a read,
        # or move the branch into the delay slot. Word histogram unchanged.
        for a,b in [(26,46),(24,26),(3,0),(102,103)]:
            order=issue.permutation()
            i,j=order.index(a),order.index(b)
            order[i],order[j]=b,a
            with self.assertRaises(ValueError):
                issue.analyze(order)


if __name__=="__main__":
    unittest.main()
