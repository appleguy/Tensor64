"""The paid foreground fields must count every callback exactly once."""
import unittest
from collections import Counter

from ..v8_native_buffers import Call
from ..v8_native_width_overlap import sd_price
from .firmware_planner import difference, lookup_counts, planner, repriced, terms


def sample():
    fields = {"sector_set": 9, "sd_issue": 5, "tag_setup": 3, "publish_cache": 1,
              "fast_arm": 1, "pi_issue": 2, "pi_wait": 20, "fast_restore": 3, "tag_release": 3}
    calls = [Call(i, sector, 13, 2, 60000, boundary, ((17, 13000, 30, 20),)*2)
             for i, (sector, boundary) in enumerate(((0, None), (13, "within"), (26, "within"),
                                                     (0, None), (39, None)))]
    source = planner.Reader({"phase": calls}, {13: [{"charges": {"fast": fields}}]*2},
                            {}, {}, (2, 2), 0, 0, {})
    manifest = [dict(file_sector=0, sectors=13, offset=8*131072)]
    pins = planner.pinned(calls, manifest)
    return source, manifest, pins


class PlannerFees(unittest.TestCase):
    def test_waive_only_a_hit(self):
        source, manifest, pins = sample()
        paid = repriced(source, pins, "unmerged", waive_hit=True)
        self.assertEqual([c.costs[0][0] for c in paid.ordered()], [17, 17, 17, 3, 17])
        self.assertEqual([c.costs[0][0] for c in source.ordered()], [17]*5)
        self.assertEqual(paid.background, source.background)
        probes = lookup_counts(source, manifest, pins)
        self.assertEqual([probes[k]["callbacks"] for k in ("fill", "scratch", "hit")], [1, 3, 1])
        self.assertEqual(probes["scratch"]["probes"], 3)

    def test_merged_lookup(self):
        source, manifest, pins = sample()
        paid = repriced(source, pins, "tails128", waive_hit=True, post=7, lookup=5)
        old = source.ordered()
        new = paid.ordered()
        self.assertEqual(sd_price([c.costs[0] for c in new[1:3]], 1, terms("tails128"))[0], 20)
        self.assertEqual([c.costs[0][0] for c in new], [15, 20, 10, 8, 15])
        for a, b in zip(old, new):
            self.assertEqual(a.costs[0][1:], b.costs[0][1:])
        budget = planner.Budget.size_only(131072, 16384, 3)
        def run(calls):
            _, program = next(planner.profiles(calls, budget, manifest=manifest, merge="tails128",
                                               terms=terms("tails128"), scopes=("chain",)))
            plan = planner.Plan(2, 2, 1, False)
            orders = planner.replay(program, plan)
            planner.certify(program, plan, orders)
            return orders
        reference, candidate = run(source), run(paid)
        self.assertEqual(candidate[0]["sd_commands"], 3)
        self.assertEqual(candidate[0]["sd_submit"], 50)
        self.assertEqual(candidate[0]["resident_host"], 8)
        self.assertEqual(difference(reference, candidate)["io_s"], 10/planner.HZ)

    def test_refuse_double_discount_or_different_work(self):
        source, manifest, pins = sample()
        with self.assertRaisesRegex(ValueError, "original submit"):
            repriced(repriced(source, pins, "unmerged", post=7), pins, "unmerged")
        with self.assertRaisesRegex(ValueError, "map mismatch"):
            lookup_counts(source, manifest, {})
        with self.assertRaisesRegex(ValueError, "changed useful"):
            difference([Counter(pi_commands=4)], [Counter(pi_commands=3)])
        with self.assertRaisesRegex(ValueError, "issue contract"):
            repriced(source, pins, "wire256")


if __name__ == "__main__":
    unittest.main()
