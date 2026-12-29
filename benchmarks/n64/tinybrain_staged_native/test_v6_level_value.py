import unittest

from codesign.tick_e2e import whole_policy
from v6_level_value import cases, usable_bytes, solve_cases


class ValueTest(unittest.TestCase):
    def setUp(self):
        self.grant = dict(windows=[[0, 16], [32, 40], [48, 58], [64, 72]], exclusions=[])

    def test_equal_granted_bytes_do_not_join_disjoint_ranges(self):
        arms = {name: windows for name, windows, _ in cases(self.grant)}
        removed = arms["largest-window-withheld"]
        spread = arms["same-byte-trim-two-windows"]
        self.assertNotEqual(removed, spread)
        self.assertEqual(usable_bytes(dict(self.grant, windows=removed)), 26)
        self.assertEqual(usable_bytes(dict(self.grant, windows=spread)), 26)
        for windows in arms.values():
            self.assertTrue(all(any(lo <= a < b <= hi for lo, hi in self.grant["windows"])
                                for a, b in windows))

    def test_available_bytes_debit_nested_exclusions_once(self):
        self.assertEqual(usable_bytes(dict(self.grant, exclusions=[[1, 6], [2, 4], [36, 40]])), 33)

    def test_shape_restriction_only_changes_rank_eligibility(self):
        # The production branches survive even when a layer has no retained ranks.
        from unittest.mock import patch
        incumbent = dict(self.grant, address_space="cart_pi_absolute",
                         publication="prefill_once_through_stop")
        policy = dict(placement=incumbent, groups=[object()], repeats=3, scale=10, contention=0)
        model = dict(expert_layers=[dict(layer=0, group="Q4"), dict(layer=1, group="HALF")])
        branches = [whole_policy.Branch(i, f"route{i}", ("hit",), ("miss",), 2, (2, 1))
                    for i in range(2)]
        with patch("whole_v6.sequence", return_value=branches), \
             patch.object(whole_policy, "score", return_value=({}, {"status": "modeled"}, 0)) as score:
            rows = list(solve_cases(policy, {}, model))
        restrictions = {row[0]: call.args[0] for row, call in zip(rows[1:], score.call_args_list)}
        q4 = restrictions["full-q4-only"]
        half = restrictions["full-half-only"]
        self.assertEqual([x.rank_weights for x in q4], [(2, 1), ()])
        self.assertEqual([x.rank_weights for x in half], [(), (2, 1)])
        for i in range(2):
            self.assertEqual(q4[i].miss, branches[i].miss)
            self.assertEqual(half[i].hit, branches[i].hit)
        self.assertTrue(all(call.args[2]["exclusions"] == self.grant["exclusions"]
                            for call in score.call_args_list))


if __name__ == "__main__":
    unittest.main()
