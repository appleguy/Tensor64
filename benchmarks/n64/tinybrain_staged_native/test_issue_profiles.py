"""Test bounded issue-profile coverage and malformed cost inputs."""
from types import SimpleNamespace as NS
import unittest

from decision_export import issue_profiles


def step(role, layer):
    return NS(wave=NS(requests=[NS(band=NS(role=role,layer=layer))]))


class IssueProfiles(unittest.TestCase):
    def setUp(self):
        self.stages = [step(role,layer) for layer in range(12) for role in ("q","k","v","o")]
        self.stages.append(step("head",-1))

    def test_scoped_exact_profiles(self):
        profiles, prices, exhaustive = issue_profiles(self.stages,{"head":{"serial":0,"early":5}})
        self.assertTrue(exhaustive)
        self.assertEqual(set(profiles), {(a,)*48+(h,) for a in (False,True) for h in (False,True)})
        self.assertEqual(prices,((0,0),)*48+((0,5),))

    def test_all_49_prices_have_bounded_search(self):
        keys = [f"{r}{i}" for i in range(12) for r in ("q","k","v","o")]+["head"]
        costs = {k:{"serial":5,"early":0} for k in keys}
        costs["head"] = {"serial":1,"early":6}
        costs["q0"] = {"serial":0,"early":80}
        profiles, prices, exhaustive = issue_profiles(self.stages,costs)
        self.assertFalse(exhaustive)
        self.assertLessEqual(len(profiles),8)
        self.assertEqual(len(set(profiles)),len(profiles))
        self.assertIn((False,)*49,profiles)
        self.assertIn((True,)*49,profiles)
        preferred = (False,)+(True,)*47+(False,)
        self.assertIn(preferred,profiles)
        self.assertIn(preferred[:-1]+(True,),profiles)
        self.assertIn((True,)+preferred[1:],profiles)
        self.assertEqual((prices[0],prices[-1]),((0,80),(1,6)))

    def test_actual_issue_agrees_with_priced_packets(self):
        from decision_evidence import verify_selection, winner
        from codesign.tick_e2e.joint_horizon import select_rows
        layout=((0, 8), (16, 24))
        rows=[dict(windows=layout,early=True,issues=(True,),metrics={},wall=4,early_launches=((1,),),exposed_issue_ticks=9),
              dict(windows=layout,early=False,issues=(False,),metrics={},wall=8,early_launches=((),),exposed_issue_ticks=0)]
        audit=select_rows(rows,{"wall":1},1,timing=dict(windows=layout,issues=(True,),margin_ticks=1))
        self.assertIs(winner(audit),rows[1])
        wave=dict(packets=[{},{}],actions=[(0,"PI_ISSUE",0,0),(1,"PI_ISSUE",0,1),
                                           (0,"USE",0,0),(1,"USE",0,1)])
        verify_selection(layout, rows[0], [wave])
        with self.assertRaisesRegex(ValueError,"issue order"):
            verify_selection(layout, rows[1], [wave])
        with self.assertRaisesRegex(ValueError,"issue order"):
            verify_selection(layout, dict(rows[0],early_launches=((),)), [wave])

    def test_unknown_matrix_or_malformed_cost(self):
        for costs in ({"q12":{"serial":3,"early":7}},{"head":{"serial":0}},
                      {"head":{"serial":-1,"early":1}},{"head":{"serial":False,"early":1}}):
            with self.subTest(costs=costs), self.assertRaises(ValueError):
                issue_profiles(self.stages,costs)


if __name__ == "__main__":
    unittest.main()
