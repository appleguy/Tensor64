"""Divergent stops retain each history and the earlier ordered reference."""
import json
import unittest

from ..t1_natural import evaluate
from ..test_t1_natural import data
from .t1_natural_stream import MODES, service, sensitivity


class NaturalStreamTest(unittest.TestCase):
    def test_pair_groups_and_immutable_costs(self):
        tapes = data()
        # .336 writes JSON, including integer geometry keys serialized as strings.
        base = json.loads(json.dumps(evaluate(tapes,budgets=(48,))))
        record = sensitivity(tapes,base,(48,))["capacities"]["48"]
        ref = base["capacities"]["48"]
        self.assertEqual([p["group"] for p in record["requests"]],["lf_lf","lf_cap","cap_cap"])
        for mode in MODES:
            groups = record["schedules"][mode]["paired"]
            self.assertIsNone(groups["lf_lf"]["q6"]["later_s_per_position"])
            self.assertEqual(groups["lf_cap"]["q4"]["decisions"],3)
            for key, row in groups.items():
                for arm in ("q4","q6"):
                    current, prior = row[arm], ref["paired"][key][arm]
                    self.assertLessEqual(current["total_s"],prior["total_s"]+1e-9)
                    for phase in ("prefill","later"):
                        for field in ("sd_B","pi_B","unused_B","fees_s","pi_fragments","hits"):
                            self.assertEqual(current[phase][field],prior[phase][field])
        base["capacities"]["48"]["requests"][0]["q6_seconds"] += 1
        with self.assertRaisesRegex(ValueError,"changed .336"):
            sensitivity(tapes,base,(48,))

    def test_no_cap_charged_as_another_step(self):
        row = dict(case="a",stop="cap",position="later:2",ordered_s=1.25,floor_s=1.15,miss_after=1)
        times = dict(case="a",stop="cap",position="later:2",ordered=1.25,both=1.19)
        new, = service([row],[times],"both")
        self.assertEqual(new["miss_after"],0)
        self.assertAlmostEqual(new["extra_s"],0.04)
        self.assertEqual(row["miss_after"],1)
        with self.assertRaisesRegex(ValueError,"mismatched step"):
            list(service([row],[dict(times,position="later:3")],"both"))
        with self.assertRaisesRegex(ValueError,"invalid service"):
            list(service([row],[dict(times,both=1.14)],"both"))
