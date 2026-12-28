"""Capped routing, cache accounting and saved-output fixtures."""
import unittest
from codesign.event_sim.v6_trace import Prediction, read_trace
from codesign.planner import route_cache
from weight_routes import compare_cache, route_inputs


class RouteChecks(unittest.TestCase):
    def setUp(self):
        self.panel = {"a":{"prompt":[3]*126,"arms":{"Q8":{"ids":[2,7]},"V8":{"ids":[6,7]}}}}
        lines = []
        for bits in (8,4):
            for mode in ("matched","free"):
                first = 2 if bits==8 else 6
                for i,token in enumerate((3,2 if mode=="matched" else first)):
                    keys = [0,1,2,3]*12
                    if bits==4 and i:
                        keys[:4]=[1,0,2,3]
                        keys[4]=4
                    route = ",".join(map(str,keys if i else keys*126))
                    lines.append(f"STEP\ta\t{bits}\t{mode}\t{i}\t{token}\t{7 if i else first}\t{route}")
        self.arms,_ = read_trace(lines)

    def test_matching_distinguishes_membership_and_rank(self):
        counts = route_inputs(self.arms,self.panel)
        self.assertEqual((counts["rank_changed"],counts["members_changed"],counts["replaced"]),(2,1,1))
        self.assertEqual(counts["groups"],12)

    def test_129th_id_refused(self):
        rows=self.arms[4,"matched"]["a"]
        rows.append(rows[-1])
        with self.assertRaisesRegex(ValueError,"over budget"):
            route_inputs(self.arms,self.panel)

    def test_missing_arm_and_free_drift(self):
        self.panel["a"]["arms"]["V8"]["ids"]=[2,7]
        with self.assertRaisesRegex(ValueError,"saved free"):
            route_inputs(self.arms,self.panel)
        del self.arms[8,"matched"]
        with self.assertRaisesRegex(ValueError,"expected"):
            route_inputs(self.arms,self.panel)

    def test_charge_once_per_prompt(self):
        step = Prediction(1,2,((0,1,2,3),)*12)
        folds = {"a":[step]*4,"b":[step]*4}
        layout = {"layers":[dict(up=1,gate=1,down=1)]*12,"tied":1}
        results = compare_cache(route_cache,folds,layout,1792)
        self.assertEqual(results["pins_net"],4*1792)
        self.assertEqual(results["lru_net"],0)
        self.assertEqual(results["head_net"],4*1792)


if __name__ == "__main__":
    unittest.main()
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.20.6
