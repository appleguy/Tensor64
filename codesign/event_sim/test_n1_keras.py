"""N1 adapter acceptance against the checked local v1 graphs and M19 artifacts."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from . import n1_keras as n1

EVIDENCE = n1.DEFAULT_STACK / 'evidence/v1'
AVAILABLE = all((EVIDENCE / (a + '.keras.json')).is_file() for a in ('ctrl','keep8','passbias')) and (n1.DEFAULT_PLANNER / 'problem.py').is_file()

@unittest.skipUnless(AVAILABLE, 'local N1 v1 graphs and M19 planner required')
class N1KerasTest(unittest.TestCase):
    def graph(self, arm):
        return EVIDENCE / (arm + '.keras.json')

    def test_all_structures_and_unpriced_bias(self):
        for arm, held in (('ctrl',0), ('keep8',40), ('passbias',0)):
            with self.subTest(arm=arm):
                result, plan, schedule = n1.simulate_keras(self.graph(arm), policy='structure')
                self.assertEqual((result['arm'], result['visits'], result['held_blocks']), (arm,15,held))
                attn = result["attention"]
                histories = attn["logical_histories"]
                self.assertEqual(len(histories), 18)
                self.assertEqual([histories[f"A{turn}"]["weight_group"] for turn in (1,2,3)],
                                 ["A", "A", "A"])
                self.assertEqual({k for k, v in histories.items() if v["rereads"]}, {"E1","E2","E3"})
                self.assertEqual(attn["history_bytes"], 1216512)
                self.assertFalse(attn["physical_addresses_verified"])
                self.assertIsNone(result['elapsed_us'])
                self.assertIsNone(plan)
                self.assertIsNone(schedule)
        with self.assertRaisesRegex(ValueError, 'lacks a cost model'):
            n1.simulate_keras(self.graph('passbias'), policy='cold')
        with self.assertRaisesRegex(ValueError, 'only valid for ctrl'):
            n1.simulate_keras(self.graph('keep8'), policy='m19')

    def test_reject_attention_alias_or_omission(self):
        with n1.reader(n1.DEFAULT_STACK) as reader:
            data, summary = reader.lower(self.graph("ctrl").read_text(), n1.DEFAULT_PLANNER)
        visits = summary["visit_map"]
        for name, key, value in (
            ("B2.qkv0.0", "reads", ["A.qkv.0"]),
            ("B2.qkv0.0", "deps", ["B1.route.1"]),
            ("E2.qkv1.1", "reads", ["E.qkv.0"]),
            ("A3.o0.0", "dur", 0),
            ("E3.norm2", "deps", ["E3.o0.1"]),
        ):
            with self.subTest(name=name, key=key):
                bad = copy.deepcopy(data)
                next(op for op in bad["ops"] if op["id"] == name)[key] = value
                with self.assertRaisesRegex(ValueError, name):
                    n1.attention_contract(bad, visits)
        alias = copy.deepcopy(visits)
        alias[5]["planner_site"] = "A1"
        with self.assertRaisesRegex(ValueError, "history"):
            n1.attention_contract(data, alias)
        alias = copy.deepcopy(visits)
        alias[9]["last_reread"] = ["E1.qkv1.0", "E1.o1.0"]
        with self.assertRaisesRegex(ValueError, "reread"):
            n1.attention_contract(data, alias)
        extra = copy.deepcopy(data)
        extra["ops"][-1]["reads"].append("A.qkv.1")
        with self.assertRaisesRegex(ValueError, "projection consumers"):
            n1.attention_contract(extra, visits)
        short = copy.deepcopy(data)
        short["static"]["history"] -= 337920
        with self.assertRaisesRegex(ValueError, "history budget"):
            n1.attention_contract(short, visits)
        next(b for b in data["blocks"] if b["id"] == "B.qkv.0")["uses"].pop()
        with self.assertRaisesRegex(ValueError, "projection consumers"):
            n1.attention_contract(data, visits)

    def test_m19_and_cold_addressed(self):
        result, plan, schedule = n1.simulate_keras(self.graph('ctrl'), policy='m19')
        self.assertEqual(result['elapsed_us'], 509135)
        self.assertEqual(result['addressed_check']['ms'], 509.135)
        self.assertEqual(schedule.makespan_ticks, 509135)
        self.assertIn('addr', plan['plan'])
        for arm in ('ctrl', 'keep8'):
            with self.subTest(arm=arm):
                info, plan, schedule = n1.simulate_keras(self.graph(arm), policy='cold')
                self.assertGreater(info['elapsed_us'], 0)
                self.assertEqual(info['addressed_check']['ms'], info['elapsed_us']/1000)
                self.assertFalse(info['timing_qualified'])
                self.assertIn('Cold single token', info['scope'])
                self.assertFalse(info['cross_token_carry'])
                count = 40 if arm == 'keep8' else 0
                self.assertEqual((info['held_loads'], info['held_uses'], info['held_raw_bytes']),
                                 (count, count * 3, count * 41_280))
                keys = {b['id'] for b in plan['problem']['blocks'] if b['kind'] == 'held'}
                self.assertCountEqual([(k, i) for k, i, t in plan['plan']['loads'] if k in keys],
                                      [(k, 0) for k in keys])
                self.assertTrue(plan['plan']['addr'])
                self.assertTrue(schedule.spans)

    def test_bad_graph_and_lookahead(self):
        original = json.loads(self.graph('ctrl').read_text())
        for mutation in ('reorder', 'wrong_config'):
            data = json.loads(json.dumps(original))
            if mutation == 'reorder':
                data['config']['layers'][4], data['config']['layers'][5] = data['config']['layers'][5], data['config']['layers'][4]
            else:
                data['config']['layers'][4]['config']['top_k'] = 16
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'bad.json'
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    n1.simulate_keras(path, policy='structure')
        for lookahead in (-1, True, 10000):
            with self.subTest(lookahead=lookahead), self.assertRaises(ValueError):
                n1.simulate_keras(self.graph('ctrl'), policy='structure', lookahead=lookahead)

    def test_cli_outputs_and_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, plan, trace = (root / x for x in ('result.json','plan.json','trace.json'))
            with contextlib.redirect_stdout(io.StringIO()):
                n1.main([str(self.graph('ctrl')), '--policy','m19', '--out',str(output), '--plan-out',str(plan), '--trace',str(trace)])
            self.assertEqual(json.loads(output.read_text())['elapsed_us'], 509135)
            self.assertIn('plan', json.loads(plan.read_text()))
            self.assertIn('traceEvents', json.loads(trace.read_text()))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                n1.main([str(self.graph('ctrl')), '--out',str(output)])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                n1.main([str(self.graph('ctrl')), '--policy','structure', '--trace',str(root/'new')])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                n1.main([str(self.graph('ctrl')), '--out',str(self.graph('ctrl'))])

if __name__ == '__main__':
    unittest.main()
