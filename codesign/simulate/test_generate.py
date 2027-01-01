#!/usr/bin/env python3
"""Checks a (V6 work equals the existing description) and c (odd invented models are reported, not silently priced).
Run with the Keras env: KERAS_BACKEND=torch .venv-n1/bin/python test_generate.py"""
import json, os, sys, unittest
from pathlib import Path
sys.dont_write_bytecode = True
os.environ.setdefault("KERAS_BACKEND", "torch")
H = os.path.dirname(os.path.abspath(__file__))
WORK = Path(H).resolve().parents[2] / "work" / "general-model"
sys.path.insert(0, H); sys.path.insert(0, str(WORK))
try:
    import keras                                    # graphs.py builds the graphs with it
except ImportError as e:
    sys.exit(f"Keras is missing ({e}). Run: KERAS_BACKEND=torch /Volumes/sNVM/workspaces/Tensor64/codesign/"
             "l1-20261211/lead/stack-20261219/.venv-n1/bin/python test_generate.py")
import generate, graphs, compare_v6

def load(name): return json.load(open(WORK / "inputs" / f"{name}.json"))
def make(config, enc, routes, allow):
    struct = generate.structure(json.loads(graphs.build(load(config)).to_json()))
    return generate.work(struct, load(enc), load(routes), allow)

class Checks(unittest.TestCase):
    def test_v6_work(self):
        name, ref = compare_v6.D["cases"][0]
        w = make("v6.config", "v6.encodings", "v6-1.routes", False)
        self.assertEqual((w["missing"], w["scaled"]), ([], []))
        got = compare_v6.compare(dict(stages=generate.price(w), pool=w["pool"]), ref)
        self.assertEqual([k for k in got["differences"] if not k.startswith("reference pool entries")], [])
        self.assertFalse(any({"rsp", "cpu"} & set(b) for s in w["stages"] for b in s["blocks"]), "work holds no times")
        self.assertTrue(all("phase" in s for s in w["stages"]))
    def test_fixed_memory_formulas_give_the_linked_sizes(self):
        import run
        b = json.load(open(WORK / "build.json"))
        w = make("v6.config", "v6.encodings", "v6-1.routes", False)
        ram, _, ring = run.fixed_sizes(w["shape"], w["pool"], b)
        self.assertEqual(ram, {e["name"]: e["v6_bytes"] for e in b["ram_fixed"]})
        self.assertEqual(ring, b["landings"]["v6_bytes"])
    def test_gate_and_up_of_all_experts_share_one_input(self):
        for name, experts, width in (("v6.config", 24, 768), ("260m.config", 36, 512)):
            rows = generate.shared_inputs(json.loads(graphs.build(load(name)).to_json()))
            wide = [r for r in rows if r["each"] == 2 * experts + 1]    # and the router
            self.assertEqual([(r["values"], r["once"]) for r in wide], [(width, 1)] * 12, name)
            self.assertEqual(sum(r["each"] == 3 for r in rows), 12, name)    # query, key, value
    def test_invented_are_reported(self):
        for config, routes in (("invented-routed.config", "invented-routed.routes"), ("invented-dense.config", "dense.routes")):
            w = make(config, "flat-v6.encodings", routes, True)
            self.assertTrue(any("320 columns" in m for m in w["missing"]), config)
            self.assertTrue(any(m.startswith("no kernel yet") for m in w["scaled"]), config)
            self.assertEqual(len({s["op"] for s in w["stages"]}), len(w["stages"]))

if __name__ == "__main__":
    unittest.main()
