"""Round-trip Keras 3 structure through Tick using published candidate geometry."""
import json
import os
from pathlib import Path
import subprocess
import unittest

from .dense_keras import read_spec
from .arm_pricing_v1 import price_arm

CATALOG = Path(__file__).resolve().parents[1] / "candidates/real-checkpoints-v2/results.json"


@unittest.skipUnless(os.getenv("KERAS_PYTHON"), "set KERAS_PYTHON to the torch/Keras 3 interpreter")
class DenseGraphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for r in json.loads(CATALOG.read_text())["candidates"]
                    if r["family"] == "llama" and r["parameters"] < 300_000_000
                    and r["tick"].get("sim_tick_run")]
        cls.graphs = json.loads(subprocess.check_output(
            [os.environ["KERAS_PYTHON"], "-c", """
import json, sys
from codesign.event_sim.dense_keras import projection_graph
models = {}
for row in json.load(sys.stdin):
    graph = projection_graph(row)
    models[row['model_id']] = (graph.count_params(), json.loads(graph.to_json()))
print(json.dumps(models))
"""], input=json.dumps(cls.rows), text=True, env=dict(os.environ, KERAS_BACKEND="torch")))

    def test_catalog(self):
        self.assertIn("HuggingFaceTB/SmolLM2-135M", self.graphs)
        self.assertGreater(len({r["hidden_size"] for r in self.rows}), 1)
        for row in self.rows:
            with self.subTest(model=row["model_id"]):
                count, graph = self.graphs[row["model_id"]]
                spec = read_spec(graph, 128)
                result = price_arm(spec)
                previous = row["tick"]["sim_tick"]
                self.assertEqual(count, row["parameters"])
                for k in ("hidden", "layers", "ffn", "kv_heads", "kv_head_dim", "vocab", "head"):
                    self.assertEqual(result["spec"][k], previous["spec"][k])
                self.assertEqual(len(result["event_plan"]), previous["event_count"])
                self.assertIsNone(result["ms_token"]["value"])
                if row["model_id"] == "HuggingFaceTB/SmolLM2-135M":
                    self.assertEqual(result["cartridge_bytes"]["minimum_analytic_bytes"], 67765248)

    def test_edges_and_head(self):
        _, original = self.graphs["HuggingFaceTB/SmolLM2-135M"]
        layers = original["config"]["layers"]
        table = next(i for i in layers if i["class_name"] == "ReversibleEmbedding")
        attention = next(i for i in layers if i["class_name"] == "GroupedQueryAttention")
        for record, key, value in [
                (table["config"], "tie_weights", False),
                (attention["config"], "num_key_value_heads", 1),
                (attention["inbound_nodes"][0]["args"][1]["config"], "keras_history",
                 original["config"]["input_layers"])]:
            with self.subTest(key=key):
                old = record[key]
                try:
                    record[key] = value
                    with self.assertRaises(ValueError):
                        read_spec(original, 128)
                finally:
                    record[key] = old
