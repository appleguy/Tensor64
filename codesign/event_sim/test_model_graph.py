"""Read actual shared N1 calls and small standard interchange fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec

from .model_graph import topology


@unittest.skipUnless(find_spec("networkx"), "install the optional graph dependencies")
class GraphTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("keras") and find_spec("torch"), "requires graph authoring stack")
    def test_m1_shared_core_and_anchor(self):
        import subprocess
        import os
        import sys
        pkg = Path(__file__).resolve().parents[2] / "trainer_longrun_qk/pkg-launch"
        with tempfile.TemporaryDirectory() as folder:
            for passes, nodes, edges in [(2, 38, 87), (3, 54, 128)]:
                source = Path(folder) / f"m1-{passes}.keras.json"
                subprocess.run([sys.executable, "-B", "-m", "n1stack.m1_graph",
                                "--passes", str(passes), str(source)], cwd=pkg,
                               env=dict(os.environ, KERAS_BACKEND="torch"), check=True)
                data = topology(source)
                self.assertEqual((len(data["nodes"]), len(data["edges"])), (nodes, edges))
                self.assertEqual(data["graph"]["layers"]["core_A"]["native"]["top_k"], 16)
                visits = [n["kwargs"]["visit"] for n in data["nodes"] if n["layer"] == "core_A"]
                self.assertEqual(visits, list(range(passes)))
                anchors = [e for e in data["edges"] if e["source"] == "dense_1@0"
                           and e["target"].startswith("anchor_mix@")]
                self.assertEqual(len(anchors), 5 * passes)

    def test_n1(self):
        import networkx as nx
        inputs = Path(__file__).resolve().parents[2] / "trainer_longrun_qk/pkg-launch/inputs"
        for name in ("ctrl", "passbias", "keep8"):
            with self.subTest(arm=name):
                data = topology(inputs / name / "model.keras.json")
                graph = nx.node_link_graph(json.loads(json.dumps(data)), edges="edges")
                self.assertEqual(graph.number_of_nodes(), 20)
                self.assertEqual(graph.number_of_edges(), 108 if name == "keep8" else 98)
                self.assertEqual(graph.graph["output_layers"], [["head@0", 0], ["head@0", 1]])
                self.assertEqual(graph.nodes["core_A@2"]["layer"], "core_A")
                self.assertTrue(graph.has_edge("core_E@0", "core_A@1"))
                self.assertEqual(graph.has_edge("core_A@0", "core_A@2"), name == "keep8")

    @unittest.skipUnless(find_spec("onnx"), "install ONNX")
    def test_onnx_fanout(self):
        import onnx
        from onnx import helper as h, TensorProto
        x, y = (h.make_tensor_value_info(k, TensorProto.FLOAT, ["batch", 2]) for k in ("x", "y"))
        w = h.make_tensor("w", TensorProto.FLOAT, [2, 2], [1, 0, 0, 1])
        calls = [h.make_node("MatMul", ["x", "w"], ["z"]),
                 h.make_node("Add", ["z", "z"], ["y"])]
        model = h.make_model(h.make_graph(calls, "double", [x], [y], [w]))
        onnx.checker.check_model(model)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "model.onnx"
            onnx.save(model, source)
            data = topology(source)
        self.assertEqual(data["graph"]["outputs"]["y"], ["op:1", 0])
        self.assertEqual([e["slot"] for e in data["edges"] if e["tensor"] == "z"], [0, 1])
        self.assertEqual([e["shape"] for e in data["edges"] if e["tensor"] == "z"],
                         [["batch", 2], ["batch", 2]])
        self.assertEqual(len(data["nodes"]), 4)
