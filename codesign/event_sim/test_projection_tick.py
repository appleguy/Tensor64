from importlib.util import find_spec
import unittest

from .model_graph import keras_graph, onnx_graph
from .projection_tick import evaluate


class KerasProjectionTickTest(unittest.TestCase):
    def test_single_position_linear_dense(self):
        tensor = {"class_name": "__keras_tensor__", "config": {
            "keras_history": ["input", 0, 0], "shape": [1, 1, 64], "dtype": "float32"}}
        graph = keras_graph({"class_name": "Functional", "config": {
            "name": "single_position", "input_layers": ["input", 0, 0],
            "output_layers": ["projection", 0, 0], "layers": [
                {"name": "input", "class_name": "InputLayer", "config": {}},
                {"name": "projection", "class_name": "Dense",
                 "config": {"units": 32, "activation": "linear", "use_bias": False},
                 "inbound_nodes": [{"args": [tensor], "kwargs": {}}]},
            ]}})
        self.assertEqual(evaluate(graph)["traffic"], {"w4_bytes": 1032, "projection_calls": 1})


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class ProjectionTickTest(unittest.TestCase):
    def test_static_shared_gemm_and_symbolic_cut(self):
        from onnx import TensorProto as T, helper as h

        x = h.make_tensor_value_info("x", T.FLOAT, [1, 512])
        dynamic = h.make_tensor_value_info("tokens", T.FLOAT, ["sequence", 512])
        weight = T(name="weight", data_type=T.FLOAT, dims=[512, 512])
        nodes = [h.make_node("Gemm", ["x", "weight"], ["a"], transB=1),
                 h.make_node("Relu", ["a"], ["b"]),
                 h.make_node("Gemm", ["b", "weight"], ["out"], transB=1),
                 h.make_node("Gemm", ["tokens", "weight"], ["other"], transB=1)]
        outputs = [h.make_tensor_value_info("out", T.FLOAT, [1, 512]),
                   h.make_tensor_value_info("other", T.FLOAT, ["sequence", 512])]
        g = onnx_graph(h.make_model(h.make_graph(nodes, "shared", [x, dynamic], outputs,
                                               initializer=[weight])))
        result = evaluate(g, w8_weights=["weight"])
        self.assertEqual(result["operator_cuts"], {"onnx:Relu": 1, "onnx:Gemm": 1})
        self.assertEqual(result["unique_projection_bytes"], 512 * 516)
        self.assertEqual(result["traffic"]["w8_bytes"], 2 * 512 * 516)
        self.assertGreaterEqual(result["projection_schedule_ms"], result["resource_service_ms"]["pi"])
        priced = evaluate(g, w8_weights=["weight"], operator_prices={"onnx:Relu": ("rsp", 500)})
        self.assertAlmostEqual(priced["resource_service_ms"]["rsp"] - result["resource_service_ms"]["rsp"],
                               0.5, places=4)
        with self.assertRaisesRegex(ValueError, "unknown cut prices"):
            evaluate(g, operator_prices={"onnx:Missing": ("rsp", 500)})
        with self.assertRaisesRegex(ValueError, "unlowered W8 weights"):
            evaluate(g, w8_weights=["missing"])

    def test_haidass_projection_and_cache_counts(self):
        from .haidass_tick import budget

        result = budget(128)
        self.assertEqual(result["int8_kv_plus_fp16_scales_bytes"], 4190208)
        self.assertEqual(result["w4_body_w4_head"]["traffic"]["projection_calls"], 126)
        self.assertEqual(result["w4_body_w4_head"]["traffic"]["w4_bytes"], 65833344)
        self.assertEqual(result["w4_body_w8_head"]["traffic"]["w8_bytes"], 19021824)
        self.assertEqual(result["w4_body_w8_head"]["operator_cuts"]["t64.haidass:CausalAttention"], 31)
