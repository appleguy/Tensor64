"""Run: python -m unittest test_frontend   (from this folder, in the trial's venv)."""
import json
import unittest
from pathlib import Path

import torch

import named_ops
import price_join
import whole


def made_up_model(family, layers=2, **more):
    """A small made-up config and the GGUF-style header that goes with it."""
    width, heads, kv, head, inner, vocab = 128, 4, 2, 32, 192, 256
    config = dict(model_type=family, hidden_size=width, num_attention_heads=heads, num_key_value_heads=kv, head_dim=head,
                  intermediate_size=inner, vocab_size=vocab, num_hidden_layers=layers, tie_word_embeddings=True, **more)
    experts = config.get("num_local_experts")
    tensors = [("token_embd", [vocab, width], "Q8_0"), ("output_norm", [width], "F32")]
    for i in range(layers):
        stack = [experts] if experts else []
        x = "_exps" if experts else ""
        tensors += [(f"blk.{i}.{n}", s, e) for n, s, e in (
            ("attn_norm", [width], "F32"), ("ffn_norm", [width], "F32"), ("attn_q", [heads * head, width], "Q8_0"),
            ("attn_k", [kv * head, width], "Q8_0"), ("attn_v", [kv * head, width], "Q8_0"),
            ("attn_output", [width, heads * head], "Q8_0"), ("ffn_gate" + x, [*stack, inner, width], "Q8_0"),
            ("ffn_up" + x, [*stack, inner, width], "Q8_0"), ("ffn_down" + x, [*stack, width, inner], "Q8_0"))]
        if experts:
            tensors.append((f"blk.{i}.ffn_gate_inp", [experts, width], "F32"))
    return {"config": config, "header": {"tensors": [{"name": n + ".weight", "shape": s, "encoding": e} for n, s, e in tensors]}}


class Bodies(unittest.TestCase):
    def test_named_operations_compute_what_the_library_computes(self):
        from transformers.models.llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb
        torch.manual_seed(0)
        x, angle = torch.randn(1, 2, 3, 8), torch.randn(1, 3, 8)
        library = LlamaRMSNorm(8, eps=1e-5)
        with torch.no_grad():
            torch.testing.assert_close(named_ops.norm(x, library.weight, 1e-5), library(x))
            theirs, _ = apply_rotary_pos_emb(x, x, angle.cos(), angle.sin())
            torch.testing.assert_close(named_ops.rotate(x, angle.cos()[:, None], angle.sin()[:, None]), theirs)


class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dense = whole.build(made_up_model("llama"), "dense")
        cls.routed = whole.build(made_up_model("mixtral", num_local_experts=6, num_experts_per_tok=2), "routed")

    def stage(self, work, op):
        return next(s for s in work["stages"] if s["op"] == op)

    def test_every_header_tensor_is_read_and_has_its_shape(self):
        self.assertEqual((self.dense["header_unused"], self.routed["header_unused"]), ([], []))
        wrong = made_up_model("llama")
        wrong["header"]["tensors"][-1]["shape"] = [1, 1]
        with self.assertRaises(ValueError):
            whole.build(wrong, "wrong")

    def test_last_layer_keeps_keys_and_values_for_every_position(self):
        for work in (self.dense, self.routed):
            self.assertEqual(self.stage(work, "1 attention")["positions"], "all")
            self.assertEqual({b["name"].split()[1] for b in self.stage(work, "1 attention")["blocks"]}, {"k", "v"})
            self.assertEqual(self.stage(work, "1 attention output")["positions"], "last")
            self.assertEqual(self.stage(work, "0 attention output")["positions"], "all")
            self.assertEqual(self.stage(work, "output")["positions"], "last")

    def test_one_code_for_the_matrices_that_read_one_value(self):
        summary = self.routed["codes_summary"]
        # Two layers: queries/keys/values, attention output, experts' gate and up, one down input an expert; plus the output.
        self.assertEqual(summary["codes"], 2 * (3 + 6) + 1)
        self.assertEqual(summary["with norm_code"], 2 * 2 + 1)

    def test_routed_blocks_wait_for_their_router(self):
        experts = self.stage(self.routed, "1 experts")
        self.assertEqual(experts["known_after"], "1 router")
        self.assertEqual(self.routed["choices"]["1"], {"items": 6, "take": 2})
        self.assertEqual({b["kernel"] for b in experts["blocks"]}, {"gate/up|q8", "down|q8"})

    def test_choices_take_the_planner_shapes_and_no_price_is_written(self):
        blocks = [b for s in self.routed["stages"] for b in s["blocks"]]
        self.assertFalse({"rsp", "cpu", "alone_cpu_us", "positions_per_load"} & {k for b in blocks for k in b})
        empty = {"cpu": {}, "rsp": {}}
        self.assertEqual({(b["kind"], b["kernel"]) for b in blocks if "either" in b}, {("activation", "down|q8")})
        self.assertTrue(all(b["either"] == empty for b in blocks if "either" in b))
        for name, kind in (("1 attention output", "attention math"), ("1 router", "router")):
            self.assertEqual((self.stage(self.routed, name)["kind"], self.stage(self.routed, name)["either"]), (kind, empty))
        codes = [c for s in self.routed["stages"] for c in s["codes"]]
        self.assertEqual({c["kind"] for c in codes}, {"input coding"})
        self.assertEqual({tuple(c["either"]) for c in codes}, {("code",), ("code", "norm_code")})

    def test_output_scan_is_offered_in_two_steps_with_sizes_from_the_format(self):
        scan = {s["op"]: s for s in self.routed["stages"] if "when" in s}
        self.assertEqual(set(scan), {"output", "coarse output", "chosen rows, cart", "chosen rows, card"})
        # 128 values: 2 bits of each and 4 one-byte scales; then 6 bits of each and 4 two-byte scales.
        self.assertEqual(scan["coarse output"]["blocks"][0]["bytes"], 128 * (32 + 4))
        self.assertEqual(scan["chosen rows, cart"]["blocks"][0]["bytes"], 96 + 8)
        self.assertEqual(scan["chosen rows, card"]["blocks"][0]["bytes"], 512)
        self.assertEqual({s["words"] for name, s in scan.items() if name != "output"}, {"unchecked"})

    def priced(self, drop=()):
        machine = json.loads(price_join.CONSOLE.read_text())
        for name in drop:
            del machine["unit_prices"][name]
        return price_join.join(self.routed, machine)

    def test_join_prices_every_step_from_the_shared_machine(self):
        work = self.priced()
        router, attention = self.stage(work, "1 router"), self.stage(work, "1 attention output")
        self.assertEqual(set(router["either"]), {"cpu", "rsp"})
        self.assertEqual(set(attention["either"]), {"cpu", "rsp"})
        self.assertEqual({tuple(sorted(b["either"])) for s in work["stages"] for b in s["blocks"] if "either" in b},
                         {("cpu, exact", "cpu, table", "rsp, coded there too", "rsp, tables")})
        for job in work["jobs"].values():
            self.assertLessEqual(job["code_bytes"], work["imem_bytes"])
        self.assertTrue(all(row["source"] for row in work["prices"].values()))
        self.assertEqual({row["uses"] for row in work["pool"]}, {1, 2 / 6})

    def test_a_way_without_a_price_is_named_and_not_offered(self):
        work = self.priced(["activation, exact", "work around an RSP router"])
        self.assertEqual(set(self.stage(work, "1 router")["either"]), {"cpu"})
        self.assertIn("activation, exact", work["missing_prices"])
        self.assertNotIn("cpu, exact", [way for s in work["stages"] for b in s["blocks"] for way in b.get("either", ())])

    def test_a_step_with_no_priced_way_stops(self):
        with self.assertRaisesRegex(KeyError, "convert a result"):
            self.priced(["convert a result"])

    def test_a_price_for_another_unit_stops(self):
        with self.assertRaisesRegex(ValueError, "priced per"):
            price_join.Prices(json.loads(price_join.CONSOLE.read_text())).unit("router", "launch", 1)


if __name__ == "__main__":
    unittest.main()
