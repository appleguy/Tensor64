"""Run: python -m unittest test_frontend   (from this folder, in the trial's venv)."""
import unittest

import torch
from egglog import EGraph
from torch import nn

import frontend as f
import named_ops
import rewrites as r
import whole


class Two(nn.Module):
    def __init__(self, same, spelling="rsqrt"):
        super().__init__()
        self.a, self.b = f.Blocks(64, 64, "a", "Q4_K"), f.Blocks(64, 64, "b", "Q4_K")
        self.gain = nn.Parameter(torch.ones(64))
        self.same, self.spelling = same, spelling

    def forward(self, x, y):
        power = x.pow(2).mean(-1, keepdim=True) + 1e-5
        n = self.gain * (x * torch.rsqrt(power)) if self.spelling == "rsqrt" else self.gain * (x / torch.sqrt(power))
        return self.a(n) + self.b(n if self.same else y) + torch.cos(x)


def graph(module):
    with torch.no_grad():
        program = torch.export.export(module, (torch.randn(1, 64), torch.randn(1, 64)), strict=False)
    egraph, (matrices, angles, out) = EGraph(), r.terms(program, "t", {"Q4_K": "q8 blocks"})
    egraph.let("out", out[0])
    egraph.run(r.rules * 12)
    return egraph, r.report(egraph, matrices, angles), angles


class Rules(unittest.TestCase):
    def test_equal_inputs_share_one_code(self):
        self.assertEqual(graph(Two(True))[1]["coded inputs"], 1)

    def test_different_inputs_do_not_share(self):
        self.assertEqual(graph(Two(False))[1]["coded inputs"], 2)

    def test_fused_form_is_added_not_substituted(self):
        self.assertEqual(graph(Two(True))[1]["codes with a fused-norm form"], 1)
        self.assertEqual(graph(Two(False))[1]["codes with a fused-norm form"], 1)    # Only the normalized one.

    def test_uncoded_form_stays_open(self):
        self.assertEqual(graph(Two(True))[1]["matrices keeping both forms"], 2)

    def test_cosine_of_data_is_not_position_only(self):
        self.assertEqual(graph(Two(True))[1]["of them position only"], 0)

    def test_another_spelling_of_the_norm_is_missed(self):    # The limit of structural rules, recorded.
        self.assertEqual(graph(Two(True, "divide"))[1]["codes with a fused-norm form"], 0)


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

    def test_positions_per_load_is_open_and_no_price_is_written(self):
        blocks = [b for s in self.routed["stages"] for b in s["blocks"]]
        self.assertEqual({b["positions_per_load"] for b in blocks}, {"open"})
        self.assertFalse({"rsp", "cpu", "alone_cpu_us"} & {k for b in blocks for k in b})


if __name__ == "__main__":
    unittest.main()
