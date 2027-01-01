"""Operator rules on small ONNX graphs, and a planner file with missing kernels. Needs onnx and networkx (the Keras env)."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import any_work
import operators


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.unknown = operators.describe(any_work.load("scaled:gdn2"))

    def one(self, kind):
        return next(r for r in self.records if r["kind"] == kind)

    def test_every_operator_has_a_rule(self):
        self.assertEqual(self.unknown, [])

    def test_recurrent_step_follows_the_prompt_in_small_parts(self):
        step = self.one("recurrent step")
        self.assertEqual((step["order"], step["parts"], step["state"]["values"]), ("prompt", 64, 8 * 64 * 64))
        self.assertEqual(2 * step["state"]["values"] // step["parts"], 1024)

    def test_short_convolution_runs_together_with_a_fixed_ring(self):
        row = self.one("short convolution")
        self.assertEqual((row["order"], row["state"]["kind"]), ("any", "fixed"))

    def test_history_grows_and_a_ring_does_not(self):
        short, long = (operators.states(self.records, n) for n in (16, 32))
        grown = {name for name in short if long[name] != short[name]}
        self.assertTrue(grown and all(name.endswith(".history") for name in grown))

    def test_tied_table_is_one_weight(self):
        self.assertEqual(list(operators.weights(self.records)).count("vocab"), 1)

    def test_every_price_names_its_source_and_bytes_are_kept(self):
        work, rows = any_work.planner_work(self.records, {"q8 matrix 512x512, 1 positions": {"event": {"us": 100.}}})
        standing = {row["kernel"]: row["standing"] for row in rows}
        self.assertEqual((standing["gdn2 step 8x64"], standing["q8 matrix 512x512"]), ("formula", "event"))
        stored = sum(r["work"] for r in self.records if r["matrices"]) * 136 // 128
        self.assertEqual(sum(b["bytes"] for s in work["stages"] for b in s["blocks"]), stored)

    def test_formats_are_data(self):
        """One rule changes one weight's size and kernel; nothing else moves."""
        name = next(r["matrices"][0][0] for r in self.records if r["kind"] == "matrix")
        plain, mixed = (any_work.planner_work(self.records, {}, formats=f)[0] for f in ({}, {"rules": [[name, "q4"]]}))
        changed = {a["name"] for s, t in zip(plain["stages"], mixed["stages"]) for a, b in zip(s["blocks"], t["blocks"]) if a != b}
        self.assertTrue(changed and all(block.startswith(name + ".") for block in changed))

    def test_a_published_config_gives_the_published_weight_count(self):
        """Made-up small sizes: 3 recurrent layers, then 1 gated attention layer; the table is stored once."""
        from bindings import gated_delta
        config = dict(model_type="t", hidden_size=128, intermediate_size=256, vocab_size=512, head_dim=32, num_attention_heads=4,
                      num_key_value_heads=2, rotary_dim=16, gdn_head_dim=32, conv_size=4, gdn_layers_per_gqa=3, num_hidden_layers=4,
                      max_position_embeddings=64, tie_word_embeddings=True)
        records, unknown = operators.describe(gated_delta.graph(config))
        delta, attention, ffn = 6 * 128 * 128 + 4 * 32 * 128, 128 * 256 + 2 * 128 * 64 + 128 * 128, 3 * 128 * 256
        self.assertEqual(unknown, [])
        self.assertEqual(sum(operators.weights(records).values()), 512 * 128 + 3 * delta + attention + 4 * ffn)


if __name__ == "__main__":
    unittest.main()
