"""Offline sanity checks for published-checkpoint streaming estimates."""
import importlib.util
import json
import math
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "codesign" / "tools" / "sweep_real_checkpoints.py"
spec = importlib.util.spec_from_file_location("sweep_real_checkpoints", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def fake(repo="Example/Test", params=128, config=None):
    return {"repo": repo, "revision": "a" * 40,
            "parameters_from_checkpoint_safetensors": params,
            "source": "https://example.test", "config": config}


class RealCheckpointSweepTest(unittest.TestCase):
    def test_exact_group64_accounting(self):
        q = mod.evaluate(fake(params=65, config={"model_type": "llama", "tie_word_embeddings": True}))
        self.assertEqual(q["readout"]["int4_affine_codes_scale_bias"]["packed_total_bytes_est"], 72)
        self.assertEqual(q["readout"]["int2_affine_codes_scale_bias"]["packed_total_bytes_est"], 40)

    def test_untied_embedding_is_not_fully_streamed_per_token(self):
        q = mod.evaluate(fake(params=500, config={"model_type": "gpt_neox",
                       "hidden_size": 8, "vocab_size": 10, "tie_word_embeddings": False}))
        self.assertEqual(q["params_excluding_input_only_embedding"], 500 - 72)

    def test_unavailable_config_never_claims_full_token_time(self):
        q = mod.evaluate(fake(config=None))
        self.assertIsNone(q["readout"]["int4_affine_codes_scale_bias"]["PI_only_seconds_if_all_used"])

    def test_moe_never_confuses_total_with_active(self):
        for repo, config in [
            ("facebook/MobileMoE-S-Base", None),
            ("Example/MoE", {"model_type": "moe", "num_local_experts": 16}),
        ]:
            q = mod.evaluate(fake(repo=repo, config=config))
            self.assertTrue(q["moe"])
            self.assertIsNone(q["params_excluding_input_only_embedding"])

    def test_real_local_smollm2_header_when_available(self):
        p = mod.SMOL_WEIGHTS
        if not p.is_file():
            self.skipTest("full SmolLM2 checkpoint not on this host")
        with p.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.assertLess(hdr_len, 10 * 1024 * 1024)
            h = json.loads(f.read(hdr_len))
        params = sum(math.prod(v["shape"]) for v in h.values() if "shape" in v)
        self.assertEqual(params, 134_515_008)
        self.assertIn("model.layers.0.self_attn.q_proj.weight", h)

    def test_pinned_catalog_offline_if_present(self):
        folder = mod.OUT / "source_snapshots"
        if not folder.exists():
            self.skipTest("sweep snapshots not yet initialized")
        s = json.loads((folder / "tiiuae--Falcon-H1-Tiny-90M-Instruct.json").read_text())
        self.assertEqual(s["parameters_from_checkpoint_safetensors"], 91_131_072)
        self.assertEqual(s["config"]["num_hidden_layers"], 24)
        self.assertEqual(s["config"]["model_type"], "falcon_h1")


if __name__ == "__main__":
    unittest.main()
