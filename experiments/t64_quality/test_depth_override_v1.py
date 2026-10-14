"""Random-depth training sampler + eval-time depth override (CPU, tiny model)."""
from pathlib import Path
import random
import subprocess
import sys
import unittest

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.depth_override_v1 import set_depth

TINY = dict(vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=64, shared_ffn_hidden=64,
            n_physical_layers=2, loops=4, use_moe=False, use_engram=False, kv_share_loops=True, head_rank=16)
X = torch.randint(0, 256, (2, 16))


def model(**kw):
    torch.manual_seed(0)
    return T64CSHybrid(T64CSConfig(**{**TINY, **kw}))


class Depth(unittest.TestCase):
    def test_default_unchanged_vs_head(self):
        """Default config: same state_dict and logits as the pre-change module (git HEAD)."""
        src = subprocess.run(["git", "show", "HEAD:experiments/t64_quality/t64cs_hybrid.py"], cwd=REPO,
                             capture_output=True, text=True)
        if src.returncode:
            self.skipTest("no git HEAD")
        import types
        mod = types.ModuleType("old_hybrid"); mod.__package__ = "experiments.t64_quality"
        sys.modules["old_hybrid"] = mod
        exec(compile(src.stdout, "old", "exec"), mod.__dict__)
        ns = mod.__dict__
        torch.manual_seed(0)
        old = ns["T64CSHybrid"](ns["T64CSConfig"](**TINY))
        new = model()
        self.assertEqual(list(old.state_dict()), list(new.state_dict()))
        new.load_state_dict(old.state_dict())
        old.eval(); new.eval()
        self.assertTrue(torch.equal(old(X)[0], new(X)[0]))

    def test_range_sampling(self):
        for dist in ("uniform", "geometric"):
            m = model(loops=8, loops_train_range=(2, 8), loops_train_dist=dist)
            m.train(); random.seed(1)
            seen = []
            for _ in range(300):
                m(X); seen.append(int(m.last_stats["loops"]))
            self.assertEqual((min(seen), max(seen)), (2, 8))
            if dist == "geometric":
                self.assertGreater(seen.count(2), seen.count(8) * 4)
            m.eval(); m(X)
            self.assertEqual(m.last_stats["loops"], 8.0)  # eval at max
        with self.assertRaises(ValueError):
            m = model(loops=4, loops_train_range=(2, 8)); m.train(); m(X)

    def test_set_depth(self):
        m = model(); m.eval()
        base = m(X)[0]
        set_depth(m, 4); self.assertTrue(torch.equal(m(X)[0], base))
        set_depth(m, 2); self.assertEqual(m(X) and m.last_stats["loops"], 2.0)
        m = model(); m.eval()
        info = set_depth(m, 7)
        self.assertTrue(info["extended"])
        out = m(X)[0]
        self.assertEqual(m.last_stats["loops"], 7.0)
        self.assertEqual(m.last_stats["effective_steps_executed"], 14.0)
        self.assertTrue(torch.isfinite(out).all())
        w = m.step_embed.weight
        self.assertEqual(w.shape[0], 14)
        self.assertTrue(torch.equal(w[10], w[6]) and torch.equal(w[13], w[7]))  # clamp to last trained loop

    def test_set_depth_moe_and_gate(self):
        m = model(use_moe=True, num_experts=4, expert_ffn_hidden=32, loop_inject=True); m.eval()
        set_depth(m, 6)
        self.assertEqual(len(m.routers), 12); self.assertEqual(m.loop_gate.numel(), 6)
        self.assertTrue(torch.isfinite(m(X)[0]).all())


if __name__ == "__main__":
    unittest.main()
