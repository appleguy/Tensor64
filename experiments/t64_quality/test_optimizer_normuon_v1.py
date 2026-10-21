"""L18 adoption contract: AdamW default unchanged, NorMuon path trains, state round-trips, queue key validates (CPU only)."""
import copy, json, unittest
import torch
from experiments.t64_quality.train_t64cs import build_optimizer, param_groups
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as q


def _model():
    cfg = T64CSConfig(vocab_size=512, max_seq_len=64, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16,
                      n_physical_layers=2, loops=2, shared_ffn_hidden=128, use_engram=False,
                      engram_v2={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [257, 509], "table_bits": 4, "seed": 0})
    torch.manual_seed(0)
    return T64CSHybrid(cfg)


def _loss(m, x):
    out = m(x[:, :-1])
    return torch.nn.functional.cross_entropy((out[0] if isinstance(out, tuple) else out).reshape(-1, 512), x[:, 1:].reshape(-1))


def _steps(m, opt, x, n):
    ls = []
    for _ in range(n):
        l = _loss(m, x); opt.zero_grad(); l.backward(); opt.step(); ls.append(float(l))
    return ls


class OptimizerContract(unittest.TestCase):
    def test_adamw_default_is_plain_adamw(self):
        a, b = _model(), _model()
        x = torch.randint(0, 512, (4, 33))
        oa = build_optimizer("adamw", param_groups(a, 0.1, 5.0), 1e-3, 0.1, 1.0, False)
        ob = torch.optim.AdamW(param_groups(b, 0.1, 5.0), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
        _steps(a, oa, x, 3); _steps(b, ob, x, 3)
        for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
            self.assertTrue(torch.equal(pa, pb), n)

    def test_normuon_trains_finite_and_state_roundtrips(self):
        m = _model(); x = torch.randint(0, 512, (4, 33))
        opt = build_optimizer("normuon", param_groups(m, 0.1, 5.0), 1e-3, 0.1, 1.0, False)
        ls = _steps(m, opt, x, 4)
        self.assertTrue(all(map(torch.isfinite, map(torch.tensor, ls))))
        self.assertLess(ls[-1], ls[0])
        self.assertGreater(len(opt.param_groups[0]["params"]), 0)
        self.assertTrue(all(p.ndim == 2 for p in opt.param_groups[0]["params"]))
        sd = opt.state_dict(); m2 = copy.deepcopy(m)
        opt2 = build_optimizer("normuon", param_groups(m2, 0.1, 5.0), 1e-3, 0.1, 1.0, False)
        opt2.load_state_dict(sd)
        l1 = _steps(m, opt, x, 1); l2 = _steps(m2, opt2, x, 1)
        self.assertAlmostEqual(l1[0], l2[0], places=6)

    def test_queue_key(self):
        row = {"id": "T", "arch": {"d_model": 512}, "train": {"steps": 10, "compile": "model", "python": "p", "optimizer": "normuon", "muon_lr_mult": 1.0}}
        q.validate_append_entry(row, set())
        for bad in ({"optimizer": "muon"}, {"compile": "off"}):
            r = copy.deepcopy(row); r["train"].update(bad)
            with self.assertRaises(ValueError):
                q.validate_append_entry(r, set())
        r = copy.deepcopy(row); del r["train"]["optimizer"]
        with self.assertRaises(ValueError):
            q.validate_append_entry(r, set())  # muon_lr_mult without normuon


if __name__ == "__main__":
    unittest.main()
