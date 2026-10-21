"""L18 diff review (b2a6af9): resume contract for build_optimizer, mirroring the trainer loop (CPU only).

The trainer sets the schedule with `for g in opt.param_groups: g["lr"] = lr * g["lr_mult"]` after
`opt.load_state_dict(ck["optimizer"])`. torch.optim.Optimizer.load_state_dict replaces its param_groups dicts,
so the _OptimizerBundle's cached list goes stale and a resumed normuon run keeps the checkpoint-time LR.
The two expectedFailure tests document that bug; remove the markers when the bundle exposes live groups
(e.g. a `param_groups` property). An unexpected pass is reported as a failure, so the markers cannot rot.
"""
import copy, unittest
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.train_t64cs import build_optimizer, lr_at, param_groups

STEPS, WARMUP, LR, SPLIT = 6, 2, 1e-3, 3


def _model():
    cfg = T64CSConfig(vocab_size=512, max_seq_len=64, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16,
                      n_physical_layers=2, loops=2, shared_ffn_hidden=128, use_engram=False, use_moe=False,
                      engram_v2={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [257, 509], "table_bits": 4, "seed": 0})
    torch.manual_seed(0)
    return T64CSHybrid(cfg)


def _opt(kind, m):
    return build_optimizer(kind, param_groups(m, 0.1, 5.0), LR, 0.1, 1.0, False)


def _train(m, opt, x, start, stop):
    """Trainer lines 924-967: schedule via opt.param_groups, zero_grad, backward, clip, step."""
    for step in range(start, stop):
        lr = lr_at(step, STEPS, WARMUP, LR, LR * 0.1, "cosine", 0.1)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        opt.zero_grad(set_to_none=True)
        out = m(x[:, :-1])
        loss = torch.nn.functional.cross_entropy((out[0] if isinstance(out, tuple) else out).reshape(-1, 512), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


def _resume_matches(kind):
    x = torch.randint(0, 512, (4, 33), generator=torch.Generator().manual_seed(1))
    a = _model(); oa = _opt(kind, a); _train(a, oa, x, 0, SPLIT)
    ck = copy.deepcopy({"model": a.state_dict(), "optimizer": oa.state_dict()})
    _train(a, oa, x, SPLIT, STEPS)
    b = _model(); b.load_state_dict(ck["model"]); ob = _opt(kind, b); ob.load_state_dict(ck["optimizer"])
    _train(b, ob, x, SPLIT, STEPS)
    return [n for (n, pa), pb in zip(a.named_parameters(), b.parameters()) if not torch.equal(pa, pb)]


class ResumeContract(unittest.TestCase):
    def test_adamw_resume_mid_schedule_bit_identical(self):
        self.assertEqual(_resume_matches("adamw"), [])

    @unittest.expectedFailure  # b2a6af9 bug: bundle LR frozen after load_state_dict
    def test_normuon_resume_mid_schedule_bit_identical(self):
        self.assertEqual(_resume_matches("normuon"), [])

    @unittest.expectedFailure  # b2a6af9 bug: bundle.param_groups are not the inner optimizers' groups after load
    def test_bundle_groups_live_after_load(self):
        m = _model(); sd = _opt("normuon", m).state_dict()
        o = _opt("normuon", m); o.load_state_dict(sd)
        for g in o.param_groups:
            g["lr"] = 1e-5 * g["lr_mult"]
        self.assertEqual([g["lr"] for g in o.matrix.param_groups + o.adamw.param_groups], [1e-5, 1e-5, 1e-5, 5e-5])

    def test_cross_kind_resume_fails_loudly(self):
        m = _model()
        with self.assertRaises(KeyError):
            _opt("normuon", m).load_state_dict(_opt("adamw", m).state_dict())
        with self.assertRaises(KeyError):
            _opt("adamw", m).load_state_dict(_opt("normuon", m).state_dict())


if __name__ == "__main__":
    unittest.main()
