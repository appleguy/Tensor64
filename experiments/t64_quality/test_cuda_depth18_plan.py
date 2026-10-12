"""Depth-18 and loop-embedding reinjection are gated before Windows GPU queue."""
import unittest
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid,footprint_report

class Depth18PlanTests(unittest.TestCase):
    def test_eighteen_effective_layers_do_not_expand_hot_KV_by_recurrence(self):
        base=dict(vocab_size=256,d_model=64,n_heads=2,n_kv_heads=1,
                  head_dim=32,shared_ffn_hidden=64,
                  n_groups=3,n_physical_layers=2,kv_share_loops=True,
                  core_resident=False,use_moe=False,use_engram=False)
        a=T64CSConfig(**base,loops=2)
        b=T64CSConfig(**base,loops=3)
        self.assertEqual(a.n_steps,12)
        self.assertEqual(b.n_steps,18)
        f=footprint_report(a)
        g=footprint_report(b)
        self.assertEqual(f["rdram"]["kv_bytes_ctx256"],g["rdram"]["kv_bytes_ctx256"])
        self.assertEqual(f["pi_stream"]["bytes_per_token"],g["pi_stream"]["bytes_per_token"])
        self.assertGreater(g["compute"]["macs_per_token"],f["compute"]["macs_per_token"])
    def test_zero_initialized_loop_reinjection_exactly_matches_baseline(self):
        base=dict(vocab_size=256,d_model=64,n_heads=2,n_kv_heads=1,
                  head_dim=32,shared_ffn_hidden=64,
                  n_groups=3,n_physical_layers=2,loops=3,
                  kv_share_loops=True,core_resident=False,
                  use_moe=False,use_engram=False)
        torch.manual_seed(1996)
        control=T64CSHybrid(T64CSConfig(**base,loop_inject=False))
        torch.manual_seed(1996)
        candidate=T64CSHybrid(T64CSConfig(**base,loop_inject=True))
        missing,unexpected=candidate.load_state_dict(control.state_dict(),strict=False)
        self.assertEqual(missing,["loop_gate"])
        self.assertEqual(unexpected,[])
        self.assertTrue(torch.count_nonzero(candidate.loop_gate)==0)
        a=torch.randint(0,256,(2,8))
        c=torch.randint(0,256,(2,2))
        control.eval();candidate.eval()
        with torch.no_grad():
            c0,_=control(a,left_ctx=c)
            c1,_=candidate(a,left_ctx=c)
        self.assertTrue(torch.equal(c0,c1))
        candidate.train()
        o,_=candidate(a,left_ctx=c)
        o.float().mean().backward()
        self.assertIsNotNone(candidate.loop_gate.grad)
        self.assertTrue(torch.isfinite(candidate.loop_gate.grad).all())
    def test_256_token_hot_KV_fixed_for_two_by_three_groups(self):
        b=dict(vocab_size=256,d_model=64,n_heads=2,n_kv_heads=1,head_dim=32,
               shared_ffn_hidden=64,n_groups=2,n_physical_layers=3,
               kv_share_loops=True,core_resident=False,use_moe=False,use_engram=False)
        fp2=footprint_report(T64CSConfig(**b,loops=2))
        fp3=footprint_report(T64CSConfig(**b,loops=3))
        self.assertEqual(fp2["rdram"]["kv_bytes_ctx256"],fp3["rdram"]["kv_bytes_ctx256"])
        self.assertEqual(fp2["pi_stream"]["core_bytes_per_token"],fp3["pi_stream"]["core_bytes_per_token"])
if __name__=="__main__":unittest.main()
