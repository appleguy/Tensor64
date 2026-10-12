"""Exact Engram slot/key identity parity between CPU and Metal MPS."""
import unittest
import torch
from experiments.t64_quality.t64cs_hybrid import ngram_slot_ids,T64CSConfig
from experiments.t64_quality.collision_aware_engram import ExactKeyEngram
class TestEngramMetalHash(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(),"macOS Metal required")
    def test_hasher_cpu_mps_exact_all_seeds(self):
        for seed in (1996,2026,4096):
            gen=torch.Generator().manual_seed(seed)
            inp=torch.randint(0,8192,(4,96),generator=gen)
            left=torch.randint(0,8192,(4,2),generator=gen)
            for slots in (17,8191,524287):
                cpu2,cpu3=ngram_slot_ids(inp,slots,8192,left)
                mp2,mp3=ngram_slot_ids(inp.to("mps"),slots,8192,left.to("mps"))
                self.assertTrue(torch.equal(cpu2,mp2.cpu()))
                self.assertTrue(torch.equal(cpu3,mp3.cpu()))
    @unittest.skipUnless(torch.backends.mps.is_available(),"macOS Metal required")
    def test_exact_fingerprint_mps_no_false_hit_and_gradient(self):
        cfg=T64CSConfig(vocab_size=8192,d_model=32,n_heads=1,n_kv_heads=1,
                        head_dim=32,engram_dim=8,engram_slots=17)
        cpu=ExactKeyEngram(cfg)
        bi=[(1,5)]*9+[(2,5)]
        tri=[(3,1,5)]*9+[(4,2,5)]
        cpu.admit(bi,tri)
        metal=ExactKeyEngram(cfg)
        metal.load_state_dict(cpu.state_dict())
        metal=metal.to("mps")
        tok=torch.tensor([[5],[5],[10]],dtype=torch.long)
        left=torch.tensor([[3,1],[4,2],[5,6]],dtype=torch.long)
        h=torch.randn(3,1,32)
        with torch.no_grad():
            yy,cc=cpu(h,tok,left)
            mm,mc=metal(h.to("mps"),tok.to("mps"),left.to("mps"))
            self.assertTrue(torch.equal(cc["bigram_hit"],mc["bigram_hit"].cpu()))
            self.assertTrue(torch.equal(cc["trigram_hit"],mc["trigram_hit"].cpu()))
            self.assertTrue(torch.allclose(yy,mm.cpu(),atol=1e-5))
        with torch.no_grad():metal.gain_raw.fill_(0.01)
        yy,_=metal(h.to("mps"),tok.to("mps"),left.to("mps"))
        yy.square().mean().backward()
        self.assertTrue(torch.isfinite(metal.gain_raw.grad).all().item())
if __name__=="__main__":unittest.main()
