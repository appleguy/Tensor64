"""Synthetic CPU optimizer round trip and proof of the stock trainer gap.

This is a unit test, not a trainer integration or a training run.
"""
from pathlib import Path
import tempfile
import unittest
import torch
from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.t64cs_hybrid import build_model
import kv_only_qat as kv

PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working')

class TrainerBlockerTest(unittest.TestCase):
    def model(self):
        torch.manual_seed(117)
        m=build_model(dict(vocab_size=64,d_model=128,n_heads=2,n_kv_heads=1,head_dim=64,max_seq_len=8,
            n_physical_layers=1,loops=2,shared_ffn_hidden=128,num_experts=2,use_moe=False,use_engram=False,kv_share_loops=True))
        m.enable_qat(True);m.set_qat_scale('q15');m.train();return m
    def update(self,m,opt,ids):
        opt.zero_grad(set_to_none=True)
        with kv.kv_only_qat(m,mode=kv.resume_mode(None,enabled=True)):
            logits=m(ids)[0];loss=logits.square().mean();loss.backward()
        for p in (m.blocks[0].attn.k_proj.weight,m.blocks[0].attn.v_proj.weight):
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)
        opt.step();return loss.detach().clone()
    def test_synthetic_manual_protocol_optimizer_roundtrip(self):
        a=self.model();opt_a=torch.optim.AdamW(a.parameters(),lr=1e-3)
        self.update(a,opt_a,torch.tensor([[0,5,9,11]]))
        mode=kv.resume_mode(None,enabled=True)
        with tempfile.TemporaryDirectory(prefix='b-wza2-trainer-gap-',dir=PRIVATE) as d:
            path=Path(d)/'latest.pt'
            payload=mode.checkpoint({'step':1,'tokens_seen':4,'qat_enabled':True,'qat_scale':'q15',
                'model_state_dict':a.state_dict(),'optimizer':opt_a.state_dict(),'torch_rng':torch.get_rng_state()})
            trainer.atomic_save(payload,path)
            ck,used=trainer.load_resume_checkpoint(path)
            self.assertEqual(used,path);self.assertEqual(kv.resume_mode(ck,enabled=True),mode)
            with self.assertRaisesRegex(ValueError,'mismatch'):kv.resume_mode(ck,enabled=False)
            b=self.model();b.load_state_dict(ck['model_state_dict']);opt_b=torch.optim.AdamW(b.parameters(),lr=1e-3)
            opt_b.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['torch_rng'])
            next_ids=torch.tensor([[1,3,7,12]])
            l_a=self.update(a,opt_a,next_ids);l_b=self.update(b,opt_b,next_ids)
            self.assertTrue(torch.equal(l_a,l_b))
            for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]),k)
            for p,q in zip(opt_a.param_groups[0]['params'],opt_b.param_groups[0]['params']):
                for k,v in opt_a.state[p].items():
                    w=opt_b.state[q][k]
                    if isinstance(v,torch.Tensor):self.assertTrue(torch.equal(v,w))
                    else:self.assertEqual(v,w)
    def test_stock_loader_accepts_enabled_and_unknown_without_mode_check(self):
        with tempfile.TemporaryDirectory(prefix='b-wza2-trainer-loader-',dir=PRIVATE) as d:
            path=Path(d)/'latest.pt'
            for value in (kv.ON,'unknown-future-mode'):
                trainer.atomic_save({kv.KEY:value,'step':17},path)
                loaded,_=trainer.load_resume_checkpoint(path)
                self.assertEqual(loaded[kv.KEY],value)
                with self.assertRaises(ValueError):kv.resume_mode(loaded,enabled=False)
    def test_actual_main_checks_mode_and_saves_binding(self):
        source=Path(trainer.__file__).read_text()
        self.assertIn('kv_qat.resume_mode(ck, enabled=args.kv_only_qat)',source)
        self.assertIn('b_wza2_kv_qat_binding',source)
        self.assertIn('def checkpoint_payload(step: int, with_opt: bool)',source)
        self.assertIn('ck, resume_path = (None, None) if args.no_resume else load_resume_checkpoint(latest)',source)

if __name__=='__main__':unittest.main()
