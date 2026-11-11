#!/usr/bin/env python3
"""A synthetic QAT checkpoint checks the layer tracer against actual forward hooks."""
import unittest
import numpy as np
import torch
from experiments.t64_quality.t64cs_hybrid import build_model
from scripts.g3_layer0_trace import trainer

class LayerTraceTest(unittest.TestCase):
    def test_actual_forward_boundaries(self):
        torch.manual_seed(17); torch.set_num_threads(4)
        cfg=dict(vocab_size=64,d_model=512,n_heads=8,n_kv_heads=2,head_dim=64,
                 max_seq_len=128,n_groups=5,n_physical_layers=2,loops=2,
                 shared_ffn_hidden=64,expert_ffn_hidden=64,num_experts=10,top_k=1,
                 use_moe=True,use_engram=False,kv_share_loops=True,head_rank=64,
                 moe_route_source='prev_token_early',moe_top1_raw_gate=True,
                 engram_v2=dict(orders=[2,3],heads=4,d_head=64,rows=[17,29],table_bits=4,seed=0))
        m=build_model(cfg); m.enable_qat(True); m.set_qat_scale('q15'); m.eval();m.s2_no_sync=True
        tokens=[i%60+2 for i in range(128)]
        ref=trainer(m,tokens); captured={}
        def hook(name):
            def f(module,args): captured.setdefault(name,args[0][0].detach().numpy().copy())
            return f
        hooks=[m.blocks[0].ffn_norm.register_forward_pre_hook(hook('ffn')),
               m.blocks[1].attn_norm.register_forward_pre_hook(hook('next'))]
        try:
            with torch.inference_mode(): m(torch.tensor([tokens]))
        finally:
            for h in hooks: h.remove()
        np.testing.assert_allclose(ref['attn_residual'],captured['ffn'],rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(ref['engram_output']+m.step_embed.weight[1].detach().numpy(),captured['next'],rtol=1e-5,atol=1e-5)

if __name__=='__main__': unittest.main()
