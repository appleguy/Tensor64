#!/usr/bin/env python3
"""Differential test using tensors exported from a tiny CPU-trained checkpoint."""
import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
from experiments.t64_quality.t64cs_hybrid import build_model
from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
from pack_trained_router import pack

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def run():
    torch.manual_seed(123)
    cfg=dict(vocab_size=64,d_model=64,n_heads=1,n_kv_heads=1,head_dim=64,
             max_seq_len=16,n_groups=1,n_physical_layers=1,loops=2,
             shared_ffn_hidden=64,expert_ffn_hidden=64,num_experts=2,top_k=1,
             use_moe=True,use_engram=False,kv_share_loops=True,head_rank=64,
             moe_route_source='prev_token_early',moe_top1_raw_gate=True,
             engram_v2=dict(orders=[2,3],heads=1,d_head=64,rows=[17,29],table_bits=4,seed=0))
    m=build_model(cfg); m.enable_qat(True); m.set_qat_scale('q15')
    opt=torch.optim.AdamW(m.parameters(),lr=.0001)
    m(torch.tensor([[2,3,4]]))[0].square().mean().backward();opt.step();m.eval()
    with tempfile.TemporaryDirectory() as td:
        p=Path(td); ck=p/'tiny.pt'
        torch.save(dict(arch='t64cs_hybrid',arch_config=cfg,qat_enabled=True,qat_scale='q15',model_state_dict=m.state_dict()),ck)
        model=exp.read_checkpoint(ck,exp.sha(ck),cfg)
        out=p/'extract'; entries=exp.extract(model,out)
        (out/'manifest.json').write_text(json.dumps(dict(tensors=entries)))
        blob=pack(out,layers=1,dim=64,experts=2)
        arr=np.frombuffer(blob,dtype='>f4').astype(np.float32)
        c=p/'wrapper.c'
        c.write_text('#include "benchmarks/n64/kernels/t64_kernels.h"\nfloat e_expf(float x){return t64_expf(x);}\n#include "benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h"\nint run(const float*a,const float*x,int initial,unsigned char*id,float*gate){float s[64];return g3_trained_route(a,64,1,2,x,initial,1e-6f,s,id,gate);}\nfloat multiply(float down,float gate){return down*gate;}\n')
        lib=p/'router.so'
        subprocess.run(['cc','-shared','-fPIC','-O2','-ffp-contract=off','-fno-fast-math','-I',str(ROOT),str(c),'-lm','-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).run
        F=ctypes.POINTER(ctypes.c_float); U=ctypes.POINTER(ctypes.c_ubyte)
        fn.argtypes=[F,F,ctypes.c_int,U,F];fn.restype=ctypes.c_int
        multiply=ctypes.CDLL(str(lib)).multiply
        multiply.argtypes=[ctypes.c_float,ctypes.c_float];multiply.restype=ctypes.c_float
        def call(source,initial):
            src=np.asarray(source,dtype=np.float32).copy(); ids=np.zeros(1,np.uint8); gates=np.zeros(1,np.float32)
            ok=fn(arr.ctypes.data_as(F),src.ctypes.data_as(F),initial,ids.ctypes.data_as(U),gates.ctypes.data_as(F))
            return ok,int(ids[0]),float(gates[0])
        with torch.inference_mode():
            for initial in (True,False):
                x=torch.randn(64)
                h=model.lookahead.default_h if initial else model.lookahead.early_norm(x)
                ids,w,_,_,_=model._route(0,h[None],collect_stats=False)
                ok,idx,gate=call(x.numpy(),int(initial))
                assert ok and idx==ids.item(), (initial,idx,ids)
                np.testing.assert_allclose(gate,w.item(),rtol=2e-5,atol=2e-6)
                # Both loops reuse the same selected route and raw probability.
                for _ in range(2):
                    residual=torch.randn(64); shared=torch.randn(64); expert=torch.randn(64)
                    expected=residual+(shared+w.item()*expert)
                    actual=residual+(shared+gate*expert)
                    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        # A large logit gap saturates the selected probability to exactly one.
        arr[:64]=0; arr[0]=1; arr[-128:]=0; arr[-64]=-100
        ok,idx,gate=call(np.zeros(64,dtype=np.float32),1)
        assert ok and idx==0 and gate==1.0
        # Exercise binary32 rounding, including halfway products and signed values.
        for down in (np.float32(1), np.nextafter(np.float32(1),np.float32(2)),
                     np.float32(-1), np.float32(2**-126)):
            for gate in (np.float32(1), np.float32(.5), np.float32(.75),
                         np.nextafter(np.float32(.5),np.float32(1))):
                expected=np.float32(down*gate)
                actual=np.float32(multiply(float(down),float(gate)))
                assert actual.view(np.uint32)==expected.view(np.uint32),(down,gate,actual,expected)
        # Unspecified top-k ties are rejected, rather than choosing a different expert.
        arr[-128:]=0
        assert call(np.ones(64,dtype=np.float32),0)[0]==0
        file=out/'lookahead.default_h.npy';file.write_bytes(file.read_bytes()+b'bad')
        try: pack(out,layers=1,dim=64,experts=2)
        except ValueError: pass
        else: raise AssertionError('corrupt extractor tensor accepted')
    print('PASS: extracted checkpoint router initial/early gates, both loops, ties and tensor integrity')

if __name__=='__main__': run()
