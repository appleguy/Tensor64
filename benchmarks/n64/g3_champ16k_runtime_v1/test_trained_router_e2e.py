#!/usr/bin/env python3
"""Differential-check actual staged e_step router and residual against torch."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch

if len(sys.argv)!=3:
    raise SystemExit('usage: test_trained_router_e2e.py BUILD_DIR FULL_BANK')
build,bank=map(Path,sys.argv[1:]); meta=json.loads((build/'manifest.json').read_text()); source=build/'source/benchmarks/n64'; cdir=source/'e2e_decoder_v1'
asset=build/'build/obj/fsroot/g3_router.bin'
a=np.frombuffer(asset.read_bytes(),dtype='>f4').astype(np.float32)
default=torch.from_numpy(a[:512].copy()); norm=torch.from_numpy(a[512:1024].copy()); weights=torch.from_numpy(a[1024:].copy().reshape(10,10,512))
src=(cdir/'e2e_core.c').read_text().replace('#include <math.h>', '#include <stdio.h>\n#include <math.h>', 1)
def once(old,new):
 global src
 if src.count(old)!=1: raise ValueError('staged source drift: '+old[:100])
 src=src.replace(old,new,1)
once('''        if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,0,s->moe_next,E_LAYERS);''','''        fprintf(stderr,"INIT");
        for (unsigned i=0;i<E_LAYERS;i++) fprintf(stderr,",%u:%a",s->moe_next[i],(double)s->g3_gate_next[i]);
        fprintf(stderr,"\\n");
        if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,0,s->moe_next,E_LAYERS);''')
once('''                    if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,s->pos+1u,s->moe_next,E_LAYERS);''','''                    if (s->pos < 2) {
                        fprintf(stderr,"SOURCE,%u",s->pos);
                        for (unsigned i=0;i<E_D;i++) fprintf(stderr,",%a",(double)src[i]);
                        for (unsigned i=0;i<E_LAYERS;i++) fprintf(stderr,",%u:%a",s->moe_next[i],(double)s->g3_gate_next[i]);
                        fprintf(stderr,"\\n");
                    }
                    if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,s->pos+1u,s->moe_next,E_LAYERS);''')
once('''                    s->x[d]=s->x[d]+ffn;
                });''','''                    float before=s->x[d];
                    s->x[d]=before+ffn;
                    if (d==0 && s->pos<2) fprintf(stderr,"FFN,%u,%u,%u,%a,%a,%a,%a,%a\\n",s->pos,layer,r,(double)before,(double)s->g3_shared[d],(double)s->down[d],(double)s->g3_gate_current[layer],(double)s->x[d]);
                });''')
with tempfile.TemporaryDirectory() as td:
 p=Path(td); staged=p/'n64/e2e_decoder_v1';staged.mkdir(parents=True)
 (p/'n64/kernels').symlink_to(source/'kernels',target_is_directory=True)
 for n in ('e2e_core.h','x5v6_moe.h','g3_rank_head.h','g3_trained_router.h'):(staged/n).symlink_to(cdir/n)
 (staged/'e2e_core.c').write_text(src)
 exe=p/'replay'
 cmd=['cc','-O2','-std=c11','-fno-fast-math','-ffp-contract=off',f"-DE_F_CFG={meta['moe_shared']}",'-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10',f"-DX5V6_MOE_EXPERT={meta['moe_expert']}",'-DX5V6_MOE_ROUTER_GEMV=1','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256','-I'+str(cdir),str(cdir/'host_engram_replay.c'),str(staged/'e2e_core.c'),'-lm','-o',str(exe)]
 subprocess.run(cmd,check=True)
 env=dict(os.environ,T64_G3_ASSETS=str(asset.parent))
 run=subprocess.run([str(exe),str(build/'oracle/weights_full.bin'),str(build/'oracle/prompts.bin'),str(build/'engram_kv_fused.bin'),str(build/'engram_norms.bin'),str(bank),str(build/'oracle/moe_experts.bin')],env=env,capture_output=True,text=True,check=True)
 assert len(run.stdout.splitlines())==128
 lines=run.stderr.splitlines(); initial=[x for x in lines if x.startswith('INIT,')]; sources=[x for x in lines if x.startswith('SOURCE,')]; ffn=[x for x in lines if x.startswith('FFN,')]
 assert len(initial)==1 and len(sources)==2 and len(ffn)==40,(len(initial),len(sources),len(ffn))
 def compare(h,values):
  logits=torch.nn.functional.linear(h.float(),weights.reshape(100,512)).reshape(10,10)
  probs=logits.softmax(-1); v,idx=probs.topk(1,dim=-1)
  for i,pair in enumerate(values):
   ii,g=pair.split(':');assert int(ii)==idx[i].item(),(i,ii,idx[i].item())
   np.testing.assert_allclose(float.fromhex(g),v[i].item(),rtol=3e-5,atol=3e-6)
 compare(default,initial[0].split(',')[1:])
 for line in sources:
  parts=line.split(','); x=torch.tensor([float.fromhex(i) for i in parts[2:514]],dtype=torch.float32)
  h=x*torch.rsqrt(x.pow(2).mean()+1e-6)*norm
  compare(h,parts[514:])
 for line in ffn:
  _,pos,layer,loop,*vals=line.split(','); before,shared,down,gate,after=map(lambda z:np.float32(float.fromhex(z)),vals)
  expected=np.float32(before+np.float32(shared+np.float32(down*gate)))
  assert after==expected,(pos,layer,loop,after,expected)
 print('PASS: staged CPU e_step initial/early routing vs torch and residual on both loops, 128 outputs')
