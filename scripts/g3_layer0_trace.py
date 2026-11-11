#!/usr/bin/env python3
"""Compare real trainer and CPU first-layer operation boundaries without changing arithmetic."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from scripts.g3_cpu_equivalence import CK, DEV, EXPORT, IDS, compile_oracle, replace_once, run_oracle
from experiments.g2b_sft_design.export_checkpoint_intermediate import read_checkpoint, sha
from experiments.t64_quality.model import apply_rotary_pos_emb

POS=(0,44,97)

def stage_trace(build,out):
    exe=compile_oracle(build,out)
    d=out/'source/benchmarks/n64/e2e_decoder_v1'; p=d/'e2e_core.c'; shutil.copy2(p,str(p)+'.before')
    c=p.read_text()
    c=replace_once(c,'#include "g3_trained_router.h"', '''void g3op(unsigned pos, const char *name, const float *v, unsigned n, int append);
extern unsigned g3pos;
#include "g3_trained_router.h"''')
    anchor='const char *const e_stage_names[S_NSTAGE]'
    c=replace_once(c,anchor,'''unsigned g3pos; static int g3active;
void g3op(unsigned pos,const char *name,const float *v,unsigned n,int append) {
    const char *dir=getenv("G3_OP_DIR"); if (!dir || (pos!=0 && pos!=44 && pos!=97)) return;
    char path[4096]; if (snprintf(path,sizeof path,"%s/%u-%s.bin",dir,pos,name)>=(int)sizeof path) abort();
    FILE *f=fopen(path,append?"ab":"wb"); if (!f || fwrite(v,sizeof(float),n,f)!=n || fclose(f)) abort();
}
''' + anchor)
    c=replace_once(c,'    if (!m || !m->g3_router_asset) return -1; /* no synthetic-router fallback */',
        '    g3pos=s->pos;\n    if (!m || !m->g3_router_asset) return -1; /* no synthetic-router fallback */')
    c=replace_once(c,'    unsigned step_base = 0;', '    g3op(s->pos,"input",s->x,E_D,0);\n    unsigned step_base = 0;')
    c=replace_once(c,'            const e_mat *W = m->w[layer];',
        '            g3active=(g==0 && r==0 && l==0);\n            const e_mat *W = m->w[layer];')
    c=replace_once(c,'            bool ok = true;\n            TICK(s, S_NORM, {',
        '            if (g3active) g3op(s->pos,"step",s->x,E_D,0);\n            bool ok = true;\n            TICK(s, S_NORM, {')
    needle='''            if (!ok) return -1;
            if (!gemv_with_quant(s, be, &W[M_WQ], &s->quant, s->q)) return -1;'''
    repl='''            if (!ok) return -1;
            if (g3active) { float q[E_D]; for(unsigned d=0;d<E_D;d++) q[d]=(float)s->quant.act[d]*s->quant.scale;
                g3op(s->pos,"attn_norm",s->n,E_D,0); g3op(s->pos,"act_quant",q,E_D,0); }
            if (!gemv_with_quant(s, be, &W[M_WQ], &s->quant, s->q)) return -1;'''
    c=replace_once(c,needle,repl)
    needle='            TICK(s, S_ROPE, { rope(m, s->pos, s->q, E_NH); if (r == 0) rope(m, s->pos, s->k, E_NKV); });'
    c=replace_once(c,needle,'''            if(g3active) {g3op(s->pos,"q",s->q,E_D,0);g3op(s->pos,"k",s->k,E_NKV*E_HD,0);g3op(s->pos,"v",s->v,E_NKV*E_HD,0);}
''' + needle + '''
            if(g3active) {g3op(s->pos,"q_rope",s->q,E_D,0);g3op(s->pos,"k_rope",s->k,E_NKV*E_HD,0);}''')
    c=replace_once(c,'            float sum = 0.0f;\n            for (unsigned t = 0; t < n; t++) { sc[t] = e_expf(sc[t] - mxs); sum = sum + sc[t]; }',
        '''            if(g3active) g3op(s->pos,"scores",sc,n,1);
            float sum = 0.0f;
            for (unsigned t = 0; t < n; t++) { sc[t] = e_expf(sc[t] - mxs); sum = sum + sc[t]; }
            if(g3active) {float sm[E_CTX]; for(unsigned t=0;t<n;t++) sm[t]=sc[t]/sum;g3op(s->pos,"softmax",sm,n,1);}''')
    c=replace_once(c,'            if (!linear(s, be, &W[M_WO], s->a, s->o)) return -1;',
        '''            if(g3active) g3op(s->pos,"attention",s->a,E_D,0);
            if (!linear(s, be, &W[M_WO], s->a, s->o)) return -1;
            if(g3active) g3op(s->pos,"o",s->o,E_D,0);''')
    c=replace_once(c,'            TICK(s, S_NORM, {\n                t64_quant tq_ffn =',
        '''            if(g3active) g3op(s->pos,"attn_residual",s->x,E_D,0);
            TICK(s, S_NORM, {
                t64_quant tq_ffn =''')
    c=replace_once(c,'            if (be->ffn_gate_up) {',
        '            if(g3active) g3op(s->pos,"ffn_norm",s->n,E_D,0);\n            if (be->ffn_gate_up) {')
    c=replace_once(c,'            if (m->g3_router_asset) memcpy(s->g3_shared,s->down,sizeof s->g3_shared);',
        '            if(g3active) g3op(s->pos,"shared_ffn",s->down,E_D,0);\n            if (m->g3_router_asset) memcpy(s->g3_shared,s->down,sizeof s->g3_shared);')
    c=replace_once(c,'            if (m->g3_router_asset) {\n                TICK(s, S_ACT, for (unsigned d=0;d<E_D;++d) {',
        '''            if(g3active) {g3op(s->pos,"expert_raw",s->down,E_D,0); float gate=s->g3_gate_current[layer];g3op(s->pos,"router_gate_used",&gate,1,0);}
            if (m->g3_router_asset) {
                TICK(s, S_ACT, for (unsigned d=0;d<E_D;++d) {''')
    c=replace_once(c,'            } else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));\n        }',
        '            } else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));\n            if(g3active) g3op(s->pos,"residual",s->x,E_D,0);\n        }')
    p.write_text(c)
    h=d/'g3_trained_router.h'; content=h.read_text(); h.rename(str(h)+'.before')
    content=replace_once(content,'#define G3_TRAINED_ROUTER_H', '#define G3_TRAINED_ROUTER_H\nvoid g3op(unsigned, const char *, const float *, unsigned, int);\nextern unsigned g3pos;')
    content=replace_once(content,'        ids[l]=(uint8_t)arg; gates[l]=1.0f/denom;',
        '''        ids[l]=(uint8_t)arg; gates[l]=1.0f/denom;
        if(l==0) {g3op(g3pos+(initial?0:1),"router_logits",logits,experts,0);g3op(g3pos+(initial?0:1),"router_gate",&gates[l],1,0);}''')
    h.write_text(content)
    host=d/'host_engram_replay.c'; shutil.copy2(host,str(host)+'.before')
    hc=host.read_text()
    hc=replace_once(hc,'#include <stdio.h>', '#include <stdio.h>\nvoid g3op(unsigned,const char *,const float *,unsigned,int);\nextern unsigned g3pos;')
    hc=replace_once(hc,'    t64_quant q = {act, sums, 0.0f, X5E_VEC};',
        '    g3op(g3pos,"engram_rows",x,X5E_VEC,0);\n    t64_quant q = {act, sums, 0.0f, X5E_VEC};')
    hc=replace_once(hc,'    g_crc[0] = e_crc32_be_floats(g_state->x, X5E_VEC);',
        '    float kv[2*X5E_VEC]; for(unsigned i=0;i<2*X5E_VEC;i++) kv[i]=(float)q6[i]*(q.scale/64.0f);\n'
        '    g3op(g3pos,"engram_k",kv,X5E_VEC,0); g3op(g3pos,"engram_v",kv+X5E_VEC,X5E_VEC,0);\n'
        '    g_crc[0] = e_crc32_be_floats(g_state->x, X5E_VEC);')
    hc=replace_once(hc,'    memcpy(g_state->x, xo, sizeof xo);',
        '    g3op(g3pos,"engram_output",xo,X5E_VEC,0);\n    memcpy(g_state->x, xo, sizeof xo);')
    host.write_text(hc)
    meta=json.loads((build/'manifest.json').read_text())
    cmd=['cc','-mcpu=native','-O2','-std=c11','-fno-fast-math','-ffp-contract=off',
         f"-DE_F_CFG={meta['moe_shared']}",'-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2',
         '-DX5V6_MOE_E=10',f"-DX5V6_MOE_EXPERT={meta['moe_expert']}",'-DX5V6_MOE_ROUTER_GEMV=0',
         '-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256','-I'+str(d),
         str(d/'host_engram_replay.c'),str(d/'e2e_core.c'),'-lm','-o',str(exe)]
    # Preserve the original executable from compile_oracle.
    exe.rename(str(exe)+'.before'); subprocess.run(cmd,check=True)
    return exe


def trainer(model,tokens):
    b=model.blocks[0]; xids=torch.tensor([tokens]); qfn=b.attn._qat_quantize
    with torch.inference_mode():
        x,_,_=model._input_embedding(xids,True); result={'input':x[0]}
        x=x+model.step_embed.weight[0]; result['step']=x[0]
        h=b.attn_norm(x); result['attn_norm']=h[0]; result['act_quant']=h[0]
        q=F.linear(h,qfn(b.attn.q_proj.weight)).view(1,-1,8,64).transpose(1,2)
        k=F.linear(h,qfn(b.attn.k_proj.weight)).view(1,-1,2,64).transpose(1,2)
        v=F.linear(h,qfn(b.attn.v_proj.weight)).view(1,-1,2,64).transpose(1,2)
        result['q']=q[0].transpose(0,1).reshape(-1,512);result['k']=k[0].transpose(0,1).reshape(-1,128);result['v']=v[0].transpose(0,1).reshape(-1,128)
        cos,sin=model.rope(len(tokens),x.device); q,k=apply_rotary_pos_emb(q,k,cos,sin)
        result['q_rope']=q[0].transpose(0,1).reshape(-1,512);result['k_rope']=k[0].transpose(0,1).reshape(-1,128)
        kr=k.repeat_interleave(4,dim=1); vr=v.repeat_interleave(4,dim=1)
        scores=q@kr.transpose(-2,-1)*0.125
        mask=torch.ones((len(tokens),len(tokens)),dtype=torch.bool).triu(1)
        weights=scores.masked_fill(mask,-float('inf')).softmax(-1)
        att=F.scaled_dot_product_attention(q,kr,vr,is_causal=True).transpose(1,2).contiguous().view(1,-1,512)
        result['attention']=att[0]
        o=F.linear(att,qfn(b.attn.o_proj.weight)); result['o']=o[0]
        x=x+o;result['attn_residual']=x[0];h=b.ffn_norm(x);result['ffn_norm']=h[0]
        shared=b.shared_ffn(h,qat=True);result['shared_ffn']=shared[0]
        route=model.lookahead.early_norm(x+shared)
        route=torch.cat((model.lookahead.default_h.view(1,1,-1),route[:,:-1]),dim=1)
        logits=F.linear(route,model.routers[0].weight); probs=logits.softmax(-1)
        gate,idx=probs.topk(1,dim=-1);result['router_logits']=logits[0];result['router_gate']=gate[0];result['router_gate_used']=gate[0]
        raw,_=b.experts(h.reshape(-1,512),idx.reshape(-1,1),torch.ones_like(gate).reshape(-1,1),len(tokens),qat=True,collect_stats=False)
        result['expert_raw']=raw; residual=x+(shared+raw.view(1,-1,512)*gate);result['residual']=residual[0]
        from experiments.t64_quality.engram_v2 import engram_v2_indices, fake_quant_rows
        en=model.engram
        ix=engram_v2_indices(xids,en.orders,en.heads,en.rows,en.sentinel,None,en.seed)
        mem=torch.cat([fake_quant_rows(F.embedding(ix[o][j],en.tables[o*en.heads+j]),en.table_bits,stored_scale=True)
                       for o in range(len(en.orders)) for j in range(en.heads)],dim=-1)
        ek=F.linear(mem,en._qat_quantize(en.k_proj.weight)); ev=F.linear(mem,en._qat_quantize(en.v_proj.weight))
        eg=torch.sigmoid((en.h_norm(residual)*en.k_norm(ek)).sum(-1,keepdim=True)*en.scale)
        result['engram_rows']=mem[0];result['engram_k']=ek[0];result['engram_v']=ev[0];result['engram_output']=(residual+eg*ev)[0]
        for pos in POS:
            result[f'scores-{pos}']=scores[0,:,pos,:pos+1].contiguous()
            result[f'softmax-{pos}']=weights[0,:,pos,:pos+1].contiguous()
        return {k:v.detach().cpu().numpy() for k,v in result.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('build','export','checkpoint','architecture','prompts','out'): ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    if not a.out.is_absolute() or not Path(os.path.abspath(a.out)).is_relative_to(Path('/Volumes/NVM/Tensor64-Private')): raise ValueError('private output required')
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'ops').mkdir()
    if sha(a.checkpoint)!=CK or sha(a.export/'manifest.json')!=EXPORT: raise ValueError('checkpoint or export mismatch')
    em=json.loads((a.export/'manifest.json').read_text()); meta=json.loads((a.build/'manifest.json').read_text())['g3_runtime']['trained_export']
    if meta['checkpoint_sha256']!=CK or meta['export_manifest_sha256']!=EXPORT or meta['architecture_sha256']!=sha(a.architecture): raise ValueError('build provenance mismatch')
    if sha(a.export/'sol11_bank.bin')!=em['files']['sol11_bank.bin']['sha256']: raise ValueError('bank SHA mismatch')
    prompts=json.loads(a.prompts.read_text()); rows=prompts['prompts']
    if prompts['dev_manifest_sha256']!=DEV or tuple(x['id'] for x in rows)!=IDS: raise ValueError('prompt binding mismatch')
    row=next(x for x in rows if x['id']=='g1-1117920')
    exe=stage_trace(a.build,a.out)
    os.environ['G3_OP_DIR']=str(a.out/'ops')
    run_oracle(exe,a.build,a.export/'sol11_bank.bin',row['tokens'],a.out)
    torch.set_num_threads(8); model=read_checkpoint(a.checkpoint,CK,json.loads(a.architecture.read_text()));model.s2_no_sync=True
    ref=trainer(model,row['tokens']); np.savez(a.out/'trainer_ops.npz',**ref)
    order=['input','step','attn_norm','act_quant','q','k','v','q_rope','k_rope','scores','softmax','attention','o','attn_residual','ffn_norm','shared_ffn','router_logits','router_gate','router_gate_used','expert_raw','residual','engram_rows','engram_k','engram_v','engram_output']
    result={}
    for pos in POS:
        errors={}
        for op in order:
            oracle=np.fromfile(a.out/'ops'/f'{pos}-{op}.bin',dtype=np.float32)
            target=ref[f'{op}-{pos}'].reshape(-1) if op in ('scores','softmax') else ref[op][pos].reshape(-1)
            if oracle.shape!=target.shape: raise ValueError(f'{pos}-{op} shape {oracle.shape} != {target.shape}')
            errors[op]=float(np.max(np.abs(oracle.astype(np.float64)-target.astype(np.float64))))
        result[str(pos)]=errors
    (a.out/'op_errors.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
