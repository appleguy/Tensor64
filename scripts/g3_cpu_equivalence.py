#!/usr/bin/env python3
"""Measure frozen DEV contract against the actual trained G3 CPU replay.

Outputs are private, exclusive, and include raw logits and divergent traces.
Requires the staged sustained-host build; does not change runtime arithmetic.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.g2b_sft_design import export_checkpoint_intermediate as exp

CK = '81bf07a6c02f0086c2978d7c758e6ee64e724da0b8bacd165f2ede053d15d221'
EXPORT = 'd290f5513435786d8ac15ad4b5a863f98fd30fbbbb7aefcb36a656edd0fee1b0'
DEV = 'd4110072779f5d012dc03a423f6931706f8a508fcd1f1ea36a079590f98a113c'
IDS = ('g1-1140377','g1-1386911','g1-1117920','g1-1489812','g1-1311448','g1-1772471',
       'g1-1347619','g1-1422543','g1-1318945','g1-1743282','g1-1710489','g1-759271',
       'g1-1398964','g1-765153','g1-1079942','g1-1728458')


def replace_once(s, old, new):
    if s.count(old) != 1: raise ValueError('staged source drift: '+old[:80])
    return s.replace(old,new,1)


def compile_oracle(build, out):
    src = build/'source/benchmarks/n64'; core = src/'e2e_decoder_v1'
    dest = out/'source/benchmarks/n64/e2e_decoder_v1'; dest.mkdir(parents=True)
    (dest.parent/'kernels').symlink_to(src/'kernels', target_is_directory=True)
    for p in core.iterdir():
        if p.is_file() and p.name not in ('e2e_core.c','host_engram_replay.c'):
            (dest/p.name).symlink_to(p)
    c = (core/'e2e_core.c').read_text()
    c = replace_once(c, '#include <math.h>', '#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>')
    anchor = '            TICK(s, S_NORM, {\n                t64_quant tq_ffn ='
    c = replace_once(c, anchor, '''            const char *trace_path = getenv("G3_TRACE_PATH"), *trace_pos = getenv("G3_TRACE_POS");
            if (trace_path && trace_pos && s->pos == (unsigned)strtoul(trace_pos, NULL, 10)) {
                FILE *trace = fopen(trace_path, "ab");
                if (!trace || fwrite(s->x,sizeof(float),E_D,trace) != E_D || fclose(trace)) return -1;
            }
''' + anchor)
    (dest/'e2e_core.c').write_text(c)
    c = (core/'host_engram_replay.c').read_text()
    start = '    memcpy(sustained_ids, prompts + 20, 256);'
    end = '    fclose(sustained_bank);'
    if c.count(start)!=1 or c.count(end)!=1: raise ValueError('staged sustained host drift')
    before, tail = c.split(start,1); _, after = tail.split(end,1)
    c = before + '''    memcpy(sustained_ids, prompts + 20, 256);
    bool greedy = getenv("G3_GREEDY") != NULL;
    unsigned count = greedy ? 159 : 128;
    for (unsigned pos=0; pos<count; ++pos) {
        unsigned id=((unsigned)sustained_ids[2*pos]<<8)|sustained_ids[2*pos+1];
        if (!sustained_load_rows(pos)) return 9;
        g_tok_pass=0; g_timed=0; memset(g_crc,0,sizeof g_crc); g_rewritten=0;
        int token=e_step(&m,&s,&be,id,true);
        if (token<0) return 10;
        if (!greedy || pos>=127) {
            if (fwrite(s.logits,sizeof(float),E_VOCAB,stdout)!=E_VOCAB) return 12;
        }
        if (greedy && pos>=127 && pos+1<count) {
            sustained_ids[2*(pos+1)]=(uint8_t)((unsigned)token>>8);
            sustained_ids[2*(pos+1)+1]=(uint8_t)token;
        }
    }
    fclose(sustained_bank);''' + after
    (dest/'host_engram_replay.c').write_text(c)
    manifest=json.loads((build/'manifest.json').read_text())
    if manifest['g3_runtime']['synthetic'] or not manifest['g3_runtime']['trained_router_only']:
        raise ValueError('build is not trained-router-only')
    exe=out/'cpu_oracle'
    cmd=['cc','-mcpu=native','-O2','-std=c11','-fno-fast-math','-ffp-contract=off',
         f"-DE_F_CFG={manifest['moe_shared']}",'-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2',
         '-DX5V6_MOE_E=10',f"-DX5V6_MOE_EXPERT={manifest['moe_expert']}",
         '-DX5V6_MOE_ROUTER_GEMV=0','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256',
         '-I'+str(dest),str(dest/'host_engram_replay.c'),str(dest/'e2e_core.c'),'-lm','-o',str(exe)]
    subprocess.run(cmd,check=True)
    return exe


def run_oracle(exe, build, bank, tokens, out, greedy=False, trace=None):
    prompt = out/'oracle-prompt.bin'
    prompt.write_bytes(b'T64PRM01'+struct.pack('>III',1,1,128)+struct.pack('>128H',*tokens))
    env=dict(os.environ,T64_G3_ASSETS=str(build/'build/obj/fsroot'))
    if greedy: env['G3_GREEDY']='1'
    if trace:
        env['G3_TRACE_PATH'],env['G3_TRACE_POS'] = str(trace[0]),str(trace[1])
    argv=[str(exe),str(build/'oracle/weights_full.bin'),str(prompt),str(build/'engram_kv_fused.bin'),
          str(build/'engram_norms.bin'),str(bank),str(build/'oracle/moe_experts.bin')]
    proc=subprocess.run(argv,env=env,stdout=subprocess.PIPE,check=True)
    count=32 if greedy else 128
    result=np.frombuffer(proc.stdout,dtype=np.float32)
    if result.size != count*16384: raise ValueError('oracle logits length')
    return result.reshape(count,16384).copy()


def compare(ref, candidate, prompts):
    if ref.shape != candidate.shape or not np.isfinite(ref).all() or not np.isfinite(candidate).all():
        raise ValueError('logits shape or nonfinite output')
    diff=np.abs(ref.astype(np.float64)-candidate.astype(np.float64))
    rt=ref.argmax(-1); ct=candidate.argmax(-1)
    divergences=[]
    for i,j in np.argwhere(rt!=ct):
        vals=np.partition(ref[i,j],-2)[-2:]
        divergences.append(dict(prompt=prompts[i]['id'],position=int(j),trainer=int(rt[i,j]),
                                oracle=int(ct[i,j]),trainer_margin=float(vals.max()-vals.min())))
    return dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                top1_agreement=float(np.mean(rt==ct)),divergences=divergences)


@contextlib.contextmanager
def exported_rope_context(model, export):
    """Temporarily bind the model to the exported G3 rotary tables."""
    if export is None:
        raise ValueError('G3 QAT requires the bound export for its RoPE table')
    blob = (export / 'x5_resident.bin').read_bytes()
    if blob[:8] != b'T64X5R01' or len(blob) < 56:
        raise ValueError('invalid resident asset')
    saved = model.rope.cos_cached, model.rope.sin_cached
    saved_max = model.rope.max_seq_len
    had_forward = 'forward' in model.rope.__dict__
    saved_forward = model.rope.__dict__.get('forward')
    tables = []
    for index in (3, 4):
        off, size = struct.unpack_from('>II', blob, 16 + 8 * index)
        if off < 56 or off + size > len(blob) or size == 0 or size % (32 * 4):
            raise ValueError('invalid resident RoPE table geometry')
        values = np.frombuffer(blob, dtype='>f4', count=size//4, offset=off).astype(np.float32).reshape(-1, 32)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite resident RoPE table')
        tables.append(torch.from_numpy(np.concatenate((values, values), axis=1)))
    if tables[0].shape != tables[1].shape or tables[0].shape[1] != saved[0].shape[1]:
        raise ValueError('model RoPE geometry does not match G3')
    def bounded_rope(seq_len, device):
        if seq_len > tables[0].shape[0]:
            raise ValueError('sequence exceeds exported RoPE table')
        return tables[0][:seq_len].to(device), tables[1][:seq_len].to(device)
    try:
        model.rope.cos_cached, model.rope.sin_cached = tables
        model.rope.max_seq_len = tables[0].shape[0]
        model.rope.forward = bounded_rope
        yield model
    finally:
        model.rope.cos_cached, model.rope.sin_cached = saved
        model.rope.max_seq_len = saved_max
        if had_forward:
            model.rope.forward = saved_forward
        else:
            delattr(model.rope, 'forward')


@contextlib.contextmanager
def cpu_qat_context(model, enabled, export=None):
    """Use the partial CPU reference and the pinned export's RoPE table."""
    if not enabled:
        yield model
        return
    from codesign.numerics_v1.shared_qat_integration import shared_c_qat
    with exported_rope_context(model, export), shared_c_qat(
            model, g3_attention=True, g3_ops=True, g3_head=True,
            g3_engram_epilogue=model.engram is not None, g3_router=True):
        yield model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('build','export','checkpoint','architecture','prompts','dev-root','tokenizer','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--cpu-g3-qat-reference', action='store_true', help='slow partial CPU QAT arithmetic reference; not full ROM parity')
    a=p.parse_args()
    if not a.out.is_absolute() or not Path(os.path.abspath(a.out)).is_relative_to(Path('/Volumes/NVM/Tensor64-Private')):
        raise ValueError('output must be an absolute private Tensor64 path')
    a.out.mkdir(parents=True,exist_ok=False)
    prompts=json.loads(a.prompts.read_text())
    if prompts.get('dev_manifest_sha256')!=DEV or [x['id'] for x in prompts['prompts']]!=list(IDS):
        raise ValueError('DEV prompt binding')
    rows=prompts['prompts']
    from experiments.g2b_sft_design.p2_admitted_dev import P2AdmittedDev
    from experiments.g2b_sft_design.production_p2_binding import P2_RECEIPT, TOKENIZER
    from experiments.g2b_sft_design.templates import document, load_tokenizer
    if exp.sha(a.tokenizer)!=TOKENIZER: raise ValueError('tokenizer binding')
    tokenizer=load_tokenizer(a.tokenizer)
    dev=P2AdmittedDev(a.dev_root,P2_RECEIPT,TOKENIZER,tokenizer,128,2)
    candidates=[]
    for row,text in dev._rows(dev._receipt()):
        tokens,_=document(tokenizer,text)
        if len(tokens)>=128:
            doc_id=row['doc_id']
            candidates.append((hashlib.sha256(('1996:'+doc_id).encode()).hexdigest(),doc_id,tokens[:128]))
    candidates.sort()
    if [(r['id'],r['tokens']) for r in rows] != [(doc_id,tokens) for _,doc_id,tokens in candidates[:16]]:
        raise ValueError('prompt data do not match receipt-pinned selection')
    if any(len(x['tokens'])!=128 or any(type(t)!=int or not 0<=t<16384 for t in x['tokens']) for x in rows):
        raise ValueError('prompt token geometry')
    if exp.sha(a.checkpoint)!=CK or exp.sha(a.export/'manifest.json')!=EXPORT:
        raise ValueError('checkpoint/export binding')
    from benchmarks.n64.g3_champ16k_runtime_v1.validate_export import validate
    validate(a.export,a.checkpoint,a.architecture)
    meta=json.loads((a.build/'manifest.json').read_text())['g3_runtime']['trained_export']
    if meta['checkpoint_sha256']!=CK or meta['export_manifest_sha256']!=EXPORT or meta['architecture_sha256']!=exp.sha(a.architecture):
        raise ValueError('oracle binding mismatch')
    bank=a.export/'sol11_bank.bin'
    if exp.sha(bank)!=json.loads((a.export/'manifest.json').read_text())['files']['sol11_bank.bin']['sha256']:
        raise ValueError('bank SHA mismatch')
    from scripts.g3_trained_assets import oracle_inputs
    geometry=json.loads((a.build/'manifest.json').read_text())
    reconstructed=oracle_inputs(a.export,geometry['moe_shared'],geometry['moe_expert'],a.build/'source_prompts.json')
    for key,path in [('x5_full',a.build/'oracle/weights_full.bin'),('moe_experts',a.build/'oracle/moe_experts.bin')]:
        if hashlib.sha256(reconstructed[key]).hexdigest()!=exp.sha(path):
            raise ValueError('oracle asset mismatch: '+key)
    del reconstructed
    exported=json.loads((a.export/'manifest.json').read_text())['files']
    for name,dir in [('g3_rows.bin',a.build/'build/obj/fsroot'),('g3_router.bin',a.build/'build/obj/fsroot'),
                     ('engram_kv_fused.bin',a.build),('engram_norms.bin',a.build)]:
        if exp.sha(dir/name)!=exported[name]['sha256']: raise ValueError('oracle asset mismatch: '+name)
    # A paired-GEMV guest stores a distinct host copy, otherwise the host uses the ROM copy.
    host_head=a.build/'build/obj/z3_head_host.bin'
    if not host_head.exists(): host_head=a.build/'build/obj/fsroot/z3_head.bin'
    if exp.sha(host_head)!=exported['z3_head.bin']['sha256']: raise ValueError('oracle asset mismatch: z3_head.bin')
    torch.set_num_threads(a.threads)
    exe=compile_oracle(a.build,a.out)
    oracle=np.lib.format.open_memmap(a.out/'oracle_teacher.npy',mode='w+',dtype='float32',shape=(16,128,16384))
    og=np.lib.format.open_memmap(a.out/'oracle_greedy.npy',mode='w+',dtype='float32',shape=(16,32,16384))
    for i,row in enumerate(rows):
        oracle[i]=run_oracle(exe,a.build,bank,row['tokens'],a.out)
        og[i]=run_oracle(exe,a.build,bank,row['tokens'],a.out,greedy=True)
        print('oracle',i,flush=True)
    oracle.flush(); og.flush()
    model=exp.read_checkpoint(a.checkpoint,CK,json.loads(a.architecture.read_text()))
    model.s2_no_sync=True; model.eval()
    ref=np.lib.format.open_memmap(a.out/'trainer_teacher.npy',mode='w+',dtype='float32',shape=(16,128,16384))
    with cpu_qat_context(model, a.cpu_g3_qat_reference, a.export), torch.inference_mode():
        for i,row in enumerate(rows):
            logits,_=model(torch.tensor([row['tokens']],dtype=torch.long)); ref[i]=logits[0].float().numpy()
            print('trainer teacher',i,flush=True)
        ref.flush(); teacher=compare(ref,oracle,rows)
        if teacher['divergences']:
            first=teacher['divergences'][0]; i=next(i for i,x in enumerate(rows) if x['id']==first['prompt']); pos=first['position']
            captured=[]; hooks=[]
            def capture(module,args): captured.append(args[0][0,pos].detach().float().cpu().numpy().copy())
            for b in model.blocks: hooks.append(b.ffn_norm.register_forward_pre_hook(capture))
            try: model(torch.tensor([rows[i]['tokens']],dtype=torch.long))
            finally:
                for h in hooks: h.remove()
            np.save(a.out/'trainer_hidden.npy',np.stack(captured))
            run_oracle(exe,a.build,bank,rows[i]['tokens'],a.out,trace=(a.out/'oracle_hidden.bin',pos))
            cv=np.fromfile(a.out/'oracle_hidden.bin',dtype=np.float32).reshape(-1,512)
            tv=np.stack(captured)
            if cv.shape!=tv.shape: raise ValueError('hidden trace shape')
            errors=np.max(np.abs(cv.astype(np.float64)-tv.astype(np.float64)),axis=1)
            bad=np.flatnonzero(errors>1e-5)
            teacher['first_hidden_divergence']={'prompt':first['prompt'],'position':pos,
                'execution_step':int(bad[0]) if len(bad) else None,'max_abs_by_step':errors.tolist()}
        rg=np.lib.format.open_memmap(a.out/'trainer_greedy.npy',mode='w+',dtype='float32',shape=(16,32,16384))
        seq=torch.tensor([x['tokens'] for x in rows],dtype=torch.long)
        for j in range(32):
            logits,_=model(seq); last=logits[:,-1].float(); rg[:,j]=last.numpy()
            seq=torch.cat((seq,last.argmax(-1,keepdim=True)),dim=1)
            print('trainer greedy',j,flush=True)
        rg.flush()
    greedy=compare(rg,og,rows)
    match=rg.argmax(-1)==og.argmax(-1)
    greedy['sequence_agreement']=float(np.mean(np.all(match,axis=1)))
    result={'schema':'g3-cpu-equivalence-v1','cpu_g3_qat_reference':a.cpu_g3_qat_reference,'teacher':teacher,'greedy':greedy,
            'checkpoint_sha256':CK,'export_manifest_sha256':EXPORT,'dev_sha256':DEV}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:{kk:v for kk,v in val.items() if kk!='divergences'} for k,val in [('teacher',teacher),('greedy',greedy)]}),flush=True)

if __name__=='__main__': main()
