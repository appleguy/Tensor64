#!/usr/bin/env python3
"""Replay real prompt history and compare first-layer position-7 attention."""
import argparse, hashlib, json, os, signal, struct, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint','architecture','export','build','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=240);p.add_argument('--threads',type=int,default=4);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.timeout<=600 or not 1<=a.threads<=8:p.error('timeout 1..600; threads 1..8')
    return a

def instrument(s):
    from trace_first import replace_once as replace
    s='extern void b_later_dump(const char *, unsigned, const void *, unsigned);\n'+s
    anchor='    unsigned n = s->pos + 1;\n    bool ok = true;'
    s=replace(s,anchor,'    static int done; int cap = !done && s->pos == 7 && l == 0; if (cap) done=1;\n'+anchor)
    anchor='            float sum = 0.0f;\n            for (unsigned t = 0; t < n; t++) { sc[t] = e_expf(sc[t] - mxs); sum = sum + sc[t]; }\n            float maxw = 0.0f;'
    replacement='''            if (cap) b_later_dump("scores",h,sc,n*sizeof(float));
            float sum = 0.0f;
            for (unsigned t = 0; t < n; t++) { sc[t] = e_expf(sc[t] - mxs); sum = sum + sc[t]; }
            if (cap) b_later_dump("exps",h,sc,n*sizeof(float));
            float probs[E_CTX];
            float maxw = 0.0f;'''
    s=replace(s,anchor,replacement)
    s=replace(s,'for (unsigned t = 0; t < n; t++) { float w = (sc[t] / sum) * vs[t]; sc[t] = w; if (w > maxw) maxw = w; }','for (unsigned t = 0; t < n; t++) { float p = sc[t] / sum; probs[t] = p; float w = p * vs[t]; sc[t] = w; if (w > maxw) maxw = w; }\n            if (cap) { b_later_dump("prob",h,probs,n*sizeof(float)); b_later_dump("weighted",h,sc,n*sizeof(float)); }')
    anchor='    return true;\n}\n\nint e_step('
    capture='''    if (cap) {
        b_later_dump("q",0,s->q,sizeof s->q); b_later_dump("qcodes",0,s->qcodes,sizeof s->qcodes);
        b_later_dump("qscale",0,s->qscale,sizeof s->qscale); b_later_dump("a",0,s->a,sizeof s->a);
        b_later_dump("vdots",0,s->vdots,sizeof s->vdots); b_later_dump("wscale",0,s->wscale,sizeof s->wscale);
        for (unsigned h=0;h<8;h++) { b_later_dump("kdots",h,s->kdots+h*E_CTX,n*sizeof(int32_t)); b_later_dump("wcodes",h,s->wcodes+h*E_CTX,n*sizeof(int16_t)); }
        for (unsigned h=0;h<2;h++) { b_later_dump("kc",h,s->kc[l][h],E_CTX*E_HD); b_later_dump("vc",h,s->vc[l][h],n*E_HD); b_later_dump("ks",h,s->ks[l][h],n*sizeof(float)); b_later_dump("vs",h,s->vs[l][h],n*sizeof(float)); }
    }
'''
    return replace(s,anchor,capture+anchor)

def worker(a):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import compare_one as common
    import later_reference as ref
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from scripts.g3_trained_assets import oracle_inputs
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    start=time.monotonic()
    for name in ('checkpoint','architecture','export','build'):setattr(a,name,getattr(a,name).resolve(strict=True))
    private=Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private):raise ValueError('private output required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    verify_checkpoint_export_binding(a.checkpoint,a.export,a.build,a.architecture,common.CK,common.EX)
    if exp.sha(a.architecture)!=common.ARCH:raise ValueError('architecture pin')
    prompt=a.build/'oracle/prompts.bin';raw=prompt.read_bytes()
    if exp.sha(prompt)!=common.PROMPT or len(raw)!=276 or raw[:8]!=b'T64PRM01' or struct.unpack('>III',raw[8:20])!=(1,1,128):raise ValueError('prompt')
    ids=list(struct.unpack('>128H',raw[20:]));manifest=json.loads((a.export/'manifest.json').read_text());bank=a.export/'sol11_bank.bin'
    for name,path in [('sol11_bank.bin',bank),('g3_rows.bin',a.build/'build/obj/fsroot/g3_rows.bin'),('g3_router.bin',a.build/'build/obj/fsroot/g3_router.bin'),('engram_kv_fused.bin',a.build/'engram_kv_fused.bin'),('engram_norms.bin',a.build/'engram_norms.bin'),('z3_head.bin',a.build/'build/obj/z3_head_host.bin')]:
        if exp.sha(path)!=manifest['files'][name]['sha256']:raise ValueError('asset '+name)
    geom=json.loads((a.build/'manifest.json').read_text());recovered=oracle_inputs(a.export,geom['moe_shared'],geom['moe_expert'],a.build/'source_prompts.json')
    for key,path in [('x5_full',a.build/'oracle/weights_full.bin'),('moe_experts',a.build/'oracle/moe_experts.bin')]:
        if hashlib.sha256(recovered[key]).hexdigest()!=exp.sha(path):raise ValueError('oracle '+key)
    del recovered
    src=a.build/'source/benchmarks/n64/e2e_decoder_v1'
    prior=json.loads((HERE/'first_trace_result.json').read_text())
    for path,key in [(src/'e2e_core.c','original_core_sha256'),(src/'host_engram_replay.c','host_replay_sha256'),(src/'../kernels/norm_quant.c','norm_quant_sha256'),(ROOT/'experiments/t64_quality/t64cs_hybrid.py','trainer_model_sha256'),(ROOT/'experiments/t64_quality/model.py','trainer_rmsnorm_sha256')]:
        if exp.sha(path)!=prior[key]:raise ValueError('prior source pin '+str(path))
    core=a.out/'instrumented_core.c';core.write_text(instrument((src/'e2e_core.c').read_text()))
    flags=['-O2','-std=c11','-fno-fast-math','-ffp-contract=off','-DE_F_CFG=704','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10','-DX5V6_MOE_EXPERT=640','-DX5V6_MOE_ROUTER_GEMV=0','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256']
    exe=a.out/'probe';subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'t75_probe.c'),str(core),str(HERE/'later_capture.c'),'-lm','-o',str(exe)],check=True)
    env=dict(os.environ,T64_G3_ASSETS=str(a.build/'build/obj/fsroot'),B_LATER_DIR=str(a.out))
    cmd=[str(exe),'replay',str(a.build/'oracle/weights_full.bin'),str(prompt),str(a.build/'engram_kv_fused.bin'),str(a.build/'engram_norms.bin'),str(bank),str(a.build/'oracle/moe_experts.bin'),str(a.out/'runtime')]
    print('bindings verified; replaying host',flush=True)
    trace=subprocess.check_output(cmd,env=env,text=True);(a.out/'host_trace.txt').write_text(trace)
    expected=['step=0 input=6 chosen=468 logits_crc=9e56d48b q6_crc=c4913c6f','step=1 input=468 chosen=1416 logits_crc=671f6a47 q6_crc=4e1bd27b']
    if trace.splitlines()!=expected:raise ValueError('host trace anchor')
    def read(name,dtype,n,h=0):
        v=np.fromfile(a.out/f'c.{name}.{h}',dtype)
        if v.size!=n:raise ValueError('bad capture '+name)
        return v
    q=read('q',np.float32,512).reshape(8,64)
    # K is physically transposed in blocks of eight positions; V is token-major.
    kc=np.stack([read('kc',np.int8,256*64,h).reshape(32,64,8)[0,:,:8].T for h in range(2)])
    vc=np.stack([read('vc',np.int8,8*64,h).reshape(8,64) for h in range(2)])
    ks=np.stack([read('ks',np.float32,8,h) for h in range(2)]);vs=np.stack([read('vs',np.float32,8,h) for h in range(2)])
    rr=ref.reconstruct(q,kc,ks,vc,vs)
    captured={}
    for name,v in rr.items():
        actual=(np.stack([read(name,v.dtype,8,h) for h in range(8)]) if name in ('kdots','scores','exps','prob','weighted','wcodes') else read(name,v.dtype,v.size).reshape(v.shape))
        if not np.array_equal(actual,v):
            inds=np.argwhere(actual!=v);raise ValueError(f'{name} mismatch at {inds[0]}: {actual[tuple(inds[0])]} vs {v[tuple(inds[0])]}')
        captured[name]=int(v.size);v.tofile(a.out/('reference.'+name))
    print('integer and float reconstruction exact; running checkpoint',flush=True)
    torch.set_num_threads(a.threads);model=exp.read_checkpoint(a.checkpoint,common.CK,json.loads(a.architecture.read_text()));model.s2_no_sync=True
    original=F.scaled_dot_product_attention;record={}
    def hook(qt,kt,vt,*args,**kwargs):
        result=original(qt,kt,vt,*args,**kwargs)
        if not record:
            if qt.shape[2]!=128 or kt.shape[2]!=128 or not kwargs.get('is_causal',False):raise ValueError('unexpected QAT attention')
            for name,arr in [('q',qt[0,:,7,:]),('k',kt[0,::4,:8,:]),('v',vt[0,::4,:8,:]),('out',result[0,:,7,:])]:record[name]=arr.detach().float().cpu().numpy().copy()
        return result
    F.scaled_dot_product_attention=hook
    try:
        with torch.inference_mode():model(torch.tensor([ids],dtype=torch.long))
    finally:F.scaled_dot_product_attention=original
    if set(record)!={'q','k','v','out'}:raise ValueError('QAT attention hook')
    for name,val in record.items():val.tofile(a.out/('qat.'+name))
    def fattention(qf,kf,vf):
        tq=torch.from_numpy(qf.copy());tk=torch.from_numpy(kf.copy()).repeat_interleave(4,dim=0);tv=torch.from_numpy(vf.copy()).repeat_interleave(4,dim=0)
        with torch.inference_mode():
            scores=torch.einsum('hd,htd->ht',tq,tk)*0.125
            p=torch.softmax(scores,dim=-1);o=torch.einsum('ht,htd->hd',p,tv)
        return scores.numpy(),p.numpy(),o.numpy()
    ck=kc.astype(np.float32)*ks[:,:,None];cv=vc.astype(np.float32)*vs[:,:,None];cq=rr['qcodes'].astype(np.float32)*rr['qscale'][:,None]
    cfs,cfp,cfo=fattention(cq,ck,cv);qs,qp,qo=fattention(record['q'],record['k'],record['v'])
    for name,val in [('c_float_scores',cfs),('c_float_prob',cfp),('c_float_out',cfo),('qat_scores',qs),('qat_prob',qp),('qat_manual_out',qo)]:val.tofile(a.out/('reference.'+name))
    def stats(x,y):
        d=np.abs(x.astype(np.float64)-y.astype(np.float64));ix=np.flatnonzero(d)
        return {'unequal':int(len(ix)),'first_unequal_flat':int(ix[0]) if len(ix) else None,'max_abs':float(d.max()),'mean_abs':float(d.mean())}
    metrics={'q_c_vs_qat':stats(q,record['q']),'dequant_k_c_vs_qat':stats(ck,record['k']),'dequant_v_c_vs_qat':stats(cv,record['v']),
        'scores_c_vs_qat':stats(rr['scores'],qs),'prob_c_vs_qat':stats(rr['prob'],qp),'attention_c_vs_qat':stats(rr['a'],record['out']),
        'qat_manual_vs_actual_sdpa':stats(qo,record['out']),'scores_c_vs_float_same_dequantized_inputs':stats(rr['scores'],cfs),
        'prob_c_vs_float_same_dequantized_inputs':stats(rr['prob'],cfp),'attention_c_vs_float_same_dequantized_inputs':stats(rr['a'],cfo)}
    result={'schema':'b-wza2-later-attention-v1','position':7,'input_id':ids[7],'prompt_prefix_ids':ids[:8],'layer':0,'recurrent_pass':0,'kv_positions':8,
        'reference_exact_elements':captured,'metrics':metrics,'trace_anchor':expected,
        'checkpoint_sha256':common.CK,'architecture_sha256':common.ARCH,'export_manifest_sha256':common.EX,'prompt_sha256':common.PROMPT,'bank_sha256':exp.sha(bank),'build_manifest_sha256':exp.sha(a.build/'manifest.json'),
        'asset_hashes':{str(p):exp.sha(p) for p in [a.build/'oracle/weights_full.bin',a.build/'oracle/moe_experts.bin',a.build/'engram_kv_fused.bin',a.build/'engram_norms.bin']},
        'source_hashes':{str(p):exp.sha(p) for p in [Path(__file__),HERE/'later_capture.c',HERE/'later_reference.py',HERE/'t75_probe.c',src/'e2e_core.c',src/'e2e_core.h',src/'host_engram_replay.c',src/'../kernels/t64_kernels.h',src/'../kernels/kv_store.c',src/'../kernels/norm_quant.c',src/'../kernels/gemv_i4.c',src/'../kernels/rope.c',src/'../kernels/attn_gqa.c',src/'../kernels/utils.c',src/'g3_rank_head.h',src/'g3_trained_router.h',ROOT/'experiments/t64_quality/t64cs_hybrid.py',ROOT/'experiments/t64_quality/model.py',ROOT/'experiments/g2b_sft_design/export_checkpoint_intermediate.py',ROOT/'scripts/g3_cpu_equivalence.py',ROOT/'scripts/g3_trained_assets.py',HERE/'trace_first.py',HERE/'first_trace_result.json',core]},
        'capture_sha256':{p.name:exp.sha(p) for p in sorted(a.out.glob('c.*'))},'qat_sha256':{p.name:exp.sha(p) for p in sorted(a.out.glob('qat.*'))},'reference_sha256':{p.name:exp.sha(p) for p in sorted(a.out.glob('reference.*'))},
        'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'flags':flags,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'threads':a.threads,'watchdog_seconds':a.timeout,'elapsed_seconds':time.monotonic()-start,
        'limitations':'first-layer position 7 only; histories and QAT internals differ; QAT probabilities are independently recomputed, not SDPA internals; controls use dequantized C inputs'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(metrics,indent=2),flush=True)

def main():
    a=parse()
    if a.worker:return worker(a)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try:code=p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL);p.wait();print('watchdog killed process group; output incomplete',file=sys.stderr);code=124
    raise SystemExit(code)
if __name__=='__main__':main()
