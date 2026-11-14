#!/usr/bin/env python3
"""Bounded first-layer KV-only QAT vs archived host C, with route/history guards."""
import argparse, hashlib, json, os, signal, struct, subprocess, sys, time, types
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRIVATE=Path('/Volumes/NVM/Tensor64-Private')

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def first_mismatch(ids,c_ids,routes):
    """Return first token/history or route discrepancy, before any comparisons."""
    import numpy as np
    if len(c_ids)!=len(ids) or any(np.asarray(x).shape!=(len(ids),10) for x in routes.values()):raise ValueError('history/route capture geometry')
    for pos,(token,ctoken) in enumerate(zip(ids,c_ids)):
        if token!=ctoken:return {'position':pos,'kind':'token_history','c':int(ctoken),'qat':int(token)}
        ref=routes['c'][pos]
        for name in ('ordinary','identity','enabled'):
            bad=np.flatnonzero(ref!=routes[name][pos])
            if len(bad):
                layer=int(bad[0]);return {'position':pos,'kind':'route','path':name,'layer':layer,'c':int(ref[layer]),'qat':int(routes[name][pos,layer])}
    return None

def instrument(source):
    from trace_first import replace_once
    source='extern void b_later_dump(const char *, unsigned, const void *, unsigned);\n'+source
    anchor='    TICK(s, S_EMBED, {\n        if (m->g3_read_input) {'
    insert='''    if (s->pos < 8) {
        unsigned pair[2] = {s->pos, token};
        b_later_dump("history",s->pos,pair,sizeof pair);
        b_later_dump("routes",s->pos,s->moe_current,E_LAYERS);
    }
'''
    source=replace_once(source,anchor,insert+anchor)
    anchor='            if (!attention(s, be, layer)) return -1;\n'
    insert='''            if (g == 0 && r == 0 && l == 0 && s->pos < 8) {
                b_later_dump("attention",s->pos,s->a,sizeof s->a);
                b_later_dump("query",s->pos,s->q,sizeof s->q);
            }
'''
    return replace_once(source,anchor,anchor+insert)

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('checkpoint','architecture','export','build','out'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=240);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.timeout<=600:p.error('timeout 1..600')
    return a

def worker(a):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from unittest import mock
    import compare_one as common
    import kv_only_qat as hook
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    start=time.monotonic();torch.set_num_threads(4)
    for n in ('checkpoint','architecture','export','build'):setattr(a,n,getattr(a,n).resolve(strict=True))
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(PRIVATE.resolve()):raise ValueError('private output required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    prior=json.loads((HERE/'later_attention_result.json').read_text());kv_receipt=json.loads((HERE/'kv_only_checkpoint_result.json').read_text())
    # Reject source drift, including the actual replay and numerical kernels.
    for path,digest in prior['source_hashes'].items():
        if sha(path)!=digest:raise ValueError('prior source pin: '+path)
    for path,digest in kv_receipt['sources_sha256'].items():
        if sha(path)!=digest:raise ValueError('KV source pin: '+path)
    expected_build=(ROOT/'codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2').resolve()
    if a.build!=expected_build or sha(a.build/'manifest.json')!=prior['build_manifest_sha256']:raise ValueError('build pin')
    verify_checkpoint_export_binding(a.checkpoint,a.export,a.build,a.architecture,common.CK,common.EX)
    if sha(a.architecture)!=common.ARCH:raise ValueError('architecture pin')
    for path,digest in prior['asset_hashes'].items():
        if sha(path)!=digest:raise ValueError('asset pin: '+path)
    manifest=json.loads((a.export/'manifest.json').read_text())
    for name,path in [('g3_rows.bin',a.build/'build/obj/fsroot/g3_rows.bin'),('g3_router.bin',a.build/'build/obj/fsroot/g3_router.bin'),('z3_head.bin',a.build/'build/obj/z3_head_host.bin')]:
        if sha(path)!=manifest['files'][name]['sha256']:raise ValueError('runtime asset pin '+name)
    prompt=a.build/'oracle/prompts.bin';raw=prompt.read_bytes()
    if sha(prompt)!=common.PROMPT or len(raw)!=276 or raw[:8]!=b'T64PRM01' or struct.unpack('>III',raw[8:20])!=(1,1,128):raise ValueError('prompt pin/format')
    ids=list(struct.unpack('>128H',raw[20:]))[:8]
    if ids!=prior['prompt_prefix_ids'] or ids!=kv_receipt['prompt_prefix_ids']:raise ValueError('prompt prefix alignment')
    bank=a.export/'sol11_bank.bin'
    if sha(bank)!=prior['bank_sha256']:raise ValueError('bank pin')
    src=a.build/'source/benchmarks/n64/e2e_decoder_v1'
    core=a.out/'instrumented_core.c';core.write_text(instrument((src/'e2e_core.c').read_text()))
    flags=prior['flags'];exe=a.out/'probe'
    subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'t75_probe.c'),str(core),str(HERE/'later_capture.c'),'-lm','-o',str(exe)],check=True)
    env=dict(os.environ,T64_G3_ASSETS=str(a.build/'build/obj/fsroot'),B_LATER_DIR=str(a.out))
    cmd=[str(exe),'replay',str(a.build/'oracle/weights_full.bin'),str(prompt),str(a.build/'engram_kv_fused.bin'),str(a.build/'engram_norms.bin'),str(bank),str(a.build/'oracle/moe_experts.bin'),str(a.out/'runtime')]
    print('replaying pinned host with token, route, and attention capture',flush=True)
    trace=subprocess.check_output(cmd,env=env,text=True)
    if trace.splitlines()!=prior['trace_anchor']:raise ValueError('host trace anchor')
    (a.out/'host_trace.txt').write_text(trace)
    def load(name,pos,dtype,n):
        v=np.fromfile(a.out/f'c.{name}.{pos}',dtype)
        if v.size!=n:raise ValueError('bad C capture '+name)
        return v
    c_ids=[];routes={'c':[]};c_attn=[]
    for pos in range(8):
        pair=load('history',pos,np.uint32,2)
        if pair[0]!=pos:raise ValueError('C position mismatch')
        c_ids.append(int(pair[1]));routes['c'].append(load('routes',pos,np.uint8,10));c_attn.append(load('attention',pos,np.float32,512))
    routes['c']=np.stack(routes['c']);c_attn=np.stack(c_attn)
    if sha(a.out/'c.attention.7')!=prior['capture_sha256']['c.a.0'] or sha(a.out/'c.query.7')!=prior['capture_sha256']['c.q.0']:raise ValueError('independent position-7 anchor')
    model=exp.read_checkpoint(a.checkpoint,common.CK,json.loads(a.architecture.read_text()));model.s2_no_sync=True
    tokens=torch.tensor([ids],dtype=torch.long);mode=hook.resume_mode(None,enabled=True)
    def run(kind):
        captures=[];route=[];orig_sdpa=F.scaled_dot_product_attention;orig_route=model._route
        def record_route(self,*args,**kwargs):
            result=orig_route(*args,**kwargs);route.append(result[0].detach().cpu().numpy().copy());return result
        def record_sdpa(q,k,v,*args,**kwargs):
            output=orig_sdpa(q,k,v,*args,**kwargs)
            if not captures:
                if q.shape!=(1,8,8,64) or k.shape!=(1,8,8,64) or v.shape!=k.shape or not kwargs.get('is_causal'):raise ValueError('attention geometry')
                captures.append(output[0].detach().numpy().transpose(1,0,2).reshape(8,512).copy())
            return output
        model._route=types.MethodType(record_route,model);F.scaled_dot_product_attention=record_sdpa
        try:
            with torch.inference_mode():
                if kind=='ordinary':logits=model(tokens)[0]
                elif kind=='identity':
                    with mock.patch.object(hook,'kv_ste',side_effect=lambda x:x):
                        with hook.kv_only_qat(model,mode=mode):logits=model(tokens)[0]
                else:
                    with hook.kv_only_qat(model,mode=mode):logits=model(tokens)[0]
        finally:
            F.scaled_dot_product_attention=orig_sdpa;del model._route
        if len(captures)!=1 or len(route)!=10 or any(x.shape!=(8,1) for x in route):raise ValueError('QAT capture geometry')
        routes[kind]=np.stack([x[:,0] for x in route],axis=1)
        out=logits.detach().numpy().copy();captures[0].tofile(a.out/(kind+'.attention'));out.tofile(a.out/(kind+'.logits'))
        routes[kind].astype(np.int64).tofile(a.out/(kind+'.routes'))
        return captures[0],out
    print('running ordinary, identity and KV-only checkpoint forwards',flush=True)
    ordinary,bl=run('ordinary');identity,il=run('identity');enabled,el=run('enabled')
    if not np.array_equal(ordinary,identity) or not np.array_equal(bl,il) or not np.array_equal(routes['ordinary'],routes['identity']):raise ValueError('identity control mismatch')
    for name,old in [('ordinary','baseline'),('identity','identity'),('enabled','enabled')]:
        if sha(a.out/(name+'.logits'))!=kv_receipt['outputs_sha256'][old]:raise ValueError('checkpoint output anchor '+name)
    mismatch=first_mismatch(ids,c_ids,routes);stop=8 if mismatch is None else mismatch['position']
    def metrics(x,y):
        d=np.abs(x.astype(np.float64)-y.astype(np.float64));return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'unequal':int(np.count_nonzero(d))}
    rows=[]
    for pos in range(stop):
        base=metrics(c_attn[pos],ordinary[pos]);new=metrics(c_attn[pos],enabled[pos])
        rows.append({'position':pos,'input_id':ids[pos],'route_ids':routes['c'][pos].tolist(), 'ordinary':base,'kv_only':new,'mean_abs_delta':new['mean_abs']-base['mean_abs'],'max_abs_delta':new['max_abs']-base['max_abs']})
    if sha(a.checkpoint)!=common.CK or sha(bank)!=prior['bank_sha256']:raise ValueError('checkpoint/bank changed')
    sources=[Path(__file__),HERE/'test_kv_c_compare.py',HERE/'kv_only_qat.py',HERE/'later_capture.c',HERE/'t75_probe.c',HERE/'later_attention_result.json',HERE/'kv_only_checkpoint_result.json',core]
    result={'schema':'b-wza2-kv-c-comparison-v1','scope':'first-layer first-pass actual C attention vs QAT SDPA on same prompt prefix, separate numerical states',
        'prompt_prefix_ids':ids,'c_tokens':c_ids,'route_history_mismatch':mismatch,'compared_positions':rows,'identity_attention_logits_and_routes_exact':True,
        'asset_pins':{'checkpoint':common.CK,'architecture':common.ARCH,'export_manifest':common.EX,'prompt':common.PROMPT,'bank':prior['bank_sha256']},
        'sources_sha256':{str(p):sha(p) for p in sources},'artifacts_sha256':{p.name:sha(p) for p in sorted(a.out.glob('c.*'))}|{p.name:sha(p) for p in sorted(a.out.glob('*.attention'))}|{p.name:sha(p) for p in sorted(a.out.glob('*.logits'))}|{p.name:sha(p) for p in sorted(a.out.glob('*.routes'))},
        'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'flags':flags,'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'threads':4,'watchdog_seconds':a.timeout,'elapsed_seconds':time.monotonic()-start,
        'limitations':'same token and expert-ID history through each reported position; distinct numerical KV caches, gates and arithmetic; first-layer pass only; teacher forced; no full output, training, or parity claim'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'mismatch':mismatch,'rows':rows},indent=2),flush=True)

def main():
    a=parse()
    if a.worker:return worker(a)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(ROOT)+os.pathsep+str(HERE),PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try:code=p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL);p.wait();print('watchdog killed process group; incomplete',file=sys.stderr);code=124
    raise SystemExit(code)
if __name__=='__main__':main()
