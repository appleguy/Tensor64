#!/usr/bin/env python3
"""Eight-token host C logits and T75 vs checkpoint, with strict alignment guards."""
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

def sampler_winner(q, seen, ids):
    """Independently verify archived T75 prefix set and signed integer ranking."""
    import numpy as np
    if q.shape!=(16384,) or seen.shape!=(2048,) or any(not 0<=t<16384 for t in ids):raise ValueError('sampler geometry')
    expected=np.zeros(2048,np.uint8)
    for token in ids:expected[token>>3]|=1<<(token&7)
    if not np.array_equal(seen,expected):raise ValueError('sampler history mismatch')
    q=q.astype(np.int64);f=np.full(16384,130,np.int64);indices=np.array(sorted(set(ids)),np.int64)
    f[indices]=np.where(q[indices]>0,100,169)
    return int(np.argmax(q*f))

def compare_selections(selections):
    """Return the first differing checkpoint selection in fixed path order."""
    return next((name for name in ('ordinary_hybrid','identity_hybrid','kv_only_hybrid') if selections[name]!=selections['host_c']),None)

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
    from kv_c_compare import instrument,first_mismatch
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    start=time.monotonic();torch.set_num_threads(4)
    for n in ('checkpoint','architecture','export','build'):setattr(a,n,getattr(a,n).resolve(strict=True))
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(PRIVATE.resolve()):raise ValueError('private output required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    prior=json.loads((HERE/'later_attention_result.json').read_text());kv_receipt=json.loads((HERE/'kv_only_checkpoint_result.json').read_text())
    previous=json.loads((HERE/'kv_c_compare_result.json').read_text())
    for path,digest in previous['sources_sha256'].items():
        if sha(path)!=digest:raise ValueError('prior comparison source pin: '+path)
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
    t75=json.loads((HERE/'t75_result.json').read_text())
    for name,key in [('t75_sampler.c','sampler_sha256'),('g3_rank_head.h','rank_head_sha256')]:
        if sha(src/name)!=t75[key]:raise ValueError('sampler/head source pin '+name)
    core=a.out/'instrumented_core.c';core.write_text(instrument((src/'e2e_core.c').read_text()))
    flags=prior['flags'];exe=a.out/'probe'
    subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'kv_prefix_t75_probe.c'),str(core),str(HERE/'later_capture.c'),'-lm','-o',str(exe)],check=True)
    env=dict(os.environ,T64_G3_ASSETS=str(a.build/'build/obj/fsroot'),B_LATER_DIR=str(a.out))
    cmd=[str(exe),'replay',str(a.build/'oracle/weights_full.bin'),str(prompt),str(a.build/'engram_kv_fused.bin'),str(a.build/'engram_norms.bin'),str(bank),str(a.build/'oracle/moe_experts.bin'),str(a.out/'runtime')]
    print('replaying pinned host and computing prefix head and T75',flush=True)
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
        route=[];hidden=[];orig_route=model._route
        def record_route(self,*args,**kwargs):
            result=orig_route(*args,**kwargs);route.append(result[0].detach().cpu().numpy().copy());return result
        def record_hidden(_module,args):hidden.append(args[0][0,-1].detach().numpy().copy())
        model._route=types.MethodType(record_route,model)
        handle=model.final_norm.register_forward_pre_hook(record_hidden)
        try:
            with torch.inference_mode():
                if kind=='ordinary':logits=model(tokens)[0]
                elif kind=='identity':
                    with mock.patch.object(hook,'kv_ste',side_effect=lambda x:x):
                        with hook.kv_only_qat(model,mode=mode):logits=model(tokens)[0]
                else:
                    with hook.kv_only_qat(model,mode=mode):logits=model(tokens)[0]
        finally:
            handle.remove();del model._route
        if len(hidden)!=1 or hidden[0].shape!=(512,) or len(route)!=10 or any(x.shape!=(8,1) for x in route):raise ValueError('QAT capture geometry')
        routes[kind]=np.stack([x[:,0] for x in route],axis=1)
        out=logits.detach().numpy().copy();out.tofile(a.out/(kind+'.qat_logits'));hidden[0].tofile(a.out/(kind+'.hidden_input'))
        routes[kind].astype(np.int64).tofile(a.out/(kind+'.routes'))
        return hidden[0],out
    print('running ordinary, identity and KV-only checkpoint forwards',flush=True)
    oh,bl=run('ordinary');ih,il=run('identity');eh,el=run('enabled')
    if not np.array_equal(oh,ih) or not np.array_equal(bl,il) or not np.array_equal(routes['ordinary'],routes['identity']):raise ValueError('identity control mismatch')
    for name,old in [('ordinary','baseline'),('identity','identity'),('enabled','enabled')]:
        if sha(a.out/(name+'.qat_logits'))!=kv_receipt['outputs_sha256'][old]:raise ValueError('checkpoint output anchor '+name)
        if sha(a.out/(name+'.routes'))!=previous['artifacts_sha256'][name+'.routes']:raise ValueError('checkpoint route anchor '+name)
    for pos in range(8):
        for name in ('history','routes','attention','query'):
            f='c.'+name+'.'+str(pos)
            if sha(a.out/f)!=previous['artifacts_sha256'][f]:raise ValueError('prior C capture anchor '+f)
    mismatch=first_mismatch(ids,c_ids,routes)
    selections=None;metrics=None
    if mismatch is None:
        history=a.out/'empty_history';history.write_bytes(bytes([0]))
        def head(name,hidden):
            args=[str(exe),'prefix-head',str(a.build/'oracle/weights_full.bin'),str(prompt),str(a.build/'engram_kv_fused.bin'),str(a.build/'engram_norms.bin'),str(bank),str(a.build/'oracle/moe_experts.bin'),str(a.out/name),str(hidden),str(history)]
            subprocess.run(args,env=env,check=True,capture_output=True)
        head('c_control',a.out/'runtime.prefix.hidden')
        for name in ('ordinary','identity','enabled'):head(name,a.out/(name+'.hidden_input'))
        def read(prefix):
            def get(ext,dtype,n):
                x=np.fromfile(a.out/(prefix+'.'+ext),dtype)
                if x.size!=n:raise ValueError('head capture geometry '+prefix+'.'+ext)
                return x
            return {ext:get(ext,dtype,n) for ext,dtype,n in [('hidden',np.float32,512),('q6',np.int32,16384),('logits',np.float32,16384),('seen',np.uint8,2048),('winner',np.uint32,1)]}
        host=read('runtime.prefix');control=read('c_control');ordinary=read('ordinary');identity=read('identity');enabled=read('enabled')
        for k in host:
            if not np.array_equal(host[k],control[k]):raise ValueError('C head identity mismatch '+k)
            if not np.array_equal(ordinary[k],identity[k]):raise ValueError('QAT head identity mismatch '+k)
        def verify_sampler(data):
            winner=sampler_winner(data['q6'],data['seen'],ids)
            if winner!=int(data['winner'][0]):raise ValueError('independent T75 ranking mismatch')
            return winner
        selections={name:verify_sampler(data) for name,data in [('host_c',host),('c_identity',control),('ordinary_hybrid',ordinary),('identity_hybrid',identity),('kv_only_hybrid',enabled)]}
        def stats(x,y):
            d=np.abs(x.astype(np.float64)-y.astype(np.float64));return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'unequal':int(np.count_nonzero(d))}
        metrics={
            'ordinary_qat_float_logits_vs_c':stats(bl[0,-1],host['logits']),
            'kv_only_qat_float_logits_vs_c':stats(el[0,-1],host['logits']),
            'ordinary_c_head_logits_vs_c':stats(ordinary['logits'],host['logits']),
            'kv_only_c_head_logits_vs_c':stats(enabled['logits'],host['logits']),
            'ordinary_hidden_vs_c':stats(oh,host['hidden']),'kv_only_hidden_vs_c':stats(eh,host['hidden']),
            'ordinary_c_head_q6_vs_c':stats(ordinary['q6'],host['q6']),'kv_only_c_head_q6_vs_c':stats(enabled['q6'],host['q6'])}
        selections['first_divergence']=compare_selections(selections)
    if sha(a.checkpoint)!=common.CK or sha(bank)!=prior['bank_sha256']:raise ValueError('checkpoint/bank changed')
    sources=[Path(__file__),HERE/'test_kv_prefix_t75.py',HERE/'kv_prefix_t75_probe.c',HERE/'kv_c_compare.py',HERE/'kv_c_compare_result.json',HERE/'kv_only_qat.py',HERE/'later_capture.c',HERE/'later_attention_result.json',HERE/'kv_only_checkpoint_result.json',HERE/'t75_result.json',src/'t75_sampler.c',src/'g3_rank_head.h',core]
    files=[p for p in a.out.iterdir() if p.is_file() and p.name not in ('probe','instrumented_core.c','result.json')]
    result={'schema':'b-wza2-kv-prefix-t75-v1','scope':'position-7 true C logits vs ordinary and KV-only checkpoint float logits; C head/T75 hybrids',
        'prompt_prefix_ids':ids,'c_tokens':c_ids,'route_history_mismatch':mismatch,'selections':selections,'metrics':metrics,
        'identity_hidden_logits_routes_exact':True,'c_head_identity_exact':mismatch is None,
        'asset_pins':{'checkpoint':common.CK,'architecture':common.ARCH,'export_manifest':common.EX,'prompt':common.PROMPT,'bank':prior['bank_sha256']},
        'sources_sha256':{str(p):sha(p) for p in sources},'artifacts_sha256':{p.name:sha(p) for p in sorted(files)},
        'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'flags':flags,'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'threads':4,'watchdog_seconds':a.timeout,'elapsed_seconds':time.monotonic()-start,
        'limitations':'teacher-forced eight-token prefix, one selection; checkpoint T75 uses archived C normalization and rank head on checkpoint hidden, not ordinary float head; states and scales differ; no later generation or parity claim'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'mismatch':mismatch,'selections':selections,'metrics':metrics},indent=2),flush=True)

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
