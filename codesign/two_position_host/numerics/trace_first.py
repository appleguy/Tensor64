#!/usr/bin/env python3
"""Trace matched first prompt token, ordinary checkpoint QAT vs host C.

Outputs are private; the patched decoder copy only adds observational writes.
Parent process imposes a CPU worker process-group watchdog.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time
import types

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def args():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint','architecture','export','build','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--timeout',type=int,default=240)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.threads<=8 or not 1<=a.timeout<=600: p.error('threads 1..8; timeout 1..600')
    return a

def replace_once(text,old,new):
    if text.count(old)!=1: raise ValueError('source drift: '+old[:90])
    return text.replace(old,new,1)

def instrument(source):
    source='extern void b_wza2_trace(const char *, unsigned, const float *, unsigned);\n'+source
    def capture(name,vec='s->x',step='step_base + r * layers_per_group + l'):
        return f'            if (s->pos == 0) b_wza2_trace("{name}", {step}, {vec}, E_D);\n'
    anchor='    TICK(s, S_EMBED, {\n        if (m->g3_read_input) {'
    route='    if (s->pos == 0) { float routes[E_LAYERS]; for (unsigned i=0;i<E_LAYERS;i++) routes[i]=(float)s->moe_current[i]; b_wza2_trace("route_id",0,routes,E_LAYERS); b_wza2_trace("route_gate",0,s->g3_gate_current,E_LAYERS); }\n'
    source=replace_once(source,anchor,route+anchor)
    anchor='    unsigned step_base = 0;\n'
    source=replace_once(source,anchor,'    if (s->pos == 0) b_wza2_trace("embedding", 0, s->x, E_D);\n'+anchor)
    anchor='            bool ok = true;\n            TICK(s, S_NORM, {\n                t64_quant tq_attn'
    source=replace_once(source,anchor,capture('attn_in')+'            if (s->pos == 0 && step_base + r * layers_per_group + l == 0) b_wza2_trace("attn_gamma",0,m->attn_norm[layer],E_D);\n'+anchor)
    anchor='            if (!ok) return -1;\n            if (!gemv_with_quant(s, be, &W[M_WQ]'
    source=replace_once(source,anchor,'            if (!ok) return -1;\n'+capture('attn_norm','s->n')+'            if (!gemv_with_quant(s, be, &W[M_WQ]')
    anchor='            TICK(s, S_ROPE, { rope(m, s->pos, s->q, E_NH);'
    insert='            if (s->pos == 0 && step_base + r * layers_per_group + l == 0) { b_wza2_trace("q_proj", 0, s->q, E_D); b_wza2_trace("k_proj", 0, s->k, E_NKV * E_HD); b_wza2_trace("v_proj", 0, s->v, E_NKV * E_HD); }\n'
    source=replace_once(source,anchor,insert+anchor)
    anchor='            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);'
    source=replace_once(source,anchor,'            if (s->pos == 0 && step_base + r * layers_per_group + l == 0) b_wza2_trace("attn_out", 0, s->o, E_D);\n'+anchor)
    anchor='            TICK(s, S_NORM, {\n                t64_quant tq_ffn'
    source=replace_once(source,anchor,capture('ffn_in')+anchor)
    anchor='            if (!ok) return -1;\n            if (be->ffn_gate_up)'
    source=replace_once(source,anchor,'            if (!ok) return -1;\n'+capture('ffn_norm','s->n')+'            if (be->ffn_gate_up)')
    anchor='            if (be->shared_retire) be->shared_retire(be->ctx);'
    source=replace_once(source,anchor,capture('shared_out','s->down')+anchor)
    return source

def worker(a):
    import numpy as np
    import torch
    import compare_one as common
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from scripts.g3_trained_assets import oracle_inputs
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    start=time.monotonic()
    for name in ('checkpoint','architecture','export','build'): setattr(a,name,getattr(a,name).resolve(strict=True))
    private=Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private): raise ValueError('private output required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    verify_checkpoint_export_binding(a.checkpoint,a.export,a.build,a.architecture,common.CK,common.EX)
    if exp.sha(a.architecture)!=common.ARCH: raise ValueError('architecture pin')
    prompt=a.build/'oracle/prompts.bin'; raw=prompt.read_bytes()
    if exp.sha(prompt)!=common.PROMPT or len(raw)!=276 or raw[:8]!=b'T64PRM01' or struct.unpack('>III',raw[8:20])!=(1,1,128): raise ValueError('prompt binding')
    ids=list(struct.unpack('>128H',raw[20:])); assert ids[0]==0 and max(ids)<16384
    bank=a.export/'sol11_bank.bin'; manifest=json.loads((a.export/'manifest.json').read_text())
    for name,path in [('sol11_bank.bin',bank),('g3_rows.bin',a.build/'build/obj/fsroot/g3_rows.bin'),('g3_router.bin',a.build/'build/obj/fsroot/g3_router.bin'),('engram_kv_fused.bin',a.build/'engram_kv_fused.bin'),('engram_norms.bin',a.build/'engram_norms.bin'),('z3_head.bin',a.build/'build/obj/z3_head_host.bin')]:
        if exp.sha(path)!=manifest['files'][name]['sha256']: raise ValueError('asset mismatch '+name)
    geometry=json.loads((a.build/'manifest.json').read_text()); recovered=oracle_inputs(a.export,geometry['moe_shared'],geometry['moe_expert'],a.build/'source_prompts.json')
    for key,path in [('x5_full',a.build/'oracle/weights_full.bin'),('moe_experts',a.build/'oracle/moe_experts.bin')]:
        if hashlib.sha256(recovered[key]).hexdigest()!=exp.sha(path): raise ValueError('oracle mismatch '+key)
    del recovered
    src=a.build/'source/benchmarks/n64/e2e_decoder_v1'; original=src/'e2e_core.c'
    core=a.out/'instrumented_core.c'; core.write_text(instrument(original.read_text()))
    exe=a.out/'traced_probe'
    flags=['-O2','-std=c11','-fno-fast-math','-ffp-contract=off','-DE_F_CFG=704','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10','-DX5V6_MOE_EXPERT=640','-DX5V6_MOE_ROUTER_GEMV=0','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256']
    subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'t75_probe.c'),str(core),str(HERE/'trace_capture.c'),'-lm','-o',str(exe)],check=True)
    env=dict(os.environ,T64_G3_ASSETS=str(a.build/'build/obj/fsroot'),B_WZA2_TRACE_DIR=str(a.out))
    cmd=[str(exe),'replay',str(a.build/'oracle/weights_full.bin'),str(prompt),str(a.build/'engram_kv_fused.bin'),str(a.build/'engram_norms.bin'),str(bank),str(a.build/'oracle/moe_experts.bin'),str(a.out/'runtime')]
    print('bindings verified; running traced host C',flush=True)
    trace=subprocess.check_output(cmd,env=env,text=True); (a.out/'host_trace.txt').write_text(trace)
    if trace.splitlines()!=['step=0 input=6 chosen=468 logits_crc=9e56d48b q6_crc=c4913c6f','step=1 input=468 chosen=1416 logits_crc=671f6a47 q6_crc=4e1bd27b']: raise ValueError('instrumented runtime anchor mismatch')
    print('host output anchors verified; running checkpoint',flush=True)
    torch.set_num_threads(a.threads)
    model=exp.read_checkpoint(a.checkpoint,common.CK,json.loads(a.architecture.read_text())); model.s2_no_sync=True
    import torch.nn.functional as F
    import experiments.t64_quality.t64cs_hybrid as hybrid
    captures={'attn_in':[],'attn_norm':[],'ffn_in':[],'ffn_norm':[],'shared_out':[]}; embedding=[]; handles=[]
    original_input=model._input_embedding
    original_route=model._route
    route_ids=[]; route_gates=[]
    def capture_route(self,*args,**kwargs):
        result=original_route(*args,**kwargs)
        route_ids.append(int(result[0][0,0])); route_gates.append(float(result[1][0,0]))
        return result
    model._route=types.MethodType(capture_route,model)
    original_attention=hybrid.attention
    attention_capture={}
    def capture_attention(attn,x,cos,sin,qat,kv,gate):
        if not attention_capture:
            if not qat or kv is not None: raise ValueError('unexpected first attention inputs')
            original_linear=F.linear
            calls=[]
            def capture_linear(*args,**kwargs):
                output=original_linear(*args,**kwargs)
                calls.append(output[0,0].detach().float().cpu().numpy().copy())
                return output
            F.linear=capture_linear
            try: out=original_attention(attn,x,cos,sin,qat,kv,gate)
            finally: F.linear=original_linear
            if len(calls)!=4: raise ValueError('unexpected first attention projection count')
            for name,value in zip(('q_proj','k_proj','v_proj','attn_out'),calls): attention_capture[name]=value
            if not np.array_equal(attention_capture['attn_out'],out[0][0,0].detach().float().cpu().numpy()):
                raise ValueError('attention output capture mismatch')
            return out
        return original_attention(attn,x,cos,sin,qat,kv,gate)
    hybrid.attention=capture_attention
    def input_capture(self,input_ids,qat):
        result=original_input(input_ids,qat); embedding.append(result[0][0,0].detach().float().cpu().numpy().copy()); return result
    model._input_embedding=types.MethodType(input_capture,model)
    def pre(key):
        def hook(module,vals): captures[key].append(vals[0][0,0].detach().float().cpu().numpy().copy())
        return hook
    def post(key):
        def hook(module,vals,out): captures[key].append(out[0,0].detach().float().cpu().numpy().copy())
        return hook
    for block in model.blocks:
        handles += [block.attn_norm.register_forward_pre_hook(pre('attn_in')),block.attn_norm.register_forward_hook(post('attn_norm')),
                    block.ffn_norm.register_forward_pre_hook(pre('ffn_in')),block.ffn_norm.register_forward_hook(post('ffn_norm')),
                    block.shared_ffn.register_forward_hook(post('shared_out'))]
    try:
        with torch.inference_mode(): model(torch.tensor([ids],dtype=torch.long))
    finally:
        for h in handles: h.remove()
        del model._input_embedding
        del model._route
        hybrid.attention=original_attention
    if len(embedding)!=1 or any(len(x)!=20 for x in captures.values()): raise ValueError('unexpected checkpoint execution count')
    c_routes=np.fromfile(a.out/'c.00.route_id.bin',np.float32)
    c_gates=np.fromfile(a.out/'c.00.route_gate.bin',np.float32)
    gamma=np.fromfile(a.out/'c.00.attn_gamma.bin',np.float32)
    qat_gamma=model.blocks[0].attn_norm.weight.detach().float().cpu().numpy().copy()
    if len(route_ids)!=10 or c_routes.shape!=(10,) or c_gates.shape!=(10,) or gamma.shape!=(512,): raise ValueError('initial state capture geometry')
    if not np.array_equal(c_routes,np.array(route_ids,dtype=np.float32)): raise ValueError('initial expert routes differ')
    if not np.array_equal(gamma,qat_gamma): raise ValueError('first attention norm weights differ')
    qat_gamma.tofile(a.out/'qat.00.attn_gamma.bin')
    route_info={'ids':route_ids,'ids_equal':True,'gates_max_abs':float(np.max(np.abs(c_gates.astype(np.float64)-np.array(route_gates,dtype=np.float64)))),'first_attn_gamma_bit_identical':True}
    ordered=[('embedding',0,embedding[0])]
    for i in range(20):
        ordered += [(name,i,captures[name][i]) for name in ('attn_in','attn_norm')]
        if i==0: ordered += [(name,0,attention_capture[name]) for name in ('q_proj','k_proj','v_proj','attn_out')]
        ordered += [(name,i,captures[name][i]) for name in ('ffn_in','ffn_norm','shared_out')]
    metrics=[]
    for name,step,ref in ordered:
        host=np.fromfile(a.out/f'c.{step:02}.{name}.bin',np.float32)
        width=128 if name in ('k_proj','v_proj') else 512
        if host.shape!=(width,) or ref.shape!=(width,) or not np.isfinite(host).all() or not np.isfinite(ref).all(): raise ValueError('bad trace')
        ref.tofile(a.out/f'qat.{step:02}.{name}.bin')
        delta=np.abs(host.astype(np.float64)-ref.astype(np.float64)); bad=np.flatnonzero(delta)
        metrics.append({'step':step,'boundary':name,'unequal':int(len(bad)),'first_unequal_index':int(bad[0]) if len(bad) else None,
                        'max_abs':float(delta.max()),'mean_abs':float(delta.mean()),
                        'max_abs_index':int(delta.argmax()),'host_at_max':float(host[delta.argmax()]),'qat_at_max':float(ref[delta.argmax()])})
    result={'schema':'b-wza2-first-token-trace-v1','position':0,'input_id':ids[0],'prompt_tokens':128,
        'reset':'host e_state_reset; checkpoint full-prompt forward with no left context; initial default route',
        'comparison':'ordinary INT4 q15 QAT vs host C, reset and same prompt; first position',
        'thresholds':{str(t):next(({'step':m['step'],'boundary':m['boundary'],'max_abs':m['max_abs']} for m in metrics if m['max_abs']>t),None) for t in (0,1e-6,1e-5)},
        'initial_routes_and_gamma':route_info,'metrics':metrics,'checkpoint_sha256':common.CK,'architecture_sha256':common.ARCH,'export_manifest_sha256':common.EX,'prompt_sha256':common.PROMPT,
        'bank_sha256':exp.sha(bank),'build_manifest_sha256':exp.sha(a.build/'manifest.json'),
        'driver_sha256':exp.sha(Path(__file__)),'capture_sha256':exp.sha(HERE/'trace_capture.c'),'probe_sha256':exp.sha(HERE/'t75_probe.c'),
        'original_core_sha256':exp.sha(original),'instrumented_core_sha256':exp.sha(core),
        'host_replay_sha256':exp.sha(src/'host_engram_replay.c'),'norm_quant_sha256':exp.sha(src/'../kernels/norm_quant.c'),
        'trainer_model_sha256':exp.sha(ROOT/'experiments/t64_quality/t64cs_hybrid.py'),
        'trainer_rmsnorm_sha256':exp.sha(ROOT/'experiments/t64_quality/model.py'),
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0], 'compiler_flags':flags,
        'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'threads':a.threads,'watchdog_seconds':a.timeout,
        'elapsed_seconds':time.monotonic()-start,'limitations':'observed boundaries only; no equality, causal attribution, or parity claim'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'thresholds':result['thresholds'],'first':metrics[:6]}),flush=True)

def main():
    a=args()
    if a.worker: worker(a); return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try: code=p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL); p.wait(); print('watchdog killed process group; incomplete output',file=sys.stderr); code=124
    raise SystemExit(code)

if __name__=='__main__': main()
