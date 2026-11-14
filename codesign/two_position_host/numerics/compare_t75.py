#!/usr/bin/env python3
"""Two-step CPU T75 probe: QAT body + archived C head versus host C.

The model is hybrid, not ordinary QAT generation or full runtime emulation.
Both sides receive the same prompt and committed history; stop at first
selection mismatch. Parent watchdog kills the complete worker process group.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','architecture','export','build','out'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=range(1,9),default=4)
    p.add_argument('--timeout',type=int,choices=range(1,601),default=240)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    return p.parse_args()

def worker(a):
    import numpy as np
    import torch
    import compare_one as common
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from scripts.g3_trained_assets import oracle_inputs
    started=time.monotonic()
    for name in ('checkpoint','architecture','export','build'):
        setattr(a,name,getattr(a,name).resolve(strict=True))
    private=Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private): raise ValueError('private output required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    verify_checkpoint_export_binding(a.checkpoint,a.export,a.build,a.architecture,common.CK,common.EX)
    if exp.sha(a.architecture)!=common.ARCH: raise ValueError('architecture pin')
    prompt=a.build/'oracle/prompts.bin'; raw=prompt.read_bytes()
    if exp.sha(prompt)!=common.PROMPT or len(raw)!=276 or raw[:8]!=b'T64PRM01' or struct.unpack('>III',raw[8:20])!=(1,1,128): raise ValueError('prompt pin/format')
    ids=list(struct.unpack('>128H',raw[20:])); assert max(ids)<16384
    manifest=json.loads((a.export/'manifest.json').read_text()); bank=a.export/'sol11_bank.bin'
    for name,path in [('sol11_bank.bin',bank),('g3_rows.bin',a.build/'build/obj/fsroot/g3_rows.bin'),('g3_router.bin',a.build/'build/obj/fsroot/g3_router.bin'),('engram_kv_fused.bin',a.build/'engram_kv_fused.bin'),('engram_norms.bin',a.build/'engram_norms.bin'),('z3_head.bin',a.build/'build/obj/z3_head_host.bin')]:
        if exp.sha(path)!=manifest['files'][name]['sha256']: raise ValueError('asset mismatch '+name)
    geometry=json.loads((a.build/'manifest.json').read_text())
    reconstructed=oracle_inputs(a.export,geometry['moe_shared'],geometry['moe_expert'],a.build/'source_prompts.json')
    for key,path in [('x5_full',a.build/'oracle/weights_full.bin'),('moe_experts',a.build/'oracle/moe_experts.bin')]:
        if hashlib.sha256(reconstructed[key]).hexdigest()!=exp.sha(path): raise ValueError('oracle mismatch '+key)
    del reconstructed
    src=a.build/'source/benchmarks/n64/e2e_decoder_v1'
    flags=['-O2','-std=c11','-fno-fast-math','-ffp-contract=off','-DE_F_CFG=704','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10','-DX5V6_MOE_EXPERT=640','-DX5V6_MOE_ROUTER_GEMV=0','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256']
    exe=a.out/'t75_probe'; compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0]
    subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'t75_probe.c'),str(src/'e2e_core.c'),'-lm','-o',str(exe)],check=True)
    env=dict(os.environ,T64_G3_ASSETS=str(a.build/'build/obj/fsroot'))
    base=[str(exe),None,str(a.build/'oracle/weights_full.bin'),str(prompt),str(a.build/'engram_kv_fused.bin'),str(a.build/'engram_norms.bin'),str(bank),str(a.build/'oracle/moe_experts.bin')]
    def run(mode,prefix,*extra):
        cmd=base.copy(); cmd[1]=mode
        return subprocess.run([*cmd,str(prefix),*map(str,extra)],env=env,check=True,capture_output=True,text=True).stdout
    print('bindings verified; running host C',flush=True)
    trace=run('replay',a.out/'runtime'); (a.out/'host_trace.txt').write_text(trace)
    print(trace,flush=True)
    torch.set_num_threads(a.threads)
    model=exp.read_checkpoint(a.checkpoint,common.CK,json.loads(a.architecture.read_text())); model.s2_no_sync=True
    history=[]; rows=[]
    def read(prefix):
        def data(ext,dtype,count):
            x=np.fromfile(str(prefix)+'.'+ext,dtype=dtype)
            if len(x)!=count: raise ValueError('bad probe output '+ext)
            return x
        return {'hidden':data('hidden',np.float32,512),'q6':data('q6',np.int32,16384),'logits':data('logits',np.float32,16384),'seen':data('seen',np.uint8,2048),'winner':int(data('winner',np.uint32,1)[0])}
    for step in range(2):
        runtime=read(a.out/f'runtime.{step}')
        hp=a.out/f'history.{step}'; hp.write_bytes(bytes([len(history)])+b''.join(struct.pack('>H',x) for x in history))
        # An identity control validates both the bridge and history on the actual C state.
        control=a.out/f'control.{step}'; run('head',control,a.out/f'runtime.{step}.hidden',hp)
        control=read(control)
        if any(not np.array_equal(runtime[k],control[k]) for k in ('hidden','q6','logits','seen')) or runtime['winner']!=control['winner']:
            raise ValueError('C head identity control mismatch')
        captured=[]
        hook=model.final_norm.register_forward_pre_hook(lambda module,args: captured.append(args[0][0,-1].detach().float().numpy().copy()))
        try:
            with torch.inference_mode(): logits,_=model(torch.tensor([ids+history],dtype=torch.long))
        finally: hook.remove()
        if len(captured)!=1 or not np.isfinite(captured[0]).all(): raise ValueError('hidden capture')
        hidden=a.out/f'trainer.{step}.hidden_input'; captured[0].tofile(hidden)
        trainer=a.out/f'trainer.{step}'; run('head',trainer,hidden,hp); trainer=read(trainer)
        if not np.array_equal(trainer['seen'],runtime['seen']): raise ValueError('sampler history mismatch')
        qdiff=np.abs(trainer['q6'].astype(np.int64)-runtime['q6'].astype(np.int64))
        ldiff=np.abs(trainer['logits'].astype(np.float64)-runtime['logits'].astype(np.float64))
        hdiff=np.abs(trainer['hidden'].astype(np.float64)-runtime['hidden'].astype(np.float64))
        mismatches=np.flatnonzero(qdiff)
        rows.append({'step':step,'position':127+step,'input_id':(ids+history)[-1],'history':history.copy(),
            'seen_sha256':hashlib.sha256(runtime['seen'].tobytes()).hexdigest(),
            'runtime_t75':runtime['winner'],'hybrid_t75':trainer['winner'],
            'q6_first_mismatch_id':int(mismatches[0]) if len(mismatches) else None,
            'q6_unequal':int(len(mismatches)),'q6_max_abs':int(qdiff.max()),'q6_mean_abs':float(qdiff.mean()),
            'head_logits_max_abs':float(ldiff.max()),'head_logits_mean_abs':float(ldiff.mean()),
            'hidden_max_abs':float(hdiff.max()),'hidden_mean_abs':float(hdiff.mean()),
            'ordinary_qat_argmax':int(logits[0,-1].argmax()),'c_head_identity_control':'exact'})
        print(json.dumps(rows[-1]),flush=True)
        if runtime['winner']!=trainer['winner']: break
        history.append(runtime['winner'])
    result={'schema':'b-wza2-t75-hybrid-v1','scope':'ordinary checkpoint QAT body + archived C final norm/head and T75 versus host C',
        'warning':'hybrid is not ordinary QAT or full runtime equivalence; internal decoder states are not matched',
        'steps':rows,'first_token_mismatch_step':next((r['step'] for r in rows if r['runtime_t75']!=r['hybrid_t75']),None),
        'checkpoint_sha256':common.CK,'architecture_sha256':common.ARCH,'export_manifest_sha256':common.EX,'prompt_sha256':common.PROMPT,
        'bank_sha256':exp.sha(bank),'build_manifest_sha256':exp.sha(a.build/'manifest.json'),
        'c_probe_sha256':exp.sha(HERE/'t75_probe.c'),'driver_sha256':exp.sha(Path(__file__)),'compare_one_sha256':exp.sha(HERE/'compare_one.py'),
        'host_replay_sha256':exp.sha(src/'host_engram_replay.c'),'e2e_core_sha256':exp.sha(src/'e2e_core.c'),
        'sampler_sha256':exp.sha(src/'t75_sampler.c'),'rank_head_sha256':exp.sha(src/'g3_rank_head.h'),
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'compiler':compiler,'compiler_flags':flags,'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,
        'threads':a.threads,'watchdog_seconds':a.timeout,'elapsed_seconds':time.monotonic()-started}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('completed',flush=True)

def main():
    a=parse()
    if a.worker: worker(a); return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try: code=proc.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL); proc.wait(); print('watchdog killed process group; incomplete output',file=sys.stderr); code=124
    raise SystemExit(code)

if __name__=='__main__': main()
