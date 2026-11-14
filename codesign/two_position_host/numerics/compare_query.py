#!/usr/bin/env python3
"""Compare one captured-vector C query GEMV with an independent INT4/Q15 oracle."""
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

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','architecture','export','build','trace','out'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=120)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.timeout<=300: p.error('timeout must be 1..300 seconds')
    return a

def worker(a):
    import numpy as np
    import torch
    import compare_one as common
    import query_reference as reference
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from scripts.g3_trained_assets import oracle_inputs
    started=time.monotonic()
    for name in ('checkpoint','architecture','export','build','trace'): setattr(a,name,getattr(a,name).resolve(strict=True))
    private=Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private) or not a.trace.is_relative_to(private): raise ValueError('private paths required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    verify_checkpoint_export_binding(a.checkpoint,a.export,a.build,a.architecture,common.CK,common.EX)
    if exp.sha(a.architecture)!=common.ARCH: raise ValueError('architecture pin')
    trace_result=a.trace/'result.json'
    if trace_result.read_bytes()!=(HERE/'first_trace_result.json').read_bytes(): raise ValueError('trace receipt mismatch')
    subprocess.run([sys.executable,str(HERE/'verify_first.py'),str(a.trace)],check=True)
    export_manifest=json.loads((a.export/'manifest.json').read_text())
    for name in ['g3_rows.bin','x5_resident.bin']+[f'x5v6_core_{i}.bin' for i in range(5)]:
        if exp.sha(a.export/name)!=export_manifest['files'][name]['sha256']: raise ValueError('export asset mismatch '+name)
    geometry=json.loads((a.build/'manifest.json').read_text())
    reconstructed=oracle_inputs(a.export,geometry['moe_shared'],geometry['moe_expert'],a.build/'source_prompts.json')
    weights_path=a.build/'oracle/weights_full.bin'
    if hashlib.sha256(reconstructed['x5_full']).hexdigest()!=exp.sha(weights_path): raise ValueError('weights/export mismatch')
    del reconstructed
    blob=weights_path.read_bytes()
    if blob[:8]!=b'T64E2E01': raise ValueError('weight header')
    def section(index):
        offset,size=struct.unpack_from('>II',blob,16+8*index)
        if offset%16 or offset+size>len(blob): raise ValueError('invalid section')
        return blob[offset:offset+size]
    codes,scales=section(0),section(1)
    weights,qs=reference.decode_query(codes,scales)
    src=a.build/'source/benchmarks/n64/e2e_decoder_v1'; exe=a.out/'query_probe'
    flags=['-O2','-std=c11','-fno-fast-math','-ffp-contract=off','-DE_F_CFG=704','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10','-DX5V6_MOE_EXPERT=640','-DX5V6_MOE_ROUTER_GEMV=0','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256']
    subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'query_kernel_probe.c'),str(src/'e2e_core.c'),'-lm','-o',str(exe)],check=True)
    norm_input=a.trace/'c.00.attn_in.bin'; normalized=a.trace/'c.00.attn_norm.bin'; prefix=a.out/'c'
    subprocess.run([str(exe),str(weights_path),str(norm_input),str(normalized),str(prefix)],check=True)
    def read(name,dtype,n):
        v=np.fromfile(a.out/('c.'+name),dtype)
        if v.shape!=(n,) or (np.issubdtype(v.dtype,np.floating) and not np.isfinite(v).all()): raise ValueError('invalid C output '+name)
        return v
    cact=read('act',np.int16,512); csums=read('sums',np.int32,8); cscale=read('scale',np.float32,1)[0]
    cq6=read('q6',np.int32,512); cout=read('out',np.float32,512); crms=read('rms',np.float32,512); gamma=read('gamma',np.float32,512)
    x=np.fromfile(normalized,np.float32); inp=np.fromfile(norm_input,np.float32)
    if x.shape!=(512,) or inp.shape!=(512,): raise ValueError('trace geometry')
    act,sums,scale=reference.quantize(x); q6,out=reference.project(weights,qs,act,scale)
    for name,value in [('reference.act',act),('reference.sums',sums),('reference.scale',np.array([scale],np.float32)),('reference.q6',q6),('reference.out',out)]: value.tofile(a.out/name)
    saved_cq=np.fromfile(a.trace/'c.00.q_proj.bin',np.float32)
    saved_crms=np.fromfile(normalized,np.float32)
    saved_gamma=np.fromfile(a.trace/'c.00.attn_gamma.bin',np.float32)
    if not np.array_equal(cout,saved_cq) or not np.array_equal(crms,saved_crms) or not np.array_equal(gamma,saved_gamma): raise ValueError('component/trace control failed')
    torch.set_num_threads(4)
    tx=torch.from_numpy(inp.copy()).reshape(1,1,-1); tg=torch.from_numpy(gamma.copy())
    with torch.inference_mode(): trms=(tx*torch.rsqrt(tx.pow(2).mean(-1,keepdim=True)+1e-6)*tg)[0,0].numpy().copy()
    trms.tofile(a.out/'torch.rms')
    prior_qat=np.fromfile(a.trace/'qat.00.attn_norm.bin',np.float32)
    if not np.array_equal(trms,prior_qat): raise ValueError('PyTorch RMS control/trace mismatch')
    def stats(left,right):
        if left.shape!=right.shape: raise ValueError('metric shape')
        d=np.abs(left.astype(np.float64)-right.astype(np.float64)); unequal=np.flatnonzero(d)
        return {'unequal':int(len(unequal)),'first_unequal':int(unequal[0]) if len(unequal) else None,'max_abs':float(d.max()),'mean_abs':float(d.mean())}
    comparison={'activation_codes':stats(cact,act),'activation_group_sums':stats(csums,sums),
                'activation_scale':stats(np.array([cscale]),np.array([scale])),'q6':stats(cq6,q6),'output':stats(cout,out),
                'rms_c_vs_torch_same_input_gamma':stats(crms,trms)}
    result={'schema':'b-wza2-query-identical-input-v1','comparison':comparison,'position':0,'token_id':0,
        'trace_receipt_sha256':exp.sha(trace_result),'normalized_input_sha256':exp.sha(normalized),'norm_input_sha256':exp.sha(norm_input),
        'gamma_sha256':exp.sha(a.out/'c.gamma'),'weights_full_sha256':exp.sha(weights_path),
        'query_codes_sha256':hashlib.sha256(codes).hexdigest(),'query_scales_sha256':hashlib.sha256(scales).hexdigest(),
        'checkpoint_sha256':common.CK,'export_manifest_sha256':common.EX,'architecture_sha256':common.ARCH,
        'build_manifest_sha256':exp.sha(a.build/'manifest.json'),'prompt_sha256':common.PROMPT,
        'driver_sha256':exp.sha(Path(__file__)),'reference_sha256':exp.sha(HERE/'query_reference.py'),'probe_sha256':exp.sha(HERE/'query_kernel_probe.c'),
        'e2e_core_sha256':exp.sha(src/'e2e_core.c'),'gemv_i4_sha256':exp.sha(src/'../kernels/gemv_i4.c'),
        'norm_quant_sha256':exp.sha(src/'../kernels/norm_quant.c'),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'compiler_flags':flags,
        'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'threads':4,'watchdog_seconds':a.timeout,
        'elapsed_seconds':time.monotonic()-started,'limitations':'one saved first-token vector and one query matrix; host CPU; no full model parity'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(comparison),flush=True)

def main():
    a=parse()
    if a.worker: worker(a); return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try: code=p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL); p.wait(); print('watchdog killed process group; output incomplete',file=sys.stderr); code=124
    raise SystemExit(code)

if __name__=='__main__': main()
