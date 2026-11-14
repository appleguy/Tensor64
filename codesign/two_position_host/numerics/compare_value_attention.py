#!/usr/bin/env python3
"""Pinned first-token host decoder component probe and independent reference."""
import argparse, hashlib, json, os, signal, struct, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','architecture','export','build','trace','out'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=120); p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.timeout<=300: p.error('timeout must be 1..300 seconds')
    return a

def worker(a):
    import numpy as np
    import torch
    import compare_one as common
    import query_reference as qr
    import value_attention_reference as ar
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from scripts.g3_trained_assets import oracle_inputs
    start=time.monotonic()
    for name in ('checkpoint','architecture','export','build','trace'): setattr(a,name,getattr(a,name).resolve(strict=True))
    private=Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private) or not a.trace.is_relative_to(private): raise ValueError('private paths required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    verify_checkpoint_export_binding(a.checkpoint,a.export,a.build,a.architecture,common.CK,common.EX)
    if exp.sha(a.architecture)!=common.ARCH: raise ValueError('architecture pin')
    receipt=a.trace/'result.json'
    if receipt.read_bytes()!=(HERE/'first_trace_result.json').read_bytes(): raise ValueError('trace receipt mismatch')
    subprocess.run([sys.executable,str(HERE/'verify_first.py'),str(a.trace)],check=True)
    manifest=json.loads((a.export/'manifest.json').read_text())
    for name in ['g3_rows.bin','x5_resident.bin']+[f'x5v6_core_{i}.bin' for i in range(5)]:
        if exp.sha(a.export/name)!=manifest['files'][name]['sha256']: raise ValueError('export asset mismatch '+name)
    geom=json.loads((a.build/'manifest.json').read_text())
    reconstructed=oracle_inputs(a.export,geom['moe_shared'],geom['moe_expert'],a.build/'source_prompts.json')
    wp=a.build/'oracle/weights_full.bin'
    if hashlib.sha256(reconstructed['x5_full']).hexdigest()!=exp.sha(wp): raise ValueError('weights/export mismatch')
    del reconstructed
    blob=wp.read_bytes()
    if blob[:8]!=b'T64E2E01': raise ValueError('weight header')
    def section(i):
        off,n=struct.unpack_from('>II',blob,16+8*i)
        if off%16 or off+n>len(blob): raise ValueError('section')
        return blob[off:off+n]
    vc,vs,oc,oscale=(section(i) for i in (4,5,6,7))
    vw,vsc=qr.decode_query(vc,vs,128,512); ow,osc=qr.decode_query(oc,oscale,512,512)
    src=a.build/'source/benchmarks/n64/e2e_decoder_v1'; exe=a.out/'probe'
    flags=['-O2','-std=c11','-fno-fast-math','-ffp-contract=off','-DE_F_CFG=704','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10','-DX5V6_MOE_EXPERT=640','-DX5V6_MOE_ROUTER_GEMV=0','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256']
    subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'value_attention_probe.c'),'-lm','-o',str(exe)],check=True)
    inputs=[a.trace/('c.00.'+s+'.bin') for s in ('attn_norm','q_proj','k_proj')]
    subprocess.run([str(exe),str(wp),*(str(p) for p in inputs),str(a.out/'c')],check=True)
    def read(name,dtype,n):
        v=np.fromfile(a.out/('c.'+name),dtype)
        if v.shape!=(n,) or (np.issubdtype(v.dtype,np.floating) and not np.isfinite(v).all()): raise ValueError('invalid output '+name)
        return v
    def stats(x,y):
        if x.shape!=y.shape: raise ValueError('shape')
        d=np.abs(x.astype(np.float64)-y.astype(np.float64)); ix=np.flatnonzero(d)
        return {'unequal':int(len(ix)),'first_unequal':int(ix[0]) if len(ix) else None,'max_abs':float(d.max()),'mean_abs':float(d.mean())}
    x=np.fromfile(inputs[0],np.float32); act,sums,scale=qr.quantize(x); q6,v=qr.project(vw,vsc,act,scale)
    rv,rs,rwc,rws,rdots,ra=ar.singleton(v)
    oa,osums,os=qr.quantize(ra); oq,ov=qr.project(ow,osc,oa,os)
    raw=np.repeat(v.reshape(2,64),4,axis=0).ravel(); aa,_,ass=qr.quantize(raw); aq,alt=qr.project(ow,osc,aa,ass)
    refs={'v_act':act,'v_sums':sums,'v_scale':np.array([scale]),'v_q6':q6,'v':v,'vc':rv,'vs':rs,'wc':rwc,'ws':rws,'vdots':rdots,'a':ra,'o_act':oa,'o_sums':osums,'o_scale':np.array([os]),'o_q6':oq,'out':ov,'raw':raw,'alternate_q6':aq,'alternate':alt}
    comparisons={}
    for name,ref in refs.items():
        actual=read(name,ref.dtype,len(ref)); comparisons[name]=stats(actual,ref)
        ref.tofile(a.out/('reference.'+name))
        if comparisons[name]['unequal']: raise ValueError('reference mismatch: '+name+' '+str(comparisons[name]))
    tracev=np.fromfile(a.trace/'c.00.v_proj.bin',np.float32); traceo=np.fromfile(a.trace/'c.00.attn_out.bin',np.float32)
    if not np.array_equal(v,tracev) or not np.array_equal(ov,traceo): raise ValueError('component does not reproduce trace')
    qatv=np.fromfile(a.trace/'qat.00.v_proj.bin',np.float32); qato=np.fromfile(a.trace/'qat.00.attn_out.bin',np.float32)
    # Float controls use the very same decoded exported weights; torch is CPU-only.
    torch.set_num_threads(4)
    def float_project(w,sc,vec):
        wf=w.astype(np.float32)*np.repeat(np.repeat(sc.astype(np.float32)/np.float32(32768),8,axis=0),64,axis=1)
        with torch.inference_mode(): return torch.nn.functional.linear(torch.from_numpy(vec.copy()),torch.from_numpy(wf)).numpy().copy()
    vf=float_project(vw,vsc,x); of=float_project(ow,osc,ra); rawof=float_project(ow,osc,raw)
    for name,val in [('v_float',vf),('o_float',of),('raw_o_float',rawof)]: val.tofile(a.out/('reference.'+name))
    dequant=np.repeat((rv.reshape(2,64).astype(np.float32)*rs[:,None]),4,axis=0).ravel()
    metrics={'kv_dequant_vs_repeated_c_value':stats(dequant,raw),'attention_vs_kv_dequant':stats(ra,dequant),
      'v_c_vs_qat_trace':stats(v,qatv),'v_integer_vs_float_same_input':stats(v,vf),
      'attention_vs_repeated_c_value':stats(ra,raw),'o_quantized_kv_vs_unquantized_same_integer_projection':stats(ov,alt),
      'o_integer_vs_float_same_quantized_attention':stats(ov,of),'o_integer_vs_float_same_unquantized_attention':stats(alt,rawof),
      'o_c_vs_qat_trace':stats(ov,qato),'o_unquantized_c_value_vs_qat_trace':stats(alt,qato),'o_float_unquantized_c_value_vs_qat_trace':stats(rawof,qato)}
    digest=lambda b:hashlib.sha256(b).hexdigest()
    result={'schema':'b-wza2-value-attention-singleton-v1','position':0,'token_id':0,'reference_comparison':comparisons,'metrics':metrics,
      'trace_inputs_sha256':{p.name:exp.sha(p) for p in inputs+[a.trace/'c.00.v_proj.bin',a.trace/'c.00.attn_out.bin',a.trace/'qat.00.v_proj.bin',a.trace/'qat.00.attn_out.bin']},
      'trace_receipt_sha256':exp.sha(receipt),'weights_full_sha256':exp.sha(wp),'sections_sha256':{n:digest(b) for n,b in [('v_codes',vc),('v_scales',vs),('o_codes',oc),('o_scales',oscale)]},
      'checkpoint_sha256':common.CK,'export_manifest_sha256':common.EX,'architecture_sha256':common.ARCH,'prompt_sha256':common.PROMPT,'build_manifest_sha256':exp.sha(a.build/'manifest.json'),
      'source_sha256':{str(p.relative_to(HERE) if p.is_relative_to(HERE) else p.relative_to(src)):exp.sha(p) for p in [Path(__file__),HERE/'value_attention_probe.c',HERE/'value_attention_reference.py',HERE/'query_reference.py',src/'e2e_core.c',src/'e2e_core.h',src/'../kernels/gemv_i4.c',src/'../kernels/norm_quant.c',src/'../kernels/kv_store.c',src/'../kernels/utils.c',src/'../kernels/rope.c']},
      'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0], 'flags':flags,'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'threads':4,'watchdog_seconds':a.timeout,'elapsed_seconds':time.monotonic()-start,
      'limitations':'first position only; singleton attention assumes finite scores; saved trace intermediates were not individually hashed at original capture; float controls are counterfactuals, not full QAT parity'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(metrics,indent=2),flush=True)

def main():
    a=parse()
    if a.worker: return worker(a)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try: code=p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL);p.wait();print('watchdog killed process group; output incomplete',file=sys.stderr);code=124
    raise SystemExit(code)
if __name__=='__main__': main()
