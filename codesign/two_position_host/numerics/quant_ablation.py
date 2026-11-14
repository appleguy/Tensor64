#!/usr/bin/env python3
"""Same-history Q/K/V quantization factorial plus actual host C control."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def stats(a,b):
    import numpy as np
    d=np.abs(a.astype(np.float64)-b.astype(np.float64));i=int(d.argmax())
    return {'max_abs':float(d.flat[i]),'mean_abs':float(d.mean()),'max_flat_index':i}
def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('build','prior','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=120);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.timeout<=300:p.error('timeout 1..300')
    return a

def worker(a):
    import numpy as np
    import quant_ablation_reference as ar
    import later_reference as lr
    start=time.monotonic();a.prior=a.prior.resolve(strict=True);a.build=a.build.resolve(strict=True)
    private=Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.prior.is_relative_to(private) or not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private):raise ValueError('private paths required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    subprocess.run([sys.executable,str(HERE/'verify_later_attention.py'),str(a.prior)],check=True)
    prior=json.loads((HERE/'later_attention_result.json').read_text());src=a.build/'source/benchmarks/n64/e2e_decoder_v1'
    for name in ('e2e_core.c','e2e_core.h','../kernels/t64_kernels.h','../kernels/kv_store.c','../kernels/gemv_i4.c','../kernels/norm_quant.c','../kernels/rope.c','../kernels/attn_gqa.c','../kernels/utils.c'):
        p=src/name
        if prior['source_hashes'].get(str(p))!=sha(p):raise ValueError('source pin '+str(p))
    flags=prior['flags'];exe=a.out/'probe'
    subprocess.run(['cc',*flags,'-I'+str(src),str(HERE/'quant_ablation_probe.c'),'-lm','-o',str(exe)],check=True)
    inputs=[a.prior/('qat.'+n) for n in ('q','k','v')];subprocess.run([str(exe),*map(str,inputs),str(a.out)],check=True)
    def read(p,dtype,shape):
        x=np.fromfile(p,dtype)
        if x.size!=np.prod(shape) or not np.isfinite(x).all():raise ValueError('bad data '+str(p))
        return x.reshape(shape)
    q=read(inputs[0],np.float32,(8,64));k=read(inputs[1],np.float32,(2,8,64));v=read(inputs[2],np.float32,(2,8,64));qat=read(a.prior/'qat.out',np.float32,(8,64))
    r=ar.factorial(q,k,v);cr=lr.reconstruct(q,r['kcodes'],r['kscale'],r['vcodes'],r['vscale'])
    if not np.array_equal(r['qcodes'],cr['qcodes']) or not np.array_equal(r['qscale'],cr['qscale']):raise ValueError('factorial query quantizer mismatch')
    check={'kc':r['kcodes'],'ks':r['kscale'],'vc':r['vcodes'],'vs':r['vscale'],**{n:cr[n] for n in ('qcodes','qscale','kdots','wcodes','wscale','vdots','a')}}
    for n,x in check.items():
        c=read(a.out/('c.'+n),x.dtype,x.shape)
        if not np.array_equal(c,x):
            i=tuple(np.argwhere(c!=x)[0]);raise ValueError(f'host/reference {n} at {i}: {c[i]} vs {x[i]}')
        x.tofile(a.out/('reference.'+n))
    for group in ('variants','effects','probs'):
        for mask,x in r[group].items():x.tofile(a.out/f'{group}.{mask}')
    names=['none','q','k','qk','v','qv','kv','qkv']
    metrics={names[m]:stats(r['variants'][m],r['variants'][0]) for m in range(8)}
    effects={names[m]:stats(r['effects'][m],np.zeros((8,64))) for m in range(1,8)}
    result={'schema':'b-wza2-quant-ablation-v1','position':7,'layer':0,'recurrent_pass':0,'input_source':'same captured QAT post-RoPE Q and K, pre-KV-int8 V, eight prompt positions',
        'prior_receipt_sha256':sha(a.prior/'result.json'),'input_sha256':{p.name:sha(p) for p in [*inputs,a.prior/'qat.out']},
        'checkpoint_sha256':prior['checkpoint_sha256'],'architecture_sha256':prior['architecture_sha256'],'export_manifest_sha256':prior['export_manifest_sha256'],'prompt_sha256':prior['prompt_sha256'],'bank_sha256':prior['bank_sha256'],
        'component_exact_elements':{n:int(x.size) for n,x in check.items()},'variants_vs_none':metrics,'factorial_effects':effects,
        'actual_c_vs_full_quantized_float64':stats(check['a'],r['variants'][7]),'actual_c_vs_float64_unquantized':stats(check['a'],r['variants'][0]),'qat_sdpa_vs_float64_unquantized':stats(qat,r['variants'][0]),
        'artifacts_sha256':{p.name:sha(p) for p in sorted(a.out.iterdir()) if p.is_file() and (p.name.startswith(('c.','reference.','variants.','effects.','probs.')))},
        'source_sha256':{str(p):sha(p) for p in [Path(__file__),HERE/'quant_ablation_probe.c',HERE/'quant_ablation_reference.py',HERE/'later_reference.py',HERE/'verify_later_attention.py',HERE/'later_attention_result.json',src/'e2e_core.c',src/'e2e_core.h',src/'../kernels/kv_store.c',src/'../kernels/t64_kernels.h']},
        'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'flags':flags,'python':sys.version,'numpy':np.__version__,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'elapsed_seconds':time.monotonic()-start,'watchdog_seconds':a.timeout,
        'limitations':'one captured QAT history; subset outputs are float64 counterfactuals with C quantize/dequantize, not C bypass modes; full C includes integer dots, deterministic softmax and attention weight quantization'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'variants':metrics,'effects':effects,'actual_c_vs_quantized_float64':result['actual_c_vs_full_quantized_float64'],'qat_vs_float64':result['qat_sdpa_vs_float64_unquantized']},indent=2),flush=True)

def main():
    a=parse()
    if a.worker:return worker(a)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try:code=p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL);p.wait();print('watchdog killed process group; incomplete',file=sys.stderr);code=124
    raise SystemExit(code)
if __name__=='__main__':main()
