#!/usr/bin/env python3
"""Bounded CPU check of the isolated KV-only QAT context on the checkpoint."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint','architecture','export','build','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=180);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.timeout<=300:p.error('timeout 1..300')
    return a

def worker(a):
    import numpy as np
    import torch
    import compare_one as common
    from unittest import mock
    import kv_only_qat as hook
    from scripts.g3_cpu_equivalence import verify_checkpoint_export_binding
    from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
    start=time.monotonic()
    for name in ('checkpoint','architecture','export','build'):setattr(a,name,getattr(a,name).resolve(strict=True))
    private=Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private):raise ValueError('private output required')
    a.out.mkdir(mode=0o700,exist_ok=False)
    verify_checkpoint_export_binding(a.checkpoint,a.export,a.build,a.architecture,common.CK,common.EX)
    if exp.sha(a.architecture)!=common.ARCH:raise ValueError('architecture pin')
    prior=json.loads((HERE/'later_attention_result.json').read_text());model_source=ROOT/'experiments/t64_quality/t64cs_hybrid.py'
    if exp.sha(model_source)!=prior['source_hashes'][str(model_source)]:raise ValueError('model source pin')
    if exp.sha(a.build/'oracle/prompts.bin')!=common.PROMPT:raise ValueError('prompt pin')
    ids=prior['prompt_prefix_ids'];torch.set_num_threads(4)
    model=exp.read_checkpoint(a.checkpoint,common.CK,json.loads(a.architecture.read_text()));model.s2_no_sync=True
    def versions():return {n:(tuple(p.shape),p._version) for n,p in model.state_dict(keep_vars=True).items()}
    state_before=versions();tokens=torch.tensor([ids],dtype=torch.long)
    def run():
        with torch.inference_mode():return model(tokens)[0].detach().float().numpy().copy()
    print('checkpoint bound; running original, identity and KV-only CPU paths',flush=True)
    baseline=run()
    mode=hook.resume_mode(None,enabled=True)  # Evaluation, not a training resume.
    with mock.patch.object(hook,'kv_ste',side_effect=lambda x:x):
        with hook.kv_only_qat(model,mode=mode):identity=run()
    with hook.kv_only_qat(model,mode=mode):enabled=run()
    if not np.array_equal(baseline,identity):raise ValueError('identity control mismatch')
    after=run()
    if not np.array_equal(baseline,after):raise ValueError('default restored mismatch')
    if versions()!=state_before:raise ValueError('parameter/buffer version changed')
    if exp.sha(a.checkpoint)!=common.CK:raise ValueError('checkpoint changed')
    if not np.isfinite(enabled).all():raise ValueError('nonfinite enabled output')
    for name,x in [('baseline',baseline),('identity',identity),('enabled',enabled),('after',after)]:x.tofile(a.out/(name+'.bin'))
    d=np.abs(baseline.astype(np.float64)-enabled.astype(np.float64));idx=int(d.argmax())
    sources=[Path(__file__),HERE/'test_kv_only_qat.py',HERE/'test_existing_kv_qat.py',HERE/'kv_only_qat.py',ROOT/'codesign/numerics_v1/shared_qat.py',model_source]
    result={'schema':'b-wza2-kv-only-checkpoint-v1','prompt_prefix_ids':ids,'shape':list(baseline.shape),'identity_byte_equal':True,'default_after_byte_equal':True,'mode':mode.name,'state_keys_shapes_versions_unchanged':True,
        'enabled_vs_default':{'unequal':int(np.count_nonzero(d)),'max_abs':float(d.flat[idx]),'mean_abs':float(d.mean()),'max_flat_index':idx},
        'checkpoint_sha256':common.CK,'architecture_sha256':common.ARCH,'export_manifest_sha256':common.EX,'prompt_sha256':common.PROMPT,'bank_sha256':prior['bank_sha256'],
        'prior_receipt_sha256':exp.sha(HERE/'later_attention_result.json'),'sources_sha256':{str(p):exp.sha(p) for p in sources},
        'outputs_sha256':{name:exp.sha(a.out/(name+'.bin')) for name in ('baseline','identity','enabled','after')},
        'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'threads':4,'watchdog_seconds':a.timeout,'elapsed_seconds':time.monotonic()-start,
        'limitations':'8-token QAT checkpoint eval; KV-only eager CPU hook; ordinary attention projections and FFN remain in their original paths; no optimizer/resume, quality, GPU or full-prompt tests'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['enabled_vs_default']),flush=True)

def main():
    a=parse()
    if a.worker:return worker(a)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4',PYTHONPATH=str(ROOT)+os.pathsep+str(HERE),PYTHONDONTWRITEBYTECODE='1')
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
    try:code=p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL);p.wait();print('watchdog killed process group; incomplete',file=sys.stderr);code=124
    raise SystemExit(code)
if __name__=='__main__':main()
