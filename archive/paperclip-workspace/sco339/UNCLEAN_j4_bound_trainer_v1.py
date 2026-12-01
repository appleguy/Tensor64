"""J4 entrypoint: pin candidate trainer, initialized weights and replay draw hashes."""
import hashlib, importlib.util, json, os, sys
from pathlib import Path
import numpy as np
import torch

TRAINER=Path(r'E:\Tensor64\sco339_eval_20261101\UNCLEAN_j4_train_v1.py')
SOURCE=Path(r'E:\Tensor64\sco165\source_v2')
MANIFEST=Path(r'E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json')
TRAINER_SHA='91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262'
MANIFEST_SHA='f00bbabb8bd2e18406cd3552286b89af5570191392709fcd6432bbd2ad2ab634'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
if len(sys.argv)!=2:raise SystemExit('expected single spec JSON path')
spec_path=Path(sys.argv[1]);spec=json.loads(spec_path.read_text(encoding='utf-8'))
if sha(TRAINER)!=TRAINER_SHA or sha(MANIFEST)!=MANIFEST_SHA:raise ValueError('J4 pin mismatch')
if spec.get('label')!='UNCLEAN' or spec.get('seed') not in (1996,1997) or spec.get('arm') not in ('CE','KD'):
    raise ValueError('invalid J4 spec')
args=spec['trainer_argv']
if not isinstance(args,list) or any(not isinstance(x,str) for x in args):raise TypeError('invalid argv')
def option(name):
    if args.count(name)!=1:raise ValueError('missing or repeated '+name)
    return args[args.index(name)+1]
if option('--seed')!=str(spec['seed']) or option('--steps')!='381' or option('--grad-accum')!='16' or option('--batch-size')!='32' or option('--seq-len')!='256':raise ValueError('J4 dimensions differ')
if option('--window-replay')!=r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay' or option('--mix')!='fineweb=1.0':raise ValueError('replay or mix differs')
if '--no-persona-eval' not in args or option('--finite-guard')!='abort' or option('--log-every')!='1':raise ValueError('required protection missing')
if spec['arm']=='KD':
    if option('--kd-cache')!=str(MANIFEST) or option('--kd-lambda')!='0.5' or option('--kd-semantics')!='per-position' or option('--kd-lambda-schedule')!='constant':raise ValueError('KD contract differs')
elif '--kd-cache' in args or option('--kd-lambda')!='0':raise ValueError('CE contract differs')
save=Path(option('--save-dir'))
if str(save)!=spec['save_dir']:raise ValueError('save path mismatch')
if save.exists() and any(save.iterdir()):raise FileExistsError('fresh arm output is not empty')
save.mkdir(parents=True,exist_ok=True)
m=json.loads(MANIFEST.read_text(encoding='utf-8'));checks=MANIFEST.parent/m['replay_sha']['path']
if sha(checks)!=m['replay_sha']['sha256']:raise ValueError('replay hash index drift')
draws=np.load(checks,mmap_mode='r',allow_pickle=False)
sys.path.insert(0,str(SOURCE))
from experiments.t64_quality.kd_loss_v1 import micro_sha
module_spec=importlib.util.spec_from_file_location('sco339_j4_candidate',TRAINER)
t=importlib.util.module_from_spec(module_spec);sys.modules[module_spec.name]=t;module_spec.loader.exec_module(t)
orig_model=t.T64CSHybrid
class BoundModel(orig_model):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        h=hashlib.sha256()
        for name,v in sorted(self.state_dict().items()):
            h.update(name.encode());h.update(v.detach().contiguous().cpu().numpy().tobytes())
        if spec['arm']=='KD' and h.hexdigest()!=spec.get('paired_initial_state_sha256'):
            raise ValueError('KD initial state differs from paired CE')
        receipt={'label':'UNCLEAN','residuals':spec['residuals'],'seed':spec['seed'],'arm':spec['arm'],'initial_state_sha256':h.hexdigest(),'trainer_sha256':TRAINER_SHA,'manifest_sha256':MANIFEST_SHA,'spec_sha256':sha(spec_path)}
        with (save/'UNCLEAN_INITIAL_STATE.json').open('x',encoding='utf-8') as f:
            json.dump(receipt,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
orig_batch=t.ReplaySampler.batch
def bound_batch(self,*a,**kw):
    index=self.idx;batch=orig_batch(self,*a,**kw)
    if index>=6096 or micro_sha(batch[0].detach().cpu().numpy())!=bytes(draws[index]):
        raise ValueError(f'J4 replay hash mismatch at draw {index}')
    return batch
t.T64CSHybrid=BoundModel;t.ReplaySampler.batch=bound_batch
sys.argv=[str(TRAINER),*args]
t.main()
