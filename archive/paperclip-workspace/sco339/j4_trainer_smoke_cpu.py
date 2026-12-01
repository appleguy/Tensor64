"""UNCLEAN synthetic one-step CE/KD trainer integration, no GPU or private eval data."""
import contextlib, hashlib, importlib.util, io, json, sys
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

base=Path(r'E:\Tensor64\sco339_eval_20261101')
root=base/'UNCLEAN_J4_SYNTHETIC_TRAINER_CPU_V1'
root.mkdir(exist_ok=False)
trainer_path=base/'UNCLEAN_j4_train_v1.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if sha(trainer_path)!='91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262':raise ValueError('trainer drift')
sys.path.insert(0,r'E:\Tensor64\sco165\source_v2')
spec=importlib.util.spec_from_file_location('j4trainer',trainer_path)
t=importlib.util.module_from_spec(spec);sys.modules[spec.name]=t;spec.loader.exec_module(t)
from experiments.t64_quality.kd_loss_v1 import micro_sha
from experiments.t64_quality.kd_shards_v1 import SCHEMA
torch.set_num_threads(2)
data=root/'data';data.mkdir();tok=data/'tokenizer';tok.mkdir()
Tokenizer(WordLevel({'<|endoftext|>':0,**{f'w{i}':i for i in range(1,64)}},unk_token='w1')).save(str(tok/'tokenizer.json'))
replay=root/'replay';replay.mkdir()
x=np.tile(np.arange(1,9,dtype=np.uint16),(4,1,1)); y=np.roll(x,-1,axis=2)
np.save(replay/'x.npy',x);np.save(replay/'y.npy',y)
# A malformed val.npz proves that the candidate never opens replay validation.
(replay/'val.npz').write_bytes(b'INTENTIONALLY_NOT_A_VALID_NPZ')
cache=root/'cache';cache.mkdir()
rec={'B':1,'S':8,'n_micro':4,'start_step':0,'grad_accum':1}
(cache/'record_meta.json').write_text(json.dumps(rec))
np.save(cache/'sha.npy',np.array([list(micro_sha(row)) for row in x],np.uint8))
def pin(p):return {'path':p.name,'sha256':sha(p)}
teacher={'projection_policy':'fabricated','projection_sha256':'a'*64,'weights_sha256':'b'*64,'tokenizer_sha256':'c'*64,'student_tokenizer_sha256':sha(tok/'tokenizer.json'),'engine':{'runtime':'HOST-fabricated'}}
entries=[]
for lo,hi in ((0,1),(2,4)):
    path=cache/f'chunk-{lo}.npz';micro=np.arange(lo,hi,dtype=np.int32);n=len(micro)
    np.savez(path,micro=micro,b=np.zeros(n,np.int16),s=np.zeros(n,np.int16),ids=np.tile(np.array([[2,3]],np.uint16),(n,1)),vals=np.tile(np.array([[.5,.25]],np.float32),(n,1)),tail=np.full(n,.25,np.float32),mass=np.ones(n,np.float32))
    meta={'schema':'t64-cache-chunk-v1','kind':'chunk','micro_lo':lo,'micro_hi':hi,'chunk_id':path.stem,'rows':n,'top_k':2,'npz_sha256':sha(path),**teacher,'verify':{'rows_checked':n,'top1_mismatch':0,'id_set_mismatch':0,'max_abs_value_diff':0,'max_mass_rel_diff':0,'value_tol':1e-6,'mass_rtol':1e-6}}
    mp=path.with_suffix('.meta.json');mp.write_text(json.dumps(meta));entries.append({'micro_lo':lo,'micro_hi':hi,'payload':pin(path),'meta':pin(mp)})
m={'schema':SCHEMA,'role':'train','label':'UNCLEAN','residuals':['fabricated synthetic data only'],'B':1,'S':8,'K':2,'n_micro':4,'student_vocab':64,'record_meta':rec,'record_meta_pin':pin(cache/'record_meta.json'),'mass_floor':.001,'replay_sha':pin(cache/'sha.npy'),'teacher':teacher,'shards':entries}
manifest=cache/'manifest.json';manifest.write_text(json.dumps(m))
arch={'d_model':16,'n_heads':2,'n_kv_heads':1,'head_dim':8,'n_physical_layers':1,'loops':1,'shared_ffn_hidden':16,'num_experts':2,'expert_ffn_hidden':8,'top_k':1,'use_moe':False,'use_engram':False}
original=t.T64CSHybrid
states=[]
class CapturedModel(original):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        h=hashlib.sha256()
        for name,v in sorted(self.state_dict().items()):h.update(name.encode());h.update(v.detach().contiguous().numpy().tobytes())
        states.append(h.hexdigest())
t.T64CSHybrid=CapturedModel
def train(name,steps,kd):
    args=['trainer','--data-dir',str(data),'--save-dir',str(root/name),'--tokenizer',str(tok),'--batch-size','1','--seq-len','8','--grad-accum','1','--mix','fineweb=1.0','--device','cpu','--no-persona-eval','--log-every','1','--val-every','100','--val-seqs','1','--ckpt-every','100','--warmup','0','--qat-start-frac','1.0','--seed','7','--arch',json.dumps(arch),'--steps',str(steps),'--window-replay',str(replay),'--finite-guard','abort']
    if kd:args+=['--kd-cache',str(manifest),'--kd-lambda','.5','--kd-semantics','per-position','--kd-lambda-schedule','constant']
    old=sys.argv;sys.argv=args
    try:
        with (root/(name+'.log')).open('w',encoding='utf-8') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):t.main()
    finally:sys.argv=old
    return [json.loads(line) for line in (root/name/'progress.jsonl').read_text().splitlines()]
ce=train('ce',1,False);kd=train('kd',1,True)
try:train('uncovered',2,True)
except RuntimeError as e:
    if 'missing or invalid teacher contribution at update 2' not in str(e):raise
else:raise AssertionError('uncovered update accepted')
if len(set(states))!=1 or kd[0]['kd_valid_targets']!=1 or kd[0]['kd_lambda']!=.5:raise AssertionError('seed or dose mismatch')
if 'val_nll_fineweb' in ce[0] or torch.cuda.is_initialized():raise AssertionError('unexpected validation or GPU')
report={'label':'UNCLEAN','scope':'synthetic tiny-model CPU training; not champion-sized','residuals':['178 train and 4 validation legacy hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT audits incomplete'], 'trainer_sha256':sha(trainer_path),'identical_initial_state':len(set(states))==1,'initial_state_sha256':states[0],'ce_step':ce[0]['step'],'kd_step':kd[0]['step'],'kd_valid_targets':kd[0]['kd_valid_targets'],'kd_lambda':kd[0]['kd_lambda'],'uncovered_second_update_refused':True,'invalid_validation_file_unopened':True,'cuda_initialized':False}
out=base/'UNCLEAN_J4_TRAINER_SMOKE_CPU_V1.json';out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'path':str(out),'sha256':sha(out),'report':report}))
