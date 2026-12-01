"""Test J4 wrapper using transformed synthetic paths/dimensions only, CPU only."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
base=Path(r'E:\Tensor64\sco339_eval_20261101')
fixture=base/'UNCLEAN_J4_SYNTHETIC_TRAINER_CPU_V1'
root=base/'UNCLEAN_J4_BOUND_SMOKE_CPU_V1';root.mkdir(exist_ok=False)
wrapper=base/'UNCLEAN_j4_bound_trainer_v1.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(wrapper)=='522e5bd3b5bcd935ccb13e007dfca5abf65eec9404ae86df215f520ef375c7ad'
orig=wrapper.read_text(encoding='utf-8')
manifest=fixture/'cache'/'manifest.json';replay=fixture/'replay'
replacements={r'E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json':str(manifest),r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay':str(replay),
 'f00bbabb8bd2e18406cd3552286b89af5570191392709fcd6432bbd2ad2ab634':sha(manifest),
 '(1996,1997)':'(7,8)',"option('--steps')!='381'":"option('--steps')!='1'", "option('--grad-accum')!='16'":"option('--grad-accum')!='1'", "option('--batch-size')!='32'":"option('--batch-size')!='1'", "option('--seq-len')!='256'":"option('--seq-len')!='8'"}
for old,new in replacements.items():
 if orig.count(old)!=1:raise ValueError('unexpected wrapper anchor '+old)
 orig=orig.replace(old,new,1)
variant=root/'UNCLEAN_SYNTHETIC_WRAPPER.py';variant.write_text(orig,encoding='utf-8')
arch={'d_model':16,'n_heads':2,'n_kv_heads':1,'head_dim':8,'n_physical_layers':1,'loops':1,'shared_ffn_hidden':16,'num_experts':2,'expert_ffn_hidden':8,'top_k':1,'use_moe':False,'use_engram':False}
residuals=['178 train and 4 validation legacy hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT audits incomplete']
def run(name,arm,paired=None,replay_path=replay):
 save=root/name
 args=['--data-dir',str(fixture/'data'),'--save-dir',str(save),'--tokenizer',str(fixture/'data'/'tokenizer'),'--batch-size','1','--seq-len','8','--grad-accum','1','--mix','fineweb=1.0','--device','cpu','--no-persona-eval','--log-every','1','--val-every','100','--ckpt-every','100','--warmup','0','--qat-start-frac','1.0','--seed','7','--arch',json.dumps(arch),'--steps','1','--window-replay',str(replay_path),'--finite-guard','abort','--kd-lambda','0.5' if arm=='KD' else '0']
 if arm=='KD':args+=['--kd-cache',str(manifest),'--kd-semantics','per-position','--kd-lambda-schedule','constant']
 spec={'label':'UNCLEAN','residuals':residuals,'seed':7,'arm':arm,'save_dir':str(save),'trainer_argv':args,'paired_initial_state_sha256':paired}
 sp=root/(name+'.json');sp.write_text(json.dumps(spec),encoding='utf-8')
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['PYTHONDONTWRITEBYTECODE']='1';env['OMP_NUM_THREADS']='2'
 r=subprocess.run([sys.executable,'-u',str(variant),str(sp)],env=env,cwd=base,capture_output=True,text=True,encoding='utf-8',timeout=120)
 (root/(name+'.stdout.log')).write_text(r.stdout,encoding='utf-8');(root/(name+'.stderr.log')).write_text(r.stderr,encoding='utf-8')
 return r,save
ce,cep=run('ce','CE')
if ce.returncode:raise RuntimeError('CE failed: '+ce.stderr[-1500:])
initial=json.loads((cep/'UNCLEAN_INITIAL_STATE.json').read_text())['initial_state_sha256']
kd,kdp=run('kd','KD',initial)
if kd.returncode:raise RuntimeError('KD failed: '+kd.stderr[-1500:])
bad,_=run('bad_initial','KD','0'*64)
if bad.returncode==0 or 'KD initial state differs' not in bad.stderr:raise AssertionError('wrong init accepted')
# Change only the first draw in an isolated copy; do not mutate the original fixture.
corrupt=root/'replay_corrupt';corrupt.mkdir()
x=np.load(replay/'x.npy').copy();x[0,0,0]+=1
np.save(corrupt/'x.npy',x);np.save(corrupt/'y.npy',np.load(replay/'y.npy'))
# Variant recognizes the corrupt test directory while checking the same frozen hashes.
badvariant=root/'UNCLEAN_CORRUPT_WRAPPER.py';badvariant.write_text(orig.replace(str(replay),str(corrupt),1),encoding='utf-8')
saved=variant.read_text(encoding='utf-8');variant.write_text(badvariant.read_text(encoding='utf-8'),encoding='utf-8')
wrong,_=run('bad_replay','CE',replay_path=corrupt)
variant.write_text(saved,encoding='utf-8')
if wrong.returncode==0 or 'J4 replay hash mismatch' not in wrong.stderr:raise AssertionError('changed replay accepted: '+wrong.stderr[-1000:])
receipt={'label':'UNCLEAN','residuals':residuals,'scope':'synthetic CPU with path, dimension and seed substitutions in wrapper','wrapper_sha256':sha(wrapper),'synthetic_variant_sha256':sha(variant),'ce_and_kd_exit':0,'identical_initial_hash':initial,'wrong_initial_rejected':True,'wrong_replay_rejected':True,'limits':'not the unchanged production entrypoint, not GPU admission, resume or full-size training'}
out=base/'UNCLEAN_J4_BOUND_SMOKE_CPU_V1.json';out.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'path':str(out),'sha256':sha(out),'result':receipt}))
