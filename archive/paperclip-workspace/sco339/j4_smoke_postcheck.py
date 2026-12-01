"""Inspect the already-produced synthetic CPU checkpoints and uncovered-step progress."""
import hashlib,json
from pathlib import Path
import torch
base=Path(r'E:\Tensor64\sco339_eval_20261101')
root=base/'UNCLEAN_J4_SYNTHETIC_TRAINER_CPU_V1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=torch.load(root/'ce'/'final.pt',map_location='cpu',weights_only=True)['model_state_dict']
b=torch.load(root/'kd'/'final.pt',map_location='cpu',weights_only=True)['model_state_dict']
changed=[name for name in a if not torch.equal(a[name],b[name])]
lines=[json.loads(line) for line in (root/'uncovered'/'progress.jsonl').read_text().splitlines()]
if not changed or [x['step'] for x in lines]!=[1] or (root/'uncovered'/'final.pt').exists():raise AssertionError('unexpected checkpoint or step')
result={'label':'UNCLEAN','residuals':['178 train and 4 validation legacy hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT audits incomplete'],'scope':'synthetic CPU integration only','ce_checkpoint_sha256':sha(root/'ce'/'final.pt'),'kd_checkpoint_sha256':sha(root/'kd'/'final.pt'),'different_parameter_tensors':len(changed),'uncovered_logged_steps':[x['step'] for x in lines],'uncovered_final_checkpoint_exists':False,'cuda_initialized':torch.cuda.is_initialized()}
if result['cuda_initialized']:raise AssertionError('CUDA initialized')
out=base/'UNCLEAN_J4_SMOKE_POSTCHECK_V1.json';out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'path':str(out),'sha256':sha(out),'result':result}))
