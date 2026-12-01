"""Freeze four draft J4 arm argument lists; KD initial-state pin bound after paired CE starts."""
import hashlib,json
from pathlib import Path
base=Path(__file__).parent
out=base/'UNCLEAN_J4_ARM_SPECS_V1.json'
if out.exists():raise FileExistsError(out)
data=r'E:\Tensor64\sco165\inputs_v3_UNCLEAN'
root=r'E:\Tensor64\sco339_j4_20261102'
source=r'E:\Tensor64\sco165\source_v2'
manifest=r'E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json'
residuals=['178 train and 4 validation legacy hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT audits incomplete']
arms=[]
for seed in (1996,1997):
 for arm in ('CE','KD'):
  save=root+'\\'+str(seed)+'_'+arm
  args=['--data-dir',data,'--save-dir',save,'--tokenizer',data+r'\tokenizer.json','--steps','381','--batch-size','32','--seq-len','256','--grad-accum','16','--lr','0.002','--lr-schedule','wsd','--wsd-cooldown-frac','0.1','--min-lr-frac','0.1','--warmup','100','--weight-decay','0.1','--optimizer','adamw','--engram-lr-mult','5.0','--aux-coef','0.01','--qat-start-frac','0.20','--qat-bits','4','--compile','off','--moe-dispatch','static','--finite-guard','abort','--no-persona-eval','--mix','fineweb=1.0','--window-replay',data+r'\replay','--arch-file',source+r'\experiments\teacher_transfer_v1\lightning16k_moe_engram_rank128_arch_draft_v1.json','--seed',str(seed),'--log-every','1','--ckpt-every-minutes','15','--latest-generations','2','--pause-file',r'E:\Tensor64\runs\PAUSE_ALL','--step-timing','--kd-lambda','0.5' if arm=='KD' else '0']
  if arm=='KD':args+=['--kd-lambda-schedule','constant','--kd-semantics','per-position','--kd-cache',manifest]
  arms.append({'label':'UNCLEAN','residuals':residuals,'seed':seed,'arm':arm,'save_dir':save,'trainer_argv':args,'paired_initial_state_sha256':None if arm=='KD' else 'not_applicable'})
body={'label':'UNCLEAN','residuals':residuals,'status':'draft; not admission or launch','candidate_trainer_sha256':'91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262','paired_order':'1996 CE then KD; 1997 CE then KD, same GPU1','kd_binding':'before KD launch replace null with paired CE initial-state SHA; fail if mismatch','resume':'fresh starts only; supervisor must not auto-repeat or silently resume','arms':arms}
out.write_text(json.dumps(body,indent=2)+'\n',encoding='utf-8')
print(hashlib.sha256(out.read_bytes()).hexdigest())
