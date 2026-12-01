"""Generate separate matched-KD supervisor from pinned CE supervisor."""
import ast,hashlib
from pathlib import Path
base=Path(__file__).parent
src=base/'UNCLEAN_j4_ce_supervisor_v1.py';out=base/'UNCLEAN_j4_kd_supervisor_v1.py'
raw=src.read_bytes()
if hashlib.sha256(raw).hexdigest()!='dafff8b6a85fdae8062a6e15c66a321bea378bb1252ddddf36b5cfe6a0348500':raise ValueError('CE supervisor drift')
text=raw.decode()
def once(old,new):
 global text
 if text.count(old)!=1:raise ValueError('missing or repeated anchor: '+old)
 text=text.replace(old,new,1)
once('one fresh J4 CE arm','one fresh matched J4 KD arm')
once('SUPERVISOR_CE1996_V1','SUPERVISOR_KD1996_V1')
once('SCO-339-J4-CE1996-GPU1-20261102-V1','SCO-339-J4-KD1996-GPU1-20261102-V1')
once("plan=json.loads(SPECS.read_text(encoding='utf-8'));arm=plan['arms'][0]","plan=json.loads(SPECS.read_text(encoding='utf-8'));arm=plan['arms'][1]")
once("if (arm['arm'],arm['seed'])!=('CE',1996):raise ValueError('unexpected arm')",'''if (arm['arm'],arm['seed'])!=('KD',1996):raise ValueError('unexpected arm')
 ce_root=Path(r'E:\\Tensor64\\sco339_j4_20261102\\SUPERVISOR_CE1996_V1')
 ce_exit=json.loads((ce_root/'UNCLEAN_EXIT.json').read_text(encoding='utf-8'))
 if ce_exit.get('exit_code')!=0 or not ce_exit.get('final_exists') or ce_exit.get('error_type') or ce_exit.get('release_error') or not ce_exit.get('lease_release_sha256'):
  raise RuntimeError('paired CE not successfully completed and released')
 ce_save=Path(r'E:\\Tensor64\\sco339_j4_20261102\\1996_CE')
 if not (ce_save/'final.pt').is_file():raise FileNotFoundError('paired CE final checkpoint missing')
 initial=json.loads((ce_save/'UNCLEAN_INITIAL_STATE.json').read_text(encoding='utf-8'))
 if initial.get('seed')!=1996 or initial.get('arm')!='CE' or initial.get('trainer_sha256')!='91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262':raise ValueError('paired CE initial receipt mismatch')
 arm['paired_initial_state_sha256']=initial['initial_state_sha256']''')
once('SCO339 J4 CE seed1996 UNCLEAN','SCO339 J4 KD seed1996 UNCLEAN')
once('SCO339 J4 CE supervisor PID ','SCO339 J4 KD supervisor PID ')
once('SCO339 J4 CE worker exited','SCO339 J4 KD worker exited')
ast.parse(text)
with out.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
print(hashlib.sha256(out.read_bytes()).hexdigest())
