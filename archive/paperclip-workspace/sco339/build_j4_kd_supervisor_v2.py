"""Version the pending KD supervisor with the memory-bounded head."""
import ast,hashlib
from pathlib import Path
p=Path(__file__).parent
src=p/'UNCLEAN_j4_kd_supervisor_v1.py';out=p/'UNCLEAN_j4_kd_supervisor_v2.py'
raw=src.read_bytes()
if hashlib.sha256(raw).hexdigest()!='fb323ddf8619006fa3d15ffc9a1e448f784de8d5388393efe16ce96f039a5edd':raise ValueError('source drift')
text=raw.decode()
for old,new in [('SUPERVISOR_KD1996_V1','SUPERVISOR_KD1996_V2'),('SCO-339-J4-KD1996-GPU1-20261102-V1','SCO-339-J4-KD1996-GPU1-20261102-V2'),("arm['paired_initial_state_sha256']=initial['initial_state_sha256']", "arm['paired_initial_state_sha256']=initial['initial_state_sha256']\n arm['trainer_argv']+=['--kd-head-chunk-size','256']")]:
 if text.count(old)!=1:raise ValueError('anchor drift')
 text=text.replace(old,new,1)
ast.parse(text)
with out.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
print(hashlib.sha256(out.read_bytes()).hexdigest())
