"""Version KD supervision for the documented CE lease recovery; no launch."""
from pathlib import Path
import hashlib
p=Path(__file__).parent
s=p/'UNCLEAN_j4_kd_supervisor_v2.py'
if hashlib.sha256(s.read_bytes()).hexdigest()!='fb05baeeddb4f51f595fcad8069e365131daef8dbae9c17ac7ada6eeea851073':raise ValueError('v2 source drift')
text=s.read_text(encoding='utf-8')
text=text.replace('SUPERVISOR_KD1996_V2','SUPERVISOR_KD1996_V3').replace('SCO-339-J4-KD1996-GPU1-20261102-V2','SCO-339-J4-KD1996-GPU1-20261102-V3')
old=""" if ce_exit.get('exit_code')!=0 or not ce_exit.get('final_exists') or ce_exit.get('error_type') or ce_exit.get('release_error') or not ce_exit.get('lease_release_sha256'):
  raise RuntimeError('paired CE not successfully completed and released')
"""
new=""" if sha(ce_root/'UNCLEAN_EXIT.json')!='173c603e7aaae529e0716235f2f90b2485f9818296fc878d62cb90a19bd2d207' or ce_exit.get('exit_code')!=0 or not ce_exit.get('final_exists') or ce_exit.get('error_type') or ce_exit.get('release_error')!='RuntimeError':
  raise RuntimeError('paired CE completion receipt mismatch')
 recovery=ce_root/'UNCLEAN_RELEASE_RECOVERY_V1.json'
 if sha(recovery)!='e300872f95bd4b35c3de21232f7256dc5e4673160490bd11ac3b31daabcdef79':raise RuntimeError('release recovery receipt mismatch')
 recovered=json.loads(recovery.read_text(encoding='utf-8'))
 if recovered.get('holder')!='SCO-339-J4-CE1996-GPU1-20261102-V1' or recovered.get('original_exit_sha256')!='173c603e7aaae529e0716235f2f90b2485f9818296fc878d62cb90a19bd2d207' or not recovered.get('lease_readback_sha256'):raise RuntimeError('release recovery evidence invalid')
"""
if text.count(old)!=1:raise ValueError('v2 gate changed')
text=text.replace(old,new)
out=p/'UNCLEAN_j4_kd_supervisor_v3.py'
compile(text,str(out),'exec')
with out.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
print(hashlib.sha256(out.read_bytes()).hexdigest())
