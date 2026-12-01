"""Prepare, but do not launch, an isolated one-update J4 wrapper candidate."""
import hashlib
from pathlib import Path
p=Path(__file__).parent
original=p/'UNCLEAN_j4_bound_trainer_v1.py'
target=p/'UNCLEAN_j4_gpu2_smoke_bound_candidate_v1.py'
raw=original.read_bytes()
if hashlib.sha256(raw).hexdigest()!='522e5bd3b5bcd935ccb13e007dfca5abf65eec9404ae86df215f520ef375c7ad':raise ValueError('bound wrapper source mismatch')
old="option('--steps')!='381'"
new="option('--steps')!='1'"
source=raw.decode('utf-8')
if source.count(old)!=1:raise ValueError('unexpected wrapper source')
source=source.replace(old,new)
compile(source,str(target),'exec')
with target.open('x',encoding='utf-8',newline='\n') as f:f.write(source)
print(hashlib.sha256(target.read_bytes()).hexdigest())
