"""UNCLEAN: release only this completed KD holder after strict desktop-only checks."""
import csv,datetime as dt,hashlib,json,os,subprocess,sys
from pathlib import Path

base=Path(r'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1996_V3')
gate_dir=Path(r'F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit')
gate_path=gate_dir/'gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py'
receipt=base/'UNCLEAN_RELEASE_RECOVERY_V1.json'
holder='SCO-339-J4-KD1996-GPU1-20261102-V3'
uuid='GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if receipt.exists():raise FileExistsError('recovery receipt exists')
if sha(gate_path)!='616c3ac7a3a5db1a3952e965343cb664045275bdc68522dd41fe158411a7faec':raise ValueError('gate drift')
ex=base/'UNCLEAN_EXIT.json'
if sha(ex)!='555869fd8165be62e7344e2723609c31f004fbbe662a40f1baf7c1519da8f2a3':raise ValueError('exit receipt drift')
e=json.loads(ex.read_text(encoding='utf-8'))
if e.get('holder')!=holder or e.get('gpu_uuid')!=uuid or e.get('exit_code')!=0 or not e.get('final_exists') or e.get('release_error')!='RuntimeError':raise ValueError('not the completed holder')
sys.path.insert(0,str(gate_dir));import gpu_sequence_supervisor_v11_gpu1_cofit_sco301 as gate
spec={'root':str(base),'gpu_index':1,'gpu_uuid':uuid,'holder':holder,'purpose':'completed SCO339 KD release recovery','deadline_utc':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(minutes=2)).isoformat()}
seq=gate.Seq(spec)
allowed={'dwm.exe','shellhost.exe','windowsterminal.exe','crossdeviceresume.exe','startmenuexperiencehost.exe','searchhost.exe','explorer.exe','shellexperiencehost.exe','phoneexperiencehost.exe','microsoft.cmdpal.ui.exe','textinputhost.exe','powertoys.peek.ui.exe','systemsettings.exe','taskmgr.exe','pickerhost.exe'}
rows=list(csv.reader(gate.smi('-i','1','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader').splitlines()))
users=[r for r in rows if len(r)>=3 and r[0].strip()==uuid]
guard_path=Path(r'N:\Paperclip\workspaces\tensor64\sco339\j4_release_guard_v1.py')
if sha(guard_path)!='e9a2bc6673462c28fb812a8a1b726ccdccaf7449c5859a835582affb1efdfd55':raise ValueError('guard drift')
sys.path.insert(0,str(guard_path.parent));from j4_release_guard_v1 import blockers
if blockers(rows,uuid,{147448,142792}):raise RuntimeError('unrecognized GPU user; retain lease')
if seq.compute_users():raise RuntimeError('Python GPU user exists')
info=[x.strip() for x in gate.smi('-i','1','--query-gpu=uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits').split(',')]
if info[0]!=uuid or int(info[1])>5 or int(info[2])>512:raise RuntimeError('GPU identity or occupancy')
for pid in (147448,142792):
 out=subprocess.check_output(['tasklist','/FI',f'PID eq {pid}','/FO','CSV','/NH'],text=True,encoding='utf-8',errors='replace')
 if str(pid) in out:raise RuntimeError('original trainer or supervisor PID exists')
checkpoint=Path(r'E:\Tensor64\sco339_j4_20261102\1996_KD\final.pt')
h=hashlib.sha256()
with checkpoint.open('rb') as f:
 for block in iter(lambda:f.read(8<<20),b''):h.update(block)
checkpoint_sha=h.hexdigest()
progress=checkpoint.parent/'progress.jsonl'
last=json.loads(progress.read_text(encoding='utf-8').splitlines()[-1])
if last.get('step')!=381 or last.get('tokens_seen')!=49938432 or last.get('nonfinite_total')!=0:raise ValueError('incomplete final progress')
# Repeat occupancy and process checks immediately before the exact-holder CAS.
rows=list(csv.reader(gate.smi('-i','1','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader').splitlines()))
if blockers(rows,uuid,{147448,142792}) or seq.compute_users():raise RuntimeError('GPU user changed during hashing')
info=[x.strip() for x in gate.smi('-i','1','--query-gpu=uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits').split(',')]
if info[0]!=uuid or int(info[1])>5 or int(info[2])>512:raise RuntimeError('GPU occupancy changed during hashing')
for pid in (147448,142792):
 out=subprocess.check_output(['tasklist','/FI',f'PID eq {pid}','/FO','CSV','/NH'],text=True,encoding='utf-8',errors='replace')
 if str(pid) in out:raise RuntimeError('original PID exists')
users=[r for r in rows if len(r)>=3 and r[0].strip()==uuid]
before=gate.LEASE.read_bytes(); backup=base/'UNCLEAN_LEASE_BEFORE_RECOVERY_V1.tsv'
with backup.open('xb') as f:f.write(before);f.flush();os.fsync(f.fileno())
data={'label':'UNCLEAN','original_exit_sha256':sha(ex),'checkpoint_sha256':checkpoint_sha,'checkpoint_bytes':checkpoint.stat().st_size,'holder':holder,'gpu_uuid':uuid,'gpu':info,'observed_desktop_users':users,'lease_before_sha256':hashlib.sha256(before).hexdigest(),'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'rationale':'Original child absent, GPU idle; supervisor release loop counted only exact allowlisted desktop executables. Atomic compare-and-swap on exact own holder.'}
release=seq.lease_update(holder,'free','SCO339 KD completed; desktop-only recovery')
data['lease_readback_sha256']=hashlib.sha256(release.encode()).hexdigest()
with receipt.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
print(json.dumps({'receipt':str(receipt),'sha256':sha(receipt),'gpu':info,'desktop_count':len(users),'lease_readback_sha256':data['lease_readback_sha256']}))
