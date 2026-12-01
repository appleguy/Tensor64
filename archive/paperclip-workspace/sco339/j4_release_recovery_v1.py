"""UNCLEAN: release only this completed CE holder after strict desktop-only checks."""
import csv,datetime as dt,hashlib,json,os,subprocess,sys
from pathlib import Path

base=Path(r'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_CE1996_V1')
gate_dir=Path(r'F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit')
gate_path=gate_dir/'gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py'
receipt=base/'UNCLEAN_RELEASE_RECOVERY_V1.json'
holder='SCO-339-J4-CE1996-GPU1-20261102-V1'
uuid='GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if receipt.exists():raise FileExistsError('recovery receipt exists')
if sha(gate_path)!='616c3ac7a3a5db1a3952e965343cb664045275bdc68522dd41fe158411a7faec':raise ValueError('gate drift')
ex=base/'UNCLEAN_EXIT.json'
if sha(ex)!='173c603e7aaae529e0716235f2f90b2485f9818296fc878d62cb90a19bd2d207':raise ValueError('exit receipt drift')
e=json.loads(ex.read_text(encoding='utf-8'))
if e.get('holder')!=holder or e.get('gpu_uuid')!=uuid or e.get('exit_code')!=0 or not e.get('final_exists') or e.get('release_error')!='RuntimeError':raise ValueError('not the completed holder')
sys.path.insert(0,str(gate_dir));import gpu_sequence_supervisor_v11_gpu1_cofit_sco301 as gate
spec={'root':str(base),'gpu_index':1,'gpu_uuid':uuid,'holder':holder,'purpose':'completed SCO339 CE release recovery','deadline_utc':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(minutes=2)).isoformat()}
seq=gate.Seq(spec)
allowed={'dwm.exe','shellhost.exe','windowsterminal.exe','crossdeviceresume.exe','startmenuexperiencehost.exe','searchhost.exe','explorer.exe','shellexperiencehost.exe','phoneexperiencehost.exe','microsoft.cmdpal.ui.exe','textinputhost.exe','powertoys.peek.ui.exe','systemsettings.exe','taskmgr.exe','pickerhost.exe'}
rows=list(csv.reader(gate.smi('-i','1','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader').splitlines()))
users=[r for r in rows if len(r)>=3 and r[0].strip()==uuid]
if any(Path(r[2].strip()).name.lower() not in allowed for r in users):raise RuntimeError('unrecognized GPU user; retain lease')
if seq.compute_users():raise RuntimeError('Python GPU user exists')
info=[x.strip() for x in gate.smi('-i','1','--query-gpu=uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits').split(',')]
if info[0]!=uuid or int(info[1])>5 or int(info[2])>512:raise RuntimeError('GPU identity or occupancy')
for pid in (144332,148512):
 out=subprocess.check_output(['tasklist','/FI',f'PID eq {pid}','/FO','CSV','/NH'],text=True,encoding='utf-8',errors='replace')
 if str(pid) in out:raise RuntimeError('original trainer or supervisor PID exists')
before=gate.LEASE.read_bytes(); backup=base/'UNCLEAN_LEASE_BEFORE_RECOVERY_V1.tsv'
with backup.open('xb') as f:f.write(before);f.flush();os.fsync(f.fileno())
data={'label':'UNCLEAN','original_exit_sha256':sha(ex),'holder':holder,'gpu_uuid':uuid,'gpu':info,'observed_desktop_users':users,'lease_before_sha256':hashlib.sha256(before).hexdigest(),'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'rationale':'Original child absent, GPU idle; supervisor release loop counted only exact allowlisted desktop executables. Atomic compare-and-swap on exact own holder.'}
release=seq.lease_update(holder,'free','SCO339 CE completed; desktop-only recovery')
data['lease_readback_sha256']=hashlib.sha256(release.encode()).hexdigest()
with receipt.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
print(json.dumps({'receipt':str(receipt),'sha256':sha(receipt),'gpu':info,'desktop_count':len(users),'lease_readback_sha256':data['lease_readback_sha256']}))
