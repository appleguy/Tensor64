"""Draft bounded J4 selection evaluation supervisor; never runs on import."""
import csv, datetime as dt, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT=Path(r'E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1')
BASE=Path(r'E:\Tensor64\sco339_eval_20261101')
SOURCE=BASE/'source'
GATE=Path(r'F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit')
GATE_FILE=GATE/'gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py'
GUARD=Path(r'N:\Paperclip\workspaces\tensor64\sco339\j4_release_guard_v1.py')
MANIFEST=Path(r'N:\Paperclip\workspaces\tensor64\sco339\j4_eval_argv_candidate_0324.json')
UUID='GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9'
HOLDER='SCO-339-J4-EVAL-GPU1-20261102-V1'
PINS={str(GATE_FILE):'616c3ac7a3a5db1a3952e965343cb664045275bdc68522dd41fe158411a7faec',str(GUARD):'e9a2bc6673462c28fb812a8a1b726ccdccaf7449c5859a835582affb1efdfd55',str(MANIFEST):'7e00f6cfdd13f1da644333cfc836b5e6e41a25af22ff135b46d743c7dc6c2650',str(BASE/'student_bpb_v1.py'):'b36a1ee0e50748b73def3606d885b12cf0ffab2d8913712d885c49b196881f7f',str(BASE/'student_generate_v1.py'):'163e62d9aa090dbc26c86597a1e81bd157288db83ddd27d3a01e2d5cfa01c5c5',str(BASE/'UNCLEAN_prompt_rubric_v1.json'):'807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412',r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json':'b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98',r'E:\Tensor64\sco266\eval_stagea_20261030T0500Z\data\selection_manifest.json':'fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881',r'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe':'3638cd6a1236660910fe5e278994d309c073fb4bb49ee061f48bd4ccaaa0a191',r'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1997_V1\UNCLEAN_EXIT.json':'5a668619591b0a21161e1b7def3604976412f090979d92d032794da656eccd46'}
for name,h in {'t64cs_hybrid.py':'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1','qat_bits_v1.py':'12cb47290cc2e02a5156c57df7bebf3b9404013199b57e2afa92cdd4c7ee49ef','model.py':'0dbd63994c330de2912b5b2b55318ebc2fe899c7b53071d6753307153aec8cd0','moe_lookahead.py':'8d2e0dfb47524121bb67c68bbdd2bc0bbb7e4c26c4623b2dd6ee6d3c88126ab0','engram_v2.py':'74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced'}.items():PINS[str(SOURCE/'experiments'/'t64_quality'/name)]=h
RES=['178 train and 4 validation legacy hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn audits incomplete']
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def save(name,obj):
 p=ROOT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8');os.replace(t,p)
def validate_manifest(plan):
 names=[f'{seed}_{arm}_{kind}' for seed in ('1996','1997') for arm in ('CE','KD') for kind in ('BPB','GEN')]
 if plan.get('gpu_uuid')!=UUID or [x['name'] for x in plan.get('jobs',[])]!=names:raise ValueError('unexpected job schedule')
 for job in plan['jobs']:
  a=job['argv']; name=job['name']; seed,arm,kind=name.split('_'); get=lambda flag:a[a.index(flag)+1]
  if get('--arm')!=arm or get('--device')!='cuda' or get('--checkpoint-sha')!=plan['checkpoints'][seed+'_'+arm]:raise ValueError('job binding')
  if Path(get('--out')).parent!=ROOT or Path(get('--out')).exists():raise ValueError('output location or duplicate')
  if sha(get('--checkpoint'))!=get('--checkpoint-sha'):raise ValueError('checkpoint hash')
  if kind=='BPB' and (get('--manifest')!=r'E:\Tensor64\sco266\eval_stagea_20261030T0500Z\data\selection_manifest.json' or get('--panel-root')!=r'E:\Tensor64\sco266\eval_stagea_20261030T0500Z\data\selection'):raise ValueError('panel path')
 return names
def validate_output(job,report):
 seed,arm,kind=job['name'].split('_');a=job['argv'];get=lambda f:a[a.index(f)+1]
 if report.get('label')!='UNCLEAN' or report.get('arm')!=arm or report.get('checkpoint_sha256')!=get('--checkpoint-sha') or report.get('tokenizer_sha256')!=get('--tokenizer-sha'):raise ValueError('receipt binding')
 if kind=='BPB':
  if report.get('panel_manifest_sha256')!='fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881' or len(report.get('documents',[]))!=499 or report.get('bytes')!=2588362:raise ValueError('panel receipt')
 else:
  if report.get('prompt_rubric_sha256')!=get('--prompts-sha') or len(report.get('results',[]))!=40 or report.get('max_new_tokens')!=128 or report.get('temperature')!=0.7:raise ValueError('generation receipt')
def main():
 if ROOT.exists():raise FileExistsError('evaluation root exists')
 for path,h in PINS.items():
  if sha(path)!=h:raise ValueError('pinned input drift: '+path)
 plan=json.loads(MANIFEST.read_text(encoding='utf-8'));validate_manifest(plan)
 prior=json.loads(Path(r'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1997_V1\UNCLEAN_EXIT.json').read_text(encoding='utf-8'))
 if prior.get('exit_code')!=0 or not prior.get('final_exists') or prior.get('release_error') or not prior.get('lease_release_sha256'):raise ValueError('last training arm not released')
 sys.path.insert(0,str(GATE));import gpu_sequence_supervisor_v11_gpu1_cofit_sco301 as gate
 sys.path.insert(0,str(GUARD.parent));from j4_release_guard_v1 import blockers
 deadline=gate.now()+dt.timedelta(hours=3,minutes=55)
 spec={'root':str(ROOT),'gpu_index':1,'gpu_uuid':UUID,'holder':HOLDER,'purpose':'SCO339 J4 UNCLEAN selection and generation','deadline_utc':deadline.isoformat(),'event_record_exclusions':gate.EVENT_RECORD_EXCLUSIONS,'event_record_exclusion_authority_comment':gate.EVENT_EXCLUSION_AUTHORITY}
 ROOT.mkdir(parents=True);seq=gate.Seq(spec);acquired=False;proc=None;last_pids=set()
 result={'label':'UNCLEAN','residuals':RES,'holder':HOLDER,'gpu_uuid':UUID,'manifest_sha256':PINS[str(MANIFEST)],'supervisor_sha256':sha(__file__),'started_utc':gate.now().isoformat(),'deadline_utc':deadline.isoformat(),'jobs':[]}
 try:
  ram=int(subprocess.check_output(['pwsh','-NoProfile','-NonInteractive','-Command','(Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreePhysicalMemory'],text=True,timeout=30).strip())
  if ram<48*1024*1024:raise RuntimeError('RAM reserve below 48 GiB')
  adm=seq.admission();adm['free_physical_ram_kib']=ram;save('ADMISSION.json',adm);result['admission_sha256']=sha(ROOT/'ADMISSION.json')
  lease=seq.lease_update('free',HOLDER,'SCO339 J4 eval supervisor PID '+str(os.getpid()));acquired=True;result['lease_acquired_sha256']=hashlib.sha256(lease.encode()).hexdigest();seq.admission_recheck_gpu();save('LAUNCH.json',result)
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONPATH=str(SOURCE),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1')
  for job in plan['jobs']:
   if Path(r'E:\Tensor64\runs\PAUSE_ALL').exists() or gate.now()>=deadline or shutil.disk_usage(ROOT).free<40*(1<<30):raise RuntimeError('pause, deadline or disk floor')
   rows=list(csv.reader(gate.smi('-i','1','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader').splitlines()))
   if blockers(rows,UUID,last_pids) or seq.compute_users():raise RuntimeError('unknown GPU user before worker')
   rec={'name':job['name'],'started_utc':gate.now().isoformat()};result['jobs'].append(rec);save('STATUS.json',result)
   with (ROOT/(job['name']+'.stdout.log')).open('x') as out,(ROOT/(job['name']+'.stderr.log')).open('x') as err:
    proc=subprocess.Popen(job['argv'],stdout=out,stderr=err,cwd=BASE,env=env);rec['pid']=proc.pid;last_pids.add(proc.pid);save('STATUS.json',result)
    checks=0
    while proc.poll() is None:
     checks+=1
     if checks%6==1:
      free=int(subprocess.check_output(['pwsh','-NoProfile','-NonInteractive','-Command','(Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreePhysicalMemory'],text=True,timeout=30).strip())
      if free<40*1024*1024:raise RuntimeError('RAM reserve below 40 GiB')
      gpu=gate.smi('-i','1','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits').strip().split(',')
      if len(gpu)!=2 or gpu[0].strip()!=UUID or int(gpu[1].strip())>23750:raise RuntimeError('GPU identity or memory limit')
     if Path(r'E:\Tensor64\runs\PAUSE_ALL').exists() or gate.now()>=deadline or shutil.disk_usage(ROOT).free<40*(1<<30):
      subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False);proc.wait(timeout=30);raise RuntimeError('worker stopped at safety boundary')
     time.sleep(5)
    rec['exit_code']=proc.returncode
    if proc.returncode!=0:raise RuntimeError('worker failed')
   path=Path(job['argv'][job['argv'].index('--out')+1]);report=json.loads(path.read_text(encoding='utf-8'));validate_output(job,report);rec['output_sha256']=sha(path);rec['finished_utc']=gate.now().isoformat();save('STATUS.json',result);proc=None
 except Exception as exc:
  if proc is not None and proc.poll() is None:
   subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
   try:proc.wait(timeout=30)
   except subprocess.TimeoutExpired:pass
  result['error_type']=type(exc).__name__;result['error_message']=str(exc)
 finally:
  if acquired:
   try:
    if proc is not None and proc.poll() is None:raise RuntimeError('child alive')
    for _ in range(20):
     rows=list(csv.reader(gate.smi('-i','1','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader').splitlines()))
     if not blockers(rows,UUID,last_pids) and not seq.compute_users():break
     time.sleep(3)
    else:raise RuntimeError('GPU compute remains')
    lease=seq.lease_update(HOLDER,'free','SCO339 J4 eval workers exited');result['lease_release_sha256']=hashlib.sha256(lease.encode()).hexdigest()
   except Exception as exc:result['release_error']=type(exc).__name__
  result['finished_utc']=gate.now().isoformat();save('EXIT.json',result)
 if result.get('error_type') or result.get('release_error') or len(result['jobs'])!=8:raise SystemExit(1)
if __name__=='__main__':main()
