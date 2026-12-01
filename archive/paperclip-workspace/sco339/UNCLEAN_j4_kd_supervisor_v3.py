"""DRAFT: one fresh matched J4 KD arm on GPU1; not a launch receipt."""
import csv,datetime as dt,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(r'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1996_V3')
BASE=Path(r'E:\Tensor64\sco339_eval_20261101')
GATE=Path(r'F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit')
UUID='GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9'
HOLDER='SCO-339-J4-KD1996-GPU1-20261102-V3'
PY=Path(r'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe')
BOUND=BASE/'UNCLEAN_j4_bound_trainer_v1.py'
SPECS=BASE/'UNCLEAN_J4_ARM_SPECS_V1.json'
SOURCE_PINS=BASE/'UNCLEAN_J4_SOURCE_PINS_V1.json'
SPEC_SHA='14d15d5d24a4744699a8bdf41a3eaf682f718c1cc3d6d0a9fd3a015b9625d3cd'
WRAPPER_SHA='522e5bd3b5bcd935ccb13e007dfca5abf65eec9404ae86df215f520ef375c7ad'
GATE_SHA='616c3ac7a3a5db1a3952e965343cb664045275bdc68522dd41fe158411a7faec'
PINS_SHA='e44cd2de7ba8909fb1116faaa7330c2fe890a8b44b25784a0c3cc70a079c96a0'
RES=['178 train and 4 validation legacy hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT audits incomplete']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,obj):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)
def main():
 if ROOT.exists():raise FileExistsError('supervisor root exists; inspect previous attempt')
 if sha(SPECS)!=SPEC_SHA or sha(BOUND)!=WRAPPER_SHA or sha(SOURCE_PINS)!=PINS_SHA or sha(GATE/'gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py')!=GATE_SHA:raise ValueError('supervisor input drift')
 if sha(PY)!='3638cd6a1236660910fe5e278994d309c073fb4bb49ee061f48bd4ccaaa0a191':raise ValueError('Python drift')
 source=Path(r'E:\Tensor64\sco165\source_v2')
 expected=json.loads(SOURCE_PINS.read_text(encoding='utf-8'))
 for rel,entry in expected['pinned_files'].items():
  if sha(source/rel)!=entry['expected']:raise ValueError('source pin drift: '+rel)
 for rel,h in expected['python_inventory'].items():
  if sha(source/rel)!=h:raise ValueError('source inventory drift: '+rel)
 for p,h in {Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\x.npy'):'ce4d5c81b6aa329936eb5940c9717186bb44621ee449fd502ce117c3b1ff7dc0',Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\y.npy'):'27272cfac658637a055632d521292a15ba12acaaafe3d5d55a964c68feb9e5a6',Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\left.npy'):'d2d99d6b47a3d254cf05bb130d49dcfcca081764724c2158fba8be29cdc87173',Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json'):'b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98'}.items():
  if sha(p)!=h:raise ValueError('input drift')
 plan=json.loads(SPECS.read_text(encoding='utf-8'));arm=plan['arms'][1]
 if (arm['arm'],arm['seed'])!=('KD',1996):raise ValueError('unexpected arm')
 ce_root=Path(r'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_CE1996_V1')
 ce_exit=json.loads((ce_root/'UNCLEAN_EXIT.json').read_text(encoding='utf-8'))
 if sha(ce_root/'UNCLEAN_EXIT.json')!='173c603e7aaae529e0716235f2f90b2485f9818296fc878d62cb90a19bd2d207' or ce_exit.get('exit_code')!=0 or not ce_exit.get('final_exists') or ce_exit.get('error_type') or ce_exit.get('release_error')!='RuntimeError':
  raise RuntimeError('paired CE completion receipt mismatch')
 recovery=ce_root/'UNCLEAN_RELEASE_RECOVERY_V1.json'
 if sha(recovery)!='e300872f95bd4b35c3de21232f7256dc5e4673160490bd11ac3b31daabcdef79':raise RuntimeError('release recovery receipt mismatch')
 recovered=json.loads(recovery.read_text(encoding='utf-8'))
 if recovered.get('holder')!='SCO-339-J4-CE1996-GPU1-20261102-V1' or recovered.get('original_exit_sha256')!='173c603e7aaae529e0716235f2f90b2485f9818296fc878d62cb90a19bd2d207' or not recovered.get('lease_readback_sha256'):raise RuntimeError('release recovery evidence invalid')
 ce_save=Path(r'E:\Tensor64\sco339_j4_20261102\1996_CE')
 if not (ce_save/'final.pt').is_file():raise FileNotFoundError('paired CE final checkpoint missing')
 initial=json.loads((ce_save/'UNCLEAN_INITIAL_STATE.json').read_text(encoding='utf-8'))
 if initial.get('seed')!=1996 or initial.get('arm')!='CE' or initial.get('trainer_sha256')!='91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262':raise ValueError('paired CE initial receipt mismatch')
 arm['paired_initial_state_sha256']=initial['initial_state_sha256']
 arm['trainer_argv']+=['--kd-head-chunk-size','256']
 if Path(arm['save_dir']).exists():raise FileExistsError('arm output exists; inspect before retry')
 ROOT.mkdir(parents=True);stop=ROOT/'STOP_AT_STEP';args=arm['trainer_argv'];i=args.index('--pause-file');args[i+1]=str(stop)
 specfile=ROOT/'UNCLEAN_ARM_SPEC.json';write(specfile,arm)
 sys.path.insert(0,str(GATE));import gpu_sequence_supervisor_v11_gpu1_cofit_sco301 as gate
 deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=3,minutes=55)
 gate_spec={'root':str(ROOT),'gpu_index':1,'gpu_uuid':UUID,'holder':HOLDER,'purpose':'SCO339 J4 KD seed1996 UNCLEAN','deadline_utc':deadline.isoformat(),'event_record_exclusions':gate.EVENT_RECORD_EXCLUSIONS,'event_record_exclusion_authority_comment':gate.EVENT_EXCLUSION_AUTHORITY}
 seq=gate.Seq(gate_spec);acquired=False;proc=None
 result={'label':'UNCLEAN','residuals':RES,'holder':HOLDER,'gpu_uuid':UUID,'spec_sha256':sha(specfile),'wrapper_sha256':WRAPPER_SHA,'supervisor_sha256':sha(Path(__file__)),'started_utc':gate.now().isoformat()}
 try:
  ram=int(subprocess.check_output(['pwsh','-NoProfile','-NonInteractive','-Command','(Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreePhysicalMemory'],text=True).strip())
  if ram<24*1024*1024:raise RuntimeError('less than 24 GiB free physical RAM')
  adm=seq.admission();adm.update(free_physical_ram_kib=ram);write(ROOT/'UNCLEAN_ADMISSION.json',adm);result['admission_sha256']=sha(ROOT/'UNCLEAN_ADMISSION.json')
  lease=seq.lease_update('free',HOLDER,'SCO339 J4 KD supervisor PID '+str(os.getpid()));acquired=True;result['lease_acquired_sha256']=hashlib.sha256(lease.encode()).hexdigest();seq.admission_recheck_gpu()
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1')
  argv=[str(PY),'-u',str(BOUND),str(specfile)];result['argv']=argv;result['deadline_utc']=deadline.isoformat();write(ROOT/'UNCLEAN_LAUNCH.json',result)
  with (ROOT/'stdout.log').open('x',encoding='utf-8') as fo,(ROOT/'stderr.log').open('x',encoding='utf-8') as fe:
   proc=subprocess.Popen(argv,stdout=fo,stderr=fe,cwd=BASE,env=env)
   result['child_pid']=proc.pid;write(ROOT/'UNCLEAN_ACTIVE.json',result)
   while proc.poll() is None:
    global_pause=Path(r'E:\Tensor64\runs\PAUSE_ALL').exists()
    disk_low=shutil.disk_usage(ROOT).free < 40*(1<<30)
    if global_pause or disk_low or gate.now()>=deadline:
     result['stop_reason']='pause' if global_pause else ('disk_floor' if disk_low else 'deadline')
     stop.write_text('supervisor stop at step boundary\n',encoding='utf-8');result['stop_requested_utc']=gate.now().isoformat()
     try:proc.wait(timeout=180)
     except subprocess.TimeoutExpired:
      subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False);proc.wait(timeout=30);result['forced_stop']=True
     break
    time.sleep(5)
  result['exit_code']=proc.returncode;result['final_exists']=(Path(arm['save_dir'])/'final.pt').exists();result['latest_exists']=(Path(arm['save_dir'])/'latest.pt').exists()
 except Exception as e:
  result['error_type']=type(e).__name__;result['error_message']=str(e)
 finally:
  if acquired:
   try:
    if proc is not None and proc.poll() is None:raise RuntimeError('child still running')
    for _ in range(20):
     rows=csv.reader(gate.smi('-i','1','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader').splitlines())
     if not [r for r in rows if len(r)>=3 and r[0].strip()==UUID]:break
     time.sleep(3)
    else:raise RuntimeError('GPU compute still present')
    release=seq.lease_update(HOLDER,'free','SCO339 J4 KD worker exited');result['lease_release_sha256']=hashlib.sha256(release.encode()).hexdigest()
   except Exception as e:result['release_error']=type(e).__name__
  result['finished_utc']=gate.now().isoformat();write(ROOT/'UNCLEAN_EXIT.json',result)
 if result.get('error_type') or result.get('release_error') or result.get('exit_code')!=0:raise SystemExit(1)
if __name__=='__main__':main()
