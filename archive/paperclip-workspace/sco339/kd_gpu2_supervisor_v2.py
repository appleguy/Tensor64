"""One KD-only generation, HOST / UNCLEAN. Previous run is read-only evidence."""
import datetime as dt, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT=Path(r'E:\Tensor64\sco339_eval_20261101\GPU2_KD_GENERATION_V2_20261102_01')
BASE=ROOT.parent
GATE=Path(r'F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\GPU2-GATE-DRAFT-20261101-01')
UUID='GPU-67dee5f9-d668-a5de-60c4-44fc348051f3'
HOLDER='SCO-339-KD-TEXT-GPU2-20261102-V2-01'
PY=r'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe'
CK=Path(r'E:\Tensor64\runs\lfm8b_lightning16k_kd_seed1996_20261029_v1\final.pt')
TOK=Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json')
PROMPT=BASE/'UNCLEAN_prompt_rubric_v1.json'
GEN=BASE/'student_generate_v1.py'
CE=BASE/'GPU1_STAGEA_V1_20261101_01'/'CE_20PROMPT_TEXT.json'
PINS={CK:'260add3a7c158812f3b749bf6402257c4f9f8946ed983a1738216169578c1e89',TOK:'b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98',PROMPT:'807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412',GEN:'163e62d9aa090dbc26c86597a1e81bd157288db83ddd27d3a01e2d5cfa01c5c5',CE:'395b2b996340a3abc69a906c7cec76c6b9318d82aaf3def852bb7652b4b82733',BASE/'student_bpb_v1.py':'b36a1ee0e50748b73def3606d885b12cf0ffab2d8913712d885c49b196881f7f',GATE/'gpu2_supervisor_DRAFT.py':'b928b252878cfc34e8a6cedcbc8101e85126f747903220e1c19adc31a2a04d08'}
SRC=BASE/'source'
for name,h in {'t64cs_hybrid.py':'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1','qat_bits_v1.py':'12cb47290cc2e02a5156c57df7bebf3b9404013199b57e2afa92cdd4c7ee49ef','model.py':'0dbd63994c330de2912b5b2b55318ebc2fe899c7b53071d6753307153aec8cd0','moe_lookahead.py':'8d2e0dfb47524121bb67c68bbdd2bc0bbb7e4c26c4623b2dd6ee6d3c88126ab0','engram_v2.py':'74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced'}.items():PINS[SRC/'experiments'/'t64_quality'/name]=h
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def save(name,v):
 p=ROOT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8');os.replace(t,p)
def whea():
 cmd="$x=\"*[System[Provider[@Name='Microsoft-Windows-WHEA-Logger'] and (EventID=17)]]\"; $e=@(); try{$e=@(Get-WinEvent -LogName System -FilterXPath $x -ErrorAction Stop)}catch{if($_.FullyQualifiedErrorId -notlike '*NoMatchingEventsFound*'){throw}}; $e.Count"
 return int(subprocess.check_output(['pwsh','-NoProfile','-NonInteractive','-Command',cmd],text=True,timeout=90).strip())
def main():
 if ROOT.exists():raise FileExistsError('run root exists')
 for p,h in PINS.items():
  if sha(p)!=h:raise ValueError('input pin mismatch')
 ce=json.loads(CE.read_text(encoding='utf-8')); panel=json.loads(PROMPT.read_text(encoding='utf-8'))
 if ce['tokenizer_sha256']!=PINS[TOK] or ce['prompt_rubric_sha256']!=PINS[PROMPT] or ce['max_new_tokens']!=128 or ce['temperature']!=0.7 or ce['top_k'] is not None or ce['top_p'] is not None or ce['prompt_format']!='raw prompt text; no chat template':raise ValueError('CE config mismatch')
 expected={(r['id'],r['text'],mode,339000+i) for i,r in enumerate(panel['prompts']) for mode in ('greedy','temperature_0.7')}
 actual={(r['prompt_id'],r['prompt'],r['condition'],r['seed']) for r in ce['results']}
 if len(expected)!=40 or len(ce['results'])!=40 or actual!=expected:raise ValueError('CE panel mismatch')
 sys.path.insert(0,str(GATE));import gpu2_supervisor_DRAFT as gate
 deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(minutes=50)
 spec={'root':str(ROOT),'gpu_index':2,'gpu_uuid':UUID,'holder':HOLDER,'purpose':'SCO339 UNCLEAN KD text only','deadline_utc':deadline.isoformat(),'event_record_exclusions':gate.EVENT_RECORD_EXCLUSIONS,'event_record_exclusion_authority_comment':gate.EVENT_EXCLUSION_AUTHORITY}
 ROOT.mkdir();seq=gate.Seq(spec); acquired=False;proc=None
 result={'label':'UNCLEAN','residuals':['178 legacy train and 4 validation hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT disjointness unproven'],'started_utc':gate.now().isoformat(),'gpu_uuid':UUID,'holder':HOLDER,'pins':{str(k):v for k,v in PINS.items()},'ce_config_match':True,'supervisor_sha256':sha(Path(__file__))}
 try:
  result['whea17_before']=whea();adm=seq.admission()
  if adm['other_fatal_event_count']!=0 or adm['excluded_event_records']:raise RuntimeError('event window not empty')
  result['admission']=adm;save('ADMISSION.json',adm);result['admission_sha256']=sha(ROOT/'ADMISSION.json')
  lease=seq.lease_update('free',HOLDER,'SCO339 KD-only supervisor PID '+str(os.getpid()));acquired=True
  result['lease_acquired_sha256']=hashlib.sha256(lease.encode()).hexdigest();seq.admission_recheck_gpu()
  out=ROOT/'KD_20PROMPT_TEXT.json'; argv=[PY,'-u',str(GEN),'--checkpoint',str(CK),'--checkpoint-sha',PINS[CK],'--tokenizer',str(TOK),'--tokenizer-sha',PINS[TOK],'--prompts',str(PROMPT),'--prompts-sha',PINS[PROMPT],'--arm','KD','--out',str(out),'--device','cuda']
  env=os.environ.copy();env.update(PYTHONPATH=str(SRC),CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
  result['argv']=argv;save('LAUNCH.json',result)
  with (ROOT/'stdout.log').open('x',encoding='utf-8') as stdout,(ROOT/'stderr.log').open('x',encoding='utf-8') as stderr:
   proc=subprocess.Popen(argv,env=env,cwd=BASE,stdout=stdout,stderr=stderr)
   while proc.poll() is None:
    if gate.now()>=deadline or Path(r'E:\Tensor64\runs\PAUSE_ALL').exists():
     subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);proc.wait(timeout=30);raise RuntimeError('deadline or pause stop')
    time.sleep(5)
  result['exit_code']=proc.returncode
  if proc.returncode:raise RuntimeError('generation failed')
  data=json.loads(out.read_text(encoding='utf-8'))
  observed={(r['prompt_id'],r['prompt'],r['condition'],r['seed']) for r in data['results']}
  if data['arm']!='KD' or len(data['results'])!=40 or observed!=expected or data['checkpoint_sha256']!=PINS[CK] or data['tokenizer_sha256']!=PINS[TOK]:raise ValueError('KD output mismatch')
  result['output_sha256']=sha(out);result['output_count']=len(data['results'])
 except Exception as exc:
  result['error_type']=type(exc).__name__;result['error_stage']='generation_or_admission';print('SCO339_ABORT '+type(exc).__name__,flush=True)
 finally:
  if acquired:
   try:
    if proc and proc.poll() is None:raise RuntimeError('worker alive')
    for _ in range(15):
     if not seq.compute_users():break
     time.sleep(3)
    else:raise RuntimeError('GPU compute remains')
    lease=seq.lease_update(HOLDER,'free','SCO339 KD-only worker exited');result['lease_release_sha256']=hashlib.sha256(lease.encode()).hexdigest()
   except Exception as exc:result['lease_release_error_type']=type(exc).__name__
  try:result['whea17_after']=whea()
  except Exception as exc:result['whea_error_type']=type(exc).__name__
  result['finished_utc']=gate.now().isoformat();save('EXIT.json',result)
  print('SCO339_FINISHED '+json.dumps({k:result.get(k) for k in ('error_type','exit_code','output_count','output_sha256','lease_release_sha256','whea17_before','whea17_after')}),flush=True)
 if result.get('error_type') or result.get('lease_release_error_type'):raise SystemExit(1)
if __name__=='__main__':main()
