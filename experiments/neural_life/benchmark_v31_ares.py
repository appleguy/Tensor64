"""Ares functional gate for V31 RSP neural first layer (never timing evidence)."""
from pathlib import Path
import subprocess,shutil,time,json,re,hashlib
here=Path(__file__).parent
root=here/'build'/'ares-v31'
root.mkdir(parents=True,exist_ok=True)
for name,wait in (('group4_v31_checked',180),('group4_v31',90)):
 rom=here/f'neural_life_v29_480i_{name}.z64'
 out=root/name; out.mkdir(exist_ok=True); shutil.copy2(rom,out/rom.name)
 args=['/Applications/ares.app/Contents/MacOS/ares','--system','Nintendo 64','--no-file-prompt',
  '--setting','Audio/Driver=None','--setting','Video/Driver=Metal','--setting','Video/Blocking=false',
  '--setting','Video/ThreadedRenderer=true','--setting','Nintendo64/ExpansionPak=true',rom.name]
 with (out/'ares.log').open('w') as log:
  proc=subprocess.Popen(args,cwd=out,stdout=log,stderr=subprocess.STDOUT)
  deadline=time.monotonic()+wait
  while proc.poll() is None and time.monotonic()<deadline:
   time.sleep(.5)
   progress=(out/'ares.log').read_text(errors='replace')
   checks=re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)',progress)
   if name.endswith('_checked'):
    if checks and int(checks[-1][0])>=63:break
   elif progress.count('LIFE,CPU_SPLIT,steps=16')>=4:break
  alive=proc.poll() is None
  if alive:
   proc.terminate()
   try:proc.wait(timeout=5)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
 s=(out/'ares.log').read_text(errors='replace')
 rec={'variant':name,'sha256':hashlib.sha256(rom.read_bytes()).hexdigest(),'alive_at_stop':alive,
  'neural_check':re.findall(r'LIFE,RSP_NEURAL_CHECK[^\n]+',s),
  'texture_check':re.findall(r'LIFE,TEXTURE_ORACLE[^\n]+',s),
  'v20_check':re.findall(r'LIFE,V20_CHECK[^\n]+',s),
  'frames':re.findall(r'LIFE,CPU_ART_FRAME[^\n]+',s)[-1:],
  'errors':re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE)[^\n]+',s),
  'bad_cache':s.count('CACHE access to non-cacheable')}
 checks=re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)',s)
 if name.endswith('_checked'):
  rec['verified_generations']=int(checks[-1][0])+1 if checks else 0
  rec['verified_int32_sums']=int(checks[-1][2]) if checks else 0
  rec['int32_errors']=int(checks[-1][3]) if checks else -1
  gates=re.findall(r'quant_errors=(\d+),float_errors=(\d+)',s)
  rec['quant_errors']=int(gates[-1][0]) if gates else -1
  rec['float_errors']=int(gates[-1][1]) if gates else -1
  tex=re.findall(r'LIFE,TEXTURE_ORACLE,frame=(\d+),checked=(\d+),errors=(\d+)',s)
  rec['texture_pixels_checked']=int(tex[-1][1]) if tex else 0
  rec['texture_errors']=int(tex[-1][2]) if tex else -1
  rec['all_rsp_ok']=bool(checks) and all(int(c[1])==1 for c in checks)
  rec['pass']=(rec['verified_generations']>=64 and rec['verified_int32_sums']>=64*256*40
               and rec['int32_errors']==0 and rec['quant_errors']==0 and rec['float_errors']==0
               and rec['texture_pixels_checked']>=64*512*24 and rec['texture_errors']==0
               and rec['all_rsp_ok'] and not rec['errors'] and not rec['bad_cache'])
 else:
  rec['completed_16_step_blocks']=s.count('LIFE,CPU_SPLIT,steps=16')
  rec['pass']=rec['completed_16_step_blocks']>=4 and not rec['errors'] and not rec['bad_cache']
 (out/'result.json').write_text(json.dumps(rec,indent=2)+'\n'); print(json.dumps(rec),flush=True)
 if not rec['pass']:raise SystemExit(f'ARES FAIL {name}: {out}/result.json')
