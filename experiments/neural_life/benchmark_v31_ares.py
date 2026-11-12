"""Ares functional gate for V31 RSP neural first layer (never timing evidence)."""
from pathlib import Path
import subprocess,shutil,time,json,re,hashlib
here=Path(__file__).parent
root=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v31-ares')
root.mkdir(exist_ok=True)
for name,wait in (('group4_v31_checked',30),('group4_v31',14)):
 rom=here/f'neural_life_v29_480i_{name}.z64'
 out=root/name; out.mkdir(exist_ok=True); shutil.copy2(rom,out/rom.name)
 args=['/Applications/ares.app/Contents/MacOS/ares','--system','Nintendo 64','--no-file-prompt',
  '--setting','Audio/Driver=None','--setting','Video/Driver=Metal','--setting','Video/Blocking=false',
  '--setting','Video/ThreadedRenderer=true','--setting','Nintendo64/ExpansionPak=true',rom.name]
 with (out/'ares.log').open('w') as log:
  proc=subprocess.Popen(args,cwd=out,stdout=log,stderr=subprocess.STDOUT)
  time.sleep(wait); alive=proc.poll() is None
  if alive:
   proc.terminate()
   try:proc.wait(timeout=5)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
 s=(out/'ares.log').read_text(errors='replace')
 rec={'variant':name,'sha256':hashlib.sha256(rom.read_bytes()).hexdigest(),'alive_at_stop':alive,
  'neural_check':re.findall(r'LIFE,RSP_NEURAL_CHECK[^\n]+',s),
  'v20_check':re.findall(r'LIFE,V20_CHECK[^\n]+',s),
  'frames':re.findall(r'LIFE,CPU_ART_FRAME[^\n]+',s)[-1:],
  'errors':re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE)[^\n]+',s),
  'bad_cache':s.count('CACHE access to non-cacheable')}
 (out/'result.json').write_text(json.dumps(rec,indent=2)+'\n'); print(json.dumps(rec),flush=True)
