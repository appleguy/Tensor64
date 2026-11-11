"""Ares functional gates for V27 512x240 biology / 512x480 interlaced VI."""
from pathlib import Path
import subprocess,shutil,time,json,re,hashlib,statistics
here=Path(__file__).parent
root=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v28-cpu-ares-20261024')
root.mkdir(exist_ok=True)
for name in ('control','sparse_clear','sparse_active','sparse_checked'):
 rom=here/f'neural_life_v28_480i_{name}.z64'
 out=root/name
 out.mkdir(exist_ok=True)
 shutil.copy2(rom,out/rom.name)
 args=['/Applications/ares.app/Contents/MacOS/ares','--system','Nintendo 64',
  '--no-file-prompt','--setting','Audio/Driver=None',
  '--setting','Video/Driver=Metal','--setting','Video/Blocking=false',
  '--setting','Video/ThreadedRenderer=true','--setting',
  'Nintendo64/ExpansionPak=true',rom.name]
 with (out/'ares.log').open('w') as log:
  proc=subprocess.Popen(args,cwd=out,stdout=log,stderr=subprocess.STDOUT)
  time.sleep(25 if name=='sparse_checked' else 11)
  alive=proc.poll() is None
  if alive:
   proc.terminate()
   try:proc.wait(timeout=5)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
 s=(out/'ares.log').read_text(errors='replace')
 profile=[tuple(map(int,x)) for x in re.findall(
     r'LIFE,PROFILE,frames=\d+,bands=10,macro_ticks_per_frame=(\d+),'
     r'fine_ticks_per_frame=(\d+),texture_ticks_per_frame=(\d+),'
     r'paint_flush_ticks_per_frame=(\d+)',s)]
 frames=[tuple(map(int,x)) for x in re.findall(
     r'LIFE,CPU_ART_FRAME,frames=(\d+),steps=(\d+),mode=(\d+),width=(\d+),height=(\d+)',s)]
 record={'variant':name,'sha256':hashlib.sha256(rom.read_bytes()).hexdigest(),
      'alive_at_stop':alive,'frame_last':frames[-1] if frames else None,
      'profile_medians':{k:statistics.median(row[i] for row in profile)
       for i,k in enumerate(('macro','fine','texture','paint'))} if profile else {},
      'profile_samples':len(profile),
      'checks':re.findall(r'LIFE,V20_CHECK[^\n]+',s),
      'cpu_split':re.findall(r'LIFE,CPU_SPLIT[^\n]+',s),
      'errors':re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE)[^\n]+',s),
      'bad_cache':s.count('CACHE access to non-cacheable')}
 (out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps(record),flush=True)
