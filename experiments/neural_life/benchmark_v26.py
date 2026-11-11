"""V26 2x biological resolution displayed via 256x240 horizontal two-tap."""
from pathlib import Path
import subprocess,shutil,hashlib,time,json,re,statistics
here=Path(__file__).parent
out=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v26-ares-20261024')
out.mkdir(exist_ok=True)
for variant in ('random','coral','compete','checked'):
 rom=here/f'neural_life_v26_{variant}.z64'
 directory=out/variant
 directory.mkdir(exist_ok=True)
 shutil.copy2(rom,directory/rom.name)
 args=['/Applications/ares.app/Contents/MacOS/ares','--system','Nintendo 64',
       '--no-file-prompt','--setting','Audio/Driver=None',
       '--setting','Video/Driver=Metal','--setting','Video/Blocking=false',
       '--setting','Video/ThreadedRenderer=true',
       '--setting','Nintendo64/ExpansionPak=true',rom.name]
 with (directory/'ares.log').open('w') as f:
  proc=subprocess.Popen(args,cwd=directory,stdout=f,stderr=subprocess.STDOUT)
  time.sleep(10)
  alive=proc.poll() is None
  if alive:
   proc.terminate()
   try:proc.wait(timeout=5)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
 s=(directory/'ares.log').read_text(errors='replace')
 metrics=[tuple(map(int,x)) for x in re.findall(
      r'LIFE,PROFILE,frames=\d+,bands=10,macro_ticks_per_frame=(\d+),'
      r'fine_ticks_per_frame=(\d+),texture_ticks_per_frame=(\d+),'
      r'paint_flush_ticks_per_frame=(\d+)',s)]
 frames=[tuple(map(int,x)) for x in re.findall(
      r'LIFE,CPU_ART_FRAME,frames=(\d+),steps=(\d+),mode=(\d+),width=(\d+),height=(\d+)',s)]
 record={'variant':variant,'sha256':hashlib.sha256(rom.read_bytes()).hexdigest(),
     'alive_after_10s':alive,'last_frames':frames[-1] if frames else None,
     'profile_samples':len(metrics),
     'medians':{name:statistics.median(row[i] for row in metrics)
        for i,name in enumerate(('macro','fine','texture','paint'))} if metrics else {},
     'checks':re.findall(r'LIFE,V20_CHECK[^\n]+',s),
     'crashes':s.count('T64BENCH,CRASH'),
     'rsp_failures':s.count('LIFE,V20_RSP_FAILURE'),
     'cache_warnings':s.count('CACHE access to non-cacheable')}
 (directory/'result.json').write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps(record),flush=True)
