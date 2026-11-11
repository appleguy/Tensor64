"""Matched, sequential Ares captures for checked 480i full-art RSP variants."""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,time,statistics
root=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v22-480i-dual-art-compare-20261022')
root.mkdir(exist_ok=True)
results=[]
for label in ('normal','dual'):
 rom=f'neural_life_v22_480i_{label}_checked.z64'
 src=Path(rom).resolve()
 dst=root/label
 dst.mkdir(exist_ok=True)
 shutil.copy2(src,dst/rom)
 args=['/Applications/ares.app/Contents/MacOS/ares','--system','Nintendo 64',
       '--no-file-prompt','--setting','Audio/Driver=None',
       '--setting','Video/Driver=Metal','--setting','Video/Blocking=false',
       '--setting','Video/ThreadedRenderer=true',
       '--setting','Nintendo64/ExpansionPak=true',rom]
 with (dst/'ares.log').open('w') as stream:
  process=subprocess.Popen(args,cwd=dst,stdout=stream,stderr=subprocess.STDOUT)
  time.sleep(13)
  was_alive=process.poll() is None
  if was_alive:
   process.terminate()
   try:process.wait(timeout=5)
   except subprocess.TimeoutExpired:process.kill()
 s=(dst/'ares.log').read_text(errors='replace')
 profile=[tuple(map(int,x)) for x in re.findall(
     r'LIFE,PROFILE,frames=\d+,bands=10,macro_ticks_per_frame=(\d+),'
     r'fine_ticks_per_frame=(\d+),texture_ticks_per_frame=(\d+),'
     r'paint_flush_ticks_per_frame=(\d+)',s)]
 frames=re.findall(r'LIFE,CPU_ART_FRAME,frames=(\d+),steps=(\d+),'
                   r'mode=(\d+),width=(\d+),height=(\d+)',s)
 checks=re.findall(r'LIFE,V20_CHECK[^\n]+',s)
 info={'label':label,'rom_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
       'alive_after_13s':was_alive,'frame_last':frames[-1] if frames else None,
       'checks':checks,'numerical_failures':re.findall('LIFE,V20_NUMERIC_FAIL[^\n]+',s),
       'guest_crashes':s.count('T64BENCH,CRASH'),
       'bad_cache_warnings':s.count('CACHE access to non-cacheable'),
       'median_profile':{k:statistics.median(x[i] for x in profile)
         for i,k in enumerate(('macro','fine','texture','paint'))} if profile else {}}
 (dst/'result.json').write_text(json.dumps(info,indent=2)+'\n')
 results.append(info)
 print(json.dumps(info),flush=True)
(root/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
