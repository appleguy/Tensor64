"""Three sequential V23 Ares gate runs, no hardware ownership."""
import hashlib,json,re,shutil,statistics,subprocess,time
from pathlib import Path
srcroot=Path(__file__).parent
outroot=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v23-o3-ares-20261022')
outroot.mkdir(exist_ok=True)
for name in ('macro','macro_o3','macro_o3_checked'):
 rom=srcroot/f'neural_life_v23_{name}.z64'
 dst=outroot/name
 dst.mkdir(exist_ok=True)
 shutil.copy2(rom,dst/rom.name)
 args=['/Applications/ares.app/Contents/MacOS/ares','--system','Nintendo 64',
       '--no-file-prompt','--setting','Audio/Driver=None',
       '--setting','Video/Driver=Metal','--setting','Video/Blocking=false',
       '--setting','Video/ThreadedRenderer=true',
       '--setting','Nintendo64/ExpansionPak=true',rom.name]
 with (dst/'ares.log').open('w') as f:
  proc=subprocess.Popen(args,cwd=dst,stdout=f,stderr=subprocess.STDOUT)
  time.sleep(12)
  alive=proc.poll() is None
  if alive:
   proc.terminate()
   try:proc.wait(timeout=5)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=3)
 text=(dst/'ares.log').read_text(errors='replace')
 tuples=[tuple(map(int,m)) for m in re.findall(
    r'LIFE,PROFILE,frames=\d+,bands=10,macro_ticks_per_frame=(\d+),'
    r'fine_ticks_per_frame=(\d+),texture_ticks_per_frame=(\d+),'
    r'paint_flush_ticks_per_frame=(\d+)',text)]
 med={k:statistics.median(v[i] for v in tuples)
      for i,k in enumerate(('macro','fine','texture','paint'))} if tuples else {}
 frames=re.findall(r'LIFE,CPU_ART_FRAME,frames=(\d+),steps=(\d+),'
                  r'mode=(\d+),width=(\d+),height=(\d+)',text)
 checks=re.findall(r'LIFE,V20_CHECK[^\n]+',text)
 result={'name':name,'sha256':hashlib.sha256(rom.read_bytes()).hexdigest(),
     'alive_at_12_seconds':alive,'last_frame':frames[-1:] if frames else [],
     'median_stage_ticks':med,'profile_samples':len(tuples),
     'checks':checks,'numeric_failures':re.findall(r'LIFE,V20_NUMERIC_FAIL[^\n]+',text),
     'rsp_failures':re.findall(r'LIFE,V20_RSP_FAILURE[^\n]+',text),
     'crashes':text.count('T64BENCH,CRASH'),
     'bad_cache_warnings':text.count('CACHE access to non-cacheable')}
 (dst/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result),flush=True)
