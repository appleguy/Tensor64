"""Matched V25 ROMs: control, exact texture acceleration, optional intrinsic filament focus."""
from pathlib import Path
import os,subprocess,hashlib,json
here=Path(__file__).parent
env=os.environ.copy()
env['N64_INST']=str(Path.home()/'.local/share/n64-toolchain')
env['PATH']=env['N64_INST']+'/bin:'+env['PATH']
base={'LIFE_HIRES':1,'LIFE_CPU_ART':1,'LIFE_COMPACT_VIDEO':1,
      'LIFE_CPU_CACHED_FB':1,'LIFE_MICRODOMAINS':1,'LIFE_CLEAN_ART':1,
      'LIFE_SEPARATE_CADENCE':1,'LIFE_MACRO_PERIOD':3,'LIFE_MICRO_PERIOD':2,
      'LIFE_VERSION_TAG':25,'LIFE_VERSION_CELLS':1,'LIFE_FILAMENTS':0,
      'LIFE_FINE_WORLD':1,'LIFE_FINE_DOUBLE':1,'LIFE_FINE_WIDE':0,
      'LIFE_VIDEO_480I':0,'LIFE_STATUS_ENABLE':1,'LIFE_RSP_VEC2':1,
      'LIFE_RSP_DUAL':0,'LIFE_RSP_FINE':0,'LIFE_RDP_PALETTE':0,
      'LIFE_RSP_VALIDATE':0,'LIFE_FINE_BANDS':10,'LIFE_WAIT_MS':0,
      'LIFE_PROFILE':1,'LIFE_INTERACTIVE':1,'LIFE_CAPTURE_PIXELS':0,
      'LIFE_SKIP_DEAD_QUANT':1,'LIFE_VEC2_FAST_PACK':0}
for variant,cache,ridge in (('control',0,0),('cache',1,0),('ridge',1,1)):
 name=f'neural_life_v25_{variant}'
 args=['make',f'BUILD_DIR=build/v25_{variant}',f'ROM_NAME={name}',f'LIFE_LIGHT_ROW_CACHE={cache}',f'LIFE_RIDGE_GLOW={ridge}', '-j3']
 args += [f'{k}={v}' for k,v in base.items()]
 proc=subprocess.run(args,cwd=here,env=env,capture_output=True,text=True)
 (here/f'build_v25_{variant}.log').write_text(proc.stdout+proc.stderr)
 if proc.returncode:
  print(f'FAIL {variant}: {proc.stderr[-2500:]}',flush=True)
  raise SystemExit(proc.returncode)
 blob=(here/(name+'.z64')).read_bytes()
 print(json.dumps({'variant':variant,'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest()}),flush=True)
