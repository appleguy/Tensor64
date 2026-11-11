"""V26 512 independent columns, 256 progressive scanout; checked and optional seed models."""
from pathlib import Path
import hashlib,json,os,subprocess
here=Path(__file__).parent
env=os.environ.copy()
env['N64_INST']=str(Path.home()/'.local/share/n64-toolchain')
env['PATH']=env['N64_INST']+'/bin:'+env['PATH']
base={'LIFE_HIRES':1,'LIFE_CPU_ART':1,'LIFE_COMPACT_VIDEO':1,
      'LIFE_CPU_CACHED_FB':1,'LIFE_MICRODOMAINS':1,'LIFE_CLEAN_ART':1,
      'LIFE_SEPARATE_CADENCE':1,'LIFE_MACRO_PERIOD':3,'LIFE_MICRO_PERIOD':2,
      'LIFE_VERSION_TAG':26,'LIFE_VERSION_CELLS':1,'LIFE_FILAMENTS':0,
      'LIFE_FINE_WORLD':1,'LIFE_FINE_DOUBLE':0,'LIFE_FINE_WIDE':1,
      'LIFE_VIDEO_480I':0,'LIFE_VIDEO_DOWNSAMPLE':1,'LIFE_STATUS_ENABLE':1,
      'LIFE_RSP_VEC2':1,'LIFE_RSP_DUAL':0,'LIFE_RSP_FINE':0,
      'LIFE_RDP_PALETTE':0,'LIFE_RSP_VALIDATE':0,
      'LIFE_FINE_BANDS':10,'LIFE_WAIT_MS':0,'LIFE_PROFILE':1,
      'LIFE_INTERACTIVE':1,'LIFE_CAPTURE_PIXELS':0,
      'LIFE_SKIP_DEAD_QUANT':1,'LIFE_VEC2_FAST_PACK':0,
      'LIFE_LIGHT_ROW_CACHE':1,'LIFE_RIDGE_GLOW':0}
for label,seed,check in (('random',0,0),('coral',1,0),
                         ('compete',2,0),('checked',1,1)):
 rom=f'neural_life_v26_{label}'
 flags={**base,'LIFE_SEED_PROFILE':seed,'LIFE_RSP_VALIDATE':check}
 cmd=['make',f'ROM_NAME={rom}',f'BUILD_DIR=build/v26_{label}','-j3']
 cmd += [f'{k}={v}' for k,v in flags.items()]
 proc=subprocess.run(cmd,cwd=here,env=env,capture_output=True,text=True)
 log=here/f'build_v26_{label}.log'
 log.write_text(proc.stdout+proc.stderr)
 if proc.returncode:
  print('BUILD FAIL',label,proc.stderr[-4000:],flush=True)
  raise SystemExit(proc.returncode)
 b=(here/(rom+'.z64')).read_bytes()
 print(json.dumps({'label':label,'size':len(b),
                   'sha256':hashlib.sha256(b).hexdigest()}),flush=True)
