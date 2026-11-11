"""Build mathematically equivalent reduced-quantization candidate and oracle."""
import os,subprocess,hashlib,json
from pathlib import Path
root=Path(__file__).parent
env=os.environ.copy()
n64=Path.home()/'.local/share/n64-toolchain'
env['N64_INST']=str(n64)
env['PATH']=str(n64/'bin')+os.pathsep+env['PATH']
base={
 'LIFE_HIRES':1,'LIFE_CPU_ART':1,'LIFE_COMPACT_VIDEO':1,
 'LIFE_CPU_CACHED_FB':1,'LIFE_MICRODOMAINS':1,'LIFE_CLEAN_ART':1,
 'LIFE_SEPARATE_CADENCE':1,'LIFE_MACRO_PERIOD':3,'LIFE_MICRO_PERIOD':2,
 'LIFE_VERSION_TAG':23,'LIFE_VERSION_CELLS':1,'LIFE_FILAMENTS':0,
 'LIFE_FINE_WORLD':1,'LIFE_FINE_DOUBLE':0,'LIFE_FINE_WIDE':1,
 'LIFE_VIDEO_480I':1,'LIFE_RSP_VEC2':1,'LIFE_RSP_DUAL':0,
 'LIFE_RSP_FINE':0,'LIFE_RDP_PALETTE':0,'LIFE_FINE_BANDS':10,
 'LIFE_WAIT_MS':0,'LIFE_PROFILE':1,'LIFE_INTERACTIVE':1,
 'LIFE_CAPTURE_PIXELS':0,'LIFE_VEC2_FAST_PACK':0,
 'LIFE_FAST_INTERP':0,'LIFE_TEX_CACHED':0}
for label,validated in (('macro_o3',0),('macro_o3_checked',1)):
 name=f'neural_life_v23_{label}'
 args=['make',f'BUILD_DIR=build/v23_{label}',f'ROM_NAME={name}',
       'LIFE_SKIP_DEAD_QUANT=1','LIFE_OPT_O3=1',f'LIFE_RSP_VALIDATE={validated}','-j3']
 args.extend(f'{k}={v}' for k,v in base.items())
 proc=subprocess.run(args,cwd=root,env=env,capture_output=True,text=True)
 (root/f'build_v23_{label}.log').write_text(proc.stdout+proc.stderr)
 if proc.returncode:
  print(f'FAIL {label}: {proc.stderr[-2000:]}',flush=True)
  raise SystemExit(proc.returncode)
 rom=root/(name+'.z64')
 print(json.dumps({'name':name,'sha256':hashlib.sha256(rom.read_bytes()).hexdigest()}),flush=True)
