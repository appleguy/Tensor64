"""Build exact matched V23 480i control, accelerated, and checked ROMs."""
import os,subprocess,hashlib,json
from pathlib import Path
root=Path(__file__).parent
n64=Path.home()/".local/share/n64-toolchain"
env=os.environ.copy()
env["N64_INST"]=str(n64)
env["PATH"]=str(n64/"bin")+os.pathsep+env["PATH"]
flags={
 "LIFE_HIRES":1,"LIFE_CPU_ART":1,"LIFE_COMPACT_VIDEO":1,
 "LIFE_CPU_CACHED_FB":1,"LIFE_MICRODOMAINS":1,"LIFE_CLEAN_ART":1,
 "LIFE_SEPARATE_CADENCE":1,"LIFE_MACRO_PERIOD":3,"LIFE_MICRO_PERIOD":2,
 "LIFE_VERSION_TAG":23,"LIFE_VERSION_CELLS":1,"LIFE_FILAMENTS":0,
 "LIFE_FINE_WORLD":1,"LIFE_FINE_DOUBLE":0,"LIFE_FINE_WIDE":1,
 "LIFE_VIDEO_480I":1,"LIFE_RSP_VEC2":1,"LIFE_RSP_DUAL":0,
 "LIFE_RSP_FINE":0,"LIFE_RDP_PALETTE":0,"LIFE_FINE_BANDS":10,
 "LIFE_WAIT_MS":0,"LIFE_PROFILE":1,"LIFE_INTERACTIVE":1,
 "LIFE_CAPTURE_PIXELS":0,"LIFE_VEC2_FAST_PACK":0,
}
for name,fast,cached,check in (
  ("control",0,0,0),
  ("optimized",1,1,0),
  ("checked",1,1,1)
):
 rom=f"neural_life_v23_{name}.z64"
 args=["make",f"BUILD_DIR=build/v23_{name}",f"ROM_NAME=neural_life_v23_{name}",
       f"LIFE_FAST_INTERP={fast}",f"LIFE_TEX_CACHED={cached}",
       f"LIFE_RSP_VALIDATE={check}", "-j3"]
 args.extend(f"{k}={v}" for k,v in flags.items())
 proc=subprocess.run(args,cwd=root,env=env,capture_output=True,text=True)
 log=root/f"build_v23_{name}.log"
 log.write_text(proc.stdout+"\n"+proc.stderr)
 if proc.returncode:
  print(f"FAIL {name}: {log}\n"+proc.stderr[-2000:],flush=True)
  raise SystemExit(proc.returncode)
 data=(root/rom).read_bytes()
 print(json.dumps({"name":name,"sha256":hashlib.sha256(data).hexdigest(),
                   "bytes":len(data),"rom":str(root/rom)}),flush=True)
