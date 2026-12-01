"""V27 final-video direction: genuine 512x240 biology with 512x480i output.

Separate from V26's 256p horizontal downsample. Same RSP/CPU rules, one
491,520-byte VI framebuffer, seed profiles 0/1/2, and optional exact oracle
or per-tile pipeline instrumentation. No physical claims from build alone.
"""
from pathlib import Path
import os,subprocess,hashlib,json
here=Path(__file__).parent
env=os.environ.copy()
env["N64_INST"]=str(Path.home()/".local/share/n64-toolchain")
env["PATH"]=env["N64_INST"]+"/bin:"+env["PATH"]
base={
 "LIFE_HIRES":1,"LIFE_CPU_ART":1,"LIFE_COMPACT_VIDEO":1,
 "LIFE_CPU_CACHED_FB":1,"LIFE_MICRODOMAINS":1,"LIFE_CLEAN_ART":1,
 "LIFE_SEPARATE_CADENCE":1,"LIFE_MACRO_PERIOD":3,"LIFE_MICRO_PERIOD":2,
 "LIFE_VERSION_TAG":27,"LIFE_VERSION_CELLS":1,"LIFE_FILAMENTS":0,
 "LIFE_FINE_WORLD":1,"LIFE_FINE_DOUBLE":0,"LIFE_FINE_WIDE":1,
 "LIFE_VIDEO_480I":1,"LIFE_VIDEO_DOWNSAMPLE":0,
 "LIFE_STATUS_ENABLE":1,"LIFE_RSP_VEC2":1,"LIFE_RSP_DUAL":0,
 "LIFE_RSP_FINE":0,"LIFE_RDP_PALETTE":0,
 "LIFE_FINE_BANDS":10,"LIFE_WAIT_MS":0,"LIFE_PROFILE":1,
 "LIFE_INTERACTIVE":1,"LIFE_CAPTURE_PIXELS":0,
 "LIFE_SKIP_DEAD_QUANT":1,"LIFE_VEC2_FAST_PACK":0,
 "LIFE_LIGHT_ROW_CACHE":1,"LIFE_RIDGE_GLOW":0,
}
for name,profile,oracle,pipe in [
 ("historical",0,0,0),
 ("coral",1,0,0),
 ("compete",2,0,0),
 ("checked",1,1,0),
 ("pipeline",1,0,1),
]:
 rom=f"neural_life_v27_480i_{name}"
 args=["make",f"BUILD_DIR=build/v27_480i_{name}",
       f"ROM_NAME={rom}",f"LIFE_SEED_PROFILE={profile}",
       f"LIFE_RSP_VALIDATE={oracle}",f"LIFE_PIPELINE_PROFILE={pipe}","-j3"]
 args += [f"{k}={v}" for k,v in base.items()]
 result=subprocess.run(args,cwd=here,env=env,capture_output=True,text=True)
 (here/f"build_v27_480i_{name}.log").write_text(result.stdout+result.stderr)
 if result.returncode:
  print("FAIL",name,result.stderr[-3000:],flush=True)
  raise SystemExit(result.returncode)
 binary=(here/(rom+".z64")).read_bytes()
 print(json.dumps({"variant":name,"rom":rom+".z64",
      "sha256":hashlib.sha256(binary).hexdigest(),
      "bytes":len(binary)}),flush=True)
