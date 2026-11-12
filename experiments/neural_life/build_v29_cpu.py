"""V27 final-video direction: genuine 512x240 biology with 512x480i output.

Separate from V26's 256p horizontal downsample. Same RSP/CPU rules, one
491,520-byte VI framebuffer, seed profiles 0/1/2, and optional exact oracle
or per-tile pipeline instrumentation. No physical claims from build alone.
"""
from pathlib import Path
import os,subprocess,hashlib,json
here=Path(__file__).parent
env=os.environ.copy()
inst = Path.home()/".local/share/n64-toolchain"
if not inst.exists():
    inst = Path(os.environ.get("N64_INST", "/Users/tech/.local/share/n64-toolchain"))
env["N64_INST"]=str(inst)
env["PATH"]=env["N64_INST"]+"/bin:"+env["PATH"]
base={
 "LIFE_HIRES":1,"LIFE_CPU_ART":1,"LIFE_COMPACT_VIDEO":1,
 "LIFE_CPU_CACHED_FB":1,"LIFE_MICRODOMAINS":1,"LIFE_CLEAN_ART":1,
 "LIFE_SEPARATE_CADENCE":1,"LIFE_MACRO_PERIOD":3,"LIFE_MICRO_PERIOD":2,
 "LIFE_VERSION_TAG":29,"LIFE_VERSION_CELLS":1,"LIFE_FILAMENTS":0,
 "LIFE_FINE_WORLD":1,"LIFE_FINE_DOUBLE":0,"LIFE_FINE_WIDE":1,
 "LIFE_VIDEO_480I":1,"LIFE_VIDEO_DOWNSAMPLE":0,
 "LIFE_STATUS_ENABLE":1,"LIFE_RSP_VEC2":1,"LIFE_RSP_DUAL":0,
 "LIFE_RSP_FINE":0,"LIFE_RDP_PALETTE":0,
 "LIFE_FINE_BANDS":10,"LIFE_WAIT_MS":0,"LIFE_PROFILE":1,
 "LIFE_INTERACTIVE":1,"LIFE_CAPTURE_PIXELS":0,
 "LIFE_SKIP_DEAD_QUANT":1,"LIFE_VEC2_FAST_PACK":0,
 "LIFE_LIGHT_ROW_CACHE":1,"LIFE_RIDGE_GLOW":0,
}
ONLY=os.environ.get("V29_ONLY")
for name,layout,oracle,extra in [
 ("control",0,0,{}),
 ("weight_major",1,0,{}),
 ("group4",2,0,{}),
 ("group4_checked",2,1,{}),
 # V30 dual-issue schedule plus energy-gated phase tint (artifact fix).
 ("group4_v30",2,0,{"LIFE_RSP_V30":1,"LIFE_PHASE_ENERGY_GATE":1}),
 ("group4_v30_checked",2,1,{"LIFE_RSP_V30":1,"LIFE_PHASE_ENERGY_GATE":1}),
 ("group4_png",2,0,{"LIFE_USB_CAPTURE":1}),
 # V31 must retain V30's diagonal-gated fine RSP kernel, not just tint.
 # Otherwise the original eight-neighbor square fronts return (v31 web A/B).
 ("group4_v31",2,0,{"LIFE_RSP_NEURAL":1,"LIFE_RSP_V30":1,"LIFE_PHASE_ENERGY_GATE":1,"LIFE_TEXTURE_LUT":1,"LIFE_APPLY_SPARSE":1}),
 ("group4_v31_checked",2,1,{"LIFE_RSP_NEURAL":1,"LIFE_RSP_V30":1,"LIFE_PHASE_ENERGY_GATE":1,"LIFE_TEXTURE_LUT":1,"LIFE_APPLY_SPARSE":1}),
 ("group4_v31_png",2,0,{"LIFE_RSP_NEURAL":1,"LIFE_RSP_V30":1,"LIFE_PHASE_ENERGY_GATE":1,"LIFE_TEXTURE_LUT":1,"LIFE_APPLY_SPARSE":1,"LIFE_USB_CAPTURE":1}),
 ("group4_v31_probe",2,0,{"LIFE_RSP_NEURAL":1,"LIFE_RSP_V30":1,"LIFE_PHASE_ENERGY_GATE":1,"LIFE_TEXTURE_LUT":1,"LIFE_APPLY_SPARSE":1}),
 ("group4_v30_png",2,0,{"LIFE_RSP_V30":1,"LIFE_PHASE_ENERGY_GATE":1,"LIFE_USB_CAPTURE":1}),
 ]:
 if ONLY and name!=ONLY: continue
 if name.startswith("group4_v31"):
  assert extra.get("LIFE_RSP_NEURAL")==1 and extra.get("LIFE_RSP_V30")==1, "V31 must retain V30 isotropic fine-world microcode"
 rom=f"neural_life_v29_480i_{name}"
 args=["make",f"BUILD_DIR=build/v29_480i_{name}",
       f"ROM_NAME={rom}","LIFE_SEED_PROFILE=1",
       f"LIFE_RSP_VALIDATE={oracle}","LIFE_PIPELINE_PROFILE=0",
       "LIFE_MOTE_SPARSE_CLEAR=1","LIFE_MOTE_ACTIVE_LIST=1",f"LIFE_NEURAL_LAYOUT={layout}","LIFE_CPU_PHASE_PROFILE=1","-j3"]
 args += [f"{k}={v}" for k,v in {**base,**extra}.items()]
 # V31 only: skip empty badge bands while retaining the original CI8
 # texture path. Force rebuild because make does not track CFLAGS changes.
 if name.startswith("group4_v31"):
  args.extend(("LIFE_PAINT_UNBADGED_FAST=1","-B"))
  # Exact cross-frame RSP prefetch experiment. Not promoted: steady Ares was
  # 0.76 ms/frame slower. Defaults remain byte-for-byte the physical V31 ROMs.
  if os.environ.get("V31_EXPERIMENT_OVERLAP") == "1":
   args.append("LIFE_FINE_PREFETCH=1")
 result=subprocess.run(args,cwd=here,env=env,capture_output=True,text=True)
 (here/f"build_v29_480i_{name}.log").write_text(result.stdout+result.stderr)
 if result.returncode:
  print("FAIL",name,result.stderr[-3000:],flush=True)
  raise SystemExit(result.returncode)
 binary=(here/(rom+".z64")).read_bytes()
 print(json.dumps({"variant":name,"rom":rom+".z64",
      "sha256":hashlib.sha256(binary).hexdigest(),
      "bytes":len(binary)}),flush=True)
