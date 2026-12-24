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
# Hardware stage-trace twin of the adopted V31 build. Same flags, plus the
# buffered STG marker path; no other behaviour changes.
STG=os.environ.get("V31_STAGE_TRACE")=="1"
if STG: ONLY="group4_v31"
# Opt-in cached-alias experiment for the fine-world texture (V32 candidate).
# Default 0 leaves the adopted V31 ROM unchanged.
TEXCACHED=os.environ.get("V31_TEX_CACHED")=="1"
TEXTURE_FAST=os.environ.get("V31_TEXTURE_FAST")=="1"
PAINT_FAST=os.environ.get("V31_PAINT_FAST")=="1"
VEC2_FAST_PACK=os.environ.get("V31_VEC2_FAST_PACK")=="1"
VEC2_FAST_SCATTER=os.environ.get("V31_VEC2_FAST_SCATTER")=="1"
APPLY_FAST=os.environ.get("V31_APPLY_FAST")=="1"
MACRO_FAST=os.environ.get("V31_MACRO_FAST")=="1"
TEACHER_FAST=os.environ.get("V31_TEACHER_FAST")=="1"
TEACHER_V2=os.environ.get("V31_TEACHER_V2")=="1"
MOTE_INTERLEAVED=os.environ.get("V31_MOTE_INTERLEAVED")=="1"
BOUND_FAST=os.environ.get("V31_BOUND_FAST")=="1"
FUSE_PAINT=os.environ.get("V31_FUSE_PAINT")=="1"
FUSE_ROW=os.environ.get("V31_FUSE_ROW")=="1"
FUSE_CDE=os.environ.get("V31_FUSE_CDE")=="1"
TEACHER_CDE=os.environ.get("V31_TEACHER_CDE")=="1"
GATHER_CDE=os.environ.get("V31_GATHER_CDE")=="1"
FUSE_BADGE=os.environ.get("V31_FUSE_BADGE")=="1"
BADGE_BOUNDED=os.environ.get("V31_BADGE_BOUNDED")=="1"
RSP_ODD_COPY=os.environ.get("V31_RSP_ODD_COPY")=="1"
FUSE_64=os.environ.get("V31_FUSE_64")=="1"
FUSE_DIRECT=os.environ.get("V31_FUSE_DIRECT")=="1"
FUSE_UNCACHED=os.environ.get("V31_FUSE_UNCACHED")=="1"
FUSE_CACHED64=os.environ.get("V31_FUSE_CACHED64")=="1"
FUSE_NOSTORE=os.environ.get("V31_FUSE_NOSTORE")=="1"
PALETTE_EXT=os.environ.get("V31_PALETTE_EXT")=="1"
LIGHT_PACKED=os.environ.get("V31_LIGHT_PACKED")=="1"
LIGHT_SPLIT=os.environ.get("V31_LIGHT_SPLIT")=="1"
TEXTURE_SCHED=os.environ.get("V31_TEXTURE_SCHED")=="1"
PIPE_REORDER=os.environ.get("V31_PIPE_REORDER")=="1"
APPLY_BLOCK=os.environ.get("V31_APPLY_BLOCK")=="1"
APPLY_SPARSE2=os.environ.get("V31_APPLY_SPARSE2")=="1"
APPLY_ASM=os.environ.get("V31_APPLY_ASM")=="1"
APPLY_EARLY_RELU=os.environ.get("V31_APPLY_EARLY_RELU")=="1"
APPLY_FUSED_BLEND=os.environ.get("V31_APPLY_FUSED_BLEND")=="1"
GATHER_FAST=os.environ.get("V31_GATHER_FAST")=="1"
MUL_SAFE_SCHED=os.environ.get("V31_MUL_SAFE_SCHED")=="1"
MUL_FIX_ASM=os.environ.get("V31_MUL_FIX_ASM")=="1"
TEXTURE_V2=os.environ.get("V31_TEXTURE_V2")=="1"
TEXTURE_LUT_FOLD=os.environ.get("V31_TEXTURE_LUT_FOLD")=="1"
TEXTURE_SPLIT64=os.environ.get("V31_TEXTURE_SPLIT64")=="1"
PAINT_CDE=os.environ.get("V31_PAINT_CDE")=="1"
TEXTURE_CDE=os.environ.get("V31_TEXTURE_CDE")=="1"
CLAMP_BRANCH=os.environ.get("V31_CLAMP_BRANCH")=="1"
PACK_V2=os.environ.get("V31_PACK_V2")=="1"
PACK_U4=os.environ.get("V31_PACK_U4")=="1"
PACK_CDE=os.environ.get("V31_PACK_CDE")=="1"
PACK_DELAY=int(os.environ.get("V31_PACK_DELAY","0") or 0)
PACK_EAGER_WB=os.environ.get("V31_PACK_EAGER_WB")=="1"
INVAL_POSTFLUSH=os.environ.get("V31_INVAL_POSTFLUSH")=="1"
RSP_PROBE=os.environ.get("V31_RSP_PROBE")=="1"
WAIT_INLINE=os.environ.get("V31_WAIT_INLINE")=="1"
SCATTER_BYTE=os.environ.get("V31_SCATTER_BYTE")=="1"
SKIP_OUT_WBINV=os.environ.get("V31_SKIP_OUT_WBINV")=="1"
PIPE2=os.environ.get("V31_PIPE2")=="1"
DIRECT=os.environ.get("V31_DIRECT")=="1"
RSP_META=os.environ.get("V31_RSP_META")=="1"
PACK_TIMERS=os.environ.get("V31_PACK_TIMERS")=="1"
MOTE_SPARSE_TEX=os.environ.get("V31_MOTE_SPARSE_TEX")=="1"
MOTE_NO_FLAG=os.environ.get("V31_MOTE_NO_FLAG")=="1"
MOTE_PACKED=os.environ.get("V31_MOTE_PACKED")=="1"
RSP_OUT_WB_ONCE=os.environ.get("V31_RSP_OUT_WB_ONCE")=="1"
RSP_FAST_CACHE=os.environ.get("V31_RSP_FAST_CACHE")=="1"
RSP_SKIP_WAIT_INVAL=os.environ.get("V31_RSP_SKIP_WAIT_INVAL")=="1"
STATE_GAP=int(os.environ.get("V31_STATE_GAP","0") or 0)
MOTE_ROW_COUNTS=os.environ.get("V31_MOTE_ROW_COUNTS","")
SNAPSHOT_FUSE=os.environ.get("V31_SNAPSHOT_FUSE")=="1"
TEXTURE_SEQ=os.environ.get("V31_TEXTURE_SEQ")=="1"
PINS=os.environ.get("V31_LAYOUT_PINS")=="1"
PIPE_PROF=os.environ.get("V31_PIPELINE_PROFILE")=="1"
CPU_PROF=os.environ.get("V31_CPU_PROFILE")=="1"
fasttag=("_texfast" if TEXTURE_FAST else "")+("_paintfast" if PAINT_FAST else "")+("_packfast" if VEC2_FAST_PACK else "")+("_scfast" if VEC2_FAST_SCATTER else "")+("_macrofast" if MACRO_FAST else "")+("_teachfast" if TEACHER_FAST else "")+("_tv2" if TEACHER_V2 else "")+("_nobi" if SKIP_OUT_WBINV else "")+("_pipe2" if PIPE2 else "")+("_dscatter" if DIRECT else "")+("_rspmeta" if RSP_META else "")+("_packu4" if PACK_U4 else "")+("_packcde" if PACK_CDE else "")+("_ewb" if PACK_EAGER_WB else "")+("_pi" if INVAL_POSTFLUSH else "")+("_rspdbg" if RSP_PROBE else "")+("_packt" if PACK_TIMERS else "")+("_pcde" if PAINT_CDE else "")+("_tcde" if TEXTURE_CDE else "")+("_sp2" if APPLY_SPARSE2 else "")+("_aasm" if APPLY_ASM else "")+("_erelu" if APPLY_EARLY_RELU else "")+("_bg" if APPLY_FUSED_BLEND and GATHER_FAST else ("_fb" if APPLY_FUSED_BLEND else "")+("_gf" if GATHER_FAST else ""))+("_smtex" if MOTE_SPARSE_TEX else "")+("_snapf" if SNAPSHOT_FUSE else "")+("_tseq" if TEXTURE_SEQ else "")+("_lf" if TEXTURE_LUT_FOLD else "")+("_s64" if TEXTURE_SPLIT64 else "")+("_fuserow" if FUSE_ROW else "")+("_fusecde" if FUSE_CDE else "")+("_fbadge" if FUSE_BADGE else "")+("_badgeb" if BADGE_BOUNDED else "")+("_rspcopy" if RSP_ODD_COPY else "")+("_f64" if FUSE_64 else "")+("_fusedir" if FUSE_DIRECT else "")+("_func" if FUSE_UNCACHED else "")+("_c64" if FUSE_CACHED64 else "")+("_nost" if FUSE_NOSTORE else "")+("_palext" if PALETTE_EXT else "")+("_mnf" if MOTE_NO_FLAG else "")+("_mpk" if MOTE_PACKED else "")+("_owb" if RSP_OUT_WB_ONCE else "")+("_rspfastcache" if RSP_FAST_CACHE else "")+("_rspskipwait" if RSP_SKIP_WAIT_INVAL else "")+("_teachercde" if TEACHER_CDE else "")+("_gathercde" if GATHER_CDE else "")+(("_gap%d"%STATE_GAP) if STATE_GAP else "")+("_lpack" if LIGHT_PACKED else "")+("_tsched" if TEXTURE_SCHED else "")+("_mulsafe" if MUL_SAFE_SCHED else "")+("_asmfix" if MUL_FIX_ASM else "")
if os.environ.get("V31_COMPACT_TAGS")=="1":
 # Keep ROM names under NAME_MAX (n64.mk appends .elf.stripped) for new candidates.
 for long_tag,short_tag in (
  ("_teachfast","_tf"),("_macrofast","_mf"),("_paintfast","_pf"),
  ("_packfast","_pkf"),("_smtex","_smt"),("_snapf","_sf"),
  ("_fuserow","_fr"),("_fusecde","_fc"),("_fbadge","_bd"),
  ("_fusedir","_fd"),("_func","_uc"),("_palext","_pe"),
  ("_packcde","_pcd"),("_rspmeta","_rm"),("_dscatter","_ds"),
  ("_tv2","_t2"),("_aasm","_aa"),("_badgeb","_bb"),("_rspcopy","_oc"),
  ("_mpk","_mp"),("_owb","_ow"),("_rspfastcache","_rx"),("_rspskipwait","_sw"),
  ("_teachercde","_tcd"),("_gathercde","_gcd"),
 ):
  fasttag=fasttag.replace(long_tag,short_tag)
opt_tag=os.environ.get("V31_TAG","")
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
 rom=f"neural_life_v29_480i_{name}"+("_stg" if STG else "")+("_texcached" if TEXCACHED else "")+fasttag+opt_tag
 args=["make",f"BUILD_DIR=build/v29_480i_{name}",
       f"ROM_NAME={rom}","LIFE_SEED_PROFILE=1",
       f"LIFE_RSP_VALIDATE={oracle}","LIFE_PIPELINE_PROFILE=0",
       "LIFE_MOTE_SPARSE_CLEAR=1","LIFE_MOTE_ACTIVE_LIST=1",f"LIFE_NEURAL_LAYOUT={layout}","LIFE_CPU_PHASE_PROFILE=1","-j3"]
 flags={**base,**extra}
 if name.startswith("group4_v31"):
  flags["LIFE_VERSION_TAG"]=int(os.environ.get("V31_VERSION_TAG","31"))
 if TEXCACHED: flags["LIFE_TEX_CACHED"]=1
 if TEXTURE_FAST: flags["LIFE_TEXTURE_FAST"]=1
 if PAINT_FAST: flags["LIFE_PAINT_FAST"]=1
 if VEC2_FAST_PACK: flags["LIFE_VEC2_FAST_PACK"]=1
 if VEC2_FAST_SCATTER: flags["LIFE_VEC2_FAST_SCATTER"]=1
 if APPLY_FAST: flags["LIFE_APPLY_FAST"]=1
 if MACRO_FAST: flags["LIFE_MACRO_FAST"]=1
 if TEACHER_FAST: flags["LIFE_TEACHER_FAST"]=1
 if TEACHER_V2: flags["LIFE_TEACHER_V2"]=1
 if MOTE_INTERLEAVED: flags["LIFE_MOTE_INTERLEAVED"]=1
 if BOUND_FAST: flags["LIFE_BOUND_FAST"]=1
 if FUSE_PAINT: flags["LIFE_FUSE_PAINT"]=1
 if FUSE_ROW: flags["LIFE_FUSE_ROW"]=1
 if FUSE_CDE: flags["LIFE_FUSE_CDE"]=1
 if TEACHER_CDE: flags["LIFE_TEACHER_CDE"]=1
 if GATHER_CDE: flags["LIFE_GATHER_CDE"]=1
 if FUSE_BADGE: flags["LIFE_FUSE_BADGE"]=1
 if BADGE_BOUNDED: flags["LIFE_BADGE_BOUNDED"]=1
 if RSP_ODD_COPY: flags["LIFE_RSP_ODD_COPY"]=1
 if FUSE_64: flags["LIFE_FUSE_64"]=1
 if FUSE_DIRECT: flags["LIFE_FUSE_DIRECT"]=1
 if FUSE_UNCACHED: flags["LIFE_FUSE_UNCACHED"]=1
 if FUSE_CACHED64: flags["LIFE_FUSE_CACHED64"]=1
 if FUSE_NOSTORE: flags["LIFE_FUSE_NOSTORE"]=1
 if PALETTE_EXT: flags["LIFE_PALETTE_EXT"]=1
 if LIGHT_PACKED: flags["LIFE_LIGHT_PACKED"]=1
 if LIGHT_SPLIT: flags["LIFE_LIGHT_SPLIT"]=1
 if TEXTURE_SCHED: flags["LIFE_TEXTURE_SCHED"]=1
 if PIPE_REORDER: flags["LIFE_PIPE_REORDER"]=1
 if APPLY_BLOCK: flags["LIFE_APPLY_BLOCK"]=1
 if APPLY_SPARSE2: flags["LIFE_APPLY_SPARSE2"]=1
 if APPLY_ASM: flags["LIFE_APPLY_ASM"]=1
 if APPLY_EARLY_RELU: flags["LIFE_APPLY_EARLY_RELU"]=1
 if APPLY_FUSED_BLEND: flags["LIFE_APPLY_FUSED_BLEND"]=1
 if GATHER_FAST: flags["LIFE_GATHER_FAST"]=1
 if MUL_SAFE_SCHED: flags["LIFE_MUL_SAFE_SCHED"]=1
 if MUL_FIX_ASM: flags["LIFE_MUL_FIX_ASM"]=1
 if TEXTURE_V2: flags["LIFE_TEXTURE_V2"]=1
 if TEXTURE_LUT_FOLD: flags["LIFE_TEXTURE_LUT_FOLD"]=1
 if TEXTURE_SPLIT64: flags["LIFE_TEXTURE_SPLIT64"]=1
 if PAINT_CDE: flags["LIFE_PAINT_CDE"]=1
 if TEXTURE_CDE: flags["LIFE_TEXTURE_CDE"]=1
 if CLAMP_BRANCH: flags["LIFE_CLAMP_BRANCH"]=1
 if PACK_V2: flags["LIFE_VEC2_PACK_V2"]=1
 if PACK_U4: flags["LIFE_VEC2_PACK_U4"]=1
 if PACK_CDE: flags["LIFE_VEC2_PACK_CDE"]=1
 if PACK_DELAY: flags["LIFE_VEC2_PACK_DELAY"]=PACK_DELAY
 if PACK_EAGER_WB: flags["LIFE_VEC2_PACK_EAGER_WB"]=1
 if INVAL_POSTFLUSH: flags["LIFE_VEC2_INVAL_POSTFLUSH"]=1
 if RSP_PROBE: flags["LIFE_VEC2_RSP_PROBE"]=1
 if WAIT_INLINE: flags["LIFE_VEC2_WAIT_INLINE"]=1
 if os.environ.get("V31_BSS_PAD"): flags["LIFE_BSS_PAD"]=os.environ["V31_BSS_PAD"]
 if SCATTER_BYTE: flags["LIFE_VEC2_SCATTER_BYTE"]=1
 if SKIP_OUT_WBINV: flags["LIFE_VEC2_SKIP_OUT_WBINV"]=1
 if PIPE2: flags["LIFE_VEC2_PIPE2"]=1
 if DIRECT: flags["LIFE_VEC2_DIRECT_SCATTER"]=1
 if RSP_META: flags["LIFE_VEC2_RSP_META"]=1
 if PACK_TIMERS: flags["LIFE_PACK_TIMERS"]=1
 if MOTE_SPARSE_TEX: flags["LIFE_MOTE_SPARSE_TEX"]=1
 if MOTE_NO_FLAG: flags["LIFE_MOTE_NO_FLAG"]=1
 if MOTE_PACKED: flags["LIFE_MOTE_PACKED"]=1
 if RSP_OUT_WB_ONCE: flags["LIFE_RSP_OUT_WB_ONCE"]=1
 if RSP_FAST_CACHE: flags["LIFE_RSP_FAST_CACHE"]=1
 if RSP_SKIP_WAIT_INVAL: flags["LIFE_RSP_SKIP_WAIT_INVAL"]=1
 if STATE_GAP: flags["LIFE_STATE_GAP"]=STATE_GAP
 if MOTE_ROW_COUNTS: flags["LIFE_MOTE_ROW_COUNTS"]=MOTE_ROW_COUNTS
 if SNAPSHOT_FUSE: flags["LIFE_SNAPSHOT_FUSE"]=1
 if TEXTURE_SEQ: flags["LIFE_TEXTURE_SEQ"]=1
 if PINS: flags["LIFE_LAYOUT_PINS"]=1
 if os.environ.get("V31_BSS_PIN"): flags["LIFE_BSS_PIN"]=os.environ["V31_BSS_PIN"]
 if os.environ.get("V31_RODATA_PIN"): flags["LIFE_RODATA_PIN"]=os.environ["V31_RODATA_PIN"]
 if os.environ.get("V31_DATA_PIN"): flags["LIFE_DATA_PIN"]=os.environ["V31_DATA_PIN"]
 if PIPE_PROF: flags["LIFE_PIPELINE_PROFILE"]=1
 if os.environ.get("V31_APPLY_DENSE")=="1": flags["LIFE_APPLY_SPARSE"]=0
 if os.environ.get("V31_OPT_O3")=="1": flags["LIFE_OPT_O3"]=1
 if os.environ.get("V31_EXTRA_CFLAGS"): flags["LIFE_EXTRA_CFLAGS"]=os.environ["V31_EXTRA_CFLAGS"]
 if STG: flags.update({"LIFE_PROFILE":0,"LIFE_CPU_PHASE_PROFILE":0})
 args += [f"{k}={v}" for k,v in flags.items()]
 if STG:
  assert "LIFE_CPU_PHASE_PROFILE=1" in args
  args=[("LIFE_CPU_PHASE_PROFILE=0" if a=="LIFE_CPU_PHASE_PROFILE=1" else a) for a in args]
  args.append("LIFE_STAGE_TRACE=1")
 if CPU_PROF:
  args=[("LIFE_CPU_PHASE_PROFILE=1" if a=="LIFE_CPU_PHASE_PROFILE=0" else a) for a in args]
 # V31 only: skip empty badge bands while retaining the original CI8
 # texture path. Force rebuild because make does not track CFLAGS changes.
 if name.startswith("group4_v31"):
  args.append("LIFE_PAINT_UNBADGED_FAST=1")
  if os.environ.get("V31_NO_B") != "1": args.append("-B")
  # Exact cross-frame RSP prefetch experiment. Not promoted: steady Ares was
  # 0.76 ms/frame slower. Defaults remain byte-for-byte the physical V31 ROMs.
  if os.environ.get("V31_EXPERIMENT_OVERLAP") == "1" and not STG:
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
