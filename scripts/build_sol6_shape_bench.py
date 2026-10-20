#!/usr/bin/env python3
"""Build one create-only SOL5/SOL6 per-shape GEMV ROM; no console access."""
import argparse, hashlib, json, os, shutil, subprocess, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench')
SRC=ROOT/'benchmarks/n64/sol6_shape_bench'
FILES=[SRC/'main.c',SRC/'Makefile',ROOT/'benchmarks/n64/kernels/gemv_i4.c',ROOT/'benchmarks/n64/kernels/t64_kernels.h',ROOT/'benchmarks/n64/sol5_pipeline_v1/sol6_adapter.h',ROOT/'benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S',ROOT/'benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_sol6.S',ROOT/'benchmarks/n64/hardware_telemetry.c',ROOT/'benchmarks/n64/sc64aux.c',ROOT/'benchmarks/n64/crash_recovery.c']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--overlay',choices=['sol5','sol6'],required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 subprocess.run([str(ROOT/'scripts/check_upstream_main_only.sh')],cwd=ROOT,check=True)
 out=a.output.resolve();
 if not out.is_relative_to(PRIVATE):raise SystemExit('output must be under '+str(PRIVATE))
 out.mkdir(parents=True,exist_ok=False)
 inst=Path(os.environ.get('N64_INST',str(Path.home()/'.local/share/n64-toolchain'))).expanduser().resolve();env=dict(os.environ,N64_INST=str(inst));env['PATH']=str(inst/'bin')+os.pathsep+env.get('PATH','')
 tmpbase=Path('/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign');tmpbase.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='shape-bench-',dir=tmpbase) as td:
  work=Path(td);repo=work/'repo';repo.symlink_to(ROOT,target_is_directory=True);src=work/'src';shutil.copytree(SRC,src)
  ov=ROOT/'benchmarks/n64/sol5_pipeline_v1'/('rsp_gemv_pipeline_sol6.S' if a.overlay=='sol6' else 'rsp_gemv_pipeline_cached_wait.S');shutil.copyfile(ov,src/'rsp_gemv.S')
  
  if a.overlay=='sol6':
   with (src/'Makefile').open('a') as f:f.write('\nCFLAGS += -DSOL6_GEMV=1\n')
  env['N64_INST']=os.path.relpath(inst,work);(work/'obj').mkdir()
  subprocess.run(['make','-f','src/Makefile','-j4','PROJECT_ROOT=repo','SOURCE_DIR=src','BUILD_DIR=obj','ROM_BUILD_ID=sol6_shape_bench','N64_ROM_TITLE="T64 Shape Bench '+a.overlay.upper()+'"','all'],cwd=work,env=env,check=True)
  rom=work/'sol6_shape_bench.z64'
  if not rom.exists():raise SystemExit('ROM not produced')
  syms=subprocess.check_output([str(inst/'bin/mips64-elf-nm'),str(work/'obj/sol6_shape_bench.elf')],text=True)
  if ' rsp_gemv_text_start' not in syms:raise SystemExit('RSP ucode image missing: rsp_gemv.S was not built by the n64.mk RSP rule')
  subprocess.run(['python3',str(ROOT/'benchmarks/n64/patch_telemetry_rom_header.py'),str(rom)],check=True)
  dest=out/'sol6_shape_bench.z64';shutil.copyfile(rom,dest)
 overlay=ROOT/'benchmarks/n64/sol5_pipeline_v1'/('rsp_gemv_pipeline_sol6.S' if a.overlay=='sol6' else 'rsp_gemv_pipeline_cached_wait.S')
 manifest={'schema':'t64-sol6-shape-bench-build-v1','commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'overlay':str(overlay.relative_to(ROOT)),'overlay_sha256':sha(overlay),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in FILES},'rom_sha256':sha(dest),'data_seed':'0x6a09e667 xor shape_index*0x9e3779b9','variant':a.overlay,'physical_upload_performed':False}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n');subprocess.run(['zhash',str(dest)],check=True)
if __name__=='__main__':main()
