#!/bin/zsh
set -e
cd /Volumes/sNVM/workspaces/Tensor64/repo/experiments/neural_life
export N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export PATH=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin:$PATH
export V31_TEX_CACHED=1 V31_TEXTURE_FAST=1 V31_PAINT_FAST=1 V31_VEC2_FAST_PACK=1 V31_VEC2_FAST_SCATTER=1 V31_APPLY_FAST=1 V31_APPLY_BLOCK=1 V31_APPLY_EARLY_RELU=1 V31_APPLY_SPARSE2=1 V31_MACRO_FAST=1 V31_TEACHER_FAST=1 V31_MOTE_INTERLEAVED=1 V31_PIPE_REORDER=1 V31_TEXTURE_V2=1 V31_CLAMP_BRANCH=1 V31_PACK_V2=1 V31_PACK_CDE=1 V31_PACK_EAGER_WB=1 V31_WAIT_INLINE=1 V31_SKIP_OUT_WBINV=1 V31_DIRECT=1 V31_RSP_META=1 V31_PIPELINE_PROFILE=1 V31_BSS_PAD="${V31_BSS_PAD:-0x1840}" V31_MOTE_SPARSE_TEX=1 V31_TEXTURE_SEQ=1 V31_FUSE_ROW=1 V31_FUSE_CDE=1 V31_FUSE_BADGE=1 V31_FUSE_64=1 V31_FUSE_DIRECT=1 V31_PALETTE_EXT=1 V31_LIGHT_PACKED=1 V31_MUL_SAFE_SCHED=1 V31_MUL_FIX_ASM=1 V31_EXTRA_CFLAGS=-mno-fix4300
export V31_STAGE_TRACE=1 V31_NO_B=1 V31_LAYOUT_PINS=1
export V31_RODATA_PIN="${V31_RODATA_PIN:-0x80027000}" V31_DATA_PIN="${V31_DATA_PIN:-0x8002d7f0}" V31_BSS_PIN="${V31_BSS_PIN:-0x800300c0}"
export V31_TAG="${V31_TAG:-_cand}"
touch main.c
python3 build_v29_cpu.py > /tmp/build_life.out 2>&1 || { tail -40 /tmp/build_life.out; exit 1; }
tail -1 /tmp/build_life.out | tee /tmp/build_life.last.json
python3 - <<'PY'
import json,glob,os,subprocess,time
j=json.loads(open('/tmp/build_life.last.json').read())
rom=j['rom']
elfs=glob.glob('build/v29_480i_group4_v31/*.elf')
elf=os.path.join('build/v29_480i_group4_v31',rom[:-4]+'.elf')
if not os.path.exists(elf):
    elf=max(elfs,key=os.path.getmtime)
dis='/tmp/life_cand.dis'
with open(dis,'w') as f:
    subprocess.run(['mips64-elf-objdump','-d',elf],stdout=f,check=True)
print('ELF',elf)
subprocess.run(['python3','/Volumes/sNVM/Runtime/OpenCode/scratch/scan_mul_erratum.py',dis],check=False)
PY
