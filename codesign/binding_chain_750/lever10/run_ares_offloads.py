#!/usr/bin/env python3
"""Exact real SFT-A T75 replay, opt-in Ares integer offloads, never SC64.

This is a host-side e2e replay with actual linked RSP kernel instructions,
not a claim that a complete N64 ROM has run in Ares or that full FP32 stages
have moved to the RSP. Only local shadow source is edited.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STAGED=ROOT/'codesign/binding_chain_750/lever3/rom-on/g5l2'
SRC=STAGED/'source/benchmarks/n64/e2e_decoder_v1'
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom')
MODE={'off':0,'expert':1,'quant':2,'both':3}


def once(text,old,new):
    if text.count(old)!=1:raise RuntimeError(f'source drift at {old[:75]} count={text.count(old)}')
    return text.replace(old,new,1)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=MODE,default=None)
    p.add_argument('--g3-rsp-expert-ffn',action='store_true',
                   help='opt in to integer-only expert Q6 unpack, NOT FP32 SwiGLU')
    p.add_argument('--g3-rsp-norm-quant',action='store_true',
                   help='opt in to integer-only quant sums, NOT FP32 norm/round')
    a=p.parse_args()
    if a.mode is not None and (a.g3_rsp_expert_ffn or a.g3_rsp_norm_quant):
        p.error('choose either --mode or individual default-off flags')
    mode_name=a.mode or ('both' if a.g3_rsp_expert_ffn and a.g3_rsp_norm_quant
        else 'expert' if a.g3_rsp_expert_ffn else 'quant' if a.g3_rsp_norm_quant
        else 'off')
    mode=MODE[mode_name]
    shadow=HERE/('shadow-'+mode_name)
    shadow.mkdir(exist_ok=True)
    original=(SRC/'e2e_core.c').read_text()
    core=original
    if mode:
        core=once(core,'#include "../kernels/utils.c"',
                  '#include "../kernels/utils.c"\n#include "offload_probe.h"')
        core=once(core,'    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;',
                  '    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;\n    l10_pos=s->pos;')
    if mode & 2:
        norm=(STAGED/'source/benchmarks/n64/kernels/norm_quant.c').read_text()
        a1,b1=norm.split('bool t64_norm_quant(',1)
        b1=once(b1,'            sum += (int32_t)(a0 + a1 + a2 + a3);',
                '            /* RSP QuantSums_Run writes q->sums before use. */')
        # Quant/FP32 calculations still occur on the CPU in the same order.
        (shadow/'norm_quant.c').write_text(a1+'bool t64_norm_quant('+b1)
        core=once(core,'#include "../kernels/norm_quant.c"',
                  '#include "'+str(shadow/'norm_quant.c')+'"')
    (shadow/'e2e_core.c').write_text(core)
    flags=['-O2','-std=c11','-fno-fast-math','-ffp-contract=off',
           '-DE_F_CFG=704','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2',
           '-DX5V6_MOE_E=10','-DX5V6_MOE_EXPERT=640','-DX5V6_MOE_ROUTER_GEMV=1',
           '-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256',
           '-DT64_L10_MODE='+str(mode)]
    binary=shadow/'host-t75'
    command=['cc',*flags,'-I'+str(SRC),'-I'+str(HERE),
             '-I'+str(STAGED/'source/benchmarks/n64/kernels'),
             str(SRC/'host_engram_replay.c'),str(shadow/'e2e_core.c')]
    if mode:command += [str(HERE/'libares_offloads.dylib'),'-Wl,-rpath,'+str(HERE)]
    command += ['-lm','-o',str(binary)]
    compile=subprocess.run(command,capture_output=True,text=True)
    (shadow/'compile.log').write_text(compile.stdout+compile.stderr)
    if compile.returncode:
        raise RuntimeError('host replay compile failed: '+compile.stderr[-2500:])
    cmd=[str(binary),str(STAGED/'oracle/weights_full.bin'),str(STAGED/'oracle/prompts.bin'),
         str(STAGED/'engram_kv_fused.bin'),str(STAGED/'engram_norms.bin'),
         str(PRIVATE/'exp-e1/sol11_bank.bin'),str(STAGED/'oracle/moe_experts.bin')]
    env=dict(os.environ,T64_G3_ASSETS=str(STAGED/'build/obj/fsroot'),
         T64_L10_IMEM=str(HERE/'rsp_offloads.imem'),T64_L10_DMEM=str(HERE/'rsp_offloads.dmem'))
    with (shadow/'host-t75.txt').open('w') as out,(shadow/'host-t75.err').open('w') as err:
        result=subprocess.run(cmd,stdout=out,stderr=err,env=env)
    actual=(shadow/'host-t75.txt').read_text().splitlines()
    ref=(PRIVATE/'expected-t75.txt').read_text().splitlines()
    logs=(shadow/'host-t75.err').read_text()
    match=re.search(r'L10_ARES_RECEIPT mode=(\d+) expert=(\d+) quant=(\d+) expert_cycles=(\d+) quant_cycles=(\d+) expert_instructions=(\d+) quant_instructions=(\d+) expert_dmas=(\d+) quant_dmas=(\d+) expert_dma_bytes=(\d+) quant_dma_bytes=(\d+) expert_128=(\d+) quant_128=(\d+) errors=(\d+)',logs)
    stats={x:int(v) for x,v in zip(('mode','expert','quant','expert_cycles','quant_cycles',
             'expert_instructions','quant_instructions','expert_dmas','quant_dmas',
             'expert_dma_bytes','quant_dma_bytes','expert_128','quant_128','errors'),match.groups())} if match else {}
    receipt={'schema':'t64-lever10-ares-partial-int-offload-real-t75-v1','mode':mode_name,
        'source_sha256':sha(shadow/'e2e_core.c'),'overlay_text_sha256':sha(HERE/'rsp_offloads.imem'),
        'overlay_dmem_sha256':sha(HERE/'rsp_offloads.dmem'),
        'ares_library_sha256':sha(HERE/'libares_offloads.dylib') if mode else None,
        'rom_executed_in_ares':False,'rsp_linked_instructions_executed':bool(stats),
        't75_full_crc_exact':sum(x==y for x,y in zip(actual,ref)),
        't75_output_lines':len(actual),'t75_expected_lines':len(ref),
        'returncode':result.returncode,'ares':stats,
        'cpu_fp32_retained':True,'sc64_touched':False}
    (HERE/('ARES_'+mode_name.upper()+'.json')).write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    ok=(result.returncode==0 and len(actual)==len(ref)==128 and actual==ref)
    if mode:
        ok &= bool(match) and stats['errors']==0 and stats['expert_128']==1 and stats['quant_128']==1
        if mode&1:ok &= stats['expert']==128*40
        if mode&2:ok &= stats['quant']==128*41
    print(json.dumps(receipt,indent=2,sort_keys=True),flush=True)
    if not ok:raise SystemExit(1)

if __name__=='__main__': main()
