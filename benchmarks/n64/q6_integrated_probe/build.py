#!/usr/bin/env python3
"""HOST build provenance and deterministic ROM-region placement."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOL = Path('/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain')
SOURCES = ['main.c','contract.h','q6_contract.h','rsp_multipos_q6.S',
           'oracle_generated.h','oracle.json','generate_inputs.c','Makefile','build.py',
           'preregistration.json','preregistration.sha256','upstream_pins.json',
           'q6_expected_output_hashes.json','verify_capture.py','state_comparator.py','test_probe.py',
           'test_physical_runner.py',
           'dry_run.py','CONSOLE_RECIPE.md','run_receipt.template.json','DESIGN.md']
DEPENDENCIES = ['../rdram_ras_probe/t64_stack_entry.S','../crash_recovery.c',
                '../crash_recovery.h','../sc64aux.c','../sc64aux.h']

def sha(data): return hashlib.sha256(data).hexdigest()
def inputs():
    return {name:sha((HERE/name).read_bytes()) for name in SOURCES+DEPENDENCIES}
def identity():
    return sha(json.dumps(inputs(),sort_keys=True,separators=(',',':')).encode())
def run(*args):
    return subprocess.check_output(args,cwd=HERE,text=True).strip()
def package(src,dst):
    data=bytearray((HERE/src).read_bytes())
    if len(data)>0x100000: raise ValueError('linked ROM overlaps weight bank')
    weights=(HERE/'obj/weights.bin').read_bytes()
    if len(weights)!=16*8192: raise ValueError('weight bank length')
    data.extend(bytes(0x400000-len(data)))
    data[0x100000:0x120000]=weights
    data[0x3b:0x3e]=b'NZL'
    if data[:4]!=bytes.fromhex('80371240'): raise ValueError('not big-endian N64 ROM')
    (HERE/dst).write_bytes(data)
def receipt():
    rom=HERE/'q6_integrated.z64'; elf=HERE/'obj/q6_integrated_base.elf'
    nm=run(str(TOOL/'bin/mips64-elf-nm'),'-n',str(elf))
    symbols={line.split()[-1]:int(line.split()[0],16) for line in nm.splitlines()
             if len(line.split())==3 and all(c in '0123456789abcdefABCDEF' for c in line.split()[0])}
    if symbols['t64_stack_entry']!=0x80000400: raise ValueError('entrypoint')
    if symbols.get('end',symbols.get('_end',0xffffffff))>=0x80100000: raise ValueError('BSS/heap headroom')
    source=inputs()
    deps=[TOOL/'include/n64.mk',TOOL/'mips64-elf/lib/libdragon.a',TOOL/'mips64-elf/lib/n64.ld',TOOL/'bin/mips64-elf-gcc']
    artifacts=['q6_integrated.z64','obj/q6_integrated_base.elf','obj/q6_integrated_base.map','obj/rsp_multipos_q6.elf','obj/rsp_multipos_q6.o','obj/weights.bin']
    doc={'schema':'tensor64.q6-integrated-build.v1','domain':'HOST','data_status':'UNCLEAN',
         'independent_review':False,'calibration_eligible':False,
         'built_at_utc':datetime.now(timezone.utc).isoformat(),'source_commit':run('git','rev-parse','HEAD'),
         'build_id':identity(),'source_sha256':source,
         'toolchain_sha256':{str(p):sha(p.read_bytes()) for p in deps},
         'compiler':run(str(TOOL/'bin/mips64-elf-gcc'),'--version'),
         'artifacts':{name:{'sha256':sha((HERE/name).read_bytes()),'bytes':(HERE/name).stat().st_size} for name in artifacts},
         'symbols':{k:symbols[k] for k in ['t64_stack_entry','capture','buffers','resident','groups','metadata','outputs','end'] if k in symbols},
         'buffers_physical24':[(symbols['buffers']&0xffffff)+2048,(symbols['buffers']&0xffffff)+14336,
             symbols['resident']&0xffffff,symbols['groups']&0xffffff,symbols['metadata']&0xffffff,
             symbols['outputs']&0xffffff,symbols['capture']&0xffffff,0x180000],
         'rom_regions':{'weight_offset':0x100000,'weight_bytes':0x20000,'capture_offset':0x200000,'capture_capacity':0x100000},
         'preregistration_sha256':sha((HERE/'preregistration.json').read_bytes()),
         'flags':'-march=vr4300 -mtune=vr4300 -mabi=o64 -O2 -fno-fast-math -ffp-contract=off; RSP: -march=mips1 -mabi=32',
         'shared_tree_dirty':bool(run('git','status','--porcelain')),
         'residuals':['No console run or physical timing acceptance.',
                      'Emulator functional result is reported in the SCO-212 task report; this receipt makes no timing claim.',
                      'Nominal Count clock is uncalibrated.','Pilot only; no confirmatory confidence claim.',
                      'Policy v2 masks the MODE current-control field of every chip and RI_REFRESH bit 16, and records but does not compare REF_ROW; every other raw state bit requires equality. The first capture was rejected under policy v1 and stays rejected.',
                      'Amendment 2: the guest runs the matrix at PI DOM1 (5,4,15,0) and restores the boot timing before the end snapshot; the default-timing boot-2 result is ROM ec43f5be at commit 4c4321ca.',
                      'No independent review.','No trained model, useful-token rate or clean-data claim.']}
    (HERE/'build_receipt.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps({'domain':'HOST','rom_sha256':doc['artifacts']['q6_integrated.z64']['sha256'],'build_id':doc['build_id']}))
if __name__=='__main__':
    if sys.argv[1]=='identity': (HERE/'build_id.h').write_text('#define QI_BUILD_ID "'+identity()+'"\n')
    elif sys.argv[1]=='package': package(*sys.argv[2:])
    elif sys.argv[1]=='receipt': receipt()
    else: raise SystemExit('unknown operation')
