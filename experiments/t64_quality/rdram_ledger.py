#!/usr/bin/env python3
"""Parse N64 linker-map boundary and reconcile separately documented arena figures.

Linker-map static addresses are build facts, while runtime heap observations
are explicitly attributed to emulator telemetry and are not physical-console proof.
"""
import argparse
import json
import re
from pathlib import Path

BASE=0x80000000
BANK1=0x80400000
TOP=0x80800000

def parse_map(path):
    text=Path(path).read_text(errors='replace')
    match=re.findall(r'^\s*(0x[0-9a-fA-F]+)\s+__bss_end\s*=\s*\.',text,re.M)
    if len(match)!=1:raise ValueError(f'expected one __bss_end, found {len(match)}')
    end=int(match[0],16)
    if not BASE<end<BANK1:raise ValueError('unexpected static ELF extent')
    return {'static_end_hex':hex(end),'static_footprint_bytes':end-BASE,'bank0_remaining_after_static_bytes':BANK1-end}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map',type=Path,default=Path('benchmarks/n64/build/t64_q1.map'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=parse_map(a.map)
    r.update({'classification':'LINKER_MAP_FACT_PLUS_PRIOR_EMULATOR_OBSERVATION','physical_hardware_acceptance':False,'device1_bytes':TOP-BANK1,'device1_streaming_slabs_bytes':2862080,'device1_remaining_after_slabs_and_guard_bytes':1070080,'device1_guard_bytes':262144,'previous_ares_heap_break_hex':'0x8016e000','previous_ares_free_after_slabs_bytes':3765248,'caveats':['Linker map is a build artifact, not runtime heap high-water','Ares heap break comes from prior documented emulator run, not this execution','Physical SC64 reboot/capture for new arena is still unverified','T64-CS hybrid memory must be separately measured; Q1 arena is not the hybrid allocation']})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
