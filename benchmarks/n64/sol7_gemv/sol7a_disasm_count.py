#!/usr/bin/env python3
"""Count actual assembled SOL7-A RSP tile instructions; no hardware access.
Usage: python3 sol7a_disasm_count.py path/to/rsp_sol7a_full_matrix.elf
Counts COP2 VU arithmetic vs SU load/store scalar instructions.
This is a lower bound on issue cycles, not a cycle-accurate RSP simulator.
"""
import argparse
from collections import Counter
import re
import subprocess
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("elf",type=Path)
p.add_argument("--objdump",default="/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-objdump")
args=p.parse_args()
txt=subprocess.check_output([args.objdump,"-d",str(args.elf)],text=True)
def sym(s):
    x=re.search(r"(?m)^([a-f0-9]{8}) <"+re.escape(s)+r">:",txt)
    if not x:raise SystemExit("missing RSP symbol: "+s)
    return int(x.group(1),16)
start,end=sym("F7_TILE_COMPUTE"),sym("Sol7a_Full")
assert end>start and (end-start)%4==0
word=[]
for m in re.finditer(r"(?m)^([a-f0-9]{8}):\s+([a-f0-9]{8})\s",txt):
    addr=int(m.group(1),16)
    if start<=addr<end:word.append(int(m.group(2),16))
assert len(word)==(end-start)//4
vu=[w for w in word if (w>>26)==0x12 and (w>>25)&1]
su=[w for w in word if w not in vu]
load=sum((w>>26)==0x32 for w in su)
store=sum((w>>26)==0x3a for w in su)
peak=62.5*512/len(vu)
print(f"HOST disassembly ELF={args.elf} tile_bytes={end-start} instructions={len(word)} "
      f"VU_arithmetic={len(vu)} SU={len(su)} SU_vector_load={load} "
      f"SU_vector_store={store}")
print(f"ANALYTIC lower_bound_issue_cycles_per_512MAC={len(vu)} "
      f"idealized_VU_only_MMACs={peak:.3f} "
      f"target_cycles_at_181_MMACs={62.5*512/181:.3f} "
      f"residual_budget_cycles={62.5*512/181-len(vu):.3f}")
print("HOST VU funct counts:",dict(sorted(Counter(w&63 for w in vu).items())))
assert len(vu)==164 and load==50 and store==3, "Assembly changed; regenerate analysis"
