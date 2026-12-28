"""Run a linked safety audit and the no-SC64 Ares functional probe."""
import subprocess
import sys
from build import PIN, ROM, blob, once

AUDIT_BASE = "d5a09daaa5610bbcf9c983afeb90da94c3cdc30a"

EXTRA = r'''
fast=routine("fast_transfer")
idle=routine("profile_pi_idle")
pi=routine("staged_pi")
assert "staged_pi" in fast and "dma_read_raw_async" in pi
assert "profile_pi_idle" in pi and "t64_pi_set" not in pi
assert "fast_transfer" in routine("staged") and "staged_pi" in routine("staged")
assert re.search(r"\bmfc0\s+\w+,c0_count",idle)
assert b"T64STF,FAST," in rom and b"T64STF,IMAGE," in rom
for name in ("fast_transfer","staged_pi","profile_pi_idle"):
    code=[m.groups() for line in routine(name).splitlines()
          if (m:=re.match(r"\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+(.*)",line))]
    reads=[i for i,(_,op) in enumerate(code) if "mfc0" in op and "c0_count" in op]
    for i in reads:
        assert [word for word,_ in code[i+1:i+5]]==["00000000"]*4,(name,i)
    assert reads, name
    print(f"{name}_hardened_count_reads={len(reads)}")
print("common_paired_pi=1 image_gate=1 fast_only_staged=1")
'''


if __name__=="__main__":
    scope={"__name__":"pinned_stage_audit"}
    prior=blob(AUDIT_BASE,"tinybrain_stage/verify.py")
    exec(prior[prior.index("AUDIT ="):prior.index('if __name__=="__main__":')],scope)
    mode=sys.argv[1]
    code=(scope[mode.upper()]
          .replace("tinybrain_stage", "tinybrain_stage_fast")
          .replace("T64STG", "T64STF")
          .replace("T64 SD Stage","T64 SD Stage FAST"))
    if mode=="audit":
        code += EXTRA
    else:
        code=once(code,"FALLBACK,n=3,","FALLBACK,n=15,")
    subprocess.run(["fleet-ssh","-C",PIN,"mac.local","python3","-B","-",
                    "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"],
                   input=code,text=True,check=True)
