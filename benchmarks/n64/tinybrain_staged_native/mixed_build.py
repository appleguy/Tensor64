"""Two verified staged images and the paired gate/up schedule with native down."""
from pathlib import Path
import subprocess
import sys
import build

def verified(p, identity):
    if subprocess.check_output(["zhash",str(p)],text=True).split()[0]!=identity:
        raise ValueError(str(p))
    return p.read_text()

def configure():
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-mixed-20261228"
    build.NAME="tinybrain_staged_mixed"
    build.REF="18b26788945646a08957272f36c129132f2077f7"
    build.TRANSPORT="588cf7a21d703336515dde6b0e733244e3548367"
    build.CONTROLLER="420e0facaea2b86bcbe7e974080d40cab18143b6"
    build.EXTRA["v8_lookup_generated.h"]=verified(Path("/Volumes/sNVM/agent-work/v8_lookup_generated.h"),
        "a252c6b17340ad5032a066a5769344b7724c0efa47ef9baab6a6352afc5955f0")
    plan=verified(build.N64.parents[2]/"lead/packed-executor-20261228/linked.inc",
        "2e1370b69c8bf6139ee543b67791677494e250043a4950e3e94954598b20efda")
    build.EXTRA["linked.inc"]=plan.replace('#include "v8_executor.h"','')

if __name__=="__main__":
    configure()
    {"build":lambda:build.build(mixed=True),"ares":lambda:build.ares("TBMG")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
