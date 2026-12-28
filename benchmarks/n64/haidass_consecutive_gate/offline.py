"""Exercise the pinned guest using only the existing project Ares driver."""
import argparse
from pathlib import Path
import subprocess

ROM="haidass_consecutive_gate.z64"
SIZE=2572288
PIN="932897a46683a8c7c0fa9fc8cf9d9db416228d64eb0dfb4598e864426b45770b"
CLI=["fleet-ssh","-C","/Volumes/NVM/T64-build/haidass-consecutive-gate-20261228","mac.local"]


def ares(here):
    if subprocess.check_output(CLI+["zhash",ROM],text=True).split()[0]!=PIN:
        raise SystemExit("different ROM")
    template=here.parents[6]/"reuse/checkpoints/turn/optimizer/guest/ares.py"
    stream=template.read_text().replace("haidass_acc.z64",ROM).replace("HAC,","HCG,")
    stream=stream.replace("st_size<6026496",f"st_size!={SIZE}").replace("cases=10","cases=14")
    assert "HCG,END,mode=fallback,cases=14,errors=0,restored=1" in stream
    with (here/"ares.log").open("xb") as log:
        subprocess.run(CLI+["python3 -B -"],input=stream.encode(),stdout=log,check=True)


if __name__=="__main__":
    from codesign.event_sim.haidass_qkv_reuse import ROOT
    here=Path(__file__).resolve().parents[4]/ROOT/"row-pair/active/sweep/consecutive/guest"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ares",action="store_true",required=True)
    parser.parse_args()
    ares(here)

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.169
