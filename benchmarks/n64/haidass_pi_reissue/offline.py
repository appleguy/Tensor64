"""Run only this pinned guest via the Haidass Mac Pro Ares driver."""
import argparse
from pathlib import Path
import subprocess

ROM = "haidass_pi_reissue.z64"
SIZE = 6324224
PIN = "78e642d9cd8b1324976679c658a2ecaba987c1ebb25c12da98b65761b4ab7b5f"
CLI = ["fleet-ssh", "-C", "/Volumes/NVM/T64-build/haidass-pi-reissue-20261228", "mac.local"]
HERE = Path(__file__).resolve().parents[4] / (
    "codesign/l1-20261211/cycle-12b-20261212/specialists/image-c-sd-overlap-20261226/"
    "console-cycle-20261227/search/haidass/decode/reissue-20261228/guest")


def ares():
    if subprocess.check_output(CLI+["zhash",ROM],text=True).split()[0] != PIN:
        raise SystemExit("unexpected pin")
    template = HERE.parents[2]/"prefill/reuse/checkpoints/turn/optimizer/guest/ares.py"
    stream = template.read_text().replace("haidass_acc.z64", ROM).replace("HAC,", "HPI,")
    stream = stream.replace("st_size<6026496", f"st_size!={SIZE}").replace("cases=10","cases=28")
    assert "HPI,END,mode=fallback,cases=28,errors=0,restored=1" in stream
    with (HERE/"ares.log").open("xb") as log:
        subprocess.run(CLI+["python3 -B -"], input=stream.encode(), stdout=log, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ares", action="store_true", required=True)
    parser.parse_args()
    ares()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203
