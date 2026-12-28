"""Run one pinned offline HVS in Ares. Stop only this subprocess."""
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
MAC = "/Volumes/NVM/T64-build/haidass-vocab-sum-20261228"
ROM = "haidass_vocab_sum.z64"
PIN = "a707b0efe92cbf5b75d52cd0e6c82eeeb0810a375c6ebf9fca3ddbb571de1b9b"
TEMPLATE = "codesign/l1-20261211/cycle-12b-20261212/specialists/image-c-sd-overlap-20261226/console-cycle-20261227/search/haidass/prefill/reuse/checkpoints/turn/optimizer/guest/ares.py"


def main():
    remote = ["fleet-ssh", "-C", MAC, "mac.local"]
    if subprocess.check_output(remote + ["zhash", ROM],text=True).split()[0] != PIN:
        raise SystemExit("wrong linked bytes")
    stop = (BASE.parents[3]/TEMPLATE).read_text()
    stop = stop.replace("haidass_acc.z64", ROM).replace("st_size<6026496", "st_size!=1228800")
    stop = stop.replace("HAC,", "HVS,").replace("cases=10", "cases=12")
    if "HVS,END,mode=fallback,cases=12,errors=0,restored=1" not in stop:
        raise SystemExit("changed Ares entry")
    subprocess.run(remote + ["python3 -B -"], input=stop.encode(), check=True)


if __name__ == "__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
