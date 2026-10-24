"""Parity: `lshband verify` Jaccard vs g2_dedup_v2.jaccard_batch (Python reference) on a sample. Usage: test_verify_parity.py BIN RUSTBIN SCRATCH SRC LIST [N] [SAMPLE]"""
import json, random, subprocess, sys, tempfile, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import g2_dedup_v2 as ref
bin_, rust, scratch, src, lst = sys.argv[1:6]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 6
K = int(sys.argv[7]) if len(sys.argv) > 7 else 300
names = open(lst).read().split()[:N]
sizes = [len(np.load(Path(scratch) / (n + ".npz"))["off"]) for n in names]
base = np.cumsum([0] + sizes)
offs = [np.load(Path(scratch) / (n + ".npz"))["off"] for n in names]
def row(p):
    fi = int(np.searchsorted(base, p, side="right") - 1)
    with open(Path(src) / names[fi], "rb") as f:
        f.seek(int(offs[fi][p - base[fi]])); return json.loads(f.readline())["text"]
with tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as d:
    lf = Path(d) / "l.txt"; lf.write_text("\n".join(names))
    subprocess.run([bin_, "band", "-scratch", scratch, "-list", str(lf), "-out", d], check=True, capture_output=True)
    subprocess.run([bin_, "verify", "-scratch", scratch, "-list", str(lf), "-src", src, "-lsh", d, "-binary", rust, "-out", d + "/j.npy"], check=True, capture_output=True)
    j = np.load(d + "/j.npy"); nd = np.load(d + "/near_dup.npy"); cn = np.load(d + "/canon_near.npy")
    cand = np.nonzero(nd)[0]
    assert len(j) == len(cand)
    idx = random.Random(1).sample(range(len(cand)), min(K, len(cand)))
    want = ref.jaccard_batch([(row(int(cand[i])), row(int(cn[cand[i]]))) for i in idx])
    bad = [(i, j[i], w) for i, w in zip(idx, want) if j[i] != w]
    assert not bad, bad[:5]
print("VERIFY PARITY OK", len(cand), "candidates, sample", len(idx))
