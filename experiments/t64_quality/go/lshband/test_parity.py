"""Parity: lshband vs the numpy block of g2_dedup_v2.py on the first N files of a list. Usage: test_parity.py BIN SCRATCH LIST [N]"""
import subprocess, sys, tempfile, numpy as np
from pathlib import Path
bin_, scratch, lst = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 8
names = open(lst).read().split()[:N]
sig = np.concatenate([np.load(scratch / (n + ".npz"))["sig"] for n in names])
exh = np.concatenate([np.load(scratch / (n + ".npz"))["ex"] for n in names])
n = len(exh)
_, first = np.unique(exh, return_index=True)
exact_dup = np.ones(n, bool); exact_dup[first] = False
canon_exact = np.full(n, -1, np.int64)
u, fi, inv = np.unique(exh, return_index=True, return_inverse=True)
canon_exact[:] = fi[inv]
sv = np.nonzero(~exact_dup)[0]
S = sig[sv]
dup = np.zeros(len(sv), bool); canon = np.full(len(sv), -1, np.int64)
for b in range(S.shape[1]):
    u, fb, inv = np.unique(S[:, b], return_index=True, return_inverse=True)
    mask = np.ones(len(sv), bool); mask[fb] = False
    dup |= mask
    rep = fb[inv]
    m = mask & ((canon < 0) | (rep < canon)); canon[m] = rep[m]
near_dup = np.zeros(n, bool); near_dup[sv[dup]] = True
canon_near = np.full(n, -1, np.int64); canon_near[sv[dup]] = sv[canon[dup]]
with tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as d:
    lf = Path(d) / "list.txt"; lf.write_text("\n".join(names))
    r = subprocess.run([bin_, "band", "-scratch", str(scratch), "-list", str(lf), "-out", d], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for nm, ref in [("exact_dup", exact_dup), ("canon_exact", canon_exact), ("near_dup", near_dup), ("canon_near", canon_near)]:
        got = np.load(Path(d) / (nm + ".npy"))
        assert got.dtype == ref.dtype and got.shape == ref.shape and (got == ref).all(), nm
print("PARITY OK", n, "docs; exact", int(exact_dup.sum()), "near", int(near_dup.sum()))
