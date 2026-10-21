#!/usr/bin/env python3
"""Run the Rust G2 pass-A kernel and materialize Python-compatible scratch arrays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("T64_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "experiments" / "t64_quality"))
import g2_dedup_v2 as reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4, help="maximum concurrent pass-A files")
    ap.add_argument("--limit-rows", type=int, default=0)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.threads < 1:
        raise SystemExit("--threads must be >= 1")
    a.scratch.mkdir(parents=True, exist_ok=True)
    coeff = a.scratch / "rust_coefficients.json"
    coeff.write_text(json.dumps({"a": [int(x) for x in reference._A], "b": [int(x) for x in reference._B]}))
    def run_file(name: str) -> tuple[str, Path]:
        target = a.scratch / f"{name}.npz"
        prefix = a.scratch / f"{name}.rust"
        if target.exists():
            raise SystemExit(f"refusing to overwrite scratch array: {target}")
        cmd = [str(a.binary), "g2-pass-a", "1", str(coeff), str(a.src / name), str(prefix), str(a.limit_rows)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return name, prefix

    with ThreadPoolExecutor(max_workers=min(a.threads, len(a.files))) as pool:
        outputs = list(pool.map(run_file, a.files))

    for name, prefix in outputs:
        target = a.scratch / f"{name}.npz"
        sig_path = Path(str(prefix) + ".sig.bin")
        ex_path = Path(str(prefix) + ".ex.bin")
        off_path = Path(str(prefix) + ".off.bin")
        n = ex_path.stat().st_size // 8
        sig = np.fromfile(sig_path, dtype="<u8").reshape(n, 14)
        ex = np.fromfile(ex_path, dtype="<u8")
        off = np.fromfile(off_path, dtype="<u8")
        if len(sig) != n or len(off) != n:
            raise RuntimeError(f"misaligned Rust sidecars for {name}")
        np.savez(target, sig=sig, ex=ex, off=off)
        sig_path.unlink(); ex_path.unlink(); off_path.unlink()
    coeff.unlink()


if __name__ == "__main__":
    main()
