"""CPU-only scaled MinHash index of the actual 2K bins, including validation."""
import argparse
import ctypes as C
import json
import os
import sys
from pathlib import Path

import numpy as np

U64 = C.c_uint64
PTR = C.c_void_p


def library(path):
    lib = C.CDLL(str(Path(path).resolve()))
    lib.index_bin.argtypes = [C.c_char_p, PTR, U64, C.POINTER(U64), C.POINTER(U64)]
    lib.score.argtypes = [PTR, C.c_size_t, PTR, PTR, U64, PTR]
    lib.score.restype = None
    return lib


def build(src, work, lib, power):
    if sys.byteorder != "little":
        raise ValueError("requires a little-endian host")
    work.mkdir(parents=True, exist_ok=True)
    index = work / "reference-sketch.bin"
    staging = index.with_suffix(".partial")
    files = []
    for meta_path in sorted(src.glob("meta-*.json")):
        meta = json.loads(meta_path.read_text())
        for role in ("train", "val"):
            path = src / meta[role + "_file"]
            size = path.stat().st_size
            count = meta[role + "_tokens"]
            if size != count * 2 or meta["eos"] != 0:
                raise ValueError(f"bin metadata mismatch {path}")
            files.append((path, count))
    if not files:
        raise ValueError("empty base bin directory")
    bits = np.memmap(staging, dtype=np.uint8, mode="w+", shape=(2**(power-3),))
    manifest = []
    for path, expected in files:
        tokens, samples = U64(), U64()
        stamp = path.stat().st_mtime_ns
        rc = lib.index_bin(os.fsencode(path), bits.ctypes.data, 2**power-1,
                           C.byref(tokens), C.byref(samples))
        if rc or tokens.value != expected or path.stat().st_mtime_ns != stamp:
            raise ValueError(f"index scan failed {path} rc={rc} tokens={tokens.value}")
        manifest.append(dict(path=str(path), tokens=tokens.value,
                             sampled_positions=samples.value, mtime_ns=stamp))
        print(path.name, tokens.value, samples.value, flush=True)
    bits.flush()
    os.replace(staging, index)
    (work / "reference-sketch.json").write_text(json.dumps(dict(power=power, files=manifest), indent=2))


class Sketch:
    def __init__(self, work, lib):
        meta = json.loads((work / "reference-sketch.json").read_text())
        self.lib = lib
        self.mask = 2**meta["power"] - 1
        self.base = np.memmap(work / "reference-sketch.bin", dtype=np.uint8, mode="r")
        if self.base.size * 8 != self.mask + 1:
            raise ValueError("incomplete index")
        self.accepted = np.zeros_like(self.base, subok=False)
        self.result = np.zeros(3, dtype=np.uint32)

    def score(self, ids):
        ids = np.asarray(ids, dtype="<u2")
        self.lib.score(ids.ctypes.data, len(ids), self.base.ctypes.data,
                       self.accepted.ctypes.data, self.mask, self.result.ctypes.data)
        return tuple(map(int, self.result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("library")
    p.add_argument("--power", type=int, default=34)
    args = p.parse_args()
    build(args.base, args.work, library(args.library), args.power)
