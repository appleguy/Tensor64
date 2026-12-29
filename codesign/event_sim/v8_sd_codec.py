"""Lossless V8 traffic study on original, read-only publisher tensors.

Run with benchmarks/n64/tinybrain and codesign/event_sim on PYTHONPATH.
Pass a saved packed schedule with native_routes. Only aggregates leave the host.
"""
import argparse
import bisect
import ctypes as ct
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
if __package__:
    from . import v8_sd_answer as native
    from .v8_sd_scatter import requests, replay, LBA
else:
    import v8_sd_answer as native
    from v8_sd_scatter import requests, replay, LBA

SECTOR = native.SECTOR
WIDTH = {"Q4_K": 144, "Q6_K": 210, "Q8_0": 34, "F32": 4}
EXPERT = {"gate", "up", "down"}


def sector(n):
    return (n + SECTOR - 1) // SECTOR * SECTOR


class Zstd:
    def __init__(self):
        self.lib = ct.CDLL("libzstd.so.1")
        self.lib.ZSTD_versionString.restype = ct.c_char_p
        for name in ("ZSTD_compress", "ZSTD_decompress"):
            fn = getattr(self.lib, name)
            fn.restype = ct.c_size_t
            fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
        self.lib.ZSTD_compress.argtypes += [ct.c_int]

    def measure(self, raw):
        data = ct.create_string_buffer(len(raw) * 2 + 1024)
        out = ct.create_string_buffer(len(raw))
        n = self.lib.ZSTD_compress(data, len(data), raw, len(raw), 3)
        if (n > len(data) or self.lib.ZSTD_decompress(out, len(raw), data, n) != len(raw)
                or out.raw != raw):
            raise ValueError("bad Zstandard frame")
        return n


def entropy_bits(symbols):
    counts = np.bincount(symbols.ravel())
    counts = counts[counts != 0]
    return float(np.sum(counts * np.log2(symbols.size / counts)))


def planes(blocks, kind):
    """One symbol per byte and a bit-exact inverse, including all scale bytes."""
    restored = np.empty_like(blocks)
    if kind == "Q4_K":
        meta, payload = blocks[:, :16], blocks[:, 16:]
        codes = np.stack((payload & 15, payload >> 4), axis=-1)
        restored[:, :16] = meta
        restored[:, 16:] = codes[:, :, 0] | (codes[:, :, 1] << 4)
    elif kind == "Q6_K":
        lo = blocks[:, :128].reshape(-1, 2, 2, 32)
        hi = blocks[:, 128:192].reshape(-1, 2, 1, 32)
        meta = blocks[:, 192:]
        shifts = np.arange(4, dtype=np.uint8)[:, None] * 2
        codes = np.concatenate((lo & 15, lo >> 4), axis=2) | (((hi >> shifts) & 3) << 4)
        restored[:, :128] = ((codes[:, :, :2] & 15) | (codes[:, :, 2:] << 4)).reshape(-1, 128)
        restored[:, 128:192] = np.bitwise_or.reduce((codes >> 4) << shifts, axis=2).reshape(-1, 64)
        restored[:, 192:] = meta
    elif kind == "Q8_0":
        meta, codes = blocks[:, :2], blocks[:, 2:]
        restored[:, :2], restored[:, 2:] = meta, codes
    else:
        meta, codes = blocks, blocks[:, :0]
        restored[:] = meta
    if not np.array_equal(restored, blocks):
        raise ValueError("field inverse failed")
    return meta, codes


def center(data, kind):
    """One tag bit per four codes. Drop a redundant top bit in all four or none.

    Q4_K groups are two native bytes, Q6_K groups one high-plane byte.
    Only the variable region changes. All remaining bytes are literals.
    """
    if kind == "Q4_K":
        pair = data[:, 16:].reshape(-1, 2)
        flag = np.all(((pair ^ (pair >> 1)) & 0x44) == 0x44, axis=1)
        small = pair[flag] & 0x77
        rebuilt = small | (~(small << 1) & 0x88)
        raw = pair
    elif kind == "Q6_K":
        raw = data[:, 128:192].ravel()
        flag = ((raw ^ (raw >> 1)) & 0x55) == 0x55
        small = raw[flag] & 0x55
        rebuilt = small | (~(small << 1) & 0xaa)
    else:
        return data.nbytes, 0, 0
    if not np.array_equal(rebuilt, raw[flag]):
        raise ValueError("bad center group")
    hits = int(flag.sum())
    return math.ceil((8 * data.nbytes + flag.size - 4 * hits) / 8), hits, flag.size


def price(chunk, block_start, kind, zstd, limit=None):
    """Do not cross a staged transaction. Literal edges cover incomplete blocks."""
    width = WIDTH[kind]
    start = block_start if block_start >= 0 else block_start % width
    n = max(0, ((len(chunk) if limit is None else limit) - start) // width)
    if n == 0:
        start = 0
    end = start + n * width
    body = np.frombuffer(chunk[start:end], dtype=np.uint8).reshape(n, width)
    meta, codes = planes(body, kind)
    edges = len(chunk) - body.nbytes
    h = entropy_bits(codes)
    h_meta = sum(entropy_bits(row) for row in meta.T)
    center_size, hits, groups = center(body, kind)
    split = chunk[:start] + meta.T.tobytes() + codes.tobytes() + chunk[end:]
    raw_z = zstd.measure(chunk)
    field_z = zstd.measure(split)
    # One independent 8-byte record header including format, edge length and byte count.
    # A raw fallback is identified in the external extent index.
    def billed(size):
        return min(len(chunk), sector(size + 8))
    return Counter(raw=len(chunk), frames=1, edges=edges, symbols=codes.size,
                   metadata=meta.nbytes, code_bits=h, meta_bits=h_meta,
                   oracle=billed(math.ceil((h + h_meta) / 8) + edges),
                   code_only=billed(math.ceil(h / 8) + meta.nbytes + edges),
                   zstd=billed(raw_z), fields=billed(field_z),
                   center=billed(center_size + edges), hits=hits, groups=groups)


def verify_scatter(schedule, manifest, blocks):
    """Resolve DMA words against publisher views, then reassemble each byte range."""
    bases = [at for at, _ in blocks]
    def read(at, size):
        result = bytearray()
        while len(result) < size:
            index = bisect.bisect_right(bases, at) - 1
            base, data = blocks[index]
            part = memoryview(data)[at-base:at-base+size-len(result)]
            if not part:
                raise ValueError("range exceeds original mapping")
            result.extend(part)
            at += len(part)
        return result
    totals, backing = Counter(), {}
    def callback(req, ops, trim, hit):
        for sd, _ in ops:
            if sd is None:
                continue
            _, dst, count, lba = sd
            data = memoryview(read((lba-LBA)*512, count))
            for i in range(0,count,512):
                backing[dst+i] = data[i:i+512]
        landing = bytearray()
        for _, (addr, offset, length) in ops:
            if len(landing) != offset:
                raise ValueError("gap in PI output")
            start = addr-0x10000000
            for block in range(start//512*512,start+length,512):
                lo, hi = max(start-block,0), min(start+length-block,512)
                landing.extend(backing[block][lo:hi])
        skip = 0 if trim else req.offset%512
        actual = landing[skip:skip+req.size]
        if actual != read(req.offset,req.size):
            raise ValueError("PI result differs from native file")
        totals.update(callbacks=1, hits=int(hit), bytes=len(actual), hit_bytes=len(actual)*int(hit))
        if req.offset // 512 in (195829,68293) and req.stage == "prefill":
            totals[f"sum_{req.offset//512}"] = sum(actual)
    replay(schedule, manifest, 23, True, align=True, half=True, check=callback)
    return totals


def study(schedule, q4, q8, cap, manifest=None):
    from export_v8 import stripe32_segments, Q4, BLOB
    sys.path.insert(0, str(Path.home() / "llama.cpp/gguf-py"))
    from gguf import GGUFReader
    for p, pin in ((q4, Q4), (q8, BLOB)):
        if subprocess.check_output(["zhash", str(p.resolve(strict=True))], text=True).split()[0] != pin:
            raise ValueError("publisher mismatch")
    readers = GGUFReader(str(q4), "r"), GGUFReader(str(q8), "r")
    blocks = list(stripe32_segments(*readers, stripe32=False))
    with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as check:
        for at, data in blocks:
            check.stdin.write(data)
        check.stdin.close()
        digest = check.stdout.read().decode().split()[0]
        if check.wait() or digest != "443144f66687c37b1ca8efe9a84718955bebccbe8b55a51cf8198251118e80b9":
            raise ValueError("native export differs from card receipt")
    with q4.open("rb") as stream:
        vocab = native.vocab_from_publisher(stream, schedule["predictions"])
    tensors = [(at, memoryview(data), "Q8_0" if t.name.endswith(".attn_v.weight")
                else t.tensor_type.name) for (at, data), t in zip(blocks[1:], readers[0].tensors, strict=True)]
    if manifest is not None:
        return dict(image=digest, verified=verify_scatter(schedule, manifest, blocks))
    zstd = Zstd()
    out = defaultdict(Counter)
    for req, (first, last) in requests(schedule, vocab):
        if not req.stage.startswith("decode"):
            continue
        i = next(i for i, (a, d, _) in enumerate(tensors) if a <= first < a + len(d))
        origin, view, kind = tensors[i]
        if last > origin + len(view):
            raise ValueError("operator crosses tensors")
        start, stop = req.offset // SECTOR * SECTOR, sector(req.offset + req.size)
        for begin in range(start, stop, cap * SECTOR):
            end = min(stop, begin + cap * SECTOR)
            # Preserve neighboring tensor bytes touched by the physical reader.
            raw = b"".join(d[max(begin - a, 0):min(end - a, len(d))] for a, d, _ in
                           [(0, memoryview(blocks[0][1]), "")] + tensors[max(i-1, 0):i+2]
                           if a < end and a + len(d) > begin)
            raw += bytes(end - max(begin, native.BYTES)) if end > native.BYTES else b""
            if len(raw) != end - begin:
                raise ValueError("short frame")
            # Use only whole blocks inside the tensor. Neighbors are unmodified literals.
            limit = min(len(raw), origin + len(view) - begin)
            m = price(raw, origin - begin, kind, zstd, limit)
            keys = [req.stage]
            if req.item in EXPERT:
                keys += [req.stage + "_experts", "experts_" + kind]
            if req.stage == "decode1":
                keys += ["first_" + req.item + "_" + kind]
            for k in keys:
                out[k].update(m)
    reference = native.staged_native(schedule, vocab, cap)["phases"]["decode1"]
    if (out["decode1"]["raw"], out["decode1"]["frames"]) != (reference["sd_bytes"], reference["transactions"]):
        raise ValueError("staged replay mismatch")
    return dict(image=digest, case=schedule["case"], sector_cap=cap, q4=Q4, q8=BLOB,
                zstd=zstd.lib.ZSTD_versionString().decode(), totals=dict(out))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("schedule", help="schedule JSON path, or JSON text")
    cli.add_argument("q4", type=Path)
    cli.add_argument("q8", type=Path)
    cli.add_argument("--cap", type=int, default=128)
    cli.add_argument("--verify-scatter", help="manifest JSON path or text, verify without a codec sweep")
    args = cli.parse_args()
    if not 1 <= args.cap <= 256:
        cli.error("choose 1 to 256 sectors")
    schedule = json.loads(args.schedule if args.schedule.startswith("{") else Path(args.schedule).read_text())
    spec = args.verify_scatter
    lease = json.loads(spec if spec.startswith("{") else Path(spec).read_text()) if spec else None
    print(json.dumps(study(schedule, args.q4, args.q8, args.cap, lease), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
