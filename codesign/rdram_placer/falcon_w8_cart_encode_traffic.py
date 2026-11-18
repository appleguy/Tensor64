"""Observe C cart callback requests for all four pinned Falcon W8 prompts.

This is a host trace and a bounce-buffer geometry projection, not PI timing.
"""
import argparse
from collections import Counter
import ctypes as c
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build
from .audit_falcon_w8_prompt_table import ASSETS, MANIFEST_SHA, pinned
from .falcon_w8_encode_table import require
from .falcon_w8_text_c import load
from .falcon_w8_text_fixture import BANK_SHA, CartBPE

# Hypothetical test placement only; no actual linked ROM address is asserted.
BASE = 0x10200000


def pi_packets(base, off, n):
    """Replicate the even-address/512B bounce/64KiB splitting rules."""
    while n:
        source = base + off
        aligned = source & ~1
        skip = source - aligned
        take = min(n, 512 - skip, 0x10000 - (aligned & 0xffff) - skip)
        if take <= 0:
            raise ValueError("invalid modeled PI progress")
        dma = (skip + take + 1) & ~1
        if not (0x10000000 <= aligned and aligned + dma <= 0x13fe0000) or (
                aligned < 0x13900000 and aligned + dma > 0x13800000):
            raise ValueError("modeled request falls outside safe ROM aperture")
        yield aligned, dma
        off += take
        n -= take


def audit(tokenizer, bank_path, manifest_path):
    raw = pinned(tokenizer, ASSETS["tokenizer.json"])
    doc = json.loads(raw)
    bank = pinned(bank_path, BANK_SHA)
    rows = json.loads(pinned(manifest_path, MANIFEST_SHA))["prompts"]
    asset = build(doc, falcon_utf8_fixture=True)
    prompt_off = struct.unpack_from(">7I", bank, 64)[2]
    output = []
    with TemporaryDirectory() as work:
        dll = load(work)
        for index, row in enumerate(rows):
            trace = []
            bpe = CartBPE(dll, asset, request_trace=trace)
            require(len(trace) == 2, "unexpected cart init callback count")
            init = list(trace)
            trace.clear()
            text = row["rendered"].encode("utf-8")
            ids, n = (c.c_uint32 * 64)(), c.c_uint(0)
            require(dll.fw8_text_encode(c.byref(bpe.cart), text, len(text), ids, len(ids), c.byref(n)) == 0,
                    "C encode rejected pinned prompt")
            p, *expected = struct.unpack_from(">65I", bank, prompt_off + index * 308 + 48)
            require(list(ids[:n.value]) == expected[:p] == row["token_ids"], "exact pinned bank IDs")
            sizes = Counter(size for _, size in trace)
            packets = [x for off, size in trace for x in pi_packets(BASE, off, size)]
            hash_pages = [off for off, size in trace if size == 512]
            output.append({
                "index": index, "prompt_bytes": len(text), "ids": n.value,
                "init_callback_requests": init, "encode_requests_by_size": dict(sizes),
                "encode_callback_bytes": sum(sizes[s] * s for s in sizes),
                "modeled_pi_packets": len(packets), "modeled_pi_bytes": sum(s for _, s in packets),
                "hash_pages_fetched": len(hash_pages), "hash_pages_distinct": len(set(hash_pages)),
                "trace_sha256": hashlib.sha256(b"".join(struct.pack(">II", *row) for row in trace)).hexdigest(),
            })
    return {
        "scope": "host C callback trace and hypothetical PI geometry; not linked, measured PI, or ROM execution",
        "tokenizer_sha256": ASSETS["tokenizer.json"], "bank_sha256": BANK_SHA,
        "asset_sha256": hashlib.sha256(asset).hexdigest(), "asset_bytes": len(asset),
        "projected_aligned_base": f"0x{BASE:08x}", "prompts": output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "bank", "manifest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.tokenizer, args.bank, args.manifest), sort_keys=True, indent=2))
