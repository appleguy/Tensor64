"""Screen a cold secondary hash-page cache using the exact linked encoder.

The existing C single-page cache stays in the trace. This model filters its
misses, not all pair lookups. No target build, PI access or timing.
"""
import argparse
from collections import OrderedDict
import ctypes as c
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from codesign.rdram_placer.audit_falcon_w8_prompt_table import MANIFEST_SHA, pinned
from codesign.rdram_placer.falcon_w8_cart_encode_traffic import pi_packets
from codesign.rdram_placer.falcon_w8_text_c import load
from codesign.rdram_placer.falcon_w8_text_fixture import CartBPE
from scripts.replay_falcon_w8_prompt_pi import PINS
from scripts.verify_falcon_w8_raw_prompt_rom import verify


def project(trace, base, hash_start, hash_end, capacity):
    if capacity < 0:
        raise ValueError("negative capacity")
    cache = OrderedDict()
    counts = dict(pi_packets=0, pi_bytes=0, page_fetches=0, byte_id_reads=0)
    for off, n in trace:
        if hash_start <= off < hash_end:
            if n != 512 or (off - hash_start) % 512 or off + n > hash_end:
                raise ValueError("not a full hash page")
            if off in cache:
                cache.move_to_end(off)
                continue
            if capacity:
                cache[off] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
            counts["page_fetches"] += 1
        elif 36 <= off < 1060 and n == 4 and (off - 36) % 4 == 0:
            counts["byte_id_reads"] += 1
        else:
            raise ValueError("unknown encode callback")
        for _, dma in pi_packets(base, off, n):
            counts["pi_packets"] += 1
            counts["pi_bytes"] += dma
    return counts


def audit(rom_path, manifest_path):
    rom = rom_path.read_bytes()
    proof = verify(rom)
    digest = proof["rom_sha256"]
    if digest not in PINS:
        raise ValueError("not one of the pinned raw W8 ROMs")
    base, replay_reads = PINS[digest]
    start, size = proof["encoder_rom_offset"], proof["encoder_bytes"]
    if base != 0x10000000 + start:
        raise ValueError("linked base mismatch")
    asset = rom[start:start + size]
    manifest = json.loads(pinned(manifest_path, MANIFEST_SHA))
    rows = []
    with TemporaryDirectory() as temp:
        dll = load(temp)
        for index, row in enumerate(manifest["prompts"]):
            trace = []
            bpe = CartBPE(dll, asset, request_trace=trace)
            if len(trace) != 2:
                raise ValueError("unexpected init")
            trace.clear()
            text = row["rendered"].encode("utf-8")
            ids, n = (c.c_uint32 * 64)(), c.c_uint()
            if (dll.fw8_text_encode(c.byref(bpe.cart), text, len(text), ids, len(ids), c.byref(n))
                    or list(ids[:n.value]) != row["token_ids"]):
                raise ValueError("pinned prompt IDs mismatch")
            lo, hi = struct.unpack_from(">I", asset, 32)[0], bpe.cart.special_off
            projections = {str(k): project(trace, base, lo, hi, k)
                           for k in (0, 2, 4, 8, 16)}
            if index == 1 and (projections["0"]["pi_packets"], projections["0"]["pi_bytes"]) != (
                replay_reads, 42116
            ):
                raise ValueError("baseline differs from production-adapter host replay")
            rows.append(dict(prompt=index, ids=n.value, projections=projections,
                             trace_sha256=hashlib.sha256(
                                 b"".join(struct.pack(">II", *x) for x in trace)).hexdigest()))
    return dict(rom_sha256=digest, encoder_sha256=proof["encoder_sha256"],
                base=f"0x{base:08x}", rows=rows,
                evidence="Exact linked asset and C text IDs; cold LRU filter of C hash-page misses only. "
                         "Not implemented cache, hardware, timing, or predicted speedup.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.rom, args.manifest), sort_keys=True, indent=2))
