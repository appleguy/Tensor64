"""Bind the first 32 bits of each populated PI page to the exact packaged media."""
import argparse
import hashlib
import struct
import json
from pathlib import Path


def page_heads(capsule, manifest):
    layout = manifest["image"]
    if hashlib.sha256(capsule).hexdigest() != manifest["capsule"]:
        raise ValueError("capsule mismatch")
    rom_size = 64 << 20
    page = 1 << (15 + 2)
    heads = [0] * (rom_size // page)
    offset = 0
    last = 0
    for lo, hi in layout["segments"]:
        if not last <= lo < hi <= rom_size or (lo | hi) & 7:
            raise ValueError("invalid segment")
        for edge in range((lo + page - 1) & -page, hi, page):
            i = offset + edge - lo
            heads[edge // page] = int.from_bytes(capsule[i:i + 4], "big")
        offset += hi - lo
        last = hi
    if offset != len(capsule):
        raise ValueError("layout size")
    return heads


MAGIC = b"L1PIwire"
PAGE = 131072


def stamp(heads, wire):
    if wire not in (1,2) or len(heads)!=512 or any(heads[:10]):
        raise ValueError("wire mode requires the reserved 10-page prefix")
    return [*struct.unpack(">2I",MAGIC),wire,*heads[3:]]


def convert(body, segments, *, encode=False):
    """Validate every physical page before reconstructing any logical hashes.

    The marker uses entries 0..2 of the existing table, in the ROM prefix,
    which the model never DMAs. The two arms use the same code.
    """
    program=body[:0x140000]
    if MAGIC not in program and not encode:
        return body,0
    if program.count(MAGIC)!=1:
        raise ValueError("wire marker")
    base=program.index(MAGIC)
    if base%4 or base+2048>len(program):
        raise ValueError("wire table alignment")
    table=struct.unpack_from(">512I",program,base)
    wire=table[2]
    if wire not in (1,2):
        raise ValueError("wire mode")
    out=bytearray(body)
    used=set()
    prev=0x140000
    for lo,hi in segments:
        if not prev<=lo<hi<=len(body) or (lo|hi)&7:
            raise ValueError("wire layout")
        prev=hi
        for a in range((lo+PAGE-1)&-PAGE,hi,PAGE):
            idx=a//PAGE
            if idx<10 or idx>=512 or idx in used:
                raise ValueError("wire slot")
            used.add(idx)
            want=table[idx].to_bytes(4,"big")
            sent=want[:2]*2 if wire==2 else want
            if body[a:a+4]!=(want if encode else sent):
                raise ValueError("wire page data")
            out[a:a+4]=sent if encode else want
    if any(v for i,v in enumerate(table) if i>=3 and i not in used):
        raise ValueError("wire unused entry")
    return bytes(out),wire


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wire",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--encode",type=Path,nargs=2)
    args=parser.parse_args()
    manifest=json.loads(Path("manifest.json").read_bytes())
    values=page_heads(Path("capsule.bin").read_bytes(),manifest)
    if args.wire:
        values=stamp(values,args.wire)
    if args.encode:
        source,destination=args.encode
        body=source.read_bytes()
        segments=manifest["image"]["segments"]
        if not args.wire or body[:0x140000].count(struct.pack(">512I",*values))!=1:
            raise ValueError("program table")
        rom,mode=convert(body,segments,encode=True)
        if mode!=args.wire or convert(rom,segments)!=(body,mode):
            raise ValueError("wire round trip")
        with destination.open("xb") as f:
            f.write(rom)
        raise SystemExit(0)
    print("static const uint32_t page_heads[512] = {")
    for i in range(0, len(values), 8):
        print("  " + ", ".join(f"0x{x:08x}u" for x in values[i:i+8]) + ",")
    print("};")
