"""Validate independently persisted Ares SRAM, not debug-emulator console text."""
from pathlib import Path
import argparse
import hashlib
import json
import struct


def verify(data):
    if len(data)!=32768:
        raise ValueError("expected complete 32-KiB Ares SRAM")
    if data[:8]!=b"T64RSPT1":
        raise ValueError("guest completion signature absent")
    fields=struct.unpack_from(">5I",data,8)
    trials,misses,k,n,claimed_crc=fields
    calc=2166136261
    for b in data[:24]:
        calc=((calc^b)*16777619)&0xffffffff
    if calc!=claimed_crc:
        raise ValueError("guest checksum mismatch")
    if (k,n)!=(64,8) or trials!=16:
        raise ValueError("guest test incomplete or geometry mismatch")
    first=struct.unpack_from(">4I",data,32)
    result={"evidence":"ARES_GUEST_SRAM",
        "trials":trials,"checked_outputs":trials*n,
        "mismatches":misses,"geometry":[n,k],
        "first_failure":first if misses else None,
        "sram_sha256":hashlib.sha256(data).hexdigest()}
    if misses:
        raise ValueError("guest numerical mismatch: "+json.dumps(result))
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("ram",type=Path)
    args=ap.parse_args()
    print(json.dumps(verify(args.ram.read_bytes()),sort_keys=True,indent=2))


if __name__=="__main__":
    main()
