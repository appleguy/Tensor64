"""Verify independently persisted Ares SRAM, not debug or guest pass strings.

T64RSPT2 records all 128 output values; the host recomputes each dot product
independently in pure Python, not with the guest's C reference implementation.
The older T64RSPT1 form is explicitly self-check-only and insufficient for the
physical RSP deployment gate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import struct

RECEIPT_BYTES=640
RESULT_OFFSET=128
GUEST_TRIALS=16
N=8
K=64

def fnv32(data):
    h=2166136261
    for b in data:
        h=((h ^ b)*16777619)&0xffffffff
    return h

def expected(trial, lane):
    total=0
    for k in range(K):
        # C guest's int8_t cast happens AFTER unsigned 8-bit mask and
        # subtraction of 128; it is not a two's-complement cast of
        # the uncentered byte.
        x=127 if trial==0 else -128 if trial==1 else (((trial*131+k*67+29)&255)-128)
        w=127 if trial==0 else -128 if trial==1 else (((trial*17+(k*N+lane)*31+43)&255)-128)
        total+=x*w
    return total

def verify(data):
    if len(data)!=32768:
        raise ValueError("expected complete 32-KiB Ares SRAM")
    if data[:8] not in (b"T64RSPT1",b"T64RSPT2"):
        raise ValueError("guest completion signature absent")
    trials,misses,k,n,claimed_checksum=struct.unpack_from(">5I",data,8)
    if (k,n)!=(K,N) or trials!=GUEST_TRIALS:
        raise ValueError("guest test incomplete or geometry mismatch")
    is_v2=data[:8]==b"T64RSPT2"
    if is_v2:
        payload=bytearray(data[:RECEIPT_BYTES])
        payload[24:28]=b"\0"*4
        if fnv32(payload)!=claimed_checksum:
            raise ValueError("guest full-payload checksum mismatch")
        mismatches=[]
        for trial in range(GUEST_TRIALS):
            for lane in range(N):
                actual=struct.unpack_from(">i",data,RESULT_OFFSET+trial*N*4+lane*4)[0]
                gold=expected(trial,lane)
                if actual!=gold:
                    mismatches.append({"trial":trial,"lane":lane,
                                       "expected":gold,"actual":actual})
        if mismatches or misses:
            raise ValueError("independent host mismatch: "+json.dumps({
                "guest_reported_misses":misses,
                "host_mismatches":len(mismatches),
                "first_host_mismatch":mismatches[0] if mismatches else None}))
    else:
        if fnv32(data[:24])!=claimed_checksum:
            raise ValueError("guest checksum mismatch")
        if misses:
            raise ValueError("guest self-reported numerical mismatch")
    return {
        "evidence":"ARES_GUEST_SRAM",
        "receipt_version":2 if is_v2 else 1,
        "independently_checked":is_v2,
        "trials":trials,
        "checked_outputs":trials*N,
        "mismatches":0,
        "geometry":[N,K],
        "sram_sha256":hashlib.sha256(data).hexdigest(),
    }

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("ram",type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.ram.read_bytes()),sort_keys=True,indent=2))
