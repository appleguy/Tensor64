# VENDORED COPY (tensor64-lead, 2026-11-24) of t64-pebble25-quality-20261121/wbit_packing.py
# source sha256 0684d2e76190fc822d4cd7a27a3f54817da1e2faf88f15618abaa84dcb910d2b
# One change only: 5 bits is admitted (W5 group64 = 320 bits = 40 B/group).
# Nothing else in the packing/GPTQ code is modified; W4/W6/W8 must reproduce
# the published anchors exactly or this probe is invalid.
#!/usr/bin/env python3
"""Uniform 64-code group, LSB-first, signed 4/6/8-bit packing research oracle.

This defines an *experimental* cart representation, not a libdragon ABI.
Each row is a concatenation of independently byte-aligned 64-code blocks:
W4 => 32 code bytes/group; W6 => 48; W8 => 64.
Each signed code is represented in B-bit two's complement, least-significant
bit of the first code at bit 0 of the first byte of its group. Padded tail
codes must be zero and do not contribute to GEMV.
"""
from __future__ import annotations
import numpy as np
GROUP=64

def pack_signed_group64(codes:np.ndarray,bits:int)->bytes:
    if bits not in (4,5,6,8):raise ValueError(bits)
    c=np.asarray(codes,dtype=np.int16)
    if c.ndim != 3 or c.shape[2]!=GROUP:
        raise ValueError('expected [rows,groups,64] int codes')
    qmax=2**(bits-1)-1
    if c.size and (c.min()<-qmax or c.max()>qmax):
        raise ValueError('invalid symmetric signed code')
    u=(c & ((1<<bits)-1)).astype(np.uint8)
    littlebits=((u[...,None] >> np.arange(bits,dtype=np.uint8))&1)
    return np.packbits(littlebits.reshape(-1,bits*GROUP),
                       axis=1,bitorder='little').tobytes()

def unpack_signed_group64(blob:bytes,rows:int,groups:int,bits:int)->np.ndarray:
    if bits not in (4,5,6,8) or rows<0 or groups<0:raise ValueError('invalid geometry')
    group_bytes=GROUP*bits//8
    if len(blob)!=rows*groups*group_bytes:raise ValueError('byte length mismatch')
    v=np.frombuffer(blob,dtype=np.uint8).reshape(rows*groups,group_bytes)
    b=np.unpackbits(v,axis=1,bitorder='little').reshape(rows,groups,GROUP,bits)
    unsigned=np.sum((b.astype(np.int16)<<np.arange(bits,dtype=np.int16)),axis=-1)
    signed=np.where(unsigned>=(1<<(bits-1)),unsigned-(1<<bits),unsigned).astype(np.int8)
    qmax=2**(bits-1)-1
    if signed.size and (signed.min()<-qmax or signed.max()>qmax):
        raise ValueError('unused negative-only code was found')
    return signed

def physical_bytes(rows,K,bits):
    if K<=0 or rows<=0 or bits not in (4,5,6,8):raise ValueError
    g=(K+GROUP-1)//GROUP
    return {'codes':rows*g*GROUP*bits//8,'scales_FP16':rows*g*2,
            'padded_codes':rows*(g*GROUP-K),
            'total':rows*g*(GROUP*bits//8+2)}
