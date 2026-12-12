"""Append a controlled PI fixture after the boot checksum region, before V3.
Identical CPU/RSP images across arms. No model, PIF, save or logger edits.
"""
from pathlib import Path
import struct
import sys

EDGE = 0x120000
OTHER = EDGE + 4096
TAG = EDGE + 8192
ARMS = {"quiet":0x5555, "both":0xaaaa, "fall":0xffff, "rise":0}

def window(high):
    if high not in ARMS.values():
        raise ValueError("unplanned pattern")
    words = [(0x391fbfa5 ^ (0x10204081*i)) & 0xffffffff for i in range(64)]
    words[32] = high<<16 | 0x5555
    return struct.pack(">64I",*words)

def compose(program, arm):
    if not 4096<=len(program)<=0x101000 or program[:4]!=b"\x80\x37\x12\x40":
        raise ValueError("fixture requires a short big-endian program")
    data=bytearray(TAG+64)
    data[:len(program)] = program
    high=ARMS[arm]
    for off in (EDGE,OTHER):
        data[off-128:off+128]=window(high)
    data[TAG:]=struct.pack(">I",high<<16|0x5555)*16
    return bytes(data)

if __name__=="__main__":
    prog,dst,arm=sys.argv[1:]
    with Path(dst).open("xb") as f:
        f.write(compose(Path(prog).read_bytes(),arm))
