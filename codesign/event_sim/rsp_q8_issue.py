"""Project signed Q8 issue cycles from the linked instructions of two kernels.

Input is the two IMEM text segments in order, read through a pipe. Decode only
this loop's instruction subset, preserving true vector and pointer dependencies.
Common prologue, semaphore, BREAK, SP DMA and CPU dispatch are outside the loop.
"""
from __future__ import annotations

from collections import Counter
import json
import struct
import sys

from .rsp_pipe import parse_listing, simulate
from .rsp_pipe_ares_compare import backwards

CYCLES_TO_COUNT = 46_875_000 / 62_500_000
POINTERS = {8: "t0", 9: "t1", 10: "t2", 11: "t3"}


def decode(word):
    opcode, base, vt = word >> 26, (word >> 21) & 31, (word >> 16) & 31
    vs, vd, fn = (word >> 11) & 31, (word >> 6) & 31, word & 63
    if opcode in (50, 58) and base in POINTERS and not (word >> 7 & 15):
        op = {(50, 4): "lqv", (50, 6): "lpv", (58, 4): "sqv"}.get((opcode, vs))
        if op:
            offset = ((word & 127) ^ 64) - 64
            return f"{op} $v{vt:02d}, {offset * (8 if vs == 6 else 16)}({POINTERS[base]})"
    if opcode == 18 and base >= 16:
        if fn in (7, 15) and base >= 24:
            op = "vmudh" if fn == 7 else "vmadh"
            return f"{op} $v{vd:02d}, $v{vs:02d}, $v{vt:02d}.e{base-24}"
        if fn == 29 and base in (24, 25):
            return f"vsar $v{vd:02d}, acc{base-24}"
    if opcode == 9 and base == vt and base in POINTERS:
        step = ((word & 65535) ^ 32768) - 32768
        return f"addiu {POINTERS[vt]}, {POINTERS[base]}, {step}"
    if opcode == 7 and base == 11 and vt == 0:
        return "bgtz t3, loop"
    raise ValueError(f"unexpected Q8 instruction {word:08x}")


def model(data):
    if len(data) % 4 or len(data) < 32:
        raise ValueError("incomplete Q8 image")
    words = struct.unpack(f">{len(data)//4}I", data)
    edges = backwards(0, words)
    if (words[:4] != (0x24080000, 0x24090200, 0x240a0a00, 0x240b0008)
            or len(edges) != 1 or edges[0][1] != 16
            or words[edges[0][0]//4+2:] != (0x40803800, 13, 0)):
        raise ValueError("incorrect loop extent or trip count")
    end, start, _ = edges[0]
    asm = [decode(x) for x in words[start//4:end//4+2]]
    seq = parse_listing("\n".join(asm))
    ops = Counter(x.op for x in seq)
    if ops != dict(lqv=4, lpv=32, vmudh=1, vmadh=31, vsar=2, sqv=2, addiu=4, bgtz=1):
        raise ValueError("incorrect signed Q8 loop")
    result = simulate(seq, repeat=8, branch_target_aligned=start % 8 == 0)
    return {**result.as_dict(), "start_pc": start, "branch_pc": end, "blocks": 8,
            "per_block": dict(ops), "first_block": [
                [group.cycle, *[asm[j] for j in group.indices]]
                for group in result.issues if group.indices[0] < len(asm)]}


def forecast(data):
    if len(data) != 2 * 336:
        raise ValueError("expected two 336-byte IMEM segments")
    a, b = model(data[:336]), model(data[336:])
    delta = a["cycles"] - b["cycles"]
    return {"a": a, "b": b, "saved_rsp_clocks": delta, "saved_count": delta*CYCLES_TO_COUNT,
            "raw_group_delta": delta*CYCLES_TO_COUNT*128,
            "fully_visible_count": {str(n): delta*CYCLES_TO_COUNT*(n//16)
                                    for n in (768, 512)},
            "cpu_hides_after_first_count": delta*CYCLES_TO_COUNT,
            "assumption": "Fixed dispatch. Fully visible scales as width/16 calls. "
                          "If prior reduction dominates, only the first call is exposed."}


if __name__ == "__main__":
    print(json.dumps(forecast(sys.stdin.buffer.read()), indent=2))
