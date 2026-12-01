#!/usr/bin/env python3
"""Pebble-25M RSP tile GEMV v2: lane = row, byte-planar T64TIL03, generator + checker.

One loop iteration consumes one 8-row x 64-column block.  Every vector lane is
one output row, so there is no horizontal lane sum, and the per-row FP16 scale
is applied in the vector unit.  This file is the single source of truth for

  * the T64TIL03 block layout (same bytes per block as T64TIL02, permuted),
  * the per-group coefficient table the activation prologue must produce,
  * the generated kernel benchmarks/n64/rsp/pebble_tile_gemv_v2.S
    (list-scheduled for the codesign/event_sim/rsp_pipe.py issue model), and
  * a functional RSP interpreter of that exact .S text, checked bit for bit
    against the fixed-point contract on real pack data.

T64TIL03 block (8 rows x 64 columns of one tensor, same order of blocks as
T64TIL02: group-major, then 8-row blocks):

    bytes 0 .. 8B-1   byte-planar codes: plane b (8 B) = byte b of rows 0..7
                      B = 32 / 40 / 48 for 4 / 5 / 6 bits
    bytes 8B .. +15   eight big-endian FP16 scales, row 0..7

Block sizes 272 / 336 / 400 B equal T64TIL02's 8 x 34 / 42 / 50.  A short last
block (rows % 8 != 0; only the 2707-row in_proj tensors) is padded to 8 rows
(zero codes, PAD_SCALE), so the adopted pack is 18,374,720 B instead of
18,361,720 B (+13,000 B).  Each code byte, once loaded with
LPV (lane = byte << 8), holds fields at bit positions 8..15:

    4-bit  byte b (0..31): u[b] bits 8..11, u[32+b] bits 12..15
    5-bit  byte b (0..39): u[b] bits 8..12, then bits 13..15:
             b <  24: bits 2..4 of u[40+b]
             b >= 24: i=b-24: bit (i>>3) of u[56+(i&7)] at 13, bits 0..1 of u[40+i] at 14..15
    6-bit  byte b (0..47): u[b] bits 8..13, bits 2q..2q+1 of u[48+(b&15)] at 14..15, q=b>>4

u = code + bias (bias 8/16/32), unsigned as in T64TIL02.

Arithmetic (exact; see the research note for the proof):
    a field f holding bits j.. of u[c] at lane position p contributes
    (f << p) * X with X = x[c] << (16 + j - p), i.e. u-bits * x * 2^16.
    The top field of each byte is MAC'd unmasked (VMADN with X_top), the other
    fields masked with VAND and MAC'd with X_f - X_top, so all products of one
    byte sum to an exact multiple of 2^16.  ACC is preloaded with
    -bias*sum(x)*2^16 (VMUDH), so after the block ACC = dot*2^16 + junk<2^16
    and VSAR ACC_MD is the signed dot.  Then ACC = dot * M', M' = mant << (e-14)
    (two halves via MTC2), and VSAR MD/HI give (dot*mant) >> (30-e) as 32 bits,
    which is (dot*scale_q15) >> 20 of the T64TIL02 contract, added to the
    int32 output (split lo/hi planes) with VADDC/VADD.

Usage:
    pebble_gemv_v2.py gen   [--out benchmarks/n64/rsp/pebble_tile_gemv_v2.S]
    pebble_gemv_v2.py check --tiles pack.tiles.t64 [--blocks N] [--seed S]
    pebble_gemv_v2.py pack  --tiles pack.tiles.t64 --out pack.til03.t64

Evidence class: SIM-PIPE-UNVALIDATED for cycles; HOST for the interpreter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "benchmarks/n64/rsp/pebble_tile_gemv_v2.S"
BIAS = {4: 8, 5: 16, 6: 32}
NBYTES = {4: 32, 5: 40, 6: 48}
PAD_SCALE = 0x3800       # FP16 0.5: e=14, keeps padded lanes inside the scale contract
LOOKAHEAD = 2           # bytes whose masks are formed one chain ahead
LOADAHEAD = 4           # LPV of byte b waits for the chain of byte b-LOADAHEAD

# ---------------------------------------------------------------------------
# Layout: fields per byte.  (col, j, nbits, pos) with pos = bit position 8..15
# ---------------------------------------------------------------------------


def byte_fields(bits: int, b: int):
    if bits == 4:
        return [(b, 0, 4, 8), (32 + b, 0, 4, 12)]
    if bits == 5:
        f = [(b, 0, 5, 8)]
        if b < 24:
            f.append((40 + b, 2, 3, 13))
        else:
            i = b - 24
            f.append((56 + (i & 7), i >> 3, 1, 13))
            f.append((40 + i, 0, 2, 14))
        return f
    if bits == 6:
        q = b >> 4
        return [(b, 0, 6, 8), (48 + (b & 15), 2 * q, 2, 14)]
    raise ValueError(bits)


def check_layout(bits: int):
    seen = defaultdict(set)
    for b in range(NBYTES[bits]):
        used = 0
        for col, j, n, pos in byte_fields(bits, b):
            m = ((1 << n) - 1) << pos
            assert not used & m and pos >= 8 and pos + n <= 16
            used |= m
            assert 16 + j - pos >= 0
            for k in range(n):
                assert j + k not in seen[col]
                seen[col].add(j + k)
        assert used == 0xFF00, (bits, b, hex(used))
    assert sorted(seen) == list(range(64)) and all(seen[c] == set(range(bits)) for c in seen)


def pack_block(bits: int, u, scales_be: list[int]) -> bytes:
    """u: 8 rows x 64 unsigned codes; scales_be: 8 raw FP16 words."""
    out = bytearray()
    for b in range(NBYTES[bits]):
        for r in range(8):
            v = 0
            for col, j, n, pos in byte_fields(bits, b):
                v |= ((u[r][col] >> j) & ((1 << n) - 1)) << (pos - 8)
            out.append(v)
    for s in scales_be:
        out += struct.pack(">H", s)
    return bytes(out)


def unpack_block(bits: int, blob: bytes):
    u = [[0] * 64 for _ in range(8)]
    for b in range(NBYTES[bits]):
        for r in range(8):
            v = blob[8 * b + r] << 8
            for col, j, n, pos in byte_fields(bits, b):
                u[r][col] |= ((v >> pos) & ((1 << n) - 1)) << j
    sc = list(struct.unpack(">8H", blob[8 * NBYTES[bits]:8 * NBYTES[bits] + 16]))
    return u, sc


# ---------------------------------------------------------------------------
# Coefficient table (the per-group activation prologue's output)
# ---------------------------------------------------------------------------


def masked_fields(bits: int, b: int):
    f = byte_fields(bits, b)
    top = max(f, key=lambda t: t[3])
    return top, [t for t in f if t is not top]


def coef_value(field, x):
    col, j, n, pos = field
    return x[col] << (16 + j - pos)


def coef_slots(bits: int):
    """Map (k, slot) -> coefficient register index; slot 0 = top, 1.. = masked."""
    slots = []
    for k in range(NBYTES[bits] // 8):
        top, rest = masked_fields(bits, 8 * k)
        for s in range(1 + len(rest)):
            slots.append((k, s))
    assert len(slots) <= 12
    return {ks: i for i, ks in enumerate(slots)}


def mask_slots(bits: int):
    masks = []
    for b in range(NBYTES[bits]):
        for col, j, n, pos in masked_fields(bits, b)[1]:
            m = ((1 << n) - 1) << pos
            if m not in masks:
                masks.append(m)
    assert len(masks) <= 6
    return masks


def coef_table(bits: int, x: list[int]) -> bytes:
    """12 coefficient vectors, then v28 (masks + bias at e7), then v29 (-sum x)."""
    assert len(x) == 64 and all(-16 <= v <= 16 for v in x)
    cs = coef_slots(bits)
    vecs = [[0] * 8 for _ in range(12)]
    for b in range(NBYTES[bits]):
        k, e = b >> 3, b & 7
        top, rest = masked_fields(bits, b)
        xt = coef_value(top, x)
        vals = [xt] + [coef_value(f, x) - xt for f in rest]
        for s, v in enumerate(vals):
            assert -32768 <= v <= 32767, (bits, b, s, v)
            vecs[cs[(k, s)]][e] = v & 0xFFFF
    consts = [0] * 8
    for i, m in enumerate(mask_slots(bits)):
        consts[i] = m
    consts[7] = BIAS[bits]
    neg = (-sum(x)) & 0xFFFF
    out = b"".join(struct.pack(">8H", *v) for v in vecs)
    out += struct.pack(">8H", *consts) + struct.pack(">8H", *([neg] * 8))
    return out


# ---------------------------------------------------------------------------
# Kernel generation
# ---------------------------------------------------------------------------

V_POOL = [f"$v{i:02d}" for i in range(0, 16)]
S_POOL = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8",
          "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "v0", "v1", "a1", "a2"]


class Op:
    __slots__ = ("unit", "fmt", "defs", "uses", "res_w", "res_r", "kind", "idx")

    def __init__(self, unit, fmt, defs=(), uses=(), res_w=(), res_r=(), kind="alu"):
        self.unit, self.fmt = unit, fmt
        self.defs, self.uses = tuple(defs), tuple(uses)
        self.res_w, self.res_r = tuple(res_w), tuple(res_r)
        self.kind = kind   # alu | load | store | vec | mtc2


def build_ops(bits: int):
    """Logical (sequential, correct) op list of one steady-state iteration.

    Virtual names: %W<b>, %M<b>_<s>, %D, %OL, %OH, %RL, %RH, scalar %s...
    Loop-carried (pinned): W/M of bytes < LOOKAHEAD, RL, RH.
    """
    B = NBYTES[bits]
    BB = 8 * B + 16
    cs = coef_slots(bits)
    masks = mask_slots(bits)
    A = LOOKAHEAD
    vu: list[Op] = []
    su: list[Op] = []

    sink_n = [0]

    def sink():
        sink_n[0] += 1
        return f"%X{sink_n[0]}"

    def vand_ops(b, nxt=False):
        ops = []
        top, rest = masked_fields(bits, b)
        tag = "n" if nxt else ""
        for s, f in enumerate(rest, 1):
            m = ((1 << f[2]) - 1) << f[3]
            mi = masks.index(m)
            ops.append(Op("VU", "vand {d}, {u0}, $v28, e(%d)" % mi,
                          defs=[f"%M{b}_{s}{tag}" if b >= A or nxt else f"%M{b}_{s}"],
                          uses=[f"%W{b}{tag}" if (b >= A or nxt) else f"%W{b}"],
                          res_w=["ACCLO"], kind="vec"))
        return ops

    def chain_ops(b):
        k, e = b >> 3, b & 7
        top, rest = masked_fields(bits, b)
        ops = [Op("VU", "vmadn {d}, {u0}, $v%02d, e(%d)" % (16 + cs[(k, 0)], e),
                  defs=[sink()], uses=[f"%W{b}"], res_w=["ACC"], res_r=["ACC"], kind="vec")]
        for s in range(1, len(rest) + 1):
            ops.append(Op("VU", "vmadn {d}, {u0}, $v%02d, e(%d)" % (16 + cs[(k, s)], e),
                          defs=[sink()], uses=[f"%M{b}_{s}"], res_w=["ACC"], res_r=["ACC"], kind="vec"))
        return ops

    # ---- VU stream (fixed order) ----
    vu.append(Op("VU", "vmudh {d}, $v29, $v28, e(7)", defs=[sink()], res_w=["ACC"], kind="vec"))
    for b in range(B):
        if b + A < B:
            vu += vand_ops(b + A)
        vu += chain_ops(b)
        if b == 1:
            vu.append(Op("VU", "vaddc {d}, {u0}, {u1}", defs=["%OL2"], uses=["%OL", "%RL"],
                         res_w=["VCO"], kind="vec"))
            vu.append(Op("VU", "vadd {d}, {u0}, {u1}", defs=["%OH2"], uses=["%OH", "%RH"],
                         res_r=["VCO"], kind="vec"))
    vu.append(Op("VU", "vsar {d}, COP2_ACC_MD", defs=["%D"], res_r=["ACC"], kind="vec"))
    for b in range(A):
        vu += vand_ops(b, nxt=True)
    vu.append(Op("VU", "vmudm {d}, {u0}, $v30", defs=[sink()], uses=["%D"], res_r=["V30"], res_w=["ACC"], kind="vec"))
    vu.append(Op("VU", "vmadh {d}, {u0}, $v31", defs=[sink()], uses=["%D"], res_r=["V31", "ACC"], res_w=["ACC"], kind="vec"))
    vu.append(Op("VU", "vsar {d}, COP2_ACC_MD", defs=["%RLn"], res_r=["ACC"], kind="vec"))
    vu.append(Op("VU", "vsar {d}, COP2_ACC_HI", defs=["%RHn"], res_r=["ACC"], kind="vec"))

    # ---- SU stream (logical order; scheduler may reorder by deps) ----
    su.append(Op("SU", "lqv {d}, 0, -32, a3", defs=["%OL"], uses=["a3"], kind="load"))
    su.append(Op("SU", "lqv {d}, 0, -16, a3", defs=["%OH"], uses=["a3"], kind="load"))
    su.append(Op("SU", "sqv {u0}, 0, -32, a3", uses=["%OL2", "a3"], kind="store"))
    su.append(Op("SU", "sqv {u0}, 0, -16, a3", uses=["%OH2", "a3"], kind="store"))
    for b in range(A, B):
        su.append(Op("SU", "lpv {d}, 0, %d, a0" % (8 * b), defs=[f"%W{b}"], uses=["a0"], kind="load"))
    for r in range(8):
        s, e, m, h = f"%s{r}", f"%e{r}", f"%m{r}", f"%h{r}"
        su += [
            Op("SU", "lhu {d}, %d(a0)" % (8 * B + 2 * r), defs=[s], uses=["a0"], kind="load"),
            Op("SU", "srl {d}, {u0}, 10", defs=[e], uses=[s]),
            Op("SU", "andi {d}, {u0}, 0x3FF", defs=[m], uses=[s]),
            Op("SU", "addiu {d}, {u0}, -14", defs=[e + "x"], uses=[e]),
            Op("SU", "ori {d}, {u0}, 0x400", defs=[m + "x"], uses=[m]),
            Op("SU", "sllv {d}, {u0}, {u1}", defs=[m + "s"], uses=[m + "x", e + "x"]),
            Op("SU", "mtc2 {u0}, $v30.e%d" % r, uses=[m + "s"], res_w=["V30"], kind="mtc2"),
            Op("SU", "srl {d}, {u0}, 16", defs=[h], uses=[m + "s"]),
            Op("SU", "mtc2 {u0}, $v31.e%d" % r, uses=[h], res_w=["V31"], kind="mtc2"),
        ]
    for b in range(A):
        su.append(Op("SU", "lpv {d}, 0, %d, a0" % (BB + 8 * b), defs=[f"%W{b}n"], uses=["a0"], kind="load"))
    su.append(Op("SU", "addiu a3, a3, 32", defs=["a3"], uses=["a3"]))
    return vu, su, BB


def schedule(vu, su):
    """Greedy cycle list scheduler: VU in fixed order, SU reorderable by deps.

    Returns a list of issue groups (each a list of 1-2 ops) in program order.
    Timing rules mirror rsp_pipe.py: vector results 4, scalar loads 3, scalar
    ALU 1, ACC/flags 1; a store may not issue two cycles after a load.
    """
    # Dependencies among SU ops by name (RAW/WAR/WAW) and resources.
    allops = vu + su
    for i, o in enumerate(allops):
        o.idx = i

    def lat(op, name):
        if name in ("ACC", "ACCLO", "VCO"):
            return 1
        if name.startswith("%") and op.unit == "VU":
            return 4
        if op.kind in ("load",) and op.fmt.startswith(("lpv", "lqv")):
            return 4
        if op.kind == "load":
            return 3
        if name in ("V30", "V31"):
            return 4
        return 1

    # Logical sequential order used for dependence: VU ops whose inputs come
    # from SU loads follow them; we derive deps by names with a defined
    # "producer" relation rather than by position, which is sound because each
    # virtual name is defined once per iteration (SSA), with the exception of
    # loop-carried names handled through explicit WAR edges below.
    producer = {}
    for o in allops:
        for d in o.defs:
            if not d.startswith("%"):
                continue        # fixed scalar regs (a3): ordered by the SU checks
            assert d not in producer, d
            producer[d] = o
    preds = defaultdict(list)   # op -> [(pred, latency)]
    for o in allops:
        for u in o.uses:
            p = producer.get(u)
            if p is not None:
                preds[o.idx].append((p, lat(p, u)))
    # V30/V31: mtc2 before vmudm/vmadh
    for o in vu:
        for r in o.res_r:
            if r in ("V30", "V31"):
                for s in su:
                    if r in s.res_w:
                        preds[o.idx].append((s, 4))
    # VU in order
    for a, b in zip(vu, vu[1:]):
        preds[b.idx].append((a, 0 if not set(a.res_w) & {"ACC"} or not set(b.res_r) & {"ACC"} else 1))
    # Loop-carried pinned names: next-iteration value (suffix n) written after
    # every use of the incoming value in this iteration.
    for o in allops:
        for d in o.defs:
            if d.endswith("n"):
                base = d[:-1]
                for u in allops:
                    if base in u.uses:
                        preds[o.idx].append((u, 0))
    # Register pressure: LPV of byte b is held until the chain of byte
    # b-LOADAHEAD has started.
    first_chain = {}
    for o in vu:
        mm = re.match(r"vmadn \{d\}, \{u0\}", o.fmt)
        if mm and o.uses and o.uses[0].startswith("%W"):
            first_chain.setdefault(int(o.uses[0][2:].rstrip("n")), o)
    for o in su:
        if o.fmt.startswith("lpv") and o.defs[0].startswith("%W") and not o.defs[0].endswith("n"):
            b = int(o.defs[0][2:])
            if b - LOADAHEAD in first_chain:
                preds[o.idx].append((first_chain[b - LOADAHEAD], 0))
    # Out stores read OL2/OH2 (RAW handled); out loads must precede stores (same addr).
    emitted = {}
    groups = []
    cycle = 0
    vi = 0
    su_left = list(su)
    loads_at = set()
    while vi < len(vu) or su_left:
        def ready(o):
            t = 0
            for p, l in preds[o.idx]:
                if p.idx not in emitted:
                    return None
                t = max(t, emitted[p.idx] + l)
            return t
        cand_v = None
        if vi < len(vu):
            t = ready(vu[vi])
            if t is not None and t <= cycle:
                cand_v = vu[vi]
        cand_s = None
        for o in su_left:
            t = ready(o)
            if t is None or t > cycle:
                continue
            # SU program-order constraints among SU ops sharing a scalar name
            blocked = False
            for q in su_left:
                if q is o:
                    break
                if set(q.defs) & (set(o.uses) | set(o.defs)) or set(o.defs) & set(q.uses):
                    blocked = True
                    break
                if q.kind == "store" and o.kind == "load" and "a3" in o.uses:
                    blocked = True
                    break
                if "a3" in o.defs and "a3" in q.uses:
                    blocked = True
                    break
            if blocked:
                continue
            if o.kind in ("store", "mtc2") and (cycle - 2) in loads_at:
                continue
            cand_s = o
            break
        grp = []
        if cand_s is not None:
            grp.append(cand_s)
            su_left.remove(cand_s)
            emitted[cand_s.idx] = cycle
            if cand_s.kind in ("load", "mtc2"):
                loads_at.add(cycle)
        if cand_v is not None:
            grp.append(cand_v)
            vi += 1
            emitted[cand_v.idx] = cycle
        if grp:
            groups.append(grp)
        cycle += 1
        if cycle > 5000:
            hv = vu[vi] if vi < len(vu) else None
            msg = [f"vi={vi} head={hv.fmt if hv else None} uses={hv.uses if hv else None}"]
            if hv:
                msg += [f"  pred {p.fmt} {p.defs} emitted={p.idx in emitted}" for p, _ in preds[hv.idx]]
            msg += [f"  su {o.fmt} {o.defs} {o.uses}" for o in su_left[:6]]
            if su_left:
                msg += [f"  supred {p.fmt} emitted={p.idx in emitted}" for p, _ in preds[su_left[0].idx]]
            raise RuntimeError("scheduler did not converge\n" + "\n".join(msg))
    return groups


def allocate(groups, pinned_names):
    """Linear-scan register allocation over the final program order."""
    order = [o for g in groups for o in g]
    is_vec = {}
    for o in order:
        for n in o.defs + o.uses:
            if n.startswith("%"):
                is_vec[n] = n[1].isupper()
    # pinned: base name and its 'n' successor share one register
    pin_reg = {}
    vpool = list(V_POOL)
    for name in pinned_names:
        pin_reg[name] = vpool.pop(0)
        pin_reg[name + "n"] = pin_reg[name]
    first, last = {}, {}
    for i, o in enumerate(order):
        for n in o.defs + o.uses:
            if n.startswith("%") and n not in pin_reg:
                first.setdefault(n, i)
                last[n] = i
    assign = dict(pin_reg)
    free_v = {r: -1 for r in vpool}
    free_s = {r: -1 for r in S_POOL}
    active = []
    for i, o in enumerate(order):
        # expire
        for n in list(active):
            if last[n] <= i and n not in o.defs:
                active.remove(n)
                (free_v if is_vec[n] else free_s)[assign[n]] = i
        for d in o.defs:
            if d.startswith("%") and d not in assign:
                pool = free_v if is_vec[d] else free_s
                if not pool:
                    raise RuntimeError(f"out of registers at {i} for {d}")
                r = min(pool, key=lambda k: pool[k])     # least recently freed
                del pool[r]
                assign[d] = r
                active.append(d)
        # uses with last use at i that were also defined here (dead defs)
    return assign


def render(o, assign):
    d = assign.get(o.defs[0], o.defs[0]) if o.defs else None
    us = [assign.get(u, u) for u in o.uses]
    kw = {"d": d}
    for i, u in enumerate(us):
        kw[f"u{i}"] = u
    return o.fmt.format(**kw)


def gen_loop(bits: int):
    vu, su, BB = build_ops(bits)
    groups = schedule(vu, su)
    A = LOOKAHEAD
    pinned = []
    for b in range(A):
        pinned.append(f"%W{b}")
        for s in range(1, len(masked_fields(bits, b)[1]) + 1):
            pinned.append(f"%M{b}_{s}")
    pinned += ["%RL", "%RH"]
    assign = allocate(groups, pinned)
    lines = []
    for g in groups:
        for o in g:
            lines.append("    " + render(o, assign))
    # Loop control: bne + delay slot (a0 advance).  Rebuild names for prologue.
    lines.append("    bne   a0, t9, .Lblk%dv2" % bits)
    lines.append("    addiu a0, a0, %d" % BB)
    return lines, assign, pinned, BB


def gen_kernel_text(bits: int):
    lines, assign, pinned, BB = gen_loop(bits)
    A = LOOKAHEAD
    B = NBYTES[bits]
    reg = lambda n: assign[n]
    pre = [f"# ---- {bits}-bit entry: a0 first block, t9 last block, a1 coef table, a3 out ----"]
    pre.append(f".Lentry{bits}v2:")
    for i in range(12):
        pre.append(f"    lqv   $v{16 + i:02d}, 0, {16 * i}, a1")
    pre.append("    lqv   $v28, 0, 192, a1")
    pre.append("    lqv   $v29, 0, 208, a1")
    pre.append(f"    vxor  {reg('%RL')}, {reg('%RL')}, {reg('%RL')}")
    pre.append(f"    vxor  {reg('%RH')}, {reg('%RH')}, {reg('%RH')}")
    masks = mask_slots(bits)
    for b in range(A):
        pre.append(f"    lpv   {reg(f'%W{b}')}, 0, {8 * b}, a0")
    pre += ["    nop"] * 4
    for b in range(A):
        for s, f in enumerate(masked_fields(bits, b)[1], 1):
            m = ((1 << f[2]) - 1) << f[3]
            pre.append(f"    vand  {reg(f'%M{b}_{s}')}, {reg(f'%W{b}')}, $v28, e({masks.index(m)})")
    pre.append(f".Lblk{bits}v2:")
    post = [f"    # drain: add the last block's result",
            f"    lqv   $v01, 0, -32, a3",
            f"    lqv   $v02, 0, -16, a3",
            f"    vaddc $v01, $v01, {reg('%RL')}",
            f"    vadd  $v02, $v02, {reg('%RH')}",
            f"    sqv   $v01, 0, -32, a3",
            f"    sqv   $v02, 0, -16, a3",
            f"    break"]
    return pre, lines, post


HEADER = """\
# Pebble-25M RSP tile GEMV v2 (lane = row) for the T64TIL03 byte-planar layout.
# GENERATED by scripts/pebble_gemv_v2.py gen -- do not edit by hand.
#
# One loop iteration consumes one 8-row x 64-column block: 32/40/48 LPV byte
# planes (lane r = byte of row r, shifted to bits 8..15) and eight FP16 scales.
# Each byte's top field is MAC'd unmasked (VMADN, coefficient X_top) and every
# other field masked (VAND) and MAC'd with X_f - X_top, so the products of one
# byte sum to an exact multiple of 2^16; VMUDH preloads -bias*sum(x)*2^16.
# VSAR ACC_MD then holds the signed row dot in lane r -- no horizontal sum.
# The scale is applied in the VU: ACC = dot * M', M' = (1024+m) << (e-14)
# written per row with MTC2 (low half $v30, high half $v31), and
# VSAR MD/HI = (dot*(1024+m)) >> (30-e) = (dot*scale_q15) >> 20 exactly.
# The int32 output is kept as split planes per block: [lo x8][hi x8] (32 B),
# accumulated with VADDC/VADD one iteration later (software pipelined).
#
# Contract (checked by scripts/pebble_gemv_v2.py check):
#   x[c] in [-16, 16]; FP16 scale sign 0 and exponent 14..30; |dot| <= 32767
#   (6-bit: violated only by a row of 64 codes = -32 with all x = -16; the
#   adopted pack has no such row); |output| < 2^31.
# Registers: $v16..$v27 per-group coefficients, $v28 masks (e0..) + bias (e7),
#   $v29 -sum(x) in all lanes, $v30/$v31 scale halves, $v00 MAC sink.
#   The coefficient table (12 vectors + $v28 + $v29, 224 B) is produced per
#   64-column group by the activation prologue (not in this file).
# Caller: a0 first block, t9 LAST block address, a1 coefficient table,
#   a3 output planes of the first block; 32 B scratch must precede a3.
# Not modelled: SP DMA, RSPQ dispatch, the coefficient prologue, DMEM bank
# conflicts.  Evidence class SIM-PIPE-UNVALIDATED (no console).

    .set noreorder
"""


def gen_file() -> str:
    parts = [HEADER]
    for bits in (5, 6, 4):
        pre, loop, post = gen_kernel_text(bits)
        parts.append("\n".join(pre + loop + post) + "\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Functional interpreter of the generated text (RSP semantics as in
# codesign/rsp_superopt/verify/machine.py, plus LPV/VXOR/VSAR/MTC2)
# ---------------------------------------------------------------------------

def sx(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


GPR_NAMES = ["zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4",
             "t5", "t6", "t7", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9",
             "k0", "k1", "gp", "sp", "fp", "ra"]
MASK48 = (1 << 48) - 1


class RSP:
    def __init__(self, dmem: bytearray):
        self.d = dmem
        self.g = {n: 0 for n in GPR_NAMES}
        self.v = [[0] * 8 for _ in range(32)]
        self.acc = [0] * 8
        self.vco = 0
        self.steps = 0

    def run(self, text: str, entry: str, max_steps=10_000_000):
        prog, labels = [], {}
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("."):
                if line.endswith(":"):
                    labels[line[:-1]] = len(prog)
                continue
            if line.endswith(":"):
                labels[line[:-1]] = len(prog)
                continue
            op, _, rest = line.partition(" ")
            args = [a.strip() for a in rest.split(",")] if rest.strip() else []
            prog.append((op, args))
        pc, pending = labels[entry], None
        g, v, d = self.g, self.v, self.d
        V = lambda s: int(s[2:4])
        while True:
            self.steps += 1
            if self.steps > max_steps:
                raise RuntimeError("step bound")
            op, a = prog[pc]
            nxt = pending if pending is not None else pc + 1
            pending = None
            if op == "break":
                return
            if op == "nop":
                pass
            elif op == "bne":
                if g[a[0]] != g[a[1]]:
                    pending = labels[a[2]]
                else:
                    pending = pc + 2
            elif op == "addiu":
                g[a[0]] = (g[a[1]] + int(a[2], 0)) & 0xFFFFFFFF
            elif op == "andi":
                g[a[0]] = g[a[1]] & int(a[2], 0)
            elif op == "ori":
                g[a[0]] = g[a[1]] | int(a[2], 0)
            elif op == "srl":
                g[a[0]] = (g[a[1]] >> int(a[2], 0)) & 0xFFFFFFFF
            elif op == "sllv":
                g[a[0]] = (g[a[1]] << (g[a[2]] & 31)) & 0xFFFFFFFF
            elif op == "lhu":
                off, base = re.match(r"(-?\w+)\((\w+)\)", a[1]).groups()
                ad = (g[base] + int(off, 0)) & 4095
                assert ad % 2 == 0
                g[a[0]] = d[ad] << 8 | d[(ad + 1) & 4095]
            elif op == "mtc2":
                vr, el = a[1].split(".e")
                v[V(vr)][int(el)] = g[a[0]] & 0xFFFF
            elif op in ("lqv", "sqv", "lpv"):
                vr, el, off, base = V(a[0]), int(a[1], 0), int(a[2], 0), a[3]
                ad = (g[base] + off) & 4095
                assert el == 0
                if op == "lpv":
                    assert ad % 8 == 0
                    v[vr] = [d[(ad + i) & 4095] << 8 for i in range(8)]
                else:
                    assert ad % 16 == 0
                    if op == "lqv":
                        v[vr] = [d[ad + 2 * i] << 8 | d[ad + 2 * i + 1] for i in range(8)]
                    else:
                        for i in range(8):
                            d[ad + 2 * i] = v[vr][i] >> 8
                            d[ad + 2 * i + 1] = v[vr][i] & 255
            elif op == "vsar":
                sh = {"COP2_ACC_HI": 32, "COP2_ACC_MD": 16, "COP2_ACC_LO": 0}[a[1]]
                v[V(a[0])] = [(x >> sh) & 0xFFFF for x in self.acc]
            elif op.startswith("v"):
                vd, vs, vt = V(a[0]), V(a[1]), V(a[2])
                if len(a) > 3:
                    e = int(re.match(r"e\((\d)\)", a[3]).group(1))
                    tv = [v[vt][e]] * 8
                else:
                    tv = list(v[vt])
                sv = list(v[vs])
                out = []
                co = 0
                for n in range(8):
                    x, y = sv[n], tv[n]
                    if op in ("vmudn", "vmadn", "vmudm", "vmadm", "vmudh", "vmadh"):
                        if op in ("vmudn", "vmadn"):
                            p = x * sx(y, 16)
                        elif op in ("vmudm", "vmadm"):
                            p = sx(x, 16) * y
                        else:
                            p = (sx(x, 16) * sx(y, 16)) << 16
                        self.acc[n] = (p + (self.acc[n] if op[2] == "a" else 0)) & MASK48
                        out.append(0)   # result value not used by the kernel (sink)
                    else:
                        if op == "vand":
                            val = x & y
                        elif op == "vxor":
                            val = x ^ y
                        elif op == "vaddc":
                            val = x + y
                            co |= (val >> 16) << n
                        elif op == "vadd":
                            val = sx(x, 16) + sx(y, 16) + ((self.vco >> n) & 1)
                        else:
                            raise ValueError(op)
                        self.acc[n] = (self.acc[n] & ~0xFFFF) | (val & 0xFFFF)
                        if op == "vadd":
                            if val > 32767 or val < -32768:
                                raise OverflowError("vadd saturated: output exceeds int32 contract")
                        out.append(val & 0xFFFF)
                if op == "vaddc":
                    self.vco = co
                elif op == "vadd":
                    self.vco = 0
                if vd != 0 or op not in ("vmudn", "vmadn", "vmudm", "vmadm", "vmudh", "vmadh"):
                    v[vd] = out
            else:
                raise ValueError("unsupported op " + op)
            g["zero"] = 0
            pc = nxt


# ---------------------------------------------------------------------------
# Reference and checks
# ---------------------------------------------------------------------------

def read_tiles(path: Path):
    """Yield (name, bits, rows, cols_padded, blocks) from a T64TIL02 pack.

    blocks[g][r8] = (u rows 8x64, scales_be 8) via the T64TIL02 row layout."""
    raw = path.read_bytes()
    assert raw[:8] == b"T64TIL02", raw[:8]
    n, table_off, data_off, group, flags = struct.unpack_from(">5I", raw, 52)
    for i in range(n):
        base = table_off + i * 84
        name = raw[base:base + 40].split(b"\0")[0].decode()
        rows, cols, pad, kind, code_off, code_bytes = struct.unpack_from(">6I", raw, base + 40)
        bits = struct.unpack_from(">I", raw, base + 80)[0]
        if kind != 0:
            continue
        yield name, bits, rows, pad, raw[data_off + code_off:data_off + code_off + code_bytes]


def til02_block(blob: bytes, bits: int, rows: int, g: int, r8: int):
    rb = {4: 34, 5: 42, 6: 50}[bits]
    hb = {4: 0, 5: 8, 6: 16}[bits]
    u, sc = [], []
    nrows = min(8, rows - 8 * r8)
    for lane in range(8):
        if lane >= nrows:          # T64TIL03 pads a short last block
            u.append([0] * 64)
            sc.append(PAD_SCALE)
            continue
        off = (g * rows + r8 * 8 + lane) * rb
        row = blob[off:off + rb]
        w = struct.unpack(">16H", row[:32])
        uu = [0] * 64
        for j in range(16):
            for k in range(4):
                val = (w[j] >> (4 * k)) & 15
                if bits == 5:
                    byte = row[32 + (j >> 1)]
                    h = (byte >> 4) if j & 1 else (byte & 15)
                    val |= ((h >> k) & 1) << 4
                elif bits == 6:
                    val |= ((row[32 + j] >> (2 * k)) & 3) << 4
                uu[4 * j + k] = val
        u.append(uu)
        sc.append(struct.unpack(">H", row[32 + hb:34 + hb])[0])
    return u, sc


def ref_block(bits, u, sc, x):
    """T64TIL02 fixed-point contract: (dot * scale_q15) >> 20 per row."""
    out = []
    for r in range(8):
        dot = sum((u[r][c] - BIAS[bits]) * x[c] for c in range(64))
        h = sc[r]
        e, m = (h >> 10) & 31, h & 0x3FF
        q15 = (1024 + m) << (e - 10)
        out.append((dot * q15) >> 20)
    return out


def run_blocks(text, bits, blocks, xs):
    """Run the kernel over len(blocks) consecutive blocks of one group (one x)."""
    B = NBYTES[bits]
    BB = 8 * B + 16
    d = bytearray(4096)
    COEF, OUT, DATA = 0x000, 0x100, 0x200
    nblk = len(blocks)
    assert DATA + (nblk + 1) * BB <= 4096 and OUT + 32 * (nblk + 1) <= DATA
    d[COEF:COEF + 224] = coef_table(bits, xs)
    for i, (u, sc) in enumerate(blocks):
        d[DATA + i * BB:DATA + (i + 1) * BB] = pack_block(bits, u, sc)
    rsp = RSP(d)
    rsp.g.update(a0=DATA, t9=DATA + (nblk - 1) * BB, a1=COEF, a3=OUT + 32)
    rsp.run(text, f".Lentry{bits}v2")
    res = []
    for i in range(nblk):
        base = OUT + 32 + 32 * i
        lo = struct.unpack(">8H", d[base:base + 16])
        hi = struct.unpack(">8h", d[base + 16:base + 32])
        res.append([(hi[r] << 16) | lo[r] for r in range(8)])
    return res


def check(tiles: Path, nblocks_cap: int, seed: int, text: str) -> dict:
    rng = random.Random(seed)
    stats = {"blocks": 0, "rows": 0, "mismatches": 0, "by_width": {}, "edge_cases": 0,
             "x_patterns": ["random", "+16", "-16", "alternating"]}
    sel = []
    all_blocks = []
    min_exp = 99
    max_exp = 0
    bad6 = 0
    total_til03 = 0
    for name, bits, rows, pad, blob in read_tiles(tiles):
        groups = pad // 64
        total_til03 += groups * ((rows + 7) // 8) * (8 * NBYTES[bits] + 16)
        for g in range(groups):
            for r8 in range((rows + 7) // 8):
                all_blocks.append((name, bits, rows, g, r8, blob))
    # Scale-exponent and 6-bit corner checks over EVERY row of the pack.
    for name, bits, rows, pad, blob in read_tiles(tiles):
        rb = {4: 34, 5: 42, 6: 50}[bits]
        hb = {4: 0, 5: 8, 6: 16}[bits]
        for off in range(0, len(blob), rb):
            h = struct.unpack(">H", blob[off + 32 + hb:off + 34 + hb])[0]
            e = (h >> 10) & 31
            assert h >> 15 == 0, "negative scale"
            min_exp, max_exp = min(min_exp, e), max(max_exp, e)
            if bits == 6:
                row = blob[off:off + rb]
                if row[:32] == b"\0" * 32 and row[32:48] == b"\0" * 16:
                    bad6 += 1     # all u = 0 -> all codes -32
    stats.update(scale_exp_min=min_exp, scale_exp_max=max_exp,
                 sixbit_all_minus32_rows=bad6, til03_total_bytes=total_til03)
    rng.shuffle(all_blocks)
    by = defaultdict(list)
    for t in all_blocks:
        by[t[1]].append(t)
    for bits in (4, 5, 6):
        picked = by[bits][:nblocks_cap]
        w = {"blocks": 0, "mismatches": 0, "roundtrip_ok": True}
        # Run in chunks of up to 6 consecutive DMEM blocks.
        for ci in range(0, len(picked), 6):
            chunk = picked[ci:ci + 6]
            blocks = [til02_block(t[5], bits, t[2], t[3], t[4]) for t in chunk]
            for u, sc in blocks:
                if unpack_block(bits, pack_block(bits, u, sc)) != (u, sc):
                    w["roundtrip_ok"] = False
            pat = (ci // 6) % 4
            if pat == 0:
                xs = [rng.randint(-16, 16) for _ in range(64)]
            elif pat == 1:
                xs = [16] * 64
            elif pat == 2:
                xs = [-16] * 64
            else:
                xs = [16 if (c + ci) % 2 else -16 for c in range(64)]
            got = run_blocks(text, bits, blocks, xs)
            for t, (u, sc), gr in zip(chunk, blocks, got):
                nrows = min(8, t[2] - 8 * t[4])
                if nrows < 8:
                    stats["partial_blocks_checked"] = stats.get("partial_blocks_checked", 0) + 1
                exp = ref_block(bits, u, sc, xs)
                exp = [sx(e_, 32) for e_ in exp][:nrows]
                gr = gr[:nrows]
                if gr != exp:
                    w["mismatches"] += sum(1 for a_, b_ in zip(gr, exp) if a_ != b_)
                w["blocks"] += 1
        # Synthetic edge blocks: extreme codes and extreme scales.
        bias = BIAS[bits]
        for kind in range(6):
            u = [[(0 if kind % 2 == 0 else (1 << bits) - 1)] * 64 for _ in range(8)]
            if kind >= 4:
                u = [[rng.randrange(1 << bits) for _ in range(64)] for _ in range(8)]
            if bits == 6 and kind == 0:
                u[0][0] = 1      # avoid the excluded all -32 row
                for r in range(8):
                    u[r][r] = 1
            sc = [(30 if kind < 2 else 14 + r) << 10 | (0x3FF if r % 2 else 0) for r in range(8)]
            if kind >= 4:
                sc = [(rng.randint(14, 30) << 10) | rng.randrange(1024) for _ in range(8)]
            for xs in ([16] * 64, [-16] * 64, [rng.randint(-16, 16) for _ in range(64)]):
                dots = [sum((u[r][c] - bias) * xs[c] for c in range(64)) for r in range(8)]
                if max(dots) > 32767:
                    # The single excluded corner: 64 codes of -2^(bits-1) times x = -16.
                    stats["excluded_precondition_cases"] = stats.get("excluded_precondition_cases", 0) + 1
                    continue
                got = run_blocks(text, bits, [(u, sc)], xs)[0]
                exp = [sx(e_, 32) for e_ in ref_block(bits, u, sc, xs)]
                if any(abs(e_) >= 1 << 31 for e_ in ref_block(bits, u, sc, xs)):
                    continue
                w["mismatches"] += sum(1 for a_, b_ in zip(got, exp) if a_ != b_)
                w["blocks"] += 1
                stats["edge_cases"] += 1
        stats["by_width"][f"{bits}b"] = w
        stats["blocks"] += w["blocks"]
        stats["mismatches"] += w["mismatches"]
    stats["rows"] = stats["blocks"] * 8
    stats["ok"] = stats["mismatches"] == 0 and all(w["roundtrip_ok"] for w in stats["by_width"].values())
    return stats


def repack_til03(tiles: Path, out: Path) -> dict:
    """Rewrite a T64TIL02 container as T64TIL03 (same header/table format).

    Quantized payloads become byte-planar blocks; a short last block is padded
    to 8 rows (zero codes, PAD_SCALE).  F32 payloads are copied unchanged."""
    raw = tiles.read_bytes()
    assert raw[:8] == b"T64TIL02"
    n, table_off, data_off, group, flags = struct.unpack_from(">5I", raw, 52)
    table, data = bytearray(), bytearray()
    q_total = q_til02 = 0
    for i in range(n):
        base = table_off + i * 84
        ent = bytearray(raw[base:base + 84])
        (rows, cols, pad, kind, code_off, code_bytes, scale_off, scale_bytes,
         f32_off, f32_bytes) = struct.unpack_from(">10I", raw, base + 40)
        bits = struct.unpack_from(">I", raw, base + 80)[0]
        while len(data) % 16:
            data.append(0)
        if kind == 0:
            blob = raw[data_off + code_off:data_off + code_off + code_bytes]
            outb = bytearray()
            for g in range(pad // 64):
                for r8 in range((rows + 7) // 8):
                    u, sc = til02_block(blob, bits, rows, g, r8)
                    outb += pack_block(bits, u, sc)
            assert len(outb) == (pad // 64) * ((rows + 7) // 8) * (8 * NBYTES[bits] + 16)
            struct.pack_into(">II", ent, 40 + 16, len(data), len(outb))
            data += outb
            q_total += len(outb)
            q_til02 += code_bytes
        else:
            struct.pack_into(">I", ent, 40 + 32, len(data))
            data += raw[data_off + f32_off:data_off + f32_off + f32_bytes]
        table += ent
    new_data_off = data_off          # header and table sizes unchanged
    head = bytearray(raw[:new_data_off])
    head[:8] = b"T64TIL03"
    head[table_off:table_off + len(table)] = table
    blob = bytes(head) + bytes(data)
    out.write_bytes(blob)
    return {"magic": "T64TIL03", "quantized_bytes": q_total, "til02_quantized_bytes": q_til02,
            "padding_bytes": q_total - q_til02, "file_bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", type=Path, default=KERNEL)
    c = sub.add_parser("check")
    c.add_argument("--tiles", type=Path, required=True)
    c.add_argument("--kernel", type=Path, default=KERNEL)
    c.add_argument("--blocks", type=int, default=600)
    c.add_argument("--seed", type=int, default=20261201)
    c.add_argument("--json", type=Path)
    p = sub.add_parser("pack")
    p.add_argument("--tiles", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for bits in (4, 5, 6):
        check_layout(bits)
    if args.cmd == "gen":
        args.out.write_text(gen_file())
        print(args.out)
    elif args.cmd == "check":
        st = check(args.tiles, args.blocks, args.seed, args.kernel.read_text())
        st["kernel_sha256"] = hashlib.sha256(args.kernel.read_bytes()).hexdigest()
        st["tiles_sha256"] = hashlib.sha256(args.tiles.read_bytes()).hexdigest()
        txt = json.dumps(st, indent=2)
        if args.json:
            args.json.write_text(txt + "\n")
        print(txt)
        return 0 if st["ok"] else 1
    elif args.cmd == "pack":
        print(json.dumps(repack_til03(args.tiles, args.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
