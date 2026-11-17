#!/usr/bin/env python3
"""Emit RSP ucode: one 8-row x 128-col GEMV slab per loop iteration, DMEM resident.

DMEM map: 0x000 reps word | 0x010 consts (15,4096,256,16) | 0x100 X (128 x i16)
          0x200 out (HI 16B, MD 16B) | 0x300 W slab.  Column-major: one vector per
column, lane = row, so vmudh/vmadh with element-broadcast X needs no reduction.
Loop body sits between '# LOOP_BEGIN' and '# LOOP_END' for predict_pipe.py.
"""
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
XB, OUT, WB, CB = 0x100, 0x200, 0x300, 0x010
V = lambda n: "$v%02d" % n
ACC, MASK, M4096, M256, M16 = 30, 24, 25, 26, 27
XREG = (28, 29)

class Body:
    def __init__(self): self.l = []; self.first = True
    def e(self, s): self.l.append("    " + s)
    def mac(self, w, g, e):
        op = "vmudh" if self.first else "vmadh"
        self.first = False
        self.e("%s %s, %s, %s.e%d" % (op, V(ACC), V(w), V(XREG[g % 2]), e))
    def lx(self, g): self.e("lqv %s, 0, %d, t9" % (V(XREG[g % 2]), g * 16))  # t9 = XB

class WStream:
    """Loads W vectors with t8 base, stepping t8 so offsets stay in +-63 units."""
    def __init__(self, body, kind):
        self.b, self.kind, self.cur = body, kind, 0
        self.unit, self.win = (16, 1024) if kind in ("lqv", "w4") else (8, 512)
    def load(self, reg, off):
        step = off // self.win
        while self.cur < step:
            self.b.e("addiu t8, t8, %d" % self.win); self.cur += 1
        op = "lqv" if self.kind in ("lqv", "w4") else self.kind
        self.b.e("%s %s, 0, %d, t8" % (op, V(reg), off % self.win))

def simple(kind, colbytes):
    b = Body(); w = WStream(b, kind)
    DEPTH = 4
    for g in range(2 * 0 + 1): pass
    b.lx(0)
    for c in range(DEPTH): w.load(c % 8, c * colbytes)
    for c in range(128):
        if c % 8 == 0 and c // 8 + 1 < 16: b.lx(c // 8 + 1)
        b.mac(c % 8, c // 8, c % 8)
        if c + DEPTH < 128: w.load((c + DEPTH) % 8, (c + DEPTH) * colbytes)
    return b

# --- W4: per packed vector q (4 columns): P=lqv, o0..o3 = nibbles 0..3 ---
def reg_o(slot, j): return 4 * slot + j
def reg_p(slot): return 16 + slot            # v16..v19 (grouped) / banks in swpipe
def unpack_stage(slot, p, j, o=None):
    o = (lambda s, k: 4 * s + k) if o is None else o
    return {0: "vand %s, %s, %s" % (V(o(slot, 0)), V(p), V(MASK)),
            1: "vmudl %s, %s, %s" % (V(o(slot, 1)), V(p), V(M4096)),
            2: "vmudl %s, %s, %s" % (V(o(slot, 2)), V(p), V(M256)),
            3: "vmudl %s, %s, %s" % (V(o(slot, 3)), V(p), V(M16))}[j]
def mask(slot, j): return "vand %s, %s, %s" % (V(4 * slot + j), V(4 * slot + j), V(MASK))

def w4(order):
    b = Body(); NQ = 32
    ld = lambda q, r: "lqv %s, 0, %d, t8" % (V(r), q * 16)
    if order == "serial":          # one q at a time, dependent chain issued back to back
        for q in range(NQ):
            if q % 2 == 0: b.lx(q // 2)
            s = q % 4
            b.e(ld(q, 16 + s))
            for j in (0, 1): b.e(unpack_stage(s, 16 + s, j))
            b.e(mask(s, 1)); b.e(unpack_stage(s, 16 + s, 2)); b.e(mask(s, 2))
            b.e(unpack_stage(s, 16 + s, 3))
            for j in range(4): b.mac(4 * s + j, q // 2, 4 * (q % 2) + j)
    elif order in ("grouped", "dualfill"):  # 4 q at a time, ops grouped by type
        for gq in range(0, NQ, 4):
            qs = range(gq, gq + 4)
            lds = [ld(q, 16 + q % 4) for q in qs]
            xl = [("lqv %s, 0, %d, t9" % (V(XREG[g % 2]), g * 16)) for g in (gq // 2, gq // 2 + 1)]
            vu = [unpack_stage(q % 4, 16 + q % 4, 0) for q in qs] + \
                 [unpack_stage(q % 4, 16 + q % 4, 1) for q in qs] + \
                 [unpack_stage(q % 4, 16 + q % 4, 2) for q in qs] + \
                 [mask(q % 4, 1) for q in qs] + \
                 [unpack_stage(q % 4, 16 + q % 4, 3) for q in qs] + \
                 [mask(q % 4, 2) for q in qs]
            su = lds + xl
            if order == "grouped":
                for s in su: b.e(s)
                for s in vu: b.e(s)
            else:                      # first load up front, rest paired under VU ops
                b.e(su[0]); rest = su[1:]
                for i, s in enumerate(vu):
                    b.e(s)
                    if i < len(rest): b.e(rest[i])
            for q in qs:
                for j in range(4): b.mac(4 * (q % 4) + j, q // 2, 4 * (q % 2) + j)
    elif order == "swpipe":        # unpack of group k+1 interleaved with MACs of group k
        # group = 2 q (8 columns = one X vector); two register banks A/B
        def bank(k): return k % 2
        def pr(k, s): return 16 + 2 * bank(k) + s       # v16..v19
        def orr(k, s, j): return 8 * bank(k) + 4 * s + j  # v0..v15
        def unp(k):
            ops = []
            for s in range(2):
                p = pr(k, s); o = lambda ss, jj, k=k: orr(k, ss, jj)
                ops += [ld(2 * k + s, p)]
            for s in range(2): ops.append(unpack_stage(s, pr(k, s), 0, lambda ss, jj, k=k: orr(k, ss, jj)))
            for s in range(2): ops.append(unpack_stage(s, pr(k, s), 1, lambda ss, jj, k=k: orr(k, ss, jj)))
            for s in range(2): ops.append(unpack_stage(s, pr(k, s), 2, lambda ss, jj, k=k: orr(k, ss, jj)))
            for s in range(2): ops.append("vand %s, %s, %s" % (V(orr(k, s, 1)), V(orr(k, s, 1)), V(MASK)))
            for s in range(2): ops.append(unpack_stage(s, pr(k, s), 3, lambda ss, jj, k=k: orr(k, ss, jj)))
            for s in range(2): ops.append("vand %s, %s, %s" % (V(orr(k, s, 2)), V(orr(k, s, 2)), V(MASK)))
            return ops
        NG = NQ // 2
        for s in unp(0): b.e(s)
        for k in range(NG):
            b.lx(k)
            nxt = unp(k + 1) if k + 1 < NG else []
            macs = [(orr(k, s, j), k, 4 * s + j) for s in range(2) for j in range(4)]
            # unpack of next group needs its P loads first (SU); then alternate VU ops
            i = 0
            for m in macs:
                b.mac(*m)
                if i < len(nxt): b.e(nxt[i]); i += 1
            for s in nxt[i:]: b.e(s)
    return b

def emit(name, body, setup_t8=True, w8=False):
    lines = ["#include <rsp.inc>", ".set noreorder", ".set at", ".text", ".globl _start", "_start:",
             "    lw s1, 0(zero)",
             "    lqv %s, 0, 16, zero" % V(MASK), "    lqv %s, 0, 32, zero" % V(M4096),
             "    lqv %s, 0, 48, zero" % V(M256), "    lqv %s, 0, 64, zero" % V(M16),
             "    addiu t9, zero, %d" % XB,
             ".Lrep:", "    # LOOP_BEGIN", "    addiu t8, zero, %d" % WB]
    lines += body.l
    lines += ["    addiu s1, s1, -1", "    bgtz s1, .Lrep", "    nop", "    # LOOP_END",
              "    vsar %s, COP2_ACC_MD" % V(30), "    vsar %s, COP2_ACC_HI" % V(31),
              "    sqv %s, 0, %d, zero" % (V(31), OUT), "    sqv %s, 0, %d, zero" % (V(30), OUT + 16),
              "    mtc0 zero, COP0_SEMAPHORE", "    break", "    nop", "", ".data", ".align 3", ".word 0, 0", ""]
    (HERE / ("rsp_wfmt_%s.S" % name)).write_text("\n".join(lines))

VARIANTS = ["w16", "w8_lpv", "w8_luv", "w4_serial", "w4_grouped", "w4_swpipe", "w4_dualfill"]
def build(v):
    if v == "w16": return simple("lqv", 16)
    if v == "w8_lpv": return simple("lpv", 8)
    if v == "w8_luv": return simple("luv", 8)
    return w4(v.split("_", 1)[1])

if __name__ == "__main__":
    for v in VARIANTS: emit(v, build(v))
    print(" ".join("rsp_wfmt_" + v for v in VARIANTS))
