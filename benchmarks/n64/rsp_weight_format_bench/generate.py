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

def emit(name, body, newk=False, spill=False, post=()):
    lines = ["#include <rsp.inc>", ".set noreorder", ".set at", ".text", ".globl _start", "_start:",
             "    lw s1, 0(zero)",
             "    lqv %s, 0, 16, zero" % V(MASK), "    lqv %s, 0, 32, zero" % V(M4096),
             "    lqv %s, 0, 48, zero" % V(M256), "    lqv %s, 0, 64, zero" % V(M16),
             "    addiu t9, zero, %d" % XB]
    if newk:
        lines += ["    lqv %s, 0, %d, zero" % (V(KA), KA_OFF), "    lqv %s, 0, %d, zero" % (V(KB), KB_OFF),
                  "    addiu t7, zero, %d" % XH]
    lines += [".Lrep:", "    # LOOP_BEGIN", "    addiu t8, zero, %d" % WB]
    lines += body.l
    lines += ["    addiu s1, s1, -1", "    bgtz s1, .Lrep", "    nop", "    # LOOP_END"]
    if spill:   # batched kernels: 32-bit running sum T_HI:T_MD stands in for ACC[47:16]
        lines += ["    sqv %s, 0, %d, zero" % (V(T_HI), OUT), "    sqv %s, 0, %d, zero" % (V(T_MD), OUT + 16)]
    else:
        lines += ["    vsar %s, COP2_ACC_MD" % V(30), "    vsar %s, COP2_ACC_HI" % V(31),
                  "    sqv %s, 0, %d, zero" % (V(31), OUT), "    sqv %s, 0, %d, zero" % (V(30), OUT + 16)]
    if newk:
        lines += ["    vsar %s, COP2_ACC_LO" % V(29), "    sqv %s, 0, %d, zero" % (V(29), OUT + 32)]
    lines += ["    " + l for l in post]
    lines += ["    mtc0 zero, COP0_SEMAPHORE", "    break", "    nop", "", ".data", ".align 3", ".word 0, 0", ""]
    (HERE / ("rsp_wfmt_%s.S" % name)).write_text("\n".join(lines))

# --- Low-bit variants (b-5fbif.6). Every VU multiply (vmudl too) writes ACC, so the unpack
# either uses no multiply (in-place radix fold, VCC/VMRG masks) or runs per batch and spills
# ACC[47:16] into a 32-bit running sum T_HI:T_MD (vsar + vaddc/vadd). ---
KA_OFF, KB_OFF, XH = 0x050, 0x060, 0xC00   # per-variant constants; plain X for w3_vcc hi plane
KA, KB, T_MD, T_HI, XHREG = 22, 23, 20, 21, (20, 21)

class Macs:
    """Column-order MACs; loads X vector g+1 when column 8g is issued (double buffer)."""
    def __init__(self, b, first, rest, xregs=XREG, base="t9"):
        self.b, self.f, self.r, self.x, self.base = b, first, rest, xregs, base
        self.load(0)
    def load(self, g):
        self.b.e("lqv %s, 0, %d, %s" % (V(self.x[g % 2]), g * 16, self.base))
    def mac(self, w, c):
        if c % 8 == 0 and c // 8 + 1 < 16: self.load(c // 8 + 1)
        op = self.f if self.b.first else self.r
        self.b.first = False
        self.b.e("%s %s, %s, %s.e%d" % (op, V(ACC), V(w), V(self.x[(c // 8) % 2]), c % 8))

def inplace(nf):
    """luv byte = nf fields of 8/nf bits at bit 7+j*8/nf; prefix masks KB.e(j-1); fold in X'."""
    b = Body(); w = WStream(b, "luv"); m = Macs(b, "vmudh", "vmadh")
    ng = 128 // nf
    L = lambda p: 16 + p % 4
    U = lambda p, j: (nf - 1) * (p % 4) + j - 1
    def vands(p): return ["vand %s, %s, %s.e%d" % (V(U(p, j)), V(L(p)), V(KB), j - 1) for j in range(1, nf)]
    for p in range(3): w.load(L(p), 8 * p)
    for s in vands(0): b.e(s)
    for p in range(ng):
        if p + 3 < ng: w.load(L(p + 3), 8 * (p + 3))
        nxt = vands(p + 1) if p + 1 < ng else []
        regs = [L(p)] + [U(p, j) for j in range(1, nf)]
        for j, r in enumerate(regs):
            m.mac(r, nf * p + j)
            if j < len(nxt): b.e(nxt[j])
    return b

def w3_vcc():
    """3-bit = 2-bit plane (in-place fold, X') + 1-bit plane: scalar lbu/ctc2 mask, vmrg 0x8000|0."""
    b = Body(); w = WStream(b, "luv"); lo = Macs(b, "vmudh", "vmadh"); hi = Macs(b, "vmudh", "vmadh", XHREG, "t7")
    L = lambda p: 16 + p % 4
    U = lambda p, j: 3 * (p % 4) + j - 1
    t = lambda c: "t%d" % (c % 2)
    for p in range(3): w.load(L(p), 8 * p)
    b.e("lbu %s, %d(t8)" % (t(0), 256))
    for p in range(32):
        if p + 3 < 32: w.load(L(p + 3), 8 * (p + 3))
        for j in range(1, 4): b.e("vand %s, %s, %s.e%d" % (V(U(p, j)), V(L(p)), V(KB), j - 1))
        for j in range(4):
            c = 4 * p + j
            b.e("ctc2 %s, COP2_CTRL_VCC" % t(c))
            if c + 1 < 128: b.e("lbu %s, %d(t8)" % (t(c + 1), 256 + c + 1))
            lo.mac(L(p) if j == 0 else U(p, j), c)
            b.e("vmrg %s, %s, %s.e3" % (V(12 + j), V(KA), V(KB)))
            hi.mac(12 + j, c)
    return b

def t_vcc():
    """Ternary: halfword (N<<8)|P per column; ctc2 P, vmrg 1|0; ctc2 N, vmrg -1|w; MAC."""
    b = Body(); m = Macs(b, "vmudh", "vmadh")
    b.e("vxor %s, %s, %s" % (V(T_MD), V(T_MD), V(T_MD)))
    t = lambda c: "t%d" % (c % 2)
    b.e("lhu %s, 0(t8)" % t(0))
    for c in range(128):
        r = c % 8
        b.e("ctc2 %s, COP2_CTRL_VCC" % t(c))
        b.e("srl t2, %s, 8" % t(c))
        if c + 1 < 128: b.e("lhu %s, %d(t8)" % (t(c + 1), 2 * (c + 1)))
        b.e("vmrg %s, %s, %s.e0" % (V(r), V(KA), V(T_MD)))
        b.e("ctc2 t2, COP2_CTRL_VCC")
        if c: m.mac((c - 1) % 8, c - 1)
        b.e("vmrg %s, %s, %s" % (V(r), V(KB), V(r)))
    m.mac(127 % 8, 127)
    return b

def batched(kind):
    """Multiply-based unpack per batch; MAC (vmudh restarts ACC); spill ACC[47:16] into T."""
    b = Body(); m = Macs(b, "vmudh", "vmadh")
    for r in (T_MD, T_HI): b.e("vxor %s, %s, %s" % (V(r), V(r), V(r)))
    def spill():
        b.e("vsar %s, COP2_ACC_MD" % V(30)); b.e("vsar %s, COP2_ACC_HI" % V(31))
        b.e("vaddc %s, %s, %s" % (V(T_MD), V(T_MD), V(30))); b.e("vadd %s, %s, %s" % (V(T_HI), V(T_HI), V(31)))
    if kind == "t5":
        w = WStream(b, "luv")
        for k0 in range(0, 26, 3):
            gs = range(k0, min(k0 + 3, 26))
            for i, g in enumerate(gs): w.load(16 + i, 8 * g)
            nt = {g: (3 if g == 25 else 5) for g in gs}
            for i, g in enumerate(gs): b.e("vmudl %s, %s, %s.e0" % (V(5 * i), V(16 + i), V(KB)))
            for k in range(1, 5):
                for i, g in enumerate(gs):
                    if k < nt[g]: b.e("vmudl %s, %s, %s.e%d" % (V(5 * i + k), V(5 * i), V(KB), k))
            b.first = True
            for i, g in enumerate(gs):
                for k in range(nt[g]): m.mac(5 * i + k, 5 * g + k)
            spill()
        return b
    w = WStream(b, "w4")
    for k0 in range(0, 32, 4):
        qs = range(k0, k0 + 4)
        for q in qs: w.load(16 + q % 4, q * 16)
        if kind == "bfp" and k0 % 8 == 0: w.load(KA, 512 + 16 * (k0 // 8))
        for j in (0, 1, 2): [b.e(unpack_stage(q % 4, 16 + q % 4, j)) for q in qs]
        for q in qs: b.e(mask(q % 4, 1))
        for q in qs: b.e(unpack_stage(q % 4, 16 + q % 4, 3))
        for q in qs: b.e(mask(q % 4, 2))
        if kind == "cmp":   # v = s*(|s|+4), s = n-8
            for c4 in range(0, 16, 4):
                cs = range(c4, c4 + 4)
                for c in cs: b.e("vsub %s, %s, %s.e0" % (V(c), V(c), V(KB)))
                for c in cs: b.e("vabs %s, %s, %s" % (V(16 + c % 4), V(c), V(c)))
                for c in cs: b.e("vadd %s, %s, %s.e1" % (V(16 + c % 4), V(16 + c % 4), V(KB)))
                for c in cs: b.e("vmudh %s, %s, %s" % (V(c), V(c), V(16 + c % 4)))
        if kind == "bfp":   # w = n * 2^e (per-row int16 2^e, one vector per 32 columns)
            for c in range(16): b.e("vmudh %s, %s, %s" % (V(c), V(c), V(KA)))
        b.first = True
        for q in qs:
            for j in range(4): m.mac(4 * (q % 4) + j, 4 * q + j)
        spill()
    return b

def mpeg():
    """MPEG ops: timed loop of 32x(vmulq, vmacq, vrndp, vrndn); then 6 conformance cases to 0x400."""
    b = Body()
    for r, off in ((1, 0x300), (2, 0x310), (3, 0x320)): b.e("lqv %s, 0, %d, zero" % (V(r), off))
    for i in range(32):
        b.e("vmulq %s, %s, %s" % (V(4 + i % 4), V(1), V(2))); b.e("vmacq %s" % V(8 + i % 4))
        b.e("vrndp %s, %s" % (V(12 + i % 4), V(2))); b.e("vrndn %s, %s" % (V(16 + i % 4), V(2)))
    return b

MPEG_CASES = ["vmulq v4, v1, v2", "vmacq v4", "vrndp v4, v2", "vrndn v4, v2", "vrndp16 v4, v2", "vrndn16 v4, v2"]
def mpeg_post():
    out = ["addiu t0, zero, 0x400"]
    for i, op in enumerate(MPEG_CASES):
        if i >= 2: out.append("vmudh $v09, $v03, %s.e0" % V(KA))   # ACC = C << 16
        out.append(op.replace("v4", "$v04").replace("v1", "$v01").replace("v2", "$v02"))
        for k, part in enumerate(("HI", "MD", "LO")): out.append("vsar %s, COP2_ACC_%s" % (V(5 + k), part))
        for k in range(4): out.append("sqv %s, 0, %d, t0" % (V(4 + k), 64 * i + 16 * k))
    return out

VARIANTS = ["w16", "w8_lpv", "w8_luv", "w4_serial", "w4_grouped", "w4_swpipe", "w4_dualfill",
            "w2_xd", "w4_xd", "w3_vcc", "t_vcc", "w4_bat", "t5_bat", "w4_cmp", "w4_bfp"]
NEW = {"w2_xd", "w4_xd", "w3_vcc", "t_vcc", "w4_bat", "t5_bat", "w4_cmp", "w4_bfp"}
SPILL = {"w4_bat", "t5_bat", "w4_cmp", "w4_bfp"}
def build(v):
    if v == "w16": return simple("lqv", 16)
    if v == "w8_lpv": return simple("lpv", 8)
    if v == "w8_luv": return simple("luv", 8)
    if v == "w2_xd": return inplace(4)
    if v == "w4_xd": return inplace(2)
    if v == "w3_vcc": return w3_vcc()
    if v == "t_vcc": return t_vcc()
    if v in SPILL: return batched({"w4_bat": "w4", "t5_bat": "t5", "w4_cmp": "cmp", "w4_bfp": "bfp"}[v])
    return w4(v.split("_", 1)[1])

if __name__ == "__main__":
    for v in VARIANTS: emit(v, build(v), newk=v in NEW, spill=v in SPILL)
    emit("mpeg", mpeg(), newk=True, post=mpeg_post())
    print(" ".join("rsp_wfmt_" + v for v in VARIANTS + ["mpeg"]))
