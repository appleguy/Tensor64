"""HOST: sequential functional RSP subset interpreter, independent of Tick.

Consumes final words, checks every DMEM access and branch. It intentionally
models neither elapsed clocks nor undocumented failure on uncertain hazards.
Private emulator source was consulted; none is copied into this file.
"""
from dataclasses import dataclass
from hashlib import sha256
from isa import decode, sx

MASK48 = (1 << 48)-1


def fnv(data):
    h = 2166136261
    for b in data: h = ((h ^ b)*16777619) & 0xffffffff
    return h


def fixture(seed):
    # Nonzero byte pattern throughout DMEM includes output guards. Vector
    # operands are small signed numbers; the final input vector is all zero.
    state, data = seed, bytearray(4096)
    for i in range(4096):
        state ^= state << 13 & 0xffffffff
        state ^= state >> 17
        state ^= state << 5 & 0xffffffff
        data[i] = state & 255
    for r in range(32):
        for lane in range(8):
            value = 0 if r == 31 else ((r*37+lane*101+seed) % 1009)-504
            data[16*r+2*lane:16*r+2*lane+2] = (value & 65535).to_bytes(2, "big")
    return data


@dataclass(frozen=True)
class Step:
    pc: int
    word: int
    address: int | None = None
    width: int = 0
    taken: bool = False
    target_entry: bool = False


@dataclass
class Result:
    dmem: bytes
    trace: tuple[Step, ...]
    registers: tuple[int, ...]
    vectors: tuple[tuple[int, ...], ...]

    @property
    def digest(self): return fnv(self.dmem)

    @property
    def sha256(self): return sha256(self.dmem).hexdigest()


def execute(words, initial, *, max_steps=10000):
    if len(words) != 1024 or len(initial) != 4096:
        raise ValueError("full 4KiB IMEM and DMEM required")
    dmem, g, v, acc, flags = bytearray(initial), [0]*32, [[0]*8 for _ in range(32)], [0]*8, [0]*3
    divin = divout = 0
    divpending = False
    pc, pending, target_entry = 0, None, True
    trace = []

    def putlane(r, lane, val): v[r][lane] = val & 65535
    def vbytes(r): return bytearray().join(x.to_bytes(2, "big") for x in v[r])
    def setbytes(r, b): v[r] = [int.from_bytes(b[i:i+2], "big") for i in range(0,16,2)]
    def read(addr, count): return bytes(dmem[(addr+i)&4095] for i in range(count))
    def write(addr, b):
        for i, val in enumerate(b): dmem[(addr+i)&4095] = val
    def sat(n): return max(-32768, min(32767, n)) & 65535
    def low(n, val): acc[n] = (acc[n] & ~65535) | (val & 65535)
    def selected(r, e):
        if e in (0,1): return v[r][:]
        if e >= 8: return [v[r][e-8]]*8
        if e in (2,3): return [v[r][(i & ~1)+(e & 1)] for i in range(8)]
        return [v[r][(i & ~3)+(e & 3)] for i in range(8)]

    for _ in range(max_steps):
        if not 0 <= pc < 4096 or pc % 4: raise ValueError("invalid PC")
        word, old_pending = words[pc//4], pending
        ins = decode(word)
        op, rs, rt, rd, e = ins.op, ins.rs, ins.rt, ins.rd, ins.e
        pending, address, width, taken = None, None, 0, False
        if old_pending is not None and op in {"beq", "bne", "break"}:
            raise ValueError("branch/halt in delay slot")
        if op == "break":
            trace.append(Step(pc, word, target_entry=target_entry))
            return Result(bytes(dmem), tuple(trace), tuple(g), tuple(tuple(a) for a in v))
        if op == "nop": pass
        elif op == "addiu": g[rt] = g[rs]+ins.imm & 0xffffffff
        elif op == "ori": g[rt] = g[rs] | ins.imm
        elif op == "addu": g[rd] = g[rs]+g[rt] & 0xffffffff
        elif op == "xor": g[rd] = g[rs] ^ g[rt]
        elif op in {"beq", "bne"}:
            taken = (g[rs] == g[rt]) == (op == "beq")
            pending = ((pc+4+4*ins.imm) if taken else pc+8) & 4095
        elif op in {"lw", "sw"}:
            address, width = (g[rs]+ins.imm) & 4095, 4
            if address % 4: raise ValueError("unaligned scalar memory outside subset")
            if op == "lw": g[rt] = int.from_bytes(read(address, 4), "big")
            else: write(address, g[rt].to_bytes(4, "big"))
        elif op in {"lqv", "sqv", "ldv", "ltv"}:
            address, width = (g[rs]+ins.imm) & 4095, (8 if op == "ldv" else 16)
            if op == "ltv":
                start = address & ~7
                cursor = ((address & 8)+e) & 15
                for lane in range(8):
                    reg = (rt & ~7)+((e//2+lane) & 7)
                    putlane(reg, lane, int.from_bytes(bytes(dmem[(start+(cursor+j)%16)&4095] for j in (0,1)), "big"))
                    cursor = (cursor+2) & 15
            else:
                b = vbytes(rt)
                count = min(8,16-e) if op == "ldv" else 16-(address & 15)
                if op in {"lqv", "ldv"}:
                    count = min(count, 16-e)
                    b[e:e+count] = read(address, count)
                    setbytes(rt, b)
                else: write(address, bytes(b[(e+i)&15] for i in range(count)))
        elif op == "mfc2":
            b = vbytes(rd)
            g[rt] = sx(b[e] << 8 | b[(e+1)&15],16) & 0xffffffff
        elif op == "mtc2":
            b = vbytes(rd)
            b[e] = g[rt] >> 8 & 255
            if e < 15: b[e+1] = g[rt] & 255
            setbytes(rd,b)
        elif op == "ctc2": flags[rd] = g[rt] & (255 if rd == 2 else 65535)
        elif op == "cfc2": g[rt] = sx(flags[rd],16) & 0xffffffff
        elif op == "vnop": pass
        elif op == "vsar":
            v[rd] = [(a >> {8:32,9:16,10:0}[e]) & 65535 for a in acc] if e in (8,9,10) else [0]*8
        elif op in {"vmov", "vrcp", "vrcpl", "vrcph"}:
            vt = selected(rt, e)
            for n in range(8): low(n, vt[n])
            if op == "vmov": putlane(rd, rs & 7, vt[rs & 7])
            elif op == "vrcph":
                putlane(rd,rs & 7, divout)
                divin, divpending = v[rt][e & 7], True
            else:
                inp = sx(divin << 16 | v[rt][e & 7],32) if op == "vrcpl" and divpending else sx(v[rt][e & 7],16)
                # Probe deliberately tests zero inputs only, a documented
                # special value. Refuse to invent a general divider oracle.
                if inp != 0: raise ValueError("reciprocal subset requires zero input")
                divpending, divout = False, 0x7fff
                putlane(rd,rs & 7,0xffff)
        else:
            vs, vt, out = v[rs][:], selected(rt,e), []
            co, cc = 0, 0
            for n, (a,b) in enumerate(zip(vs,vt)):
                if op == "vand": val = a & b
                elif op == "vxor": val = a ^ b
                elif op == "vaddc":
                    val = a+b
                    co |= (val >> 16) << n
                elif op == "vadd":
                    val = sx(a,16)+sx(b,16)+((flags[0] >> n) & 1)
                elif op == "vlt":
                    choose = sx(a,16) < sx(b,16) or (a == b and flags[0] >> n & 1 and flags[0] >> (n+8) & 1)
                    cc |= int(bool(choose)) << n
                    val = a if choose else b
                elif op == "vmrg": val = a if flags[1] >> n & 1 else b
                elif op in {"vmudh", "vmadh"}:
                    product = (sx(a,16)*sx(b,16)) << 16
                    acc[n] = (product+(acc[n] if op == "vmadh" else 0)) & MASK48
                    val = sat(sx(acc[n],48) >> 16)
                else: raise ValueError("unimplemented semantics "+op)
                if op not in {"vmudh","vmadh"}: low(n,val)
                out.append(sat(val) if op == "vadd" else val & 65535)
            v[rd] = out
            if op == "vaddc": flags[0] = co
            if op in {"vadd","vlt","vmrg"}: flags[0] = 0
            if op == "vlt": flags[1] = cc
        g[0] = 0
        trace.append(Step(pc,word,address,width,taken,target_entry))
        target_entry = old_pending is not None and trace[-2].taken
        pc = old_pending if old_pending is not None else (pc+4)&4095
    raise ValueError("instruction bound exceeded without BREAK")
