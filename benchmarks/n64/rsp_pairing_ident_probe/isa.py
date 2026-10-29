"""HOST: small final-word encoder/decoder; no timing or hardware claims.

Only the instruction subset used by this probe is accepted. Operands in the
decoder are numbers, independent of the generator's assembly descriptions.
"""
from dataclasses import dataclass

GPR = ("zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1",
       "t2", "t3", "t4", "t5", "t6", "t7", "s0", "s1", "s2", "s3",
       "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra")
VF = {"vmudh": 7, "vmadh": 15, "vadd": 16, "vaddc": 20, "vsar": 29,
      "vlt": 32, "vmrg": 39, "vand": 40, "vxor": 44,
      "vrcp": 48, "vrcpl": 49, "vrcph": 50, "vmov": 51, "vnop": 55}
MEM = {"lw": 35, "sw": 43, "lqv": 50, "ldv": 50, "ltv": 50, "sqv": 58}
VMEM = {"ldv": (3, 8), "lqv": (4, 16), "ltv": (11, 16), "sqv": (4, 16)}
COP = {"mfc2": 0, "cfc2": 2, "mtc2": 4, "ctc2": 6}


def sx(n, bits):
    return (n & ((1 << bits)-1)) - ((1 << bits) if n & (1 << (bits-1)) else 0)


def alu(op, rd, rs=0, value=0):
    if op in {"addu", "xor"}:
        return rs << 21 | value << 16 | rd << 11 | {"addu": 33, "xor": 38}[op]
    assert op in {"addiu", "ori"} and -(1 << 15) <= value < (1 << 16)
    return {"addiu": 9, "ori": 13}[op] << 26 | rs << 21 | rd << 16 | (value & 65535)


def vec(op, vd, vs=0, vt=0, e=0):
    assert op in VF and all(0 <= x < 32 for x in (vd, vs, vt)) and 0 <= e < 16
    return 0x4A000000 | e << 21 | vt << 16 | vs << 11 | vd << 6 | VF[op]


def mem(op, rt, base, offset=0, e=0):
    if op in VMEM:
        sub, scale = VMEM[op]
        assert offset % scale == 0 and -64 <= offset//scale < 64 and 0 <= e < 16
        return MEM[op] << 26 | base << 21 | rt << 16 | sub << 11 | e << 7 | (offset//scale & 127)
    assert op in {"lw", "sw"} and -32768 <= offset < 32768
    return MEM[op] << 26 | base << 21 | rt << 16 | (offset & 65535)


def cop(op, rt, vd, e=0):
    assert op in COP
    return 18 << 26 | COP[op] << 21 | rt << 16 | vd << 11 | e << 7


def branch(op, rs, rt, displacement):
    assert op in {"beq", "bne"} and -32768 <= displacement < 32768
    return {"beq": 4, "bne": 5}[op] << 26 | rs << 21 | rt << 16 | (displacement & 65535)


@dataclass(frozen=True)
class Decoded:
    op: str
    rs: int = 0
    rt: int = 0
    rd: int = 0
    e: int = 0
    imm: int = 0

    def assembly(self):
        if self.op in {"nop", "break"}: return self.op
        if self.op in {"addu", "xor"}:
            return f"{self.op} {GPR[self.rd]}, {GPR[self.rs]}, {GPR[self.rt]}"
        if self.op in {"addiu", "ori"}:
            return f"{self.op} {GPR[self.rt]}, {GPR[self.rs]}, {self.imm}"
        if self.op in {"lw", "sw"}:
            return f"{self.op} {GPR[self.rt]}, {self.imm}({GPR[self.rs]})"
        if self.op in {"beq", "bne"}:
            return f"{self.op} {GPR[self.rs]}, {GPR[self.rt]}, pc+{4+4*self.imm}"
        if self.op in VMEM:
            return f"{self.op} $v{self.rt:02d}, {self.e}, {self.imm}, {GPR[self.rs]}"
        if self.op in COP:
            dest = ("VCO", "VCC", "VCE")[self.rd] if self.op in {"ctc2", "cfc2"} else f"$v{self.rd:02d}.e{self.e}"
            return f"{self.op} {GPR[self.rt]}, {dest}"
        if self.op == "vsar": return f"vsar $v{self.rd:02d}, ACC_slice_{self.e}"
        return f"{self.op} $v{self.rd:02d}, $v{self.rs:02d}, $v{self.rt:02d}, e={self.e}"


def decode(word):
    if word == 0: return Decoded("nop")
    if word == 13: return Decoded("break")
    code, rs, rt, rd = word >> 26, word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
    if code == 0 and word & 63 in (33, 38) and word >> 6 & 31 == 0:
        return Decoded({33: "addu", 38: "xor"}[word & 63], rs, rt, rd)
    if code in (9, 13, 35, 43, 4, 5):
        return Decoded({9: "addiu", 13: "ori", 35: "lw", 43: "sw", 4: "beq", 5: "bne"}[code],
                       rs, rt, imm=(word & 65535) if code == 13 else sx(word, 16))
    if code == 18:
        if rs in COP.values() and (word & 127) == 0:
            name = next(k for k, v in COP.items() if v == rs)
            if name in {"cfc2", "ctc2"} and (rd > 2 or word & 2047):
                raise ValueError("unsupported control register/element")
            return Decoded(name, rt=rt, rd=rd, e=word >> 7 & 15)
        if rs >= 16 and word & 63 in VF.values():
            return Decoded(next(k for k, v in VF.items() if v == word & 63), rd=word >> 6 & 31,
                           rs=rd, rt=rt, e=rs & 15)
    if code in (50, 58):
        sub = word >> 11 & 31
        names = [k for k, (s, _) in VMEM.items() if s == sub and MEM[k] == code]
        if len(names) == 1:
            name = names[0]
            return Decoded(name, rs, rt, e=word >> 7 & 15, imm=sx(word, 7)*VMEM[name][1])
    raise ValueError(f"unsupported/reserved opcode {word:08x}")
