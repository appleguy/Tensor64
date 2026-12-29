"""Bind a bounded, straight MIPS III address/control replay to the CPU model.

The caller supplies known entry GPRs and the bytes that steer control flow.
Unknown data can flow through the integer ALU but cannot steer control or
addresses. COP1 values are intentionally opaque. Unsupported encodings fail.
"""
from struct import iter_unpack

from codesign.pipeline.cpu import CPUInstruction

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
FPU_CYCLES = {"add.s": 3, "mul.s": 5, "cvt.s.w": 5}  # NEC 7th ed., table 7-14


def signed(value, bits):
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


def bind_words(code, start, entry_gprs, read_u8, *, exit_pc, limit=20_000):
    """Return executed CPUInstructions, including executed branch delay slots."""
    words = dict(zip(range(start, start + len(code), 4),
                     (word for word, in iter_unpack(">I", code)), strict=True))
    gpr = [None] * 32
    for register, value in entry_gprs.items():
        if type(register) is not int or not 0 <= register < 32:
            raise ValueError("invalid GPR number")
        gpr[register] = value & MASK64
    gpr[0] = 0

    def require(value, pc, purpose):
        if value is None:
            raise ValueError(f"{pc:#x}: unresolved {purpose}")
        return value

    def decode(pc):
        if pc not in words:
            raise ValueError(f"PC {pc:#x} outside linked region")
        word = words[pc]
        op, rs, rt, rd, shift, fn = (word >> 26, word >> 21 & 31, word >> 16 & 31,
                                    word >> 11 & 31, word >> 6 & 31, word & 63)
        imm = signed(word, 16)
        a, b = gpr[rs], gpr[rt]

        def reg(r):
            return "zero" if r == 0 else f"r{r}"

        def write(dst, value, *src):
            if dst:
                gpr[dst] = None if value is None else value & MASK64
            return CPUInstruction(pc, reads=tuple(reg(r) for r in src), writes=(reg(dst),))

        if op in (4, 5) or (op == 0 and fn == 8):
            if op == 0:
                target, taken, sources = require(a, pc, "JR target") & MASK32, True, (rs,)
            else:
                equal = rs == rt or require(a, pc, "branch operand") == require(b, pc, "branch operand")
                target, taken, sources = pc + 4 + imm * 4, equal == (op == 4), (rs, rt)
            return CPUInstruction(pc, "branch", tuple(reg(r) for r in sources),
                                  branch_taken=taken, target=target)
        if op in (0x24, 0x25, 0x31, 0x37, 0x39, 0x3f):
            address = (require(a, pc, "effective address") + imm) & MASK32
            width = {0x24: 1, 0x25: 2, 0x31: 4, 0x37: 8, 0x39: 4, 0x3f: 8}[op]
            item = f"f{rt}" if op in (0x31, 0x39) else reg(rt)
            if op in (0x39, 0x3f):
                return CPUInstruction(pc, "store", (reg(rs), item), address=address, size=width)
            if rt and op != 0x31:
                gpr[rt] = read_u8(address) if op == 0x24 else None
            return CPUInstruction(pc, "load", (reg(rs),), (item,), address=address, size=width)
        if op == 0x11:
            if rs == 4 and not word & 0x7ff:
                return CPUInstruction(pc, reads=(reg(rt),), writes=(f"f{rd}",))  # MTC1
            if rs == 16 and fn in (0, 2):
                name = "add.s" if fn == 0 else "mul.s"
                reads = (f"f{rd}", f"f{rt}")
            elif rs == 20 and rt == 0 and fn == 32:
                name, reads = "cvt.s.w", (f"f{rd}",)
            else:
                raise ValueError(f"{pc:#x}: unsupported COP1 {word:08x}")
            return CPUInstruction(pc, "fpu", reads, (f"f{shift}",), ex_cycles=FPU_CYCLES[name])
        if op == 15 and rs == 0:
            return write(rt, signed((word & 0xffff) << 16, 32))
        if op in (9, 11, 12, 13):
            value = None
            if a is not None:
                if op == 9:
                    value = signed(a + imm, 32)
                elif op == 11:
                    value = int(a < (imm & MASK64))
                elif op == 12:
                    value = a & (word & 0xffff)
                else:
                    value = a | (word & 0xffff)
            return write(rt, value, rs)
        if op == 0 and rs == 0 and fn in (0, 2, 56):
            value = None
            if b is not None:
                if fn == 0:
                    value = signed(b << shift, 32)
                elif fn == 2:
                    value = signed((b & MASK32) >> shift, 32)
                else:
                    value = b << shift
            return write(rd, value, rt)
        if op == 0 and shift == 0 and fn in (33, 36, 37, 38):
            value = None
            if a is not None and b is not None:
                value = {33: signed(a + b, 32), 36: a & b, 37: a | b, 38: a ^ b}[fn]
            return write(rd, value, rs, rt)
        raise ValueError(f"{pc:#x}: unsupported instruction {word:08x}")

    trace = []
    pc = start
    while pc != exit_pc:
        if len(trace) >= limit:
            raise ValueError("linked CPU trace instruction limit exceeded")
        op = decode(pc)
        trace.append(op)
        if op.kind == "branch":
            if len(trace) >= limit:
                raise ValueError("linked CPU trace instruction limit exceeded in delay slot")
            slot = decode(pc + 4)
            if slot.kind == "branch":
                raise ValueError(f"{pc:#x}: branch in delay slot")
            trace.append(slot)
            pc = op.target if op.branch_taken else pc + 8
        else:
            pc += 4
    if len(trace) < 2 or trace[-2].kind != "branch" or not trace[-2].branch_taken:
        raise ValueError("linked CPU trace did not return through a delay slot")
    return tuple(trace)
