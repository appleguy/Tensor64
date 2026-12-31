#!/usr/bin/env python3
"""The 512-wide first pass, generated from t64-kernels' top_bits.S at build time.

variant() is top_bits.S with four tiles a block and two slabs in place of six and
three. c_model() turns that same text into C, one statement for an instruction, so
the PC does the RSP's integer arithmetic exactly. An instruction it does not know
stops the build.
"""
import pathlib
import re
import sys

SOURCE = pathlib.Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels" / "top_bits.S"


def change(text, old, new, count=1):
    text, n = re.subn(old, new, text)
    if n != count:
        raise SystemExit(f"gen_top: {old!r} matched {n} times in top_bits.S, expected {count}")
    return text


def variant():
    text = SOURCE.read_text()
    # blocks * 6 tiles -> blocks * 4
    text = change(text, r"sll\s+t1,\s*s4,\s*2\b.*\n(\s*)sll\s+s4,\s*s4,\s*1\b.*\n\s*addu\s+s4,\s*s4,\s*t1\b",
                  r"sll s4, s4, 2\n\1nop\n\1nop")
    text = change(text, r"(addiu\s+t9,\s*zero,\s*)6\b", r"\g<1>4")
    # the third slab's terms
    text = change(text, r"vmadh\s+\$v31,\s*\$v09,\s*\$v08\b", "vnop")
    text = change(text, r"vmadh\s+\$v31,\s*\$v11,\s*\$v10\b", "vnop")
    return text


def c_model(text):
    out = []
    pending = None          # a branch waiting for its delay slot
    body = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    local = 0
    for raw in body.split("\n"):
        line = re.split(r"#(?!include)|//", raw)[0].strip()
        if not line or line.startswith((".", "#include")):
            continue
        label = re.match(r"^(\w+):\s*(.*)$", line)
        if label:
            name = label[1]
            if name.isdigit():
                local += 1
                name = f"local{name}_{local}"
            out.append(f"L_{name}:;")
            line = label[2].strip()
            if not line:
                continue
        op, _, rest = line.partition(" ")
        args = [a.strip() for a in rest.split(",")] if rest.strip() else []
        code, branch = one(op, args, local)
        if pending:
            if branch:
                raise SystemExit("gen_top: branch in a delay slot")
            out.append(f"{{ int take = {pending[0]}; {code} if (take) goto {pending[1]}; }}")
            pending = None
        elif branch:
            pending = branch
        else:
            out.append(code)
    return ("static void top_model(uint8_t *dmem, const uint8_t *ram, uint8_t *out)\n{\n"
            "    int16_t v[32][8] = {{0}};\n    int64_t acc[8] = {0};\n    uint32_t r[32] = {0};\n"
            "    unsigned vcc = 0, dma_dmem = 0, dma_ram = 0;\n    (void)vcc;\n    "
            + "\n    ".join(out) + "\n}\n")


NAMES = ("zero at v0 v1 a0 a1 a2 a3 t0 t1 t2 t3 t4 t5 t6 t7 s0 s1 s2 s3 s4 s5 s6 s7 "
         "t8 t9 k0 k1 gp sp s8 ra").split()


def reg(name):
    return f"r[{NAMES.index(name.lstrip('$'))}]"


def vec(name):
    """$v05 or $v20.e3 -> (register number, broadcast element or None)."""
    m = re.fullmatch(r"\$v(\d+)(?:\.e(\d))?", name)
    return int(m[1]), None if m[2] is None else int(m[2])


def lanes(statement):
    return f"for (int i = 0; i < 8; i++) {{ {statement} }}"


def one(op, a, local):
    """One instruction -> (C statement, None) or ('', (condition, label))."""
    def target(name):
        m = re.fullmatch(r"(\d+)f", name)
        return f"L_local{m[1]}_{local + 1}" if m else f"L_{name}"

    def set_reg(dest, value):
        return f"{reg(dest)} = {value};" if dest.lstrip("$") != "zero" else ";"

    if op in ("nop", "vnop"):
        return ";", None
    if op == "break":
        return "return;", None
    if op in ("lw", "sh"):
        m = re.fullmatch(r"(\w+)\((\w+)\)", a[1])
        at = f"({reg(m[2])} + {m[1]})"
        return (f"{reg(a[0])} = be32(dmem + {at});" if op == "lw"
                else f"put16(dmem + {at}, {reg(a[0])});"), None
    if op in ("addiu", "andi", "xori", "sll"):
        symbol = {"addiu": "+", "andi": "&", "xori": "^", "sll": "<<"}[op]
        return set_reg(a[0], f"{reg(a[1])} {symbol} (uint32_t)({a[2]})"), None
    if op in ("addu", "or"):
        return set_reg(a[0], f"{reg(a[1])} {'+' if op == 'addu' else '|'} {reg(a[2])}"), None
    if op == "move":
        return set_reg(a[0], reg(a[1])), None
    if op == "bnez":
        return "", (f"{reg(a[0])} != 0", target(a[1]))
    if op == "beqz":
        return "", (f"{reg(a[0])} == 0", target(a[1]))
    if op == "bgtz":
        return "", (f"(int32_t){reg(a[0])} > 0", target(a[1]))
    if op == "bne":
        return "", (f"{reg(a[0])} != {reg(a[1])}", target(a[2]))
    if op == "mfc0":
        return set_reg(a[0], "0"), None
    if op == "mtc0":
        what = a[1]
        if what == "COP0_DMA_SPADDR":
            return f"dma_dmem = {reg(a[0])};", None
        if what == "COP0_DMA_RAMADDR":
            return f"dma_ram = {reg(a[0])};", None
        if what == "COP0_DMA_READ":
            return f"memcpy(dmem + dma_dmem, ram + dma_ram, {reg(a[0])} + 1);", None
        if what == "COP0_DMA_WRITE":
            return f"memcpy(out + dma_ram, dmem + dma_dmem, {reg(a[0])} + 1);", None
    if op in ("lqv", "ldv", "llv", "lsv", "lbv", "lpv", "sqv"):
        n, _ = vec(a[0])
        element, at = int(a[1]), f"({reg(a[3])} + ({a[2]}))"
        if op == "lpv":
            return lanes(f"v[{n}][i] = (int16_t)(dmem[{at} + i] << 8);"), None
        if op == "lqv" and element == 0:
            return f"load(v[{n}], 0, dmem + {at}, 16 - ({at} & 15));", None
        if op == "sqv" and element == 0:
            return f"store(v[{n}], dmem + {at});", None
        if op in ("ldv", "llv", "lsv", "lbv"):
            size = {"ldv": 8, "llv": 4, "lsv": 2, "lbv": 1}[op]
            return f"load(v[{n}], {element}, dmem + {at}, {size});", None
    if op == "cfc2":
        return set_reg(a[0], "vcc"), None
    if op == "vsar":
        n, _ = vec(a[0])
        shift = {"COP2_ACC_HI": 32, "COP2_ACC_MD": 16}[a[1]]
        return lanes(f"v[{n}][i] = (int16_t)(acc[i] >> {shift});"), None
    if op.startswith("v"):
        d, _ = vec(a[0])
        s, _ = vec(a[1])
        t, e = vec(a[2])
        T = f"v[{t}][i]" if e is None else f"t"
        head = "" if e is None else f"const int16_t t = v[{t}][{e}]; "
        S = f"v[{s}][i]"
        statement = {
            "vand": f"v[{d}][i] = {S} & {T};",
            "vor": f"v[{d}][i] = {S} | {T};",
            "vxor": f"v[{d}][i] = {S} ^ {T};",
            "vadd": f"v[{d}][i] = clamp16((int64_t){S} + {T});",
            "vge": f"const int ge = {S} >= {T}; vcc = (vcc & ~(1u << i)) | ((unsigned)ge << i); "
                   f"v[{d}][i] = ge ? {S} : {T};",
            "vmulf": f"acc[i] = wrap48((int64_t){S} * {T} * 2 + 0x8000); v[{d}][i] = clamp16(acc[i] >> 16);",
            "vmudh": f"acc[i] = wrap48((int64_t){S} * {T} * 65536); v[{d}][i] = clamp16(acc[i] >> 16);",
            "vmadh": f"acc[i] = wrap48(acc[i] + (int64_t){S} * {T} * 65536); v[{d}][i] = clamp16(acc[i] >> 16);",
            "vmudn": f"acc[i] = wrap48((int64_t)(uint16_t){S} * {T}); v[{d}][i] = (int16_t)acc[i];",
        }.get(op)
        if statement:
            if op == "vge":
                head = "vcc = 0; " + head
            return "{ " + head + lanes(statement) + " }", None
    raise SystemExit(f"gen_top: unknown instruction {op} {a}")


PRELUDE = """#include <stdint.h>
#include <string.h>
static inline int16_t clamp16(int64_t x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : (int16_t)x; }
static inline int64_t wrap48(int64_t x) { return (int64_t)((uint64_t)x << 16) >> 16; }
static inline uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
static inline void put16(uint8_t *p, uint32_t x) { p[0] = (uint8_t)(x >> 8); p[1] = (uint8_t)x; }
static inline void load(int16_t *v, int element, const uint8_t *p, int n)
{
    for (int k = 0; k < n && element + k < 16; k++) {
        const int b = element + k, shift = b & 1 ? 0 : 8;
        v[b >> 1] = (int16_t)(((uint16_t)v[b >> 1] & ~(0xffu << shift)) | (unsigned)p[k] << shift);
    }
}
static inline void store(const int16_t *v, uint8_t *p)
{
    for (int i = 0; i < 8; i++) put16(p + 2 * i, (uint16_t)v[i]);
}
"""


if __name__ == "__main__":
    if sys.argv[1:] == ["asm"]:
        sys.stdout.write(variant())
    else:
        sys.stdout.write(PRELUDE + c_model(variant()))
