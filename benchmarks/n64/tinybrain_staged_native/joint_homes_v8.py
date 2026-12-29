"""Bind selected homes and legal IMEM uploads to the ordinary joint guest."""

from dataclasses import dataclass
import json

from resident_frequency_build import edit

TAG = "TBJH"
TARGET = "tinybrain_joint_homes"
BANK_BYTES = 128
CACHE_LINE = 16
EXISTING = 0x8007e24c  # Registered TBJP SDK global. This symbol stays SDK-owned.
BANK_BASE = 0x8007e1c0  # Exclusive small-data window verified after each SDK link.


@dataclass(frozen=True)
class Page:
    id: str
    address: int
    size: int
    pc: int
    backing: str
    rule: str = "mismatch"


V8_PAGES = (Page("q4", 0, 512, 0, "tb_pk_q4_start"),
            Page("q6", 0, 672, 0x20, "tb_pk_q6_start"),
            Page("strip", 0, 928, 0, "tb_pk_strip_start"),
            Page("q8", 0, 352, 0, "tb_pk_q8_start"),
            Page("head", 0x800, 536, 0x800, "tb_pk_head_start", "head_begin"))


def pages_from(doc, admitted):
    rows = doc["pages"]
    if len(rows) != len(admitted):
        raise ValueError("home plan omits a required page")
    selected = []
    for ordinal, (row, legal) in enumerate(zip(rows, admitted, strict=True)):
        page = Page(*(row[key] for key in ("id", "address", "size", "pc", "backing", "rule")))
        if (row["ordinal"] != ordinal or page != legal or row["action"] != "halt_load_join"
                or row["load"] is not True):
            raise ValueError(f"unsupported placement or load for page {legal.id}")
        if (page.address % 8 or page.size % 8 or not 0 < page.size <= 4096 - page.address
                or page.pc % 4 or not page.address <= page.pc < page.address+page.size):
            raise ValueError(f"page {page.id} violates the SP DMA aperture")
        selected.append(page)
    return tuple(selected)


def load(path, grants, *, bank=BANK_BASE, existing=EXISTING):
    doc = json.loads(path.read_text())
    if doc.get("schema") != "tick-homes-v1" or doc.get("actions") != {1:"jg_head_one",2:"jg_head_two"}[grants]:
        raise ValueError("home plan does not match the linked action table")
    home, = doc["homes"]
    if (home["id"], home["space"], home["existing"], home["size"]) != (
        "pk_timeout_ticks", "rdram", existing, 4
    ):
        raise ValueError("unsupported RDRAM home")
    address = home["address"]
    if type(address) is not int or not bank <= address < bank + BANK_BYTES or address % CACHE_LINE:
        raise ValueError("timeout word needs a whole reserved cache line")
    return address - bank, pages_from(doc, V8_PAGES)


def page_c(pages):
    rows = ",".join(f"{{0x{p.address:x}u,{p.size}u}}" for p in pages)
    pcs = "".join(f"#define JH_RSP_PC_{p.id.upper()} 0x{p.pc:x}u\n" for p in pages)
    return pcs + f"""static const struct {{ unsigned address, size; }} jh_imem[]={{{rows}}};

static bool jh_page(unsigned ordinal, uintptr_t start, uintptr_t end,
                    unsigned *address, unsigned *size)
{{
    if (ordinal >= sizeof jh_imem / sizeof jh_imem[0] || (start & 7u) || end < start ||
        end - start != jh_imem[ordinal].size)
        return false;
    *address = 0x1000u + jh_imem[ordinal].address;
    *size = jh_imem[ordinal].size;
    return true;
}}
"""


def apply(unit, data, placement):
    offset, pages = placement
    if unit.name == "embed.S":
        return data + f"""
.pushsection .sbss.jh_timeout_bank,"aw",@nobits
.balign 64
.globl jh_timeout_bank, pk_timeout_ticks, jh_timeout_end
.type pk_timeout_ticks,@object
jh_timeout_bank:
{f".space {offset}" if offset else ""}
pk_timeout_ticks:
.space 4
.size pk_timeout_ticks,4
.space {BANK_BYTES-offset-4}
jh_timeout_end:
.popsection
"""
    if unit.name == "native.c":
        marker = "int main(void)\n{"
        data = edit(data, marker, "extern void jh_timeout_init(void);\n" + marker + "\n    jh_timeout_init();")
        return (data.replace("TBJG,", TAG + ",").replace('"TBJG"', f'"{TAG}"')
                .replace("TBJP,", TAG + ",").replace('"TBJP"', f'"{TAG}"')
                .replace('"tbjp29"','"tbjh29"').replace('"tbjg28"','"tbjh29"')
                .replace('"tinybrain_joint_placement"', f'"{TARGET}"')
                .replace('"tinybrain_joint_guest"', f'"{TARGET}"'))
    if unit.name != "packed_kernels.c":
        return data
    marker = "static bool wait_sp(unsigned mask, unsigned target)"
    data = edit(data, marker, """extern uint32_t pk_timeout_ticks;

void jh_timeout_init(void)
{
    pk_timeout_ticks = TICKS_FROM_MS(250);
}

""" + marker)
    data = edit(data, "if (pk_count() - start > TICKS_FROM_MS(250))",
                "if (pk_count() - start > pk_timeout_ticks)")
    data = edit(data, "start_tile(q4 ? 0 : 0x20)", "start_tile(q4 ? JH_RSP_PC_Q4 : JH_RSP_PC_Q6)")
    data = edit(data, "start_tile(0)", "start_tile(JH_RSP_PC_Q8)")
    data = edit(data, "*SP_PC = 0;", "*SP_PC = JH_RSP_PC_STRIP;")
    data = edit(data, "HEAD_PC = 0x800", "HEAD_PC = JH_RSP_PC_HEAD")
    marker = "enum { CODE_Q4 = 1, CODE_Q6, CODE_STRIP, CODE_Q8 };"
    data = edit(data, marker, marker + "\n" + page_c(pages))
    data = edit(data, """    size_t bytes = (uintptr_t)end - (uintptr_t)start;
    if (!bytes || bytes > 4096 || (bytes & 7) || ((uintptr_t)start & 7) ||
        !transfer(0x1000, start, bytes, false))""", """    unsigned addr, bytes;
    if (!jh_page(id - CODE_Q4, (uintptr_t)start, (uintptr_t)end, &addr, &bytes) ||
        !transfer(addr, start, bytes, false))""")
    data = edit(data, """        size_t high = (uintptr_t)tb_pk_head_end - (uintptr_t)tb_pk_head_start;
        if (!low || low > HEAD_PC || !high || high > 4096-HEAD_PC ||
            (high & 7) || ((uintptr_t)tb_pk_head_start & 7))""", """        unsigned addr, high;
        if (!low || low > HEAD_PC ||
            !jh_page(4, (uintptr_t)tb_pk_head_start, (uintptr_t)tb_pk_head_end, &addr, &high))""")
    return edit(data, "!transfer(0x1000+HEAD_PC, tb_pk_head_start, high, false)",
                "!transfer(addr, tb_pk_head_start, high, false)")


def verify_link(nm, placement, *, bank=BANK_BASE, existing=EXISTING):
    syms, spans = {}, []
    for line in nm.splitlines():
        cols = line.split()
        if len(cols) in (3, 4):
            syms[cols[-1]] = int(cols[0],16)
            if len(cols) == 4:
                spans.append((int(cols[0],16), int(cols[1],16), cols[-1]))
    offset, pages = placement
    if (syms["jh_timeout_bank"], syms["pk_timeout_ticks"], syms["jh_timeout_end"]) != (
        bank, bank + offset, bank + BANK_BYTES
    ):
        raise ValueError("linked timeout bank differs from the solver choice")
    if syms["__boot_consoletype"] != existing:
        raise ValueError("linked SDK timeout source differs from the plan")
    if not -32768 <= syms["pk_timeout_ticks"] - syms["_gp"] <= 32767:
        raise ValueError("timeout word is outside the GP-relative ABI window")
    if any(name != "pk_timeout_ticks" and size and addr < bank + BANK_BYTES
           and bank < addr + size for addr, size, name in spans):
        raise ValueError("a linked object overlaps the reserved timeout bank")
    for p in pages:
        start, end = (syms[name] for name in (p.backing, p.backing.removesuffix("_start") + "_end"))
        if start % 8 or end-start != p.size:
            raise ValueError(f"linked {p.id} page size or alignment differs")


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
