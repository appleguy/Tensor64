"""Link selected programs into the existing joint guest and packed kernel."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

from down_pages_build import strip_unit
from linked_pages_v8 import STRIP_ZHASH, images, strip_choice
from linked_pages_v8 import CONSTANTS, FIXED, IMAGES, Q4_ROLES, Q4S_ARTIFACTS, dmem, layout, q4s_choice, replay

from linked_pages_v8 import V_STOCK, V_FOLD, V_PAIR_BIN, V_PAIR_ZHASH, value_choice
from resident_frequency_build import edit

BUILD_ROOT = "/Volumes/NVM/T64-build"

HERE = Path(__file__).resolve().parent
IDS = dict(q4=1, q6=2, strip=3, q8=4, head=5, q4s=8)
ROLES = Q4_ROLES + tuple(FIXED) + ("head",)


def identity(unit, data, rolling, programs):
    if unit.name != "native.c":
        return data
    # Distinct artifacts and handshake identities for the opt-in paths.
    tag = ({"fallback": "TBVF", "control": "TBVC", "early": "TBVE",
            "serial": "TBVS", "rolling": "TBVR"} if not programs else
           {"fallback": "TBIF", "control": "TBIC", "early": "TBIE",
            "serial": "TBIS", "rolling": "TBIR", None: "TBIM"})[rolling]
    old = re.search(r'^#define TAG "(TB[A-Z0-9]+)"', data, re.M)[1]
    data = data.replace(old,tag).replace(old.lower()+"29", tag.lower()+"29")
    for magic in ("54425250", "54425257"):
        data = data.replace(magic, tag.encode().hex())
    return data


def linked_strip(nm, q4s="q"):
    for name in ("stock", "scheduled", "stock-padded"):
        try:
            verify_symbols(nm, name, q4s)
        except (KeyError, ValueError):
            continue
        return name
    raise ValueError("no head implementation fits the linked program")


def verify_symbols(nm, strip="stock", q4s="q"):
    symbols = {}
    for line in nm.splitlines():
        words = line.split()
        if len(words) in (3,4):
            symbols[words[-1]] = int(words[0],16)
    result = {}
    for page,(size,pc,_,_) in images(strip, q4s).items():
        prefix = "tb_pk_"+page
        lo,hi = (symbols[prefix+"_"+end] for end in ("start","end"))
        if lo%8 or hi-lo!=size or not 0x80000000<=lo<hi<=0x80800000:
            raise ValueError(f"invalid linked IMEM backing for {page}")
        result[page] = (hex(lo),hex(hi),hex(pc))
    # The reservation is outside the DMA payload. Never upload the fill.
    marker = symbols.get("tb_pk_strip_slot_end")
    if strip == "stock-padded":
        stop = symbols["tb_pk_strip_start"] + images("scheduled")["strip"][0]
        if marker != stop or symbols["tb_pk_q8_start"] != (stop + 15) & ~15:
            raise ValueError("incorrect padded head slot")
    elif marker is not None:
        raise ValueError("unexpected padded head slot")
    spans = sorted((int(lo,16),int(hi,16)) for lo,hi,_ in result.values())
    if any(a[1]>b[0] for a,b in zip(spans,spans[1:])):
        raise ValueError("overlapping linked IMEM backings")
    return result

@dataclass(frozen=True)
class Binding:
    pages: tuple
    link: dict | None
    q4s_backing: str = "q"
    q4s_zhash: str | None = None
    strip_backing: str = "stock"
    v_kernel: str | None = None
    v_fold_table: tuple | None = None
    arena: tuple | None = None


def deployed_epochs(description):
    for attention, expert in zip(description["attention"], description["expert_layers"], strict=True):
        for role in "qkvo":
            yield ((role, attention[role]["bands"]),)
        gate = tuple((p["role"], 1) for p in expert["packets"] if p["role"] != "down")
        down = "down_q4" if expert["group"] == "Q4" else "down_q6"
        for _ in range(description["top_k"]):
            yield gate
            yield ((down, expert["roles"]["down"]["bands"]),)
    yield (("head", len(description["head"])),)


def load(path, description):
    doc = json.loads(path.read_text())
    if "program" in doc:
        doc = doc["program"]
    backing, digest = q4s_choice(doc)
    value = value_choice(doc) if "v_kernel" in doc else None
    if value is not None:
        for layer in description["attention"]:
            v = layer["v"]
            if (v["lookup_role"], v["format"], v["cols"], v["rows"], v["bands"],
                    v["valid_bytes"], v["padded_bytes"]) != (3, 3, 768, 64, 4, 52224, 52224):
                raise ValueError("V plan requires deployed A12 Q8 packets")
    mask = doc["q4s_mask"]
    epochs = tuple(tuple(tuple(row) for row in epoch) for epoch in doc["epochs"])
    if epochs != tuple(deployed_epochs(description)):
        raise ValueError("IMEM epochs differ from deployed matrix and expert visit order")
    strip = strip_choice(doc)
    selected = images(strip, backing)
    from linked_pages_v8 import q6_down_choice
    q6_down = q6_down_choice(doc, description)
    checked = replay(epochs, mask, strip=strip, q4s=backing, q6_down=q6_down)
    for key in ("pages", "visits", "drains"):
        rows = doc[key]
        # Linked addresses or measured annotations are allowed alongside the
        # planner's immutable data. No action or ordering change is implicit.
        if len(rows)!=len(checked[key]) or any(
            any(row.get(k)!=v for k,v in want.items())
            for row,want in zip(rows,checked[key],strict=True)
        ):
            raise ValueError(f"IMEM {key} do not match the checked reader lifecycle")
    link = doc.get("binding_backings")
    if link is not None:
        for page in ("strip", "q4s"):
            lo, hi, pc = (int(v, 16) for v in link[page])
            if lo % 8 or (hi-lo, pc) != selected[page][:2]:
                raise ValueError(f"stale {page} backing or PC")
    chosen = {}
    for row in doc["visits"]:
        page = row["id"]
        if row.get("impl", page) != page or row.get("pc", selected[page][1]) != selected[page][1]:
            raise ValueError(f"IMEM implementation or entry PC drift for {page}")
        if link is not None and row.get("backing") != int(link[page][0], 16):
            raise ValueError(f"IMEM visit references a different linked backing for {page}")
        if row["op"]=="project" and row["role"]!="head":
            role,page = row["role"], row["id"]
            if role in chosen and chosen[role]!=page:
                raise ValueError(f"guest requires a stable implementation for {role}")
            chosen[role] = page
    for role in ROLES[:-1]:
        if role not in chosen:
            raise ValueError(f"IMEM plan lacks executable role {role}")
        dmem(chosen[role], 512 if role.startswith("down_") else 768,
             q6_down=role == "down_q6" and q6_down == "scheduled")
    dmem("strip",768)
    dmem("head",832)
    table = doc.get("v_fold_table")
    if table is not None:
        if (value != V_FOLD or not isinstance(table, list) or len(table) != 2 or
                any(type(a) is not int for a in table) or table[0] % 16 or
                table[1]-table[0] != 1024 or not 0x80000000 <= table[0] < table[1] <= 0x80800000):
            raise ValueError("invalid bound V fold table")
        table = tuple(table)
    return Binding(tuple(chosen[r] for r in ROLES[:-1]), link, backing, digest, strip, value, table)


def bind_value_arena(binding, memory, *, scout=False):
    """A linked symbol locates the table. Only the decision reserves space."""
    arena = memory.read_only_arena if memory else None
    if binding.v_kernel == V_FOLD:
        if not scout and (arena is None or binding.v_fold_table is None):
            raise ValueError("final V fold requires a reserved and linked table")
        if arena and binding.v_fold_table not in (None, arena):
            raise ValueError("V table differs from planned read-only reservation")
    return replace(binding, arena=arena)


def assemble_value(remote, folder, sdk, binding):
    if binding.v_kernel in (None, V_STOCK):
        return
    source = (HERE.parent / "tinybrain_packed_kernels/value_pair.S").read_text()
    assemble_payload(remote, folder, sdk, "value_pair", source, V_PAIR_ZHASH)


def assemble_strip(remote, folder, sdk, *, binding=None):
    """Assemble the selected RSP program beside embed.o before linking it."""
    n64 = HERE.parent
    source = (n64 / "tinybrain_packed_kernels/q6_strip_scheduled.S").read_text()
    driver = (n64 / "v6_head_pipeline/strip.S").read_text()
    if binding is not None:
        from joint_payload_v8 import strip_assembly
        driver = strip_assembly(driver, binding)
    source = edit(source, '#include "../v6_head_pipeline/strip.S"', driver)
    assemble_payload(remote, folder, sdk, "q6_strip", source, STRIP_ZHASH)


def assemble_q4s(remote, folder, sdk, binding):
    from joint_payload_v8 import q4s_assembly, q4s_source
    source = q4s_assembly(q4s_source(HERE.parent / "tinybrain_packed_kernels", binding), binding)
    assemble_payload(remote, folder, sdk, "q4s_payload", source, Q4S_ARTIFACTS[binding.q4s_backing][1])


def assemble_stock_strip(remote, folder, sdk, binding):
    from joint_payload_v8 import stock_strip_source
    source = stock_strip_source(HERE.parent / "v6_head_pipeline", binding)
    digest = "2e61a07cd3db355accf3d1bbf009b7bbeb15d36844f1a63850d5d2431a1505fd"
    assemble_payload(remote, folder, sdk, "q6_stock_payload", source, digest)


def assemble_payload(remote, folder, sdk, name, source, expected):
    tool = sdk + "/bin/mips64-elf-"
    elf, binary = f"build/{name}.elf", f"build/{name}.bin"
    remote("env", "TMPDIR=" + folder + "/build", tool + "gcc", "-march=mips1",
           "-mabi=32", "-Wa,--fatal-warnings", "-I" + sdk + "/mips64-elf/include",
           "-L" + sdk + "/mips64-elf/lib", "-nostartfiles", "-Wl,-Trsp.ld",
           "-o", elf, "-x", "assembler-with-cpp", "-",
           directory=folder, data=source)
    remote(tool + "objcopy", "-j", ".text", "-O", "binary",
           elf, binary, directory=folder)
    digest = remote("zhash", binary, directory=folder, capture=True).split()
    if not digest or digest[0] != expected:
        raise ValueError(f"assembled {name} differs from selected schedule")


def arena_link(args, sdk, *, arena):
    from bank_link import redirect
    start, end = arena
    if start % 16 or end-start != 1024 or not 0x80000000 <= start < end <= 0x80800000:
        raise ValueError("invalid read-only V reservation")
    return redirect(args, sdk, [f".t64_v_fold {start:#x} : {{ KEEP(*(.t64_v_fold)) }}"],
                    before_ctors=True)


def verify_arena(binding, remote, folder, target, memory):
    from joint_decision_v8 import verify_read_only_arena
    reader = (HERE/"joint_state_link.py").read_text().split("\ndef main(", 1)[0]
    label = "tb_pk_value_parts" if binding.v_kernel == V_FOLD else "tb_pk_value_pad"
    check = reader + f"""
sections, symbols = image('.', {target!r})
addr, size, data = sections['.t64_v_fold']
if (symbols[{label!r}] != (addr, size) or data is None or
        any(data) != {binding.v_kernel == V_FOLD!r}):
    raise ValueError('invalid V reservation contents')
print(json.dumps([[addr,addr+size], [(a,a+n) for k,(a,n,_) in sections.items()
                                    if k != '.t64_v_fold' and n]]))
"""
    linked, occupied = json.loads(remote("python3", "-B", "-", directory=folder,
                                         data=check, capture=True))
    return verify_read_only_arena(memory, linked=linked, occupied=occupied)


def verify_backing(binding, remote, folder, target):
    if binding.q4s_zhash is None and binding.strip_backing == "stock" and binding.v_kernel is None:
        return
    program = dict(q4s_backing=binding.q4s_backing)
    if binding.v_kernel is not None:
        program["v_kernel"] = binding.v_kernel
        if binding.v_fold_table is not None:
            program["v_fold_table"] = binding.v_fold_table
    if binding.q4s_zhash is not None:
        program.update(q4s_zhash=binding.q4s_zhash)
    if binding.strip_backing == "scheduled":
        program.update(strip_backing="scheduled", strip_zhash=STRIP_ZHASH)
    elf_reader = (HERE/"joint_state_link.py").read_text().split("\ndef main(", 1)[0]
    check = (HERE/"linked_pages_v8.py").read_text() + "\n" + elf_reader
    verify = "verify_link" if binding.strip_backing != "stock" else "verify_q4s"
    check += f"\nprint({verify}(*image('.', {target!r}), {BUILD_ROOT!r}, program={program!r}))\n"
    if binding.v_kernel is not None and verify != "verify_link":
        check += f"print(verify_value(*image('.', {target!r}), {BUILD_ROOT!r}, {program!r}))\n"
    print("linked Q4S backing", binding.q4s_backing,
          remote("python3", "-B", "-", directory=folder, data=check, capture=True).strip())



def role_bind(data):
    data = "extern unsigned jip_role;\n"+data
    matrix = "            if (!tb_pk_project(&packed_sp,&projection_input[i],packet,bytes,64,jobs[i].out+row))"
    gate = "    return tb_pk_project(&packed_sp, &packed_gate_input[t], payload, op->valid_bytes, 64, out + op->row_start);"
    data = edit(data,matrix,
                "            jip_role=down ? (half ? 7u : 5u) : role==V8_ATTN_O ? 2u : "
                "role==V8_ATTN_V ? 6u : role-V8_ATTN_Q;\n"+matrix)
    data = edit(data,gate,"    jip_role=op->role==V8A_GATE ? 3u : 4u;\n"+gate)
    fallback = "                    if (!tb_pk_project(&packed_sp, &packed_gate_input[token_index[i]],"
    return edit(data,fallback,"                    jip_role=kind ? 4u : 3u;\n"+fallback)


def code_dma_source(binding):
    """Emit exact selected loader spans using symbols resolved by the sized link."""
    decls, rows = [], []
    windows, pages = layout(binding.strip_backing, binding.q4s_backing)
    from codesign.tick_e2e.sp_binding import code_layout
    for page, row in code_layout(windows, pages).items():
        addr, size = row["destination"], row["size"]
        start = row["backing"]
        end = start.removesuffix("_start") + "_end"
        decls.append(f"extern const uint8_t {start}[], {end}[];")
        constants = ("q4_constants" if page in ("q4", "q4s") else
                     "q6_constants" if page in ("q6", "strip") else None)
        consts = "NULL,0,0"
        if constants:
            low, high = dmem(page, 512 if page == "q6" else 768)["constants"]
            if high - low != CONSTANTS[page]:
                raise ValueError("constant upload differs from linked DMEM shape")
            decls.append(f'_Static_assert(sizeof {constants} == {high-low}, "DMEM constants");')
            consts = f"{constants},sizeof {constants},0x{low:x}u"
        rows.append(f"    [{IDS[page]}] = {{{start},{end},0x{addr:x}u,{size}u,{consts}}},")
    return "\n".join([*decls, """
static const struct {
    const uint8_t *start, *end;
    unsigned address, bytes;
    const void *constants;
    unsigned constant_bytes, constant_address;
} jip_dma[] = {""", *rows, """};

static bool jip_code_ready(unsigned id)
{
    if (id >= sizeof jip_dma / sizeof jip_dma[0] || !jip_dma[id].bytes)
        return false;
    uintptr_t start = (uintptr_t)jip_dma[id].start, end = (uintptr_t)jip_dma[id].end;
    return !(start & 7u) && end >= start && end - start == jip_dma[id].bytes;
}

static bool jip_load_code(unsigned id)
{
    if (!jip_code_ready(id) || !transfer(jip_dma[id].address,jip_dma[id].start,jip_dma[id].bytes,false))
        return false;
    return !jip_dma[id].constant_bytes ||
           transfer(jip_dma[id].constant_address,jip_dma[id].constants,jip_dma[id].constant_bytes,false);
}
"""])


def kernel(data, binding):
    """Issue code and constant DMA from the selected plan, then observe completions."""
    marker = "static bool upload_code("
    data = edit(data, marker, code_dma_source(binding) + "\n" + marker)
    data = edit(data, "static bool upload_code(struct tb_pk_sp *sp, unsigned id,\n"
                "                        const uint8_t *start, const uint8_t *end)",
                "static bool upload_code(struct tb_pk_sp *sp, unsigned id)")
    data = edit(data, "upload_code(sp, CODE_Q8, tb_pk_q8_start, tb_pk_q8_end)",
                "upload_code(sp, CODE_Q8)")
    data = edit(data, "upload_code(sp, CODE_STRIP, tb_pk_strip_start, tb_pk_strip_end)",
                "upload_code(sp, CODE_STRIP)")
    data = edit(data, "upload_code(sp, q4 ? CODE_Q4 : CODE_Q6, q4 ? tb_pk_q4_start : tb_pk_q6_start,\n"
                "                     q4 ? tb_pk_q4_end : tb_pk_q6_end)",
                "upload_code(sp, q4 ? CODE_Q4 : CODE_Q6)")
    data = edit(data, """    size_t bytes = (uintptr_t)end - (uintptr_t)start;
    if (!bytes || bytes > 4096 || (bytes & 7) || ((uintptr_t)start & 7) ||
        !transfer(0x1000, start, bytes, false))
        return false;
    const bool q4 = id == CODE_Q4;
    if (id != CODE_Q8 && !transfer(0xfa0, q4 ? q4_constants : q6_constants,
                  q4 ? sizeof q4_constants : sizeof q6_constants, false))
        return false;""", "    if (!jip_load_code(id)) return false;")
    data = edit(data, """    size_t size=(uintptr_t)tb_pk_q4s_end-(uintptr_t)tb_pk_q4s_start;
    if (!size || (size&7) || size>2048 || ((uintptr_t)tb_pk_q4s_start&7) ||
        !transfer(0x1000,tb_pk_q4s_start,size,false) ||
        !transfer(0xfa0,q4_constants,sizeof q4_constants,false)) return false;""",
                "    if (!jip_load_code(CODE_Q4S)) return false;")
    data = edit(data, """        size_t low = (uintptr_t)tb_pk_strip_end - (uintptr_t)tb_pk_strip_start;
        size_t high = (uintptr_t)tb_pk_head_end - (uintptr_t)tb_pk_head_start;
        if (!low || low > HEAD_PC || !high || high > 4096-HEAD_PC ||
            (high & 7) || ((uintptr_t)tb_pk_head_start & 7))
            return false;
""", "        if (!jip_code_ready(CODE_STRIP)) return false;\n")
    data = edit(data, "enum { CODE_Q4 = 1, CODE_Q6, CODE_STRIP, CODE_Q8 };",
                """enum { CODE_Q4 = 1, CODE_Q6, CODE_STRIP, CODE_Q8 };
extern void jip_event(unsigned page,unsigned op,unsigned ticks);""")
    data = edit(data, "    if (sp->loaded == id)\n        return true;\n    if (!jip_load_code(id))",
                """    if (sp->loaded == id) {
        jip_event(id,0,0);
        return true;
    }
    uint32_t began=pk_count();
    if (!jip_load_code(id))""")
    data = edit(data, "    sp->loaded = id;\n    return true;",
                "    sp->loaded = id;\n    jip_event(id,1,pk_count()-began);\n    return true;")
    data = edit(data, "    if (sp->loaded==CODE_Q4S) return true;",
                """    if (sp->loaded==CODE_Q4S) {
        jip_event(CODE_Q4S,0,0);
        return true;
    }
    uint32_t began=pk_count();""")
    data = edit(data, "    sp->loaded=CODE_Q4S;\n    return true;",
                "    sp->loaded=CODE_Q4S;\n    jip_event(CODE_Q4S,1,pk_count()-began);\n    return true;")
    data = edit(data, "    sp->loaded = 0;\n    return true;",
                """#ifndef TB_PK_HOST_TEST
    jip_event(sp->loaded,2,0);
#endif
    sp->loaded = 0;
    return true;""")
    data = edit(data, "        if (!transfer(0x1000+HEAD_PC, tb_pk_head_start, high, false))\n            return head_fault(s);",
                """        uint32_t began=pk_count();
        if (!jip_load_code(5))
            return head_fault(s);
        jip_event(5,1,pk_count()-began);""")
    return edit(data, "    s->index = id;\n    s->word = word;",
                """#ifndef TB_PK_HOST_TEST
    jip_event(5,0,0);
#endif
    s->index = id;
    s->word = word;""")


def native(data, binding):
    source = (HERE/"joint_imem_v8.inc").read_text()
    source = source.replace("JIP_ROLES",",".join(str(IDS[p]) for p in binding.pages))
    if "static bool strip_cache_project(" in data:
        start = data.index("extern bool tb_pk_project_q4_strip(")
        end = data.index("bool __wrap_tb_pk_project(", start)
        data = data[:start]+data[end:]
        data = data.replace("strip_cache_project(sp,input,data,bytes,rows,out)",
                            "jip_project(sp,input,data,bytes,rows,out)")
    else:
        for prefix in ("return ","!"):
            call = "__real_tb_pk_project(sp,input,data,bytes,rows,out)"
            data = edit(data,prefix+call,prefix+call.replace("__real_tb_pk_project","jip_project"))
    data = edit(data, "bool __wrap_tb_pk_project(",source+"\nbool __wrap_tb_pk_project(")
    anchor = "        sc_report(end);" if "        sc_report(end);" in data else "        jva_report(end-1);"
    return edit(data, anchor, anchor+"\n        jip_report(end);")


def value_unit(unit, data, binding):
    # V remains page 4, PC zero. Both paired schedules return the same HI:MD
    # words. Only the ordered fold changes CPU processing of those words.
    section = '__attribute__((used,section(".t64_v_fold"))) '
    if binding.arena and unit.name == "packed_kernels.c" and binding.v_kernel != V_FOLD:
        data += ('\n' + section +
                 'static const _Alignas(16) unsigned char tb_pk_value_pad[1024] = {0};\n')
    if binding.v_kernel in (None, V_STOCK):
        return data
    if unit.name == "embed.S":
        return edit(data, ".incbin TB_PK_Q8_BIN", f'.incbin "{V_PAIR_BIN}"')
    if unit.name == "packed_kernels.c" and binding.v_kernel == V_FOLD:
        start = data.index("static void fold_q8(")
        end = data.index("\n}", start) + 2
        fold = (HERE.parent / "tinybrain_packed_kernels/value_fold.h").read_text()
        if binding.arena:
            marker = "static const _Alignas(16) uint32_t tb_pk_value_parts"
            fold = edit(fold, marker, section + marker)
        return data[:start] + fold + "\n#define fold_q8 tb_pk_value_fold\n" + data[end:]
    return data


def apply(unit, data, binding, *, strip_linked):
    data = value_unit(unit, data, binding)
    if unit.name=="tinybrain.c":
        return role_bind(data)
    if unit.name=="native.c":
        return native(data,binding)
    if not strip_linked:
        data = strip_unit(unit,data,"scale")
    if unit.name == "embed.S" and binding.strip_backing == "stock-padded":
        capacity = images("scheduled")["strip"][0]
        data = edit(data, "tb_pk_strip_end:", f"""tb_pk_strip_end:
.space {capacity} - (tb_pk_strip_end - tb_pk_strip_start), 0
.globl tb_pk_strip_slot_end
tb_pk_strip_slot_end:""")
    if unit.name == "embed.S" and binding.strip_backing == "scheduled":
        binary = images(binding.strip_backing)["strip"][3]
        data = edit(data, ".incbin TB_PK_STRIP_BIN", f'.incbin "{binary}"')
    if unit.name=="embed.S" and binding.q4s_backing!="q":
        donor = Path(BUILD_ROOT)/Q4S_ARTIFACTS["q"][0]
        chosen = Path(BUILD_ROOT)/Q4S_ARTIFACTS[binding.q4s_backing][0]
        data = edit(data, f'#define TB_PK_Q4S_BIN "{donor}"',
                          f'#define TB_PK_Q4S_BIN "{chosen}"')
    if unit.name=="packed_kernels.c":
        return kernel(data, binding)
    return data

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
