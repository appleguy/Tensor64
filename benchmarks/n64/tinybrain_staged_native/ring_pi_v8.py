"""Bind LIST PI lookahead to the existing joint reader and packed executor."""
from pathlib import Path
import subprocess

import joint_ring_v8 as ring
from joint_precision_v8 import action_source, actions_from
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
ARMS = {"control": "TBR0", "early": "TBR1", "fallback": "TBR2"}


def check(rows, count, name, rams, gate, credits=4):
    """Check the bounded stream envelope the production reader can execute."""
    if credits not in (4, 8):
        raise ValueError(f"{name}: unsupported rolling credit count")
    stages = [0] * count
    cart = {}
    landings = {}
    slots = {}
    pending = current = None
    order = dict.fromkeys(("SD_ISSUE", "SD_READY", "PI_ISSUE", "USE"), 0)
    early = 0
    for req, op, page, slot in rows:
        if (not 0 <= req < count or not 0 <= page < credits or not 0 <= slot < rams
                or stages[req] == 6 or ring.OPS[stages[req]] != op):
            raise ValueError(f"{name}: invalid action {req} {op}")
        if op in order:
            if req != order[op]:
                raise ValueError(f"{name}: reordered {op}")
            order[op] += 1
        if op == "SD_ISSUE":
            if pending is not None or page in cart:
                raise ValueError(f"{name}: busy PI or cart alias")
            slots[req] = page, slot
            cart[page] = req
        elif slots[req] != (page, slot):
            raise ValueError(f"{name}: request identity changed")
        elif op == "SD_READY":
            if pending is not None or cart.get(page) != req:
                raise ValueError(f"{name}: READY crossed active PI")
        elif op == "PI_ISSUE":
            if (pending is not None or slot in landings or cart.get(page) != req
                    or req not in (order["USE"], order["USE"] + 1)):
                raise ValueError(f"{name}: no independent landing")
            if req != order["USE"]:
                prev = req - 1
                if req == gate or stages[prev] != 4 or current is not None:
                    raise ValueError(f"{name}: invalid PI/consumer boundary")
                early += 1
            pending = req
            landings[slot] = req
        elif op == "PI_JOIN_RESTORE":
            if pending != req or current is not None or req != order["USE"]:
                raise ValueError(f"{name}: missing final use before successor join")
            del cart[page]
            pending = None
        elif op == "USE":
            if current is not None or landings.get(slot) != req:
                raise ValueError(f"{name}: improper consumer lease")
            current = req
        elif op == "RELEASE":
            if current != req or landings.get(slot) != req:
                raise ValueError(f"{name}: release without consumer")
            del landings[slot]
            current = None
        stages[req] += 1
    if stages != [6] * count or current is not None or pending is not None or cart or landings:
        raise ValueError(f"{name}: unresolved session")
    return early


def load(source, arm, description):
    rams = 1 if arm == "fallback" else 2
    tables = []
    shapes = {}
    for layer in description["expert_layers"]:
        # Layer binding, including quantization class and role boundary, belongs to V8.
        sectors = layer["roles"]["down"]["padded_bytes"] // description["sector_bytes"]
        label = {37: "q4", 53: "half"}[sectors]
        shape = len(layer["packets"]), sum(p["role"] != "down" for p in layer["packets"])
        if shapes.setdefault(label, shape) != shape:
            raise ValueError("inconsistent packet shape within a V8 quantization class")
    if set(shapes) != {"q4", "half"}:
        raise ValueError("V8 deployment expects both down shapes")
    for label, (count, gate) in sorted(shapes.items()):
        name = f"jg_roll_{label}"
        rows = actions_from(source, f"{name}_{'single' if arm == 'fallback' else arm}")
        early = check(rows, count, name, rams, gate)
        if bool(early) != (arm == "early"):
            raise ValueError(f"{name}: arm does not match emitted PI schedule")
        tables.append(action_source(f"static const struct jg_action {name}[] = {{\n}};",
                                    rows, name))
        slots = ", ".join(str(row[3]) for row in rows if row[1] == "USE")
        tables.append(f"static const uint8_t jvr_slots_{label}[] = {{ {slots} }};")
    return "\n".join(tables) + "\n"


def apply(unit, data, arm, tables, controller, *, mixed=False, rams=None):
    if unit.name == "v8_executor.c":
        data = edit(data, "static enum v8x_result check_op(",
            """extern unsigned v8x_planned_ram(const struct v8x_batch *,const struct v8x_op *,unsigned);

static enum v8x_result check_op(unsigned ram,""")
        data = data.replace("g->ram[op->ram]", "g->ram[ram]")
        data = edit(data, "if (op->ram >= g->rams", "if (ram >= g->rams")
        data = edit(data, "check_op(op, p->layer", "check_op(v8x_planned_ram(b,op,j),op,p->layer")
        return edit(data, "            const void *payload = NULL;",
            """            unsigned ram=v8x_planned_ram(b,op,j);
            if (ram>=g->rams) return V8X_GRANT;
            const void *payload = NULL;""")
    if unit.name != "native.c":
        return data
    if "v8c_roll_begin_pi(" not in controller or "v8c_roll_release(" not in controller:
        raise ValueError("rolling PI requires the checked FPGA prefetch controller")
    data = ring.apply(unit, data, "rolling", tables, "#define V8C_ROLL_PREFETCH 1\n"+controller)
    old = (ring.HERE/"joint_ring_v8.inc").read_text()
    new = subprocess.check_output(["patch","-s","-o","-",str(ring.HERE/"joint_ring_v8.inc")],
                                  input=(HERE/"ring_pi_callbacks.patch").read_text(),text=True)
    if mixed:
        start = new.index("    if (!mr_wave.active ||")
        stop = new.index("\n}", start)
        new = new[:start]+"""    if (!mr_wave.active) return op->ram;
    if (batch->expert>=MRD_EXPERTS || ordinal>=MRD_GATE_PACKETS) return 2;
    unsigned layer=mr_wave.layer;
    if (jvx_ready(batch->expert)) return mx_hit_gate[layer].slots[ordinal];
    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count) return op->ram;
    return mx_bypass_roll[layer].slots[ordinal];"""+new[stop:]
        start = new.index("    unsigned sectors=down_sectors(mr_wave.layer);")
        stop = new.index("    if (!jg_enable_rolling_sd", start)
        new = new[:start]+"""    unsigned layer=mr_wave.layer;
    jv_begin(JV_RING,mx_bypass_roll[layer].rows,mx_bypass_roll[layer].n,MRD_PACKETS,JVR_PI_RAMS);
"""+new[stop:]
    count = (1 if arm == "fallback" else 2) if rams is None else rams
    if mixed and rams is not None:
        new = edit(new, "((a|b)&63u) ||\n        !(a+65536u<=b || b+65536u<=a)",
                   "(a&63u) || (JVR_PI_RAMS==2 && ((b&63u) ||\n        !(a+65536u<=b || b+65536u<=a)))")
        new = edit(new, "    ram[1]=(struct v8a_ram){.addr=hp_second,.capacity=65536u};",
                   "    if (JVR_PI_RAMS==2) ram[1]=(struct v8a_ram){.addr=hp_second,.capacity=65536u};")
    data = edit(data, old, new)
    data = f"#define JVR_PI_RAMS {count}u\n"+data
    anchor = "static int jv_step(void *ctx,const struct jg_action *a)\n{"
    data = edit(data, anchor, anchor+"\n    if (jv.kind==JV_RING) return jvr_step(a);")
    data = edit(data, "    if (jv.kind==JV_RING) return jvr_step(a);\n    unsigned lba=0,",
                "    unsigned lba=0,")
    anchor = "static bool aa_read(void *,"
    data = edit(data, anchor, "static void jvr_grants(const struct v8x_grant *,struct v8a_ram [2]);\n"+anchor)
    data = edit(data, "    enum v8x_result rc=__real_v8x_execute(p,live,grant,&wrapped,ctx);",
        """    struct v8a_ram ram[2];
    jvr_grants(grant,ram);
    struct v8x_grant matched=*grant;
    matched.ram=ram;
    matched.rams=JVR_PI_RAMS;
    enum v8x_result rc=__real_v8x_execute(p,live,&matched,&wrapped,ctx);""")
    data = edit(data, "(owner!=9 && owner!=3)", "(owner!=9 && owner!=3 && owner!=5 && owner!=7)")
    data = data.replace("54425257", "54425250")
    tag = ARMS[arm]
    return data.replace("TBRW",tag).replace("tbrw29",tag.lower()+"29")


# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
