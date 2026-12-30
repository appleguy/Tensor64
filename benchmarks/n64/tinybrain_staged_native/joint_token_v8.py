"""Bind placed warm resident waves to the existing joint guest reader."""

from dataclasses import dataclass
import json

from joint_precision_v8 import CAPACITY, action_source, warm_rows
from resident_frequency_build import edit

ROLES = ("q", "k", "v", "o")


@dataclass(frozen=True)
class Wave:
    layer: int
    role: str
    rows: tuple
    packets: tuple
    active_landings: int | None = None

    @property
    def name(self):
        return "head" if self.layer == -1 else f"{self.role}_{self.layer}"


@dataclass(frozen=True)
class Token:
    layout: tuple
    waves: tuple
    memory: object = None

    def verify_link(self, spans):
        actual = tuple((int(spans[name][0], 16), int(spans[name][0], 16) + CAPACITY)
                       for name in ("buffer", "hp_second")[:len(self.layout)])
        if actual != self.layout or any(
                int(spans[name][1], 16) < bounds[1]
                for name, bounds in zip(("buffer", "hp_second"), actual)):
            raise ValueError("placed token landing addresses differ from the linked image")


def check_head_extent(model, sector_bytes):
    """The V6 head executor scans one contiguous range with a short tail."""
    if len(model) != 308:
        raise ValueError("head packet count differs from V8 kernel shape")
    first = model[0]["lba"]
    end = first
    for i, packet in enumerate(model):
        rows = 72 if i == 307 else 104
        valid = rows * 630
        padded = (valid + sector_bytes - 1) // sector_bytes * sector_bytes
        if (packet["row"], packet["rows"], packet["cols"], packet["format"],
                packet["valid_bytes"], packet["padded_bytes"]) != (i*104, rows, 768, 2, valid, padded):
            raise ValueError("head packet differs from V8 kernel shape")
        if packet["lba"] != end:
            raise ValueError("head packets must follow one contiguous packed extent")
        end += padded // sector_bytes


def load(path, description, position, head, attention, *, memory=None):
    if not description or not position or not attention:
        raise ValueError("placed token requires the deployed model, checked link and attention")
    doc = json.loads(path.read_text())
    declarations = (memory, doc.get("memory"), getattr(position, "memory", None))
    if (any(isinstance(m, dict) and "read_only_arena" in m for m in declarations)
            and None in declarations):
        raise ValueError("V arena must be declared by mixed, wave and precision plans")
    return bind(doc, description, position, head, attention, memory=memory)


def bind(doc, description, position, head, attention, *, memory=None):
    raw_layout = doc.get("layout")
    plan_memory = doc.get("memory")
    if memory is not None and plan_memory is not None and memory != plan_memory:
        raise ValueError("mixed decision and dense waves declare different memory")
    memory = plan_memory if memory is None else memory
    precision_memory = getattr(position, "memory", None)
    if precision_memory is not None:
        if memory is not None and precision_memory != memory:
            raise ValueError("precision and dense decision declare different memory")
        memory = precision_memory
    if memory is not None:
        from joint_decision_v8 import Memory
        memory = Memory.bind(memory, raw_layout, position)
        layout = memory.layout
    else:
        if (not isinstance(raw_layout, list) or len(raw_layout) != 2 or
            any(not isinstance(span, list) or len(span) != 2 or
                any(type(x) is not int for x in span) for span in raw_layout)):
            raise ValueError("placed token requires two concrete landing ranges")
        layout = tuple(tuple(span) for span in raw_layout)
        primary, secondary = layout
        if (secondary != position.landing or
            any(lo < 0x80000000 or hi > 0x80800000 or lo % 64 or hi-lo != CAPACITY
                for lo, hi in layout) or
            not (primary[1] <= secondary[0] or secondary[1] <= primary[0])):
            raise ValueError("placed token landings must be aligned, exclusive and match precision")

    check_head_extent(description["head"], description["sector_bytes"])
    expected = [(layer, role) for layer in range(description["layers"]) for role in ROLES]
    expected.append((-1, "head"))
    waves = doc.get("waves")
    if not isinstance(waves, list) or len(waves) != len(expected):
        raise ValueError("placed token must cover all Q/K/V/O matrices and the head")
    result = []
    # The deployed adapter owns these resident cart apertures.  They are not
    # RDRAM destinations. Descriptors must agree with the ordinary callbacks.
    if memory is None:
        # Historical contract for the pinned TBMS/TBMC inputs.
        attention_cart, head_cart = 0x12200800, 0x10800800
    else:
        spans = {"attention_cart": [], "head_cart": []}
    for raw, (layer, role) in zip(waves, expected, strict=True):
        name = f"placed token {layer}/{role}"
        if not isinstance(raw, dict) or (raw.get("layer"), raw.get("role")) != (layer, role):
            raise ValueError(f"{name}: missing, duplicated or out-of-order matrix")
        template, table = (head, "jg_head_two") if layer == -1 else (attention, f"jg_{role}_early")
        active = raw.get("active_landings")
        if "active_landings" in raw and (type(active) is not int or not 1<=active<=len(layout)):
            raise ValueError(f"{name}: invalid active landing count")
        rows = warm_rows(raw.get("actions"), template, table, rams=active or len(layout))
        if active is not None and active!=1+max(d for _,op,_,d in rows if op=="USE"):
            raise ValueError(f"{name}: active landing count differs from actions")
        if layer == -1:
            model = description["head"]
            if memory is None:
                source = head_cart
        else:
            shape = description["attention"][layer][role]
            model = [dict(shape, row=i*shape["rows"],
                          lba=shape["first_lba"]+i*shape["padded_bytes"]//description["sector_bytes"])
                     for i in range(shape["bands"])]
            if memory is None:
                source = attention_cart
        packets = raw.get("packets")
        if not isinstance(packets, list) or len(packets) != len(model) or len(rows) != 4*len(model):
            raise ValueError(f"{name}: wrong action/packet count for deployed model")
        keys = []
        for index, (packet, item) in enumerate(zip(packets, model, strict=True)):
            if memory is not None:
                source = packet.get("source") if isinstance(packet, dict) else None
                if type(source) is not int or source % description["sector_bytes"]:
                    raise ValueError(f"{name}: invalid packet source")
                aperture = "head_cart" if layer == -1 else "attention_cart"
                spans[aperture].append((source, source + item["padded_bytes"]))
            want = (item["lba"], source, item["padded_bytes"],
                    item["valid_bytes"], item["row"], item["rows"])
            fields = ("lba", "source", "bytes", "valid", "row", "rows")
            if not isinstance(packet, dict) or tuple(packet.get(k) for k in fields) != want:
                raise ValueError(f"{name}: packet {index} differs from deployed manifest/cart geometry")
            keys.append(want)
            if memory is None:
                source += item["padded_bytes"]
        if memory is None and layer != -1:
            attention_cart = source
        result.append(Wave(layer, role, rows, tuple(keys), active))
    # Publication is in logical request order. Only physical placement
    # may vary, with the same complete, immutable, non-aliasing cover.
    if memory is not None:
        for name, ranges in spans.items():
            cursor, end = memory.cart[name]
            for lo, hi in sorted(ranges):
                if lo != cursor or hi <= lo or hi > end:
                    raise ValueError(f"{name}: invalid resident packet cover")
                cursor = hi
            if cursor != end:
                raise ValueError(f"{name}: incomplete resident packet cover")
    return Token(layout, tuple(result), memory)


def head_source(source, plan):
    return action_source(source, plan.waves[-1].rows)


def bind_sd_checks(data):
    """Use the planned keys for SD checks while keeping legacy ROM links reproducible."""
    data = edit(data, "RH_LBA=V8C_PACKED_FIRST+1505, ", "")
    data = edit(data, """    if (lba>=RH_LBA+RH_N || (lba<RH_LBA && n<=RH_LBA-lba)) return 0;
    if (lba<RH_LBA || !rh.phase || rh.phase>4 || rh.visited>=308 ||
        lba!=RH_LBA+128*rh.visited || n!=(rh.visited==307 ? 89u : 128u)) return -1;""",
                """    const unsigned first=jvt_head_keys[0].lba;
    const unsigned count=sizeof(jvt_head_keys)/sizeof(*jvt_head_keys);
    const struct jvt_packet *last=&jvt_head_keys[count-1];
    const unsigned end=last->lba+last->bytes/512u;
    if (lba>=end || (lba<first && n<=first-lba)) return 0;
    if (!rh.phase || rh.phase>4 || rh.visited>=count ||
        lba!=jvt_head_keys[rh.visited].lba || n!=jvt_head_keys[rh.visited].bytes/512u) return -1;""")
    start = data.index("    return i < HP_COUNT ? ", data.index("static inline unsigned hp_lba("))
    end = data.index("\n",start)
    data = data[:start]+"    return i < HP_COUNT ? jvt_head_keys[i].lba : 0u;"+data[end:]
    data = edit(data, "(i == HP_COUNT-1u ? 89u : 128u)", "jvt_head_keys[i].bytes/512u")
    start = data.index("static const unsigned rq_lba[")
    end = data.index("\n", start)
    data = data[:start]+data[end+1:]
    data = edit(data, """lba!=rq_lba[j]) return -1;
    const bool value=(j%32>=16 && j%32<20);
    if (n!=(value ? 102u : 56u)) return -1;""",
                """lba!=jvt_attn_keys[j].lba ||
        n!=jvt_attn_keys[j].bytes/512u) return -1;""")
    return data


def apply(unit, data, plan, *, planned_sd=False):
    if unit.name != "native.c":
        return data
    # Use the same packet keys for cold destinations, warm sources and
    # ticket checks. Keep the independent manifest and prefix checks.
    keys = ["struct jvt_packet { unsigned lba, source, bytes; };"]
    for name, waves in (("attn", plan.waves[:-1]), ("head", plan.waves[-1:])):
        keys.append(f"static const struct jvt_packet jvt_{name}_keys[]={{")
        keys.extend(f"    {{{lba}u,{source:#x}u,{size}u}},"
                    for w in waves for lba, source, size, *_ in w.packets)
        keys.append("};")
    data = edit(data, "static int rh_address(", "\n".join(keys)+"\nstatic int rh_address(")
    if planned_sd:
        data = bind_sd_checks(data)
    data = edit(data, "*source=RH_CART+(lba-RH_LBA)*512;",
                "*source=jvt_head_keys[rh.visited].source;")
    data = edit(data, "(0x10800800u + i * 65536u)", "jvt_head_keys[i].source")
    data = edit(data, """    const unsigned earlier_v=4*(j/32)+(j%32<16 ? 0 : j%32<20 ? j%32-16 : 4);
    const unsigned offset=j*28672u+earlier_v*(52224u-28672u);
    if (offset>RQ_END-RQ_CART-n*512u) return -1;
    *source=RQ_CART+offset;""", """    *source=jvt_attn_keys[j].source;
    if (*source<RQ_CART || *source>RQ_END-n*512u) return -1;""")
    declarations = [
        '_Static_assert(JV_LEN(jvt_head_keys)==HP_COUNT && JV_LEN(jvt_attn_keys)==RQ_BANDS, "resident counts");',
        "struct jvt_visit { const struct jg_action *rows; size_t length, requests;"
        " const struct jvt_packet *packets; };",
    ]
    declared = any(w.active_landings is not None for w in plan.waves)
    if declared:
        if plan.memory is None or any(w.active_landings is None for w in plan.waves):
            raise ValueError("active landings require a complete mixed decision")
        declarations.append(f"#define JVT_HEAD_RAMS {plan.waves[-1].active_landings}u")
        declarations.append("static const uint8_t jvt_attention_rams[][4]={")
        for layer in range((len(plan.waves)-1)//len(ROLES)):
            local = [w.active_landings for w in plan.waves if w.layer==layer]
            declarations.append("    {" + ",".join(map(str,local)) + "},")
        declarations.append("};")
    for wave in plan.waves:
        if wave.layer != -1:
            rows = "\n".join(f"    {{{i},JG_{op},{cart},{ram},0}}," for i, op, cart, ram in wave.rows)
            declarations.append(f"static const struct jg_action jvt_{wave.name}_ops[]={{\n{rows}\n}};")
    declarations.append("static const struct jvt_visit jvt_attention[][4]={")
    offset = 0
    for layer in range((len(plan.waves)-1)//len(ROLES)):
        declarations.append("    {")
        for i, role in enumerate(ROLES):
            tag = f"jvt_{role}_{layer}"
            count = len(plan.waves[layer*len(ROLES)+i].packets)
            declarations.append(f"        {{{tag}_ops, JV_LEN({tag}_ops), {count}, jvt_attn_keys+{offset}}},")
            offset += count
        declarations.append("    },")
    declarations.append("};")
    declarations.append("""static bool jvt_key(unsigned kind, unsigned layer, unsigned role, unsigned req,
                    unsigned lba, unsigned sectors, unsigned source)
{
    const struct jvt_packet *p;
    if (kind==JV_HEAD) {
        if (req>=JV_LEN(jvt_head_keys)) return false;
        p=&jvt_head_keys[req];
    } else if (kind==JV_ATTN) {
        const struct jvt_visit *visit=&jvt_attention[layer][role];
        if (req>=visit->requests) return false;
        p=&visit->packets[req];
    } else return true;
    return lba==p->lba && source==p->source && sectors==p->bytes/512u;
}""")
    data = edit(data, "bool jva_open(", "\n".join(declarations)+"\n\nbool jva_open(")
    data = edit(data, "role>=JV_LEN(jva_actions) || layer>=RQ_BANDS/32",
                "role>=JV_LEN(*jvt_attention) || layer>=JV_LEN(jvt_attention)")
    data = edit(data, """    unsigned mode=jva_early;
    if (mode>1) v8c_retain(&controller,232);
    const __typeof__(**jva_actions) *plan=&jva_actions[role][mode];""",
                """    const struct jvt_visit *plan=&jvt_attention[layer][role];
    if (plan->requests!=requests) v8c_retain(&controller,232);""")
    data = edit(data, "static int jv_step(", """static bool jvt_key(unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned);

static int jv_step(""")
    data = edit(data, "    if (head) source=hp_cart(a->request);",
                """    if (head) source=hp_cart(a->request);
    if ((a->opcode==JG_PI_ISSUE || a->opcode==JG_PI_JOIN_RESTORE) &&
        !jvt_key(jv.kind,jv.layer,jva_role,a->request,lba,sectors,source))
        return JG_BAD;""")
    return data


# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
