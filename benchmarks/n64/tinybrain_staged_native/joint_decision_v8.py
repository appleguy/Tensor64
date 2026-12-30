"""Validate the explicit V8 transport envelope for a selected decision."""
from dataclasses import dataclass

from joint_precision_v8 import CAPACITY
from resident_frequency_build import edit

CART = {
    "attention_cart": ("RQ_CART", "RQ_END"),
    "head_cart": ("RH_CART", "RH_END"),
    "native_cart": ("V8C_CART", "V8C_CART + V8C_MAX * 512u"),
}


def span(value, label, lo, hi, align):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(addr) is not int for addr in value)):
        raise ValueError(f"{label}: expected an aligned half-open span")
    start, end = value
    if not (lo <= start < end <= hi) or start % align or end % align:
        raise ValueError(f"{label}: invalid address, alignment or size")
    return start, end


def disjoint(spans, guard=0):
    ordered = sorted(spans)
    return all(end + guard <= lo - guard for (_, end), (lo, _) in zip(ordered, ordered[1:]))


def _reservation(arena, occupied):
    """Charge one whole read-only allocation for the lifetime of the image."""
    if not isinstance(arena, (tuple, list)):
        raise ValueError("missing read-only arena interval")
    start, end = span(list(arena), "read-only arena", 0x80000000, 0x80800000, 16)
    if occupied is None:
        raise ValueError("missing RDRAM exclusions")
    checked = False
    for region in occupied:
        if not isinstance(region, (tuple, list)):
            raise ValueError("invalid RDRAM exclusion")
        lo, hi = span(list(region), "RDRAM exclusion", 0x80000000, 0x80800000, 1)
        if start < hi and lo < end:
            raise ValueError("read-only arena overlaps a live allocation")
        checked = True
    if not checked:
        raise ValueError("missing RDRAM exclusions")
    return start, end


def plan_read_only_arena(memory, *, arena, occupied):
    """Reserve a caller-owned linker interval before evaluating either arm.

    Supply the independent layout's KSEG0 exclusions, including live RAM
    homes. The reserved interval is identical for a table and its padding.
    """
    if "read_only_arena" in memory:
        raise ValueError("duplicate read-only arena reservation")
    return dict(memory, read_only_arena=list(_reservation(arena, occupied)))


def verify_read_only_arena(memory, *, linked, occupied):
    """Verify an actual dedicated backing against a prior plan, never infer it."""
    planned = span(memory.get("read_only_arena"), "planned read-only arena",
                   0x80000000, 0x80800000, 16)
    if _reservation(linked, occupied) != planned:
        raise ValueError("linked read-only arena moved outside its reservation")
    return planned


@dataclass(frozen=True)
class Memory:
    layout: tuple
    cart: dict
    read_only_arena: tuple | None = None

    @classmethod
    def bind(cls, doc, layout, position):
        if not isinstance(doc, dict) or set(doc) - {"read_only_arena"} != {*CART, "landing_count"}:
            raise ValueError("decision memory must declare landing count and the three V8 cart spans")
        count = doc["landing_count"]
        if type(count) is not int or count not in (1, 2) or not isinstance(layout, list) or len(layout) != count:
            raise ValueError("decision layout must match its one/two linked landing count")
        rams = tuple(span(row, "decision RDRAM", 0x80000000, 0x80800000, 64) for row in layout)
        if (not disjoint(rams) or any(end-lo != CAPACITY for lo, end in rams)
                or count == 2 and rams[1] != position.landing):
            raise ValueError("decision landings must be exclusive and match the linked precision envelope")
        cart = {name: span(doc[name], name, 0x10000200, 0x13fffe00, 512) for name in CART}
        if not disjoint(cart.values(), guard=4):
            raise ValueError("decision cart spans or outer guards overlap")
        arena = None
        if "read_only_arena" in doc:
            arena = _reservation(doc["read_only_arena"], (*rams, position.arena))
        return cls(rams, cart, arena)

    @property
    def count(self):
        return len(self.layout)

    def define(self):
        lines = [f"#define JVD_RAMS {self.count}u",
                 '_Static_assert(JVD_RAMS == JVR_PI_RAMS, "decision landing count disagrees with LIST");']
        for name, (start, end) in self.cart.items():
            lo, hi = CART[name]
            lines.append(f'_Static_assert({lo} == {start:#x}u && {hi} == {end:#x}u, '
                         f'"{name} differs from the guarded controller aperture");')
        return "\n".join(lines) + "\n"


def apply(unit, code, memory):
    if unit.name != "native.c":
        return code
    # Slot zero is the linked primary. The existing boot/cold path retains its
    # primary-only semantics. Hot streams lease only the advertised slots.
    code = edit(code, "static void jv_begin(", memory.define()+"\nstatic void jv_begin(")
    code = edit(code, "    return slot ? hp_second : tbmd_packet();",
                """    if (slot>=JVD_RAMS) v8c_retain(&controller,232);
    return slot ? hp_second : tbmd_packet();""")
    code = edit(code, "    jv.kind=kind;", """    if (!rams || rams>JVD_RAMS) v8c_retain(&controller,232);
    jv.kind=kind;""")
    align = """    uintptr_t one=(uintptr_t)tbmd_packet(), two=(uintptr_t)hp_second;
    if (((one|two)&63u) || !(one+65536u<=two || two+65536u<=one))
        v8c_retain(&controller,232);"""
    align_new = """    uintptr_t one=(uintptr_t)tbmd_packet(), two=(uintptr_t)hp_second;
    if ((one&63u) || (JVD_RAMS==2 && ((two&63u) ||
        !(one+65536u<=two || two+65536u<=one))))
        v8c_retain(&controller,232);"""
    if code.count(align) != 2:
        raise ValueError("decision dense-reader alignment hooks changed")
    code = code.replace(align, align_new)
    declared = "#define JVT_HEAD_RAMS " in code
    attention_rams = "jvt_attention_rams[layer][role]" if declared else "JVD_RAMS"
    head_rams = "JVT_HEAD_RAMS" if declared else "JVD_RAMS"
    code = edit(code, "jv_begin(JV_ATTN,plan->rows,plan->length,requests,2);",
                      f"jv_begin(JV_ATTN,plan->rows,plan->length,requests,{attention_rams});")
    code = edit(code, """    if (JV_HEAD_RAM==2)
        jv_begin(JV_HEAD,jg_head_two,JV_LEN(jg_head_two),HP_COUNT,2);
    else
        jv_begin(JV_HEAD,jg_head_one,JV_LEN(jg_head_one),HP_COUNT,1);""",
                f"    jv_begin(JV_HEAD,jg_head_two,JV_LEN(jg_head_two),HP_COUNT,{head_rams});")
    return code

def identity(unit, code, session):
    if unit.name != "native.c":
        return code
    tag = "TBDL" if session else "TBDJ"
    old = "TBML" if session else "TBMS" if '"TBMS"' in code else "TBMC"
    return (code.replace(old, tag).replace(old.lower()+"29", tag.lower()+"29")
            .replace(old.encode().hex(), tag.encode().hex()))


# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
