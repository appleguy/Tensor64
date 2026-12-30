"""Bind planner LIST actions to the existing live mixed expert reader."""
from pathlib import Path
import re

from joint_precision_v8 import actions_from, action_source
from resident_frequency_build import edit

HERE=Path(__file__).resolve().parent
ARMS={"serial":"TBRE","rolling":"TBRW"}
OPS=("SD_ISSUE","SD_READY","PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE")


def load(source,arm,description):
    # Manifest checking and guarded resident placement run earlier in the
    # existing builder. The controller currently exposes four scratch pages.
    shapes={}
    for layer in description["expert_layers"]:
        roles=layer["roles"]
        shape={37:"q4",53:"half"}.get(roles["down"]["padded_bytes"]//description["sector_bytes"])
        if shape is None:
            raise ValueError("rolling LIST: unsupported down packet extent")
        count=len(layer["packets"])
        if shape in shapes and shapes[shape]!=count:
            raise ValueError("rolling LIST: variable count within a packet class")
        shapes[shape]=count
    if set(shapes)!={"q4","half"}:
        raise ValueError("rolling LIST: missing packet class")
    tables=""
    for shape,count in shapes.items():
        if count%4:
            raise ValueError("LIST can only carry the physical page ordinal across phase-aligned batches")
        source_name=f"jg_roll_{shape}_{arm}"
        rows=actions_from(source,source_name)
        check_rows(rows,count,source_name)
        name=f"jg_roll_{shape}"
        tables+=action_source(f"static const struct jg_action {name}[] = {{\n}};",rows,name)+"\n"
    return tables


def check_rows(rows,count,name):
    if len(rows)!=count*len(OPS):
        raise ValueError(f"{name}: incomplete LIST stream")
    state=[0]*count
    pages=[None]*4
    next_post=next_ready=next_consumer=0
    pi=None
    ram=None
    for request,opcode,cart,slot in rows:
        if (not 0<=request<count or opcode not in OPS or
            cart!=request%4 or slot or OPS[state[request]%len(OPS)]!=opcode or state[request]==len(OPS)):
            raise ValueError(f"{name}: invalid LIST action for request {request}")
        if opcode=="SD_ISSUE":
            if pi is not None or pages[cart] is not None or request!=next_post:
                raise ValueError(f"{name}: LIST publish aliases a live page or reorders descriptors")
            pages[cart]=request
            next_post+=1
        elif opcode=="SD_READY":
            if pi is not None or pages[cart]!=request or request!=next_ready:
                raise ValueError(f"{name}: completion without same-identity submit")
            next_ready+=1
        elif opcode=="PI_ISSUE":
            if pi is not None or ram is not None or pages[cart]!=request or request!=next_consumer:
                raise ValueError(f"{name}: PI issue without independent landing")
            pi=request
            ram=request
        elif opcode=="PI_JOIN_RESTORE":
            if pi!=request:
                raise ValueError(f"{name}: PI join without same-identity issue")
            pages[cart]=None
            pi=None
        elif opcode=="USE":
            if ram!=request or request!=next_consumer:
                raise ValueError(f"{name}: consumer out of order")
            next_consumer+=1
        elif opcode=="RELEASE":
            if ram!=request:
                raise ValueError(f"{name}: release without last use")
            ram=None
        state[request]+=1
    if state!=[len(OPS)]*count or any(x is not None for x in pages) or ram is not None or pi is not None:
        raise ValueError(f"{name}: unresolved LIST handback")


def check_cart(controller,placement):
    # Bind the controller's exact scratch apertures, including both guards.
    # These are architecture ranges for link review, never live grants.
    def address(symbol):
        match=re.search(rf"\b{symbol}=(0x[0-9a-f]+)u",controller)
        if not match:
            raise ValueError(f"LIST controller missing {symbol}")
        return int(match[1],16)
    base,step,size=map(address,("V8R_BASE","V8R_STEP","V8R_SIZE"))
    ring=address("V8R_RING")
    intervals=[(base+i*step-4,base+i*step+size+4) for i in range(4)]
    if (size<28672 or base%2048 or step%2048 or step<size+8 or
        any(not(0x12000000<=lo<hi<=0x12020000) for lo,hi in intervals) or
        (ring,ring+64*16)!=(0x1fff0800,0x1fff0c00)):
        raise ValueError("LIST controller exceeds reviewed scratch geometry")
    for lo,hi in intervals:
        if any(lo<b and a<hi for a,b in (slot.allocation for slot in placement.slots)):
            raise ValueError("LIST scratch intersects guarded expert placement")
    return intervals,(ring,ring+64*16)


# Absolute, half-open PI ranges. These are build inputs, never device leases.
DEDICATED = (0x12000000, 0x12020000)
NATIVE = (0x12000200, 0x12010200)
DEFAULT_GRANTS = (DEDICATED, (0x107c07fc, 0x107c7804), (0x107c87fc, 0x107cf804))


def _ranges(rows, name):
    if not isinstance(rows, (list, tuple)):
        raise ValueError(f"expected {name} intervals")
    for pair in rows:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(type(x) is not int for x in pair) or not 0 <= pair[0] < pair[1] <= 1 << 32):
            raise ValueError(f"invalid {name} interval")
        yield tuple(pair)


def rolling_space(placement, *, grants=DEFAULT_GRANTS, reservations=()):
    """Intersect caller grants with the device map used for expert placement.

    Split at banks and both native guard words. Whole pages may use the
    drained native landing but may never straddle either end of it.
    """
    from planned_resident_build import CART, WINDOWS
    grants = tuple(_ranges(grants, "grant"))
    if any(a < CART or b > CART+0x4000000 for a,b in grants):
        raise ValueError("rolling grant outside cartridge SDRAM")
    device = (DEDICATED,) + tuple((CART+a, CART+b) for a,b in WINDOWS)
    free = []
    for lo,hi in grants:
        for left,right in device:
            start,stop = max(lo,left),min(hi,right)
            while start < stop:
                end = min(stop, ((start >> 24)+1) << 24)
                free.append((start,end))
                start = end
    excluded = (tuple(_ranges(reservations, "reservation")) +
                tuple(s.allocation for s in placement.slots) +
                ((NATIVE[0]-4,NATIVE[0]),(NATIVE[1],NATIVE[1]+4)))
    return free, excluded


def lower_pages(controller, placement, rolling_pages=None, *, grants=DEFAULT_GRANTS, reservations=()):
    """Bind four or eight guarded PI pages within the caller's windows.

    Grants include the guards. Reservations further restrict rolling placement.
    Native scratch may reuse an entire guarded page after a drained prefix.
    """
    stock, descriptors = check_cart(controller, placement)
    standard = tuple(lo+4 for lo, _ in stock)
    if standard != (0x12000800, 0x12008800, 0x12010800, 0x12018800) or any(
            hi-lo != 0x7008 for lo, hi in stock):
        raise ValueError("unexpected rolling controller geometry")
    pages = standard if rolling_pages is None else rolling_pages
    if (not isinstance(pages, (list, tuple)) or len(pages) not in (4, 8) or
            any(type(p) is not int or p % 2048 for p in pages)):
        raise ValueError("expected four or eight 2048-byte aligned rolling PI addresses")
    allowed, excluded = rolling_space(placement, grants=grants, reservations=reservations)
    intervals = [(p-4, p+0x7004) for p in pages]
    overlay = []
    for i, (lo, hi) in enumerate(intervals):
        if not any(a <= lo and hi <= b for a,b in allowed):
            raise ValueError("guarded rolling page outside a single allowed grant")
        if lo >> 24 != (hi-1) >> 24:
            raise ValueError("guarded rolling page crosses a bank")
        if any(lo < b and a < hi for a,b in excluded) or any(
                lo < b and a < hi for a,b in intervals[:i]):
            raise ValueError("rolling page overlaps a reservation, expert or another page")
        if NATIVE[0] <= lo and hi <= NATIVE[1]:
            overlay.append(i)
        elif lo < NATIVE[1]+4 and hi > NATIVE[0]-4:
            raise ValueError("partial rolling page overlap with native scratch")
    if rolling_pages is None:
        return controller, stock, descriptors
    # Derive a shared fast rejection bound from the domain, so different
    # selections within it retain the same code. Test exact pages inside it.
    external = [(a,b) for a,b in grants if a < DEDICATED[0] or b > DEDICATED[1]]
    skip = ""
    if external:
        first, last = min(a for a,b in external), max(b for a,b in external)
        skip = f"    if (source>=0x{last:08x}u || source+bytes<=0x{first:08x}u) return false;\n"
    # Keep the same emitted instructions for both explicit policies. The
    # descriptor index is a session sequence including native singletons,
    # whereas the page ID is local to the selected expert action stream.
    table = ", ".join(f"0x{p:08x}u" for p in pages)
    mask = sum(1 << i for i in overlay)
    count = len(pages)
    if count == 8:
        controller = "#define V8R_CREDITS 8u\n" + controller
    controller = edit(controller,
        "static inline uint32_t v8c_roll_source(unsigned page) { return V8R_BASE+page*V8R_STEP; }",
        f"""#if !defined(V8C_ROLL_PREFETCH) || !defined(V8C_ROLL_SESSION)
#error "explicit page bindings need action-driven rolling sessions"
#endif
_Static_assert(V8C_CART==0x12000200u && V8R_SIZE==0x7000u, "rolling geometry");
static const volatile uint32_t v8r_sources[{count}]={{{table}}};
static const volatile uint32_t v8r_overlay=0x{mask:x}u;
static inline uint32_t v8c_roll_source(unsigned page) {{ return v8r_sources[page]; }}
static inline bool v8r_reserved(uint32_t source, uint32_t bytes)
{{
    if (source<0x12020000u && source+bytes>0x12000000u) return true;
{skip}    for (unsigned i=0;i<{count};i++) {{
        uint32_t p=v8c_roll_source(i);
        if (source<p+V8R_SIZE+4u && source+bytes>p-4u) return true;
    }}
    return false;
}}""")
    controller = edit(controller, "the first two drained pages", "the selected drained pages")
    controller = edit(controller, "for (unsigned page=0;page<2;page++) {",
        f"""for (unsigned page=0;page<{count};page++) {{
        if (!(v8r_overlay & (1u<<page))) continue;""")
    controller = edit(controller, "if (p->key!=key || p->lba!=lba || p->sectors!=sectors",
        """if (p->key!=key || p->lba!=lba || p->sectors!=sectors ||
        p->seq<v8c_roll.joined || p->seq>=v8c_roll.posted""")
    for prefix in ("", "t->"):
        src, size = prefix+"source", prefix+"sectors*512u"
        controller = edit(controller, f"({src}<0x12020000u && {src}+{size}>0x12000000u)",
                          f"v8r_reserved({src},{size})")
    return controller, intervals, descriptors


def apply(unit,data,arm,tables,controller):
    if unit.name!="native.c":
        return data
    if "bool v8c_roll_pending(" not in controller:
        raise ValueError("missing reusable FPGA LIST controller")
    controller=controller.replace('#include "v8_image_c.h"',"")
    anchor="void hp_abort(void), jv_finish(void);\n"
    data=edit(data,anchor,controller+"\n"+anchor)
    # One dispatcher and one ordered projector. LIST only adds a transport
    # capability and routes the already admitted bypass group to that backend.
    anchor="#ifndef T64_JOINT_GUEST_CONSUMER_H"
    data=edit(data,anchor,"#define JG_ROLLING_SD 1\n"+anchor)
    anchor="JV_XDOWN };" if "JV_XDOWN };" in data else "JV_ATTN };"
    data=edit(data,anchor,anchor[:-3]+", JV_RING };")
    credits = 8 if "#define V8R_CREDITS 8u" in controller else 4
    data=edit(data,"    struct jg_cart cart[1];",f"    struct jg_cart cart[{credits}];")
    data=edit(data,"    jg_init(&jv.cursor,requests,jv.cart,1,jv.ram,rams);",
        f"""    if (kind==JV_RING)
        for (unsigned i=1;i<{credits};i++) jv.cart[i]=(struct jg_cart){{0}};
    jg_init(&jv.cursor,requests,jv.cart,kind==JV_RING ? {credits} : 1,jv.ram,rams);""")
    inc=(HERE/"joint_ring_v8.inc").read_text()
    anchor="static bool jv_bind("
    data=edit(data,anchor,f"#define JVR_CREDIT {credits}u\n"+tables+inc+"\n"+anchor)
    anchor="    unsigned lba=0,sectors=0,source=0;"
    data=edit(data,anchor,"    if (jv.kind==JV_RING) return jvr_step(a);\n"+anchor)
    data=edit(data,"    if (jv.kind || v8c_hp_pending() || v8c_ahead_pending()) v8c_retain(&controller,232);",
        """    if (jv.kind || v8c_hp_pending() || v8c_ahead_pending()) v8c_retain(&controller,232);
    jvr_close();""")
    anchor="""                    const void **payload)
{"""
    data=edit(data,anchor,anchor+"""
    if (batch->expert>=MRD_EXPERTS || !mr_wave.active) v8c_retain(&controller,232);
    if (mr_wave.slot_by_expert[batch->expert]>=mr_wave.count) {
        unsigned ordinal=(unsigned)(op-batch->ops);
        struct mrd_transfer packet;
        if (ordinal>=MRD_GATE_PACKETS || !mrd_lookup(mr_wave.layer,batch->expert,ordinal,&packet) ||
            op->role!=(packet.role==MRD_GATE ? V8A_GATE : V8A_UP) ||
            op->row_start!=packet.row || op->valid_bytes!=packet.valid ||
            op->backing_bytes!=packet.padded || op->image_offset%MRD_SECTOR_BYTES ||
            V8C_PACKED_FIRST+op->image_offset/MRD_SECTOR_BYTES!=packet.lba)
            v8c_retain(&controller,232);
        if (!jv.kind) jvr_begin(batch);
        if (jv.kind!=JV_RING || jv.batch!=batch) v8c_retain(&controller,232);
        *payload=jv_read(ctx,ordinal);
        return true;
    }
    jvr_close();""")
    anchor="    if (!aa_original->release(ctx,op)) return false;"
    data=edit(data,anchor,anchor+"""
    if (jv.kind==JV_RING) {
        if (op!=jv.batch->ops+jv.wanted) v8c_retain(&controller,232);
        jv_release(ctx);
        return true;
    }""")
    anchor="        row%64u || row/64u>=DOWN_COUNT) v8c_retain(&controller,232);"
    data=edit(data,anchor,anchor+"""
    if (jv.kind==JV_RING) {
        struct mrd_transfer packet;
        unsigned ordinal=MRD_GATE_PACKETS+row/64u;
        if (jv.expert!=expert || !mrd_lookup(layer,expert,ordinal,&packet) ||
            packet.role!=MRD_DOWN || packet.row!=row)
            v8c_retain(&controller,232);
        return jv_read(NULL,ordinal);
    }""")
    # Keep the original down release path for non-LIST reads.
    data=edit(data,"void jv_down_release(void) { if (jv.kind==JV_DOWN",
              "void jv_down_release(void) { if (jv.kind==JV_RING || jv.kind==JV_DOWN")
    anchor="        jva_report(end-1);"
    data=edit(data,anchor,anchor+"\n        jvr_report(end-1);")
    from joint_guest_build import HERE as BENCH
    aux=(BENCH/"resident_follow_aux.inc").read_text()
    aux=aux.replace("tbrg_wait_start","jvr_wait_start").replace("54425247","54425257")
    anchor="int main(void)\n{"
    data=edit(data,anchor,aux+"\n"+anchor)
    anchor="    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;"
    data=edit(data,anchor,"    jvr_wait_start();\n"+anchor)
    anchor="    v8c_ahead_expect(c,lba,sectors);"
    data=edit(data,anchor,"    if (v8c_roll.owner) v8c_retain(c,232);\n"+anchor)
    tag=ARMS[arm]
    for base in ("TBJA","TBXE"):
        data=data.replace(base+",",tag+",").replace(f'"{base}"',f'"{tag}"')
        data=data.replace(f'"{base.lower()}29"',f'"{tag.lower()}29"')
    return data


# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
