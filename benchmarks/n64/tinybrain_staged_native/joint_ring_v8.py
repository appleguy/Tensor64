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
    data=edit(data,"    struct jg_cart cart[1];","    struct jg_cart cart[4];")
    data=edit(data,"    jg_init(&jv.cursor,requests,jv.cart,1,jv.ram,rams);",
        """    if (kind==JV_RING)
        for (unsigned i=1;i<4;i++) jv.cart[i]=(struct jg_cart){0};
    jg_init(&jv.cursor,requests,jv.cart,kind==JV_RING ? 4 : 1,jv.ram,rams);""")
    inc=(HERE/"joint_ring_v8.inc").read_text()
    anchor="static bool jv_bind("
    data=edit(data,anchor,"#define JVR_CREDIT 4u\n"+tables+inc+"\n"+anchor)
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
