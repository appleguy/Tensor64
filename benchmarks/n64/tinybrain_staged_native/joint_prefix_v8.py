"""Lower retained prefixes only for the V6 continuous, ranked reader."""

from pathlib import Path
import re

from resident_frequency_build import edit
from joint_precision_v8 import actions_from
from ring_pi_v8 import check


def bind_masks(data, placement):
    counts = ",".join(str(s.resident_packets or 28) for s in placement.slots)
    data = edit(data, "    uint32_t joined[MR_MAX_QUOTA];",
                "    uint32_t joined[MR_MAX_QUOTA], consumed[MR_MAX_QUOTA];")
    helpers = """
static struct v8_image_c controller;
#ifndef mr_lengths
static const uint8_t mr_lengths[MRP_STORAGE]={COUNTS};
#endif
static uint32_t mr_valid[MRP_STORAGE];
static inline unsigned mr_prefix_count(unsigned slot)
{
    return slot<MR_COUNT ? mr_lengths[slot] : 0;
}
static inline uint32_t mr_prefix_mask(unsigned slot)
{
    return (1u<<mr_prefix_count(slot))-1u;
}
static inline bool mr_resident_ready(unsigned slot,unsigned expert,unsigned band)
{
    return slot<MR_COUNT && expert<MR_EMPTY && band<mr_prefix_count(slot) &&
           mr_ready[slot]==expert && (mr_valid[slot]&(1u<<band));
}
static inline bool mr_partial(unsigned expert)
{
    if (!mr_wave.active || expert>=MR_EMPTY) return false;
    unsigned id=mr_wave.slot_by_expert[expert];
    return id<mr_wave.count && mr_prefix_count(mr_wave.slot+id)<MR_BANDS;
}
static inline void mr_clear_slot(unsigned slot)
{
    mr_ready[slot]=MR_EMPTY;
    mr_valid[slot]=0;
}
""".replace("COUNTS",counts)
    data = data.replace("mr_ready[i]=MR_EMPTY;", "mr_clear_slot(i);")
    data = edit(data, "if (!*hit) mr_ready[slot]=MR_EMPTY;", "if (!*hit) mr_clear_slot(slot);")
    data = edit(data, "} mr_wave;", "} mr_wave;\n"+helpers)
    data = edit(data, "    unsigned id=mr_wave.slot_by_expert[e];\n    *source=V8C_CART;\n    *hit=false;",
                """    unsigned id=mr_wave.slot_by_expert[e];
    if (id<mr_wave.count && j>=mr_prefix_count(mr_wave.slot+id)) id=MR_EMPTY;
    *source=V8C_CART;
    *hit=false;""")
    data = edit(data, "*hit=mr_wave.prior[id]==e && mr_ready[slot]==e;",
                "*hit=mr_wave.prior[id]==e && mr_resident_ready(slot,e,j);")
    data = edit(data, "    struct rx_counts *x=rx_count+rh.phase;\n    if (kind==3) {",
                """    struct rx_counts *x=rx_count+rh.phase;
    if (!mr_wave.active || ordinal>=mr_wave.limit) v8c_retain(&controller,284);
    unsigned expert=mr_wave.batch[ordinal/MR_BANDS], band=ordinal%MR_BANDS;
    unsigned local=mr_wave.slot_by_expert[expert];
    bool stored=local<mr_wave.count && band<mr_prefix_count(mr_wave.slot+local);
    if (kind!=(stored ? 4 : 3) || (hit && !stored)) v8c_retain(&controller,284);
    if (local<mr_wave.count) {
        if (mr_wave.consumed[local]&(1u<<band)) v8c_retain(&controller,284);
        mr_wave.consumed[local]|=1u<<band;
    }
    if (kind==3) {""")
    data = edit(data, "if (mr_wave.joined[i]!=(needed ? MR_COMPLETE : 0))",
                """if (mr_wave.consumed[i]!=(needed ? MR_COMPLETE : 0) ||
            mr_wave.joined[i]!=(needed ? mr_prefix_mask(mr_wave.slot+i) : 0))""")
    data = edit(data, """    for (unsigned i=0;i<mr_wave.count;i++)
        mr_ready[mr_wave.slot+i]=mr_wave.next_id[i];""", """    for (unsigned i=0;i<mr_wave.count;i++) {
        unsigned slot=mr_wave.slot+i;
        if (mr_wave.consumed[i]) {
            mr_valid[slot]=mr_wave.joined[i];
            mr_ready[slot]=mr_wave.next_id[i];
        } else if (mr_ready[slot]!=mr_wave.next_id[i]) v8c_retain(&controller,284);
    }""")
    return data


def suffix_tables(data, credits=4):
    """Project the checked rolling order onto down. Preserve cart and RAM choices."""
    tables = {}
    for name in re.findall(r"static const struct jg_action (mx_bypass_rows_\d+)\[\]",data):
        rows = [(i-16,op,page,ram) for i,op,page,ram in actions_from(data,name) if i>=16]
        check(rows,12,name,2,0,credits=credits)
        if [r[:2] for r in rows[:credits]]!=[(i,"SD_ISSUE") for i in range(credits)]:
            raise ValueError("unsupported rolling suffix order")
        tables[name] = ",\n".join(f"    {{{i},JG_{op},{p},{r},0}}" for i,op,p,r in rows)
    layers = re.findall(r"\{(mx_bypass_rows_\d+), JV_LEN\(\1\), \1_slots\}",data)
    if len(layers)!=12:
        raise ValueError("missing V6 per-layer rolling actions")
    return "".join("static const struct jg_action suffix_"+k+"[]={\n"+v+"\n};\n"
                   for k,v in tables.items()) + (
        "static const struct jg_action *const suffix_rows[MRP_LAYERS]={"+
        ",".join("suffix_"+k for k in layers)+"};\n"+
        "enum { SUFFIX_ACTIONS=6*MRD_DOWN_PACKETS };\n")


def _front(data, placement, helpers):
    """Use the checked 28-band ring order for each bound expert, including hits."""
    tables, transport, cursor = re.split(r"/\* MF_(?:TRANSPORT|CURSOR) \*/", helpers)
    tables = tables.replace("MF_LENGTHS", ",".join(str(s.resident_packets) for s in placement.slots))
    tables = tables.replace("MF_DOWN", ",".join(f"[{i}]={{0x{s.base:x}u,{s.size}}}"
                                                for i,s in placement.sidecars) or "{0,0}")
    data = edit(data, "} mr_wave;", "} mr_wave;\n"+tables)
    data = edit(data, "    uint32_t joined[MR_MAX_QUOTA];",
                "    uint32_t joined[MR_MAX_QUOTA], released[MR_MAX_QUOTA];")
    data = edit(data, "    mr_guards[slot][1]=hi;",
                "    mr_guards[slot][1]=hi;\n    mf_guard(c,slot,check);")
    data = data.replace("mr_ready[i]=MR_EMPTY;", "mr_reserved[i]=mr_ready[i]=MR_EMPTY;")
    data = edit(data, "i<count ? mr_ready[slot+i] : MR_EMPTY;",
                "i<count ? mr_reserved[slot+i] : MR_EMPTY;")
    # Keep the producer's selector for supported experts. Complete unfilled
    # ranks in the same tie order without inventing a demand or a transfer.
    data = edit(data, """        if (e>MR_EMPTY || (old<MR_EMPTY && (used&(1u<<old)) && e!=old) ||
            (e!=old && (e==MR_EMPTY || !(used&(1u<<e))))) return false;
        if (e==MR_EMPTY) continue;""", """        if (old==MR_EMPTY) {
            if (rh.phase!=1) return false;
            if (e==MR_EMPTY) {
                for (e=0;e<MR_EMPTY && ((selected|used)&(1u<<e));e++) {}
                mr_wave.next_id[i]=e;
            }
        } else if (old!=e) return false;
        if (e>=MR_EMPTY) return false;""")
    data = edit(data, "if (mr_wave.joined[i]!=(needed ? MR_COMPLETE : 0))",
                """if (mr_wave.joined[i]!=(needed ? mf_mask(mr_wave.slot+i) : 0) ||
            mr_wave.released[i]!=(needed ? MR_COMPLETE : 0))""")
    data = edit(data, """    for (unsigned i=0;i<mr_wave.count;i++)
        mr_ready[mr_wave.slot+i]=mr_wave.next_id[i];""", """    for (unsigned i=0;i<mr_wave.count;i++) {
        unsigned slot=mr_wave.slot+i;
        mr_reserved[slot]=mr_wave.next_id[i];
        if (mr_wave.released[i]) mr_ready[slot]=mr_wave.next_id[i];
    }""")
    anchor = "static inline uint32_t v8c_roll_source(unsigned page) { return v8r_sources[page]; }"
    data = edit(data, anchor, anchor+"\n"+transport)
    data = edit(data, "v8c_roll_post(c,lba,sectors,v8c_roll_source(page),hint);",
                "v8c_roll_post(c,lba,sectors,mf_source(page),hint);")
    data = edit(data, "dma_read_raw_async(ram,v8c_roll_source(page),sectors*512u);",
                "dma_read_raw_async(ram,mf_source(page),sectors*512u);")
    anchor = "    if (!key || page>=V8R_CREDITS || v8c_roll.owner!=c) v8c_retain(c,254);"
    data = edit(data, anchor, anchor+"""
    if (mf_cart[page].resident.key) {
        struct v8c_roll_page *r=&mf_cart[page].resident;
        if (!mf_cart[page].source || r->key!=key || r->lba!=lba || r->sectors!=sectors ||
            v8c_roll.pages[page].key) v8c_retain(c,254);
        return r;
    }""")
    data = data.replace("v8c_roll_observe(c,p->seq+1,false);",
                        "v8c_roll_observe(c,mf_cart[page].resident.key ? 0 : p->seq+1,false);")
    data = edit(data, "    ++v8c_roll.joined;\n    p->key=0;",
                """    if (!mf_cart[page].resident.key) ++v8c_roll.joined;
    p->key=0;
    mf_cart[page].source=0;""")
    anchor = "static void jvs_boundary(void)\n{"
    data = edit(data, anchor, anchor+"""
    for (unsigned i=0;i<JVR_CREDIT;i++)
        if (mf_cart[i].source || mf_cart[i].resident.key) v8c_retain(&controller,232);""")
    data = edit(data, """    if (jvx_ready(batch->expert)) return mx_hit_gate[layer].slots[ordinal];
    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count) return op->ram;
""", "")
    data = edit(data, "    if (mr_wave.slot_by_expert[batch->expert]>=mr_wave.count) {",
                "    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count) {")
    data = edit(data, "        mr_wave.slot_by_expert[batch->expert]<mr_wave.count ||",
                "        mr_wave.slot_by_expert[batch->expert]>=mr_wave.count ||")
    anchor = "static void jvr_begin(const struct v8x_batch *batch)"
    data = edit(data, anchor, cursor+"\n"+anchor)
    anchor = "    jv_begin(JV_RING,mx_bypass_roll[layer].rows,"
    data = edit(data, anchor, """    jvs_boundary();
    mf_first=mr_wave.next;
    mr_guard(&controller,mr_wave.slot+mr_wave.slot_by_expert[batch->expert],true);
    mr_wave.started=true;
"""+anchor)
    data = edit(data, "        mr_wave.slot_by_expert[jv.expert]<mr_wave.count ||",
                "        jv.expert>=MR_EMPTY || a->request>=MR_BANDS ||")
    anchor = "    unsigned key=rh.phase<<24 | jv.layer<<16 | jv.expert<<8 | a->request;"
    data = edit(data, anchor, """    unsigned source;
    bool hit;
    if (!mf_lookup(a,&packet,&source,&hit)) return JG_BAD;
"""+anchor)
    data = edit(data, "            v8c_roll_release(&controller,key,ram);",
                """            unsigned id=mr_wave.slot_by_expert[jv.expert];
            if (mr_wave.next!=mf_first+a->request+1 ||
                (mr_wave.released[id]&(1u<<a->request))) return JG_BAD;
            v8c_roll_release(&controller,key,ram);
            mr_wave.released[id]|=1u<<a->request;""")
    anchor = "        v8c_roll_submit(&controller,key,lba,sectors,a->cart);"
    data = edit(data, anchor, """        mf_cart[a->cart].source=source;
        if (hit) {
            mf_cart[a->cart].resident=(struct v8c_roll_page){key,lba,sectors,0,true};
            break;
        }
"""+anchor)
    anchor = "        v8c_roll_ready(&controller,key,lba,sectors,a->cart);"
    data = edit(data, anchor, """        if (hit) {
            if (!v8c_roll_match(&controller,key,lba,sectors,a->cart)->ready) return JG_BAD;
            break;
        }
"""+anchor)
    data = edit(data, """        unsigned source;
        bool hit;
        bool early=a->request!=jv.wanted;""", "        bool early=a->request!=jv.wanted;")
    data = edit(data, """            /* mr_address checks the current bypass manifest using its native
             * callback base. The controller checks the actual PI landing. */
            mr_address(&controller,lba,sectors,tbmd_packet(),&source,&hit)!=3 || hit)""",
                "            mr_wave.next!=mf_first+a->request)")
    data = edit(data, "        mr_join(3,false,packet.padded);",
                """        if (mr_wave.next!=mf_first+a->request) return JG_BAD;
        mr_join(source ? 4 : 3,hit,packet.padded);""")
    # Nominal dense cart addresses intersect the new slots. The composed
    # build defines this only after it has redirected their packed writers.
    if placement.bounded_tx:
        data = """#if !defined(T64_PACKED_FRONT_USB_BOUND) || T64_PACKED_FRONT_USB_BOUND != 1
#error "conditional USB span requires matched bounded TX integration"
#endif
"""+data
    return """#define MRP_FULL_FRONT 1
#if !defined(T64_PACKED_FRONT_BOUND) || T64_PACKED_FRONT_BOUND != 1
#error "expert front requires matched packed dense storage"
#endif
"""+data


def apply(unit, data, *, placement, credits=4):
    if unit.name!="native.c":
        return data
    front,helpers = Path(__file__).with_suffix(".inc").read_text().split("#endif /* MF_GENERATED_ONLY */\n")
    if getattr(placement, "front", False):
        return _front(data, placement, front.removeprefix("#ifdef MF_GENERATED_ONLY\n"))
    import joint_prefix_cold
    data = joint_prefix_cold.apply(bind_masks(data, placement))
    anchor = "static void jvr_begin(const struct v8x_batch *batch)"
    data = edit(data, anchor, suffix_tables(data, credits)+helpers+"\n"+anchor)
    data = edit(data, "    if (jv.kind==JV_RING) return jvr_step(a);",
                """    if (jv.kind==JV_RING && mr_partial(jv.expert)) return suffix_step(a);
    if (jv.kind==JV_RING) return jvr_step(a);""")
    data = edit(data, "            jvx_begin(JV_XGATE,",
                """            if (mr_partial(batch->expert)) suffix_post(batch->expert);
            jvx_begin(JV_XGATE,""")
    data = edit(data, "    if (jvx_ready(expert)) {",
                """    if (mr_partial(expert)) {
        if (!jv.kind && !row) suffix_begin(expert);
        if (jv.kind!=JV_RING || jv.expert!=expert) v8c_retain(&controller,285);
        return jv_read(NULL,row/64u);
    }
    if (jvx_ready(expert)) {""")
    data = edit(data, "        return jv_read(NULL,ordinal);",
                "        return jv_read(NULL,mr_partial(expert) ? row/64u : ordinal);")
    return "#define V8C_ROLL_CONTINUE 1\n"+data


# Author · tensor64-console · GPT-6 · 01a2befd-fafc-78b0-838a-f6a960f02b7d · trial-r79.1
