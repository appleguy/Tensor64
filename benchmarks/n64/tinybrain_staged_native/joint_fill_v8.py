"""Bind generated replacement SD streams to the existing joint V8 reader."""

import re
from pathlib import Path

from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
TARGET = "tinybrain_joint_fill"
TAGS = {"serial": ("TBJE", "tbje29"), "early": ("TBJF", "tbjf29")}


def load(path):
    source = path.read_text()
    for name, count in (("gate", 16), ("down_q4", 12), ("down_half", 12)):
        m = re.search(r"static const struct jg_action jf_" + name + r"\[\]\s*=\s*\{(.*?)\n\};",
                      source, re.S)
        if not m or m[1].count("JG_") != 6*count:
            raise ValueError(f"replacement schedule lacks the generated {name} stream")
    return source


def apply(data, schedule, mode):
    tag, build_id = TAGS[mode]
    marker = "#define V8C_AHEAD_DOWN 1"
    data = edit(data, marker, """static struct { unsigned groups,submit,ready,claim; }
    jf_counts[sizeof rx_count/sizeof *rx_count];
#define V8C_AHEAD_SLOT 1
""" + marker)
    # Claim the known, ready destination before looking at any cart guards.
    marker = "    v8c_ahead_expect(c,lba,sectors);\n    int head="
    data = edit(data, marker, """    v8c_ahead_expect(c,lba,sectors);
    uint32_t staged_slot=0;
    if (v8c_ahead_pending() && v8c_ahead.key) {
        staged_slot=v8c_ahead.source;
        v8c_ahead_expect_slot(c,lba,sectors,staged_slot);
        if (!v8c_ahead.ready || v8c_ahead_join_slot(c,lba,sectors,staged_slot))
            v8c_retain(c,232);
        ++jf_counts[rh.phase].claim;
    }
    int head=""")
    marker = "    if (head<0 || (head==1)!=(owner==9))"
    data = edit(data, marker, """    if (staged_slot && (head!=4 || hit || source!=staged_slot))
        v8c_retain(c,232);
""" + marker)
    data = edit(data, "    } else if (!hit) {\n        if (!v8c_command",
                "    } else if (!hit && !staged_slot) {\n        if (!v8c_command")
    # Share the manifest/destination arithmetic between the pure ticket
    # check and the ordinary reader's guarded lookup.
    marker = "static int mr_address("
    pos = data.index(marker)
    helper, adapter = (HERE/"joint_fill_v8.inc").read_text().split("/* Fill adapter */\n", 1)
    data = data[:pos]+helper+data[pos:]
    data = edit(data, """    unsigned role=j<16 ? j%2 : 2, bands=role==2 ? 12 : 8;
    unsigned row=role==2 ? j-16 : j/2;
    unsigned layer=mr_wave.layer, sectors=role==2 ? mr_map[layer].down : 56;
    if (n!=sectors || (role==2 ? owner!=7 : owner!=5) ||
        lba!=mr_map[layer].lba[role]+(e*bands+row)*sectors)
        return -1;""", """    unsigned expected,sectors,offset;
    jf_band(mr_wave.layer,e,j,&expected,&sectors,&offset);
    if (n!=sectors || owner!=(j<16 ? 5u : 7u) || lba!=expected) return -1;""")
    data = edit(data, "        unsigned offset=j<16 ? j*28672u : 458752u+row*sectors*512u;\n", "")
    marker = "static void jv_begin("
    data = edit(data, marker, schedule+"\n"+adapter+"\n"+marker)
    data = edit(data, "    struct jg_cart cart[1];", "    struct jg_cart cart[V8X_BANDS];")
    data = edit(data, "    bool pull;\n} jv;", "    bool pull, fill;\n} jv;")
    data = edit(data, "unsigned requests,unsigned rams)\n{", "unsigned requests,unsigned rams,bool fill)\n{")
    data = edit(data, """    jv.cart[0]=(struct jg_cart){.catalog=kind==JV_HEAD};
    jg_init(&jv.cursor,requests,jv.cart,1,jv.ram,rams);""", """    jv.fill=fill;
    unsigned carts=fill ? requests : 1;
    if (carts>JV_LEN(jv.cart)) v8c_retain(&controller,232);
    for (unsigned i=0;i<carts;++i)
        jv.cart[i]=(struct jg_cart){.catalog=kind==JV_HEAD};
    jg_init(&jv.cursor,requests,jv.cart,carts,jv.ram,rams);""")
    data = edit(data, "mr_wave.slot_by_expert[jv.expert]<mr_wave.count || a->ram)",
                "(mr_wave.slot_by_expert[jv.expert]<mr_wave.count)!=jv.fill || a->ram)")
    marker = "    if (!jv_bind(a,&lba,&sectors)) return JG_BAD;"
    data = edit(data, marker, "    if (jv.fill && a->cart!=a->request) return JG_BAD;\n" + marker)
    data = edit(data, "        rc=v8c_ahead_submit(&controller,lba,sectors);", """        if (jv.fill) {
            if (a->request==jv.wanted) {
                /* The demanded cold/serial band is staged by the fused reader. */
                if (v8c_ahead_pending()) return JG_BAD;
                break;
            }
            unsigned source=jf_destination(a->request+(jv.kind==JV_DOWN ? 16u : 0u));
            if (!source) return JG_BAD;
            rc=v8c_ahead_submit_slot(&controller,lba,sectors,source);
            if (!rc) ++jf_counts[rh.phase].submit;
        } else {
            rc=v8c_ahead_submit(&controller,lba,sectors);
        }""")
    data = edit(data, """        if (!MR_SP_JOINED || !v8c_ahead_pending()) return JG_BAD;
        v8c_ahead_expect(&controller,lba,sectors);""", """        if (!MR_SP_JOINED) return JG_BAD;
        if (jv.fill) {
            if (!v8c_ahead_pending()) {
                if (a->request!=jv.wanted) return JG_BAD;
                break;
            }
            unsigned source=jf_destination(a->request+(jv.kind==JV_DOWN ? 16u : 0u));
            if (!source) return JG_BAD;
            v8c_ahead_expect_slot(&controller,lba,sectors,source);
        } else {
            if (!v8c_ahead_pending()) return JG_BAD;
            v8c_ahead_expect(&controller,lba,sectors);
        }""")
    data = edit(data, "        ++counts->ready;", "        if (jv.fill) ++jf_counts[rh.phase].ready;\n        ++counts->ready;")
    data = edit(data, """        } else if (a->request!=jv.wanted || !v8c_ahead_pending() ||
                   !v8c_ahead.ready) {""", """        } else if (a->request!=jv.wanted ||
                   (v8c_ahead_pending() ? !v8c_ahead.ready : !jv.fill)) {""")
    data = edit(data, "HP_COUNT,2);", "HP_COUNT,2,false);")
    data = edit(data, "HP_COUNT,1);", "HP_COUNT,1,false);")
    data = edit(data, """    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count)
        return aa_original->read(ctx,batch,op,payload);
    if (!jv.kind) {
        jv_begin(JV_GATE,jg_gate,JV_LEN(jg_gate),V8X_BANDS,1);""", """    if (batch->expert>=MR_EMPTY) v8c_retain(&controller,232);
    bool fill=jf_replacement(batch->expert);
    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count && !fill)
        return aa_original->read(ctx,batch,op,payload);
    if (!jv.kind) {
        jv_begin(JV_GATE,fill ? jf_gate : jg_gate,fill ? JV_LEN(jf_gate) : JV_LEN(jg_gate),
                 V8X_BANDS,1,fill);
        if (fill) ++jf_counts[rh.phase].groups;""")
    data = edit(data, """    if (mr_wave.slot_by_expert[expert]<mr_wave.count)
        return fetch(layer,expert,row,cols,format);
    if (!jv.kind) {
        if (down_sectors(layer)==37)
            jv_begin(JV_DOWN,jg_down_q4,JV_LEN(jg_down_q4),DOWN_COUNT,1);
        else if (down_sectors(layer)==53)
            jv_begin(JV_DOWN,jg_down_half,JV_LEN(jg_down_half),DOWN_COUNT,1);""", """    bool fill=jf_replacement(expert);
    if (mr_wave.slot_by_expert[expert]<mr_wave.count && !fill)
        return fetch(layer,expert,row,cols,format);
    if (!jv.kind) {
        if (down_sectors(layer)==37)
            jv_begin(JV_DOWN,fill ? jf_down_q4 : jg_down_q4,
                     fill ? JV_LEN(jf_down_q4) : JV_LEN(jg_down_q4),DOWN_COUNT,1,fill);
        else if (down_sectors(layer)==53)
            jv_begin(JV_DOWN,fill ? jf_down_half : jg_down_half,
                     fill ? JV_LEN(jf_down_half) : JV_LEN(jg_down_half),DOWN_COUNT,1,fill);""")
    for marker in ("        ++counts->sd;", "        ++counts->ready;",
                   "        ++counts->pi;", "        ++counts->join;",
                   "        ++counts->use;", "        ++counts->release;"):
        data = edit(data, marker, "        if (!jv.fill) " + marker.strip())
    data = edit(data, "        if (a->request!=jv.wanted) ++counts->early;",
                "        if (!jv.fill && a->request!=jv.wanted) ++counts->early;")
    data = edit(data, "        if (a->ram) ++counts->slot1;\n        else ++counts->slot0;",
                """        if (!jv.fill) {
            if (a->ram) ++counts->slot1;
            else ++counts->slot0;
        }""")
    marker = "static void jv_report(unsigned phases)"
    data = edit(data, marker, """static void jf_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++)
        debugf(TAG ",FILL,i=%u,groups=%u,submit=%u,ready=%u,claim=%u\\n",i,
               jf_counts[i].groups,jf_counts[i].submit,jf_counts[i].ready,jf_counts[i].claim);
}

""" + marker)
    data = edit(data, "        jv_report(end-1);", "        jv_report(end-1);\n        jf_report(end-1);")
    return (data.replace("TBJC,", tag+",").replace('"TBJC"', '"'+tag+'"')
            .replace('"tbjc29"', '"'+build_id+'"')
            .replace('"tinybrain_joint_carry"', '"'+TARGET+'"'))


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
