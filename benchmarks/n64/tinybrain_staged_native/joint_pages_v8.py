"""Opt-in ordinary V8 paging for an already routed bypass gate/up batch."""

import json
from pathlib import Path

from joint_placement_v8 import PACKED_HASH

from resident_frequency_build import edit

TAGS = {"control": ("TBJW", "tbjw29"), "early": ("TBJY", "tbjy29")}

TARGET = {
    "control": "tinybrain_joint_pages_control",
    "early": "tinybrain_joint_pages_overlap",
}


def options(parser):
    parser.add_argument("--pages-arm", choices=("control","early"))
    for name in ("actions","controller","witness"):
        parser.add_argument(f"--pages-{name}", type=Path)


def validate(doc, placement):
    if doc["image"]!=PACKED_HASH or not doc["conditional"]:
        raise ValueError("pages require a conditional plan for the deployed packed image")
    leases = doc["pages"]
    guards = doc["guards"]
    window = doc["aperture"]
    if len(leases)!=2 or len(guards)!=2:
        raise ValueError("two guarded ordinary page leases are required")
    spans = []
    for (lo,hi),(guard_lo,guard_hi) in zip(leases,guards,strict=True):
        if (lo%512 or hi%512 or hi-lo<28672 or (guard_lo,guard_hi)!=(lo-4,hi)
                or not window[0]<=guard_lo<guard_hi+4<=window[1]):
            raise ValueError("invalid cart lease or boundary guards")
        spans.append((guard_lo,guard_hi+4))
    spans.sort()
    if spans[0][1]>spans[1][0]:
        raise ValueError("guarded ordinary pages alias")
    exclusions = [(0x10800000,0x11B40000), (0x12200000,0x12E00000)]
    exclusions.extend((base-4,base+size+4) for base,size in placement[0])
    exclusions.extend(doc["exclusions"])
    if any(lo<end and begin<hi for lo,hi in spans for begin,end in exclusions):
        raise ValueError("ordinary page overlaps an excluded guarded extent")
    return doc


def load(path, placement):
    return validate(json.loads(path.read_text()), placement)


def verify_link(nm, doc):
    for line in nm.splitlines():
        fields=line.split()
        if len(fields)==4 and fields[-1]=="buffer":
            addr,extent=map(lambda word:int(word,16),fields[:2])
            if addr%64 or extent<65536 or doc["landings"]!=[[addr,addr+65536]]:
                raise ValueError("linked packed landing differs from the page plan")
            return
    raise ValueError("linked packed landing is missing")


def apply(unit, data, actions, controller, shape, arm):
    if unit.name!="native.c":
        return data
    data = edit(data, "#define T64_JOINT_GUEST_CONSUMER_H",
                "#define T64_JOINT_GUEST_CONSUMER_H\n#define JG_DETACHED_SD 1")
    a,b=shape["pages"]
    tag,capture=TAGS[arm]
    data = (data.replace("TBJA,", tag+",").replace('"TBJA"', f'"{tag}"')
            .replace('"tbja29"', f'"{capture}"')
            .replace('"tinybrain_joint_attention_active"', f'"{TARGET[arm]}"'))
    data = edit(data, "static inline int v8_image_c_begin(", controller+f"""
_Static_assert(V8C_CART=={a[0]:#x}u && V8C_CART+V8C_MAX*512u=={a[1]:#x}u &&
               V8C_PAGE_B=={b[0]:#x}u && V8C_PAGE_B+V8C_PAGE_BYTES=={b[1]:#x}u,
               "solver guards differ from controller");
static struct {{ unsigned a,b,before,after; }} jvp_counts[5];
static const unsigned jvp_page[2]={{{a[0]:#x}u,{b[0]:#x}u}};
static uint32_t jvp_key(unsigned layer,unsigned expert,unsigned band)
{{
    return (rh.phase<<24) | (layer<<16) | (expert<<8) | band;
}}
static inline int v8_image_c_begin(""")
    data = edit(data, "if ((c->flags&7)!=7 || !v8c_mapping(c,&c->cfg_init)) return v8c_fail(c,4);",
                "if ((c->flags&7)!=7 || !v8c_mapping(c,&c->cfg_init)) return v8c_fail(c,4);\n"
                "    v8c_pages_begin(c);")
    data = edit(data, "    v8c_ahead_expect(c,lba,sectors);\n    int head=",
                "    bool detached=v8c_pages_live();\n"
                "    if (detached && (owner!=5 || !mr_wave.active || "
                "mr_wave.next>=mr_wave.limit || "
                "mr_wave.slot_by_expert[mr_wave.batch[mr_wave.next/MR_BANDS]]<mr_wave.count))\n"
                "        v8c_retain(c,232);\n"
                "    if (!detached) v8c_ahead_expect(c,lba,sectors);\n    int head=")
    data = edit(data, "    if (v8c_ahead_pending()) {\n        if ((owner!=5 && owner!=7)",
                """    if (detached) {
        if (owner!=5 || head!=3 || hit || source!=V8C_CART || v8c_ahead_pending())
            v8c_retain(c,232);
        unsigned expert=mr_wave.batch[mr_wave.next/MR_BANDS], band=mr_wave.next%MR_BANDS;
        source=v8c_pages_claim(c,jvp_key(mr_wave.layer,expert,band),lba,sectors);
        if (source!=jvp_page[band&1u]) v8c_retain(c,232);
        t=selected=ready=v8c_clock();
    } else if (v8c_ahead_pending()) {
        if ((owner!=5 && owner!=7)""")
    data = edit(data, "    jv_finish();\n    v8c_hp_finish(c);", "    jv_finish();\n    v8c_pages_finish(c);\n    v8c_hp_finish(c);")
    data = edit(data, "    struct jg_cart cart[1];", "    struct jg_cart cart[2];")
    data = edit(data, "    struct jv_counts *counts=attention",
                """    bool detached=jv.cursor.detached_sd;
    uint32_t key=detached ? jvp_key(jv.layer,jv.expert,a->request) : 0;
    struct jv_counts *counts=attention""")
    data = edit(data, "        rc=v8c_ahead_submit(&controller,lba,sectors);",
                """        if (detached) {
            v8c_pages_submit(&controller,key,lba,sectors,a->cart);
            if (a->cart) ++jvp_counts[rh.phase].b;
            else ++jvp_counts[rh.phase].a;
            if (a->request!=jv.wanted) {
                if (v8c_pages.state==V8P_READY) ++jvp_counts[rh.phase].before;
                else ++jvp_counts[rh.phase].after;
            }
        }
        else rc=v8c_ahead_submit(&controller,lba,sectors);""")
    data = edit(data, "    case JG_SD_READY: {\n        if (!MR_SP_JOINED || !v8c_ahead_pending()) return JG_BAD;",
                """    case JG_SD_READY: {
        if (!MR_SP_JOINED) return JG_BAD;
        if (detached) {
            tbmt_read_begin();
            v8c_pages_ready(&controller,key,lba,sectors,a->cart);
            tbmt_read_end();
            --clocks[phase_index][owner].reads;
            ++counts->ready;
            break;
        }
        if (!v8c_ahead_pending()) return JG_BAD;""")
    data = edit(data, """} else if (a->request!=jv.wanted || !v8c_ahead_pending() ||
                   !v8c_ahead.ready) {""", """} else if (a->request!=jv.wanted ||
                   (detached ? !v8c_pages_live() : (!v8c_ahead_pending() || !v8c_ahead.ready))) {""")
    data = edit(data, "        jv.slot=a->ram;", """        if (detached) v8c_pages_join(&controller,key);
        jv.slot=a->ram;""")
    data = edit(data, "        ++counts->release;", """        if (detached) v8c_pages_release(&controller,key);
        ++counts->release;""")
    data = edit(data, "if (v8c_ahead_pending() || v8c_hp_pending()) v8c_retain(&controller,232);",
                "if (v8c_ahead_pending() || v8c_hp_pending() || v8c_pages_live()) v8c_retain(&controller,232);")
    data = edit(data, "    if (jv.kind || v8c_hp_pending() || v8c_ahead_pending()) v8c_retain(&controller,232);",
                "    if (jv.kind || v8c_hp_pending() || v8c_ahead_pending() || v8c_pages_live()) v8c_retain(&controller,232);")
    data = edit(data, "static bool aa_read(void *ctx,const struct v8x_batch *batch,const struct v8x_op *op,",
                actions+f"""
static const volatile unsigned jvp_early={int(arm=="early")};
static bool aa_read(void *ctx,const struct v8x_batch *batch,const struct v8x_op *op,""")
    data = edit(data, "        jv_begin(JV_GATE,jg_gate,JV_LEN(jg_gate),V8X_BANDS,1);",
                """        const struct jg_action *rows=jvp_early ? jg_gate_early : jg_gate_control;
        size_t len=jvp_early ? JV_LEN(jg_gate_early) : JV_LEN(jg_gate_control);
        jv_begin(JV_GATE,rows,len,V8X_BANDS,1);
        jv.cart[1]=(struct jg_cart){0};
        jv.cursor.carts=2;
        jg_enable_detached_sd(&jv.cursor);""")
    data = edit(data, "        jva_report(end-1);", """        jva_report(end-1);
    for (unsigned i=1;i<end;i++)
        debugf(TAG ",PAGES,i=%u,a=%u,b=%u,before=%u,after=%u\\n",
               i,jvp_counts[i].a,jvp_counts[i].b,jvp_counts[i].before,jvp_counts[i].after);""")
    return data


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
