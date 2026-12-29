"""Hold early gate/up fixed and bind the planner's two detached down programs."""
import argparse
from pathlib import Path

import joint_attention_v8 as attention
import joint_guest_build as guest
import joint_pages_v8 as pages
from joint_clock import ordinary_clock
from resident_frequency_build import edit

ARMS = {"control":("TBDP","control"), "early":("TBDE","early")}
CACHE = {"range":("TBDK",1), "index":("TBDX",2), "whole":("TBZI",3), "scale":("TBZT",4)}
STRIP_CACHE = {"whole":"TB4I","scale":"TB4T"}


def strip_unit(unit, data, arm):
    """Use the production strip without TB4S's full-packet QCHECK reads."""
    from joint_strip_build import BIN, donor
    if unit.name=="embed.S":
        return data+'\n#define TB_PK_Q4S_BIN "'+BIN+'"\n'+donor("q4_strip_embed.S")
    if unit.name=="packed_kernels.c":
        header=edit(donor("q4_strip.h"),'#include "packed_kernels.h"','')
        code=edit(donor("q4_strip.c"),'#include "packed_kernels.c"',data)
        return edit(code,'#include "q4_strip.h"',header)
    if unit.name!="native.c":
        return data
    tag,previous=STRIP_CACHE[arm],CACHE[arm][0]
    data=data.replace(previous,tag).replace(previous.lower()+"29",tag.lower()+"29")
    data=edit(data,"tinybrain_down_cache_"+arm,"tinybrain_strip_cache_"+arm)
    return strip_project(data)


def strip_project(data):
    # Preserve both paths through the reader's operator and handback wrapper.
    data=edit(data,"bool __wrap_tb_pk_project(","""extern bool tb_pk_project_q4_strip(
    struct tb_pk_sp *,const struct tb_pk_input *,const void *,size_t,unsigned,float *);
static bool strip_cache_project(struct tb_pk_sp *sp,const struct tb_pk_input *input,
                                const void *packet,size_t bytes,unsigned rows,float *out)
{
    if (input && input->format==TB_PK_Q4)
        return tb_pk_project_q4_strip(sp,input,packet,bytes,rows,out);
    return __real_tb_pk_project(sp,input,packet,bytes,rows,out);
}
bool __wrap_tb_pk_project(""")
    for prefix in ("return ","!"):
        call="__real_tb_pk_project(sp,input,data,bytes,rows,out)"
        data=edit(data,prefix+call,prefix+call.replace("__real_tb_pk_project","strip_cache_project"))
    return data


def timed_cache(data, arm):
    """Only applied to an early gate/up + early down guest."""
    from joint_cache_build import cache_hooks
    tag,mode=CACHE[arm]
    data=edit(data,"tinybrain_down_pages_early","tinybrain_down_cache_"+arm)
    data=cache_hooks(data.replace("TBDE",tag).replace("tbde29",tag.lower()+"29"),mode)
    if mode>=3:
        data=scale_policy(data,guest.build.EXTRA["v8_lookup_generated.h"])
    return data


def scale_policy(data,lookup):
    from scale_cache import implementation
    start=data.index("/* Direct destinations are 16-byte aligned")
    end=data.index("/* No status access or accounting",start)
    policy=implementation(lookup)
    data=data[:start]+policy+"\n"+data[end:]
    data=edit(data,"    b->indexed+=code>>2;", """    b->indexed+=(code>>2)&1u;
    if ((code&3u)<2) ++sc_uses[rh.phase][code&3u][code>>3];""")
    return edit(data,"        dc_report(end);","        dc_report(end);\n        sc_report(end);")


def native(data,arm,shape):
    tag,stem = ARMS[arm]
    for role,n,valid in (("q4",37,18944),("half",53,26880)):
        for mode in ARMS:
            stream = shape["streams"][f"jg_down_{role}_{mode}"]
            if stream["sectors"] != [n]*12 or stream["valid"] != [valid]*12:
                raise ValueError("wrong down program geometry")
    data = ordinary_clock(data).replace("TBJY",tag).replace("tbjy29",tag.lower()+"29")
    data = edit(data,"tinybrain_joint_pages_overlap","tinybrain_down_pages_"+stem)
    data = edit(data,"if (detached && (owner!=5 || !mr_wave.active",
                "if (detached && ((owner!=5 && owner!=7) || !mr_wave.active")
    data = edit(data,"if (owner!=5 || head!=3 || hit || source!=V8C_CART",
                "if ((owner!=5 && owner!=7) || head!=3 || hit || source!=V8C_CART")
    data = edit(data,"jvp_key(jv.layer,jv.expert,a->request)",
                "jvp_key(jv.layer,jv.expert,a->request+(jv.kind==JV_DOWN ? 16u : 0u))")
    data = edit(data,"static struct { unsigned a,b,before,after; } jvp_counts[5];",
                "static struct jdp_count { unsigned a,b,before,after,q4,q6; } jvp_counts[5],jdp_counts[5];")
    data = edit(data,"            v8c_pages_submit(&controller,key,lba,sectors,a->cart);",
                """            if ((jv.kind==JV_GATE && owner!=5) || (jv.kind==JV_DOWN && owner!=7))
                return JG_BAD;
            struct jdp_count *bin=(jv.kind==JV_GATE ? jvp_counts : jdp_counts)+rh.phase;
            v8c_pages_submit(&controller,key,lba,sectors,a->cart);""")
    data = data.replace("++jvp_counts[rh.phase].","++bin->")
    data = edit(data,"const void *jv_down(unsigned layer,", """
static const volatile unsigned jdp_early=JDP_MODE;
#define JDP_PLAN(role) {{jg_down_##role##_control, JV_LEN(jg_down_##role##_control)}, \\
                        {jg_down_##role##_early, JV_LEN(jg_down_##role##_early)}}
static const struct { const struct jg_action *rows; size_t n; }
    jdp_plan[2][2]={JDP_PLAN(q4),JDP_PLAN(half)};
const void *jv_down(unsigned layer,""".replace("JDP_MODE",str(int(arm=="early"))))
    begin = data.index("        if (down_sectors(layer)==37)")
    end = data.index("        jv.layer=layer;",begin)
    data = data[:begin]+"""        unsigned sectors=down_sectors(layer), half=sectors==53, early=jdp_early;
        if (row || cols!=512 || early>1 || (!half && sectors!=37) ||
            down_valid(layer)!=(half ? 26880u : 18944u) || mr_map[layer].down!=sectors)
            v8c_retain(&controller,232);
        jv_begin(JV_DOWN,jdp_plan[half][early].rows,jdp_plan[half][early].n,DOWN_COUNT,1);
        jv.cart[1]=(struct jg_cart){0};
        jv.cursor.carts=2;
        jg_enable_detached_sd(&jv.cursor);
        if (half) ++jdp_counts[rh.phase].q6;
        else ++jdp_counts[rh.phase].q4;
""" + data[end:]
    if "#define T64_JOINT_DESCRIPTION_V8 1" in data:
        data = edit(data, "mr_map[layer].down!=sectors",
                    "mrd_role_map[layer][MRD_DOWN].padded!=sectors*MRD_SECTOR_BYTES || "
                    "mrd_role_map[layer][MRD_DOWN].valid!=down_valid(layer)")
    data = edit(data,"if (jv.kind!=JV_DOWN || jv.expert!=expert)",
                "if (jv.kind!=JV_DOWN || jv.expert!=expert || jv.layer!=layer || jv.cols!=cols || jv.format!=format)")
    return edit(data,"i,jvp_counts[i].a,jvp_counts[i].b,jvp_counts[i].before,jvp_counts[i].after);",
                """i,jvp_counts[i].a,jvp_counts[i].b,jvp_counts[i].before,jvp_counts[i].after);
    for (unsigned i=1;i<end;i++)
        debugf(TAG ",DPAGE,i=%u,a=%u,b=%u,before=%u,after=%u,q4=%u,q6=%u\\n",
               i,jdp_counts[i].a,jdp_counts[i].b,jdp_counts[i].before,jdp_counts[i].after,
               jdp_counts[i].q4,jdp_counts[i].q6);""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    parser.add_argument("--down-cache",choices=CACHE)
    parser.add_argument("--strip-score",type=Path,
                        help="use the measured strip winner with whole or scale maintenance")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.down_cache and args.pages_arm!="early":
        parser.error("cache comparison requires early down")
    if args.strip_score:
        from strip_packing import build_arm
        from joint_strip_build import BIN,DIGEST
        if args.down_cache not in STRIP_CACHE or build_arm(args.strip_score)!="strip":
            parser.error("strip cache comparison requires whole/scale and a matched strip win")
        if guest.build.remote("zhash",BIN,directory="/Volumes/NVM",capture=True).split()[0]!=DIGEST:
            raise ValueError("unexpected strip image")
    if (args.output.parent!=Path(guest.head.down.ahead.BASE) or args.head_grants!=2
            or not args.placement or args.attention_arm!="early" or not args.timed_pages
            or not args.pages_arm or args.model_bounds):
        parser.error("need a fresh directory, early TBJA, timed pages and two grants")
    cfg=guest.configuration(args)
    shape=pages.load(args.pages_witness,cfg["placement"])
    acts=args.pages_actions.read_text()
    att=args.attention_actions.read_text()
    controller=args.pages_controller.read_text()

    def adapt(unit,data):
        data=attention.apply(unit,guest.variant(unit,data,**cfg),att,"early")
        if unit.name=="native.c":
            data=native(pages.apply(unit,data,acts,controller,shape,"early"),args.pages_arm,shape)
            if args.down_cache:
                data=timed_cache(data,args.down_cache)
        return strip_unit(unit,data,args.down_cache) if args.strip_score else data

    b=guest.build
    b.NAME,b.MAC="tinybrain_down_pages_"+args.pages_arm,str(args.output)
    if args.down_cache:
        b.NAME=("tinybrain_strip_cache_" if args.strip_score else "tinybrain_down_cache_")+args.down_cache
    b.build(mixed=True,adapt=adapt)
    nm=b.remote("cat",f"build/{b.NAME}.nm",directory=args.output,capture=True)
    print("down page landings", attention.verify_link(nm,args.attention_witness))
    if args.attention_witness:
        pages.verify_link(nm,shape)


if __name__=="__main__":
    main()


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
