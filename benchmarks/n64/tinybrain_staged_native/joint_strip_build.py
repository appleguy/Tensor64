"""Matched b18 Q4 projection comparison with indexed packed landings."""
import argparse
from pathlib import Path
import subprocess

from down_pages_build import attention, guest, pages, edit, native as down_native
from joint_cache_build import cache_hooks

ARMS = {"stock":("TB4C",0), "strip":("TB4S",1)}
REF = "280f943a8c48273b991f6ff358e4d68ca357095f"
BIN = "/Volumes/NVM/T64-build/tinybrain-packed-q4-strip-20261229/obj/q4_strip.bin"
DIGEST = "929282fec91d0be9bde4177e20d97d8c99c9eafdd797a388fc16afbc24151860"


def donor(name):
    return subprocess.check_output(["git","show",REF+":benchmarks/n64/tinybrain_packed_kernels/"+name],
                                   cwd=guest.build.N64,text=True)


def kernel(data):
    header=edit(donor("q4_strip.h"),'#include "packed_kernels.h"','')
    code=edit(donor("q4_strip.c"),'#include "packed_kernels.c"',data)
    code=edit(code,'#include "q4_strip.h"',header)
    start=code.index("static void reduce(")
    end=code.index("\n}",start)+2
    signature=code[start:code.index("\n{",start)]
    return (code[:start]+code[start:end].replace("void reduce(","void qs_inner(")+"""
unsigned qs_sample,qs_fold,qs_tiles;
static uint32_t pk_count(void);
"""+signature+"""
{
    if (!qs_sample) {
        qs_inner(input,slab,meta,raw,out);
        return;
    }
    unsigned tick=pk_count();
    qs_inner(input,slab,meta,raw,out);
    qs_fold+=pk_count()-tick;
    ++qs_tiles;
}
"""+code[end:])


def core(data):
    matrix="            if (!tb_pk_project(&packed_sp,&projection_input[i],packet,bytes,64,jobs[i].out+row))"
    gate="    return tb_pk_project(&packed_sp, &packed_gate_input[t], payload, op->valid_bytes, 64, out + op->row_start);"
    data=edit(data,matrix,"            qs_role=down ? 5u : role==V8_ATTN_O ? 2u : role-V8_ATTN_Q;\n"+matrix)
    return "extern unsigned qs_role;\n"+edit(data,gate,"    qs_role=op->role==V8A_GATE ? 3u : 4u;\n"+gate)


def native(data,arm):
    tag,mode=ARMS[arm]
    data=cache_hooks(data,2).replace("TBDE",tag).replace("tbde29",tag.lower()+"29")
    data=edit(data,"tinybrain_down_pages_early","tinybrain_strip_"+arm)
    data=edit(data,"return __real_tb_pk_project(sp,input,data,bytes,rows,out);",
              "return qs_call(sp,input,data,bytes,rows,out);")
    data=edit(data,"!__real_tb_pk_project(sp,input,data,bytes,rows,out))",
              "!qs_call(sp,input,data,bytes,rows,out))")
    hook=Path(__file__).with_name("joint_strip.inc").read_text().replace("QS_MODE",str(mode))
    data=edit(data,"bool __wrap_tb_pk_project(","#include <string.h>\n"+hook+"\nbool __wrap_tb_pk_project(")
    data=edit(data,"    if (v8_image_c_finish(&controller) && !bad) bad=6;",
              "    if (!bad && !qs_check()) bad=11;\n    if (v8_image_c_finish(&controller) && !bad) bad=6;")
    return edit(data,'    debugf(TAG ",IDS,','    if ((!bad || qs_diff) && controller.quiesced) qs_report(end);\n    debugf(TAG ",IDS,')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    selection=parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--strip",choices=ARMS)
    selection.add_argument("--strip-score",type=Path,
                           help="choose one linked Q4 family from a matched TB4C/TB4S score")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if (args.output.parent!=Path(guest.head.down.ahead.BASE) or args.head_grants!=2
            or not args.placement or args.attention_arm!="early" or not args.timed_pages
            or args.pages_arm!="early" or args.model_bounds):
        parser.error("need a fresh directory, early attention and early timed gate and down pages")
    if args.strip_score is not None:
        from strip_packing import build_arm
        args.strip=build_arm(args.strip_score)
    cfg=guest.configuration(args)
    shape=pages.load(args.pages_witness,cfg["placement"])
    acts=args.pages_actions.read_text()
    att=args.attention_actions.read_text()
    controller=args.pages_controller.read_text()

    def adapt(unit,data):
        data=attention.apply(unit,guest.variant(unit,data,**cfg),att,"early")
        if unit.name=="embed.S":
            return data+'\n#define TB_PK_Q4S_BIN "'+BIN+'"\n'+donor("q4_strip_embed.S")
        if unit.name=="packed_kernels.c":
            return kernel(data)
        if unit.name=="tinybrain.c":
            return core(data)
        if unit.name=="native.c":
            data=pages.apply(unit,data,acts,controller,shape,"early")
            return native(down_native(data,"early",shape),args.strip)
        return data

    b=guest.build
    if b.remote("zhash",BIN,directory="/Volumes/NVM",capture=True).split()[0]!=DIGEST:
        raise ValueError("unexpected strip image")
    b.NAME,b.MAC="tinybrain_strip_"+args.strip,str(args.output)
    b.build(mixed=True,adapt=adapt)
    nm=b.remote("cat",f"build/{b.NAME}.nm",directory=args.output,capture=True)
    print("strip landings",attention.verify_link(nm,args.attention_witness))
    if args.attention_witness:
        pages.verify_link(nm,shape)


if __name__=="__main__":
    main()


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
