"""Standalone V/HEAD return format. Stream directly to the existing SDK."""
import os
import subprocess
import sys

import run_q4_strip as qs

base,HERE,edit=qs.base,qs.HERE,qs.edit
base.BUILD=os.environ.get("TB_FR_BUILD","/Volumes/NVM/T64-build/tinybrain-fold-return-20261229")
SHARED=os.environ.get("TB_FR_SHARED","0")=="1"
for tag in ("retv","reth","rollv"):
    qs.runner.RULES+=qs.runner.attention.RULES.replace("attention",tag)
qs.runner.RULES+="""
obj/tinybrain_packed_kernels.elf: obj/roll.o
roll:
	$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/roll.o
"""


def value():
    s=(HERE/"value_pair.S").read_text()
    s=s[s.index("#include"):s.index("    addiu t1, t1, 256")]
    s=edit(s,"0x800","0x880")
    s=edit(s,"0xa00","0xa80")
    s=edit(s,".Lgroup:", """    ori t6, zero, 0xfe0
    ori t4, zero, 0x800
    lqv $v30, 0, 0, t6
.Lgroup:
    lqv $v15, 0, 0, t4""")
    return s+"""    /* Signed arithmetic shift right eight on v13:v14. */
    addiu t1, t1, 256
    addiu t4, t4, 16
    vmudl $v31, $v14, $v30.e0
    vmadm $v31, $v13, $v30.e0
    vsar $v14, COP2_ACC_MD
    vsar $v13, COP2_ACC_LO
    vmudl $v16, $v15, $v30.e0
    vmudn $v17, $v15, $v30.e0
    addiu t3, t3, -1
    vor $v15, $v16, $v17
"""+(HERE/"fold_return.S").read_text()+"""
    bnez t3, .Lgroup
    addiu t2, t2, 64
    break
    nop
.balign 8
"""


def head():
    src=subprocess.check_output([sys.executable,"-B","emit.py","strip"],
                                cwd=HERE.parent/"v6_head_signed_stream",text=True)
    tile,driver=src.split("pipeline_entry:\n")
    start=tile.index("tile_output:\n")
    tile=tile[:start]+"""tile_output:
    addiu t4, s2, 1664
    ori t6, zero, 0xfe0
    lqv $v15, 0, 0, t4
    lqv $v30, 0, 0, t6
"""+(HERE/"fold_return.S").read_text()+"""
    jr ra
    nop
.balign 8
"""
    for a,b,n in (("0xf40","0x180",1),("0xa80","0xa90",1),("1663","1679",1),
                  ("s3, 0x20","s3, 0x40",2),("zero, 31","zero, 63",2)):
        if driver.count(a)!=n:
            raise ValueError(a)
        driver=driver.replace(a,b)
    return tile+"pipeline_entry:\n"+driver


def checks():
    s=base.source(HERE/"check.c")
    s=edit(s,"static shape current;", """static shape current;
static unsigned fr_regular;
static unsigned fr_test(unsigned,bool);""")
    # Host model_tile produces a slab before its checks, so derive the
    # native oracle tile from the packet, never from the delayed audit.
    s=edit(s,"const unsigned i = audit_tiles;", """const unsigned i = input->format==TB_PK_Q6_HALF ?
        ((uintptr_t)data-(uintptr_t)&packed)/1680 : audit_tiles;
    if (i>=tile_count(current)) { ++raw_errors; return; }""")
    s=edit(s,"            block[0] = h & 255;", """            if (band) h=(((r^g)&1)<<15)|(0x1400+(r*977+g*83)%0x1800);
            block[0] = h & 255;""")
    s=edit(s,"                uint8_t *block = native + (row * p.slabs + slab) * 210;",
           """                if (fr_regular) word=(((row^slab)&1)<<15)|(0x1000+(row*577+slab*91)%0x1000);
                uint8_t *block = native + (row * p.slabs + slab) * 210;""")
    s=edit(s,"        bad += pack_errors(native, value_band.tile);",
           """        bad += pack_errors(native, value_band.tile);
        bad += fr_test(64,b!=0);
        if (sp.failed) return bad+1;""")
    s=edit(s,"int main(void)",(HERE/"check_fold_return.inc").read_text()+"\nint main(void)")
    if SHARED:
        s=edit(s,"static unsigned fr_measure(", """
extern void fr_joint_prepare(void);
extern unsigned fr_joint_guards(unsigned,bool);
static unsigned fr_measure(""")
        s=edit(s,"        unsigned t0=fr_now();","        fr_joint_prepare();\n        unsigned t0=fr_now();")
        s=edit(s,"        unsigned t3=fr_now();","        unsigned t3=fr_now();\n        bad+=fr_joint_guards(rows,arm=='f');")
    return (s[:s.index("    unsigned errors = 0, cases")]
            +"    unsigned errors=fr_suite(),cases=6;\n"
            +s[s.index("#ifdef TB_PK_N64_CHECK\n    t64_status_update"):]).replace(
                "TBPK,END","FR,END").replace("tbpkq8","tbfr")


def shared_storage(src,owner):
    """Use the same physical lines in every lean arm between drains."""
    new=(HERE/"fold_return.c").read_text()
    types=new[new.index("struct fr_line {"):new.index("#ifdef TB_PK_AUDIT")]
    if owner:
        src=edit(src,types,"")
    strip=src[src.index("enum { STRIP_TILES"):src.index("static _Alignas(16) struct strip_slot")]
    src=edit(src,strip,"")
    types=edit(types,"static _Alignas(16) struct {","struct fr_store {")
    types=edit(types,"    union {","""    union {
        uint16_t old[128];
        struct strip_slot old_head[2][13];""")
    joint=strip+edit(types,"} fr;","};")+("""
_Alignas(16) struct fr_store fr_joint;
void fr_joint_prepare(void) {
    memset(&fr_joint,0xa5,sizeof fr_joint);
    data_cache_hit_writeback_invalidate(&fr_joint,sizeof fr_joint);
}
unsigned fr_joint_guards(unsigned rows,bool wide) {
    data_cache_hit_invalidate(&fr_joint,sizeof fr_joint);
    const uint8_t *p=(const uint8_t *)&fr_joint;
    for (unsigned i=0;i<sizeof fr_joint;++i) {
        unsigned off=i-16;
        bool live=rows==64 ? off<(wide?512u:256u) :
            off<sizeof fr_joint.head && (off/96)%13<rows/8 && off%96<(wide?64u:32u);
        if (!live && p[i]!=0xa5) return 1;
    }
    return 0;
}
""" if owner else "extern struct fr_store fr_joint;\n")
    src=edit(src,"static _Alignas(16) uint16_t raw[128];",
             joint+"#define raw fr_joint.old\n#define fr fr_joint")
    return edit(src,"static _Alignas(16) struct strip_slot strip_raw[2][STRIP_TILES];",
                "#define strip_raw fr_joint.old_head")


def build(k):
    qs.runner.make_extra("retv",value())
    qs.runner.make_extra("reth",head())
    qs.runner.make_extra("rollv",(HERE/"value_pair.S").read_text())
    # Extra control measures the already available paired LPV + CPU fold.
    r=base.source(HERE/"packed_kernels.c")
    a,b=r.index("static void fold_q8("),r.index("#ifdef TB_PK_HOST_TEST\nstatic void model_q8(")
    r=(r[:a]+(HERE/"value_fold.h").read_text()+"\n"+r[b:]).replace("fold_q8(","tb_pk_value_fold(")
    r=r.replace("tb_pk_q8_start","rollv_start").replace("tb_pk_q8_end","rollv_end")
    qs.runner.make_extra("roll",qs.LEAN.replace("lean_","roll_")+(shared_storage(r,False) if SHARED else r))
    qs.runner.make_extra("lean",qs.LEAN+"#define tb_pk_project_return lean_project_return\n"+
                         (shared_storage(k,True) if SHARED else k))
    base.make("kernels","#define TB_PK_AUDIT\n"+k)
    base.make("check","#define TB_PK_N64_CHECK\n"+checks())
    embed=(HERE/"embed.S").read_text()
    for tag in ("retv","reth","rollv"):
        embed+=f"""
.balign 16
.globl {tag}_start,{tag}_end
{tag}_start:
.incbin "obj/{tag}.bin"
{tag}_end:
"""
    base.make("embed",embed)
    for target,name in (("sc64aux","sc64aux.c"),("crash_recovery","crash_recovery.c"),
                        ("status","common/t64_status.c")):
        base.make(target,subprocess.check_output(
            [sys.executable,"-B","emit.py","sdk/"+name],cwd=HERE.parent/"sol5_submit_v1",text=True))
    qs.runner.make_extra(base.ROM,"")
    base.make("audit")


def main(mode):
    if mode in ("host","build"):
        k=base.source(HERE/"fold_return.c")
        base.mac("/Volumes/NVM/T64-build","mkdir","-p",base.BUILD+"/obj")
        base.mac(base.BUILD,"test","!","-e",base.ROM)
        if mode=="host":
            return base.make("host","#define TB_PK_HOST_TEST\n#define TB_PK_AUDIT\n"
                             "#define reduce reduce_kernel\n"+k+"\n#undef reduce\n"+checks())
        return build(k)
    if mode=="ares":
        base.mac(base.BUILD,"bash","-ec",
                 'test ! -e events.csv && test ! -e ares.log || exit 1; '
                 'T64_TRACE=events.csv T64_FROM=0 T64_TO=500000000 '
                 '../ares-imagec-20261229/imagec '+base.ROM+
                 ' 12 </dev/null >ares.log 2>&1 || { tail -12 ares.log; exit 1; }; tail -10 ares.log')
        return
    raise ValueError(mode)


if __name__=="__main__":
    main(sys.argv[1])
