"""Compile a kernel-only Q4S / scheduled / prepared-return comparison in memory.

Use a fresh TB_PK_Q4R_BUILD directory for host, production and build.
The default directory is the offline reference for linked and ares.
"""
import os
import sys

import run_q4_strip as qs

# The two offline builders have distinct sibling modules named run.
_core = sys.modules.pop("run")
_path = list(sys.path)
try:
    import run_tiles as sched
finally:
    sys.modules["run"] = _core
    sys.path[:] = _path

base, HERE, edit = qs.base, qs.HERE, qs.edit
base.BUILD = os.environ.get("TB_PK_Q4R_BUILD",
    "/Volumes/NVM/T64-build/tinybrain-packed-q4-ready-paired-20261229")
qs.runner.RULES += "".join(qs.runner.attention.RULES.replace("attention", a)
                           for a in ("q4d", "q4r"))


def image(ready):
    """Join the pinned, TBQT-tested scheduled Q4 body to the current Q4S driver."""
    tile = sched.tile("q4")
    tile = tile[tile.index(".globl tile_entry"):].replace("tile_entry", "affine_entry")
    driver = (HERE/"q4_strip.S").read_text()
    if ready:
        # Both banks grow by the two 16-byte trailers. Each owns the
        # whole 1184 until its dot and scale expansion have completed.
        assert driver.count("0x480") == driver.count("1151") == 2
        assert driver.count("0xc00") == 3
        driver = (driver.replace("0x480", "0x4a0").replace("1151", "1183")
                  .replace("0xc00", "0xc40"))
        driver = edit(driver, "addiu s4, s4, 64", "addiu s4, s4, 128")
        driver = edit(driver, "Skip the 32-byte CPU trailers.", "DMA the trailers too.")
        a = tile.index("    sqv $v06, 0, 0, t2")
        b = tile.index("    vsar $v09, COP2_ACC_LO", a)
        assert tile.count("    sqv $v06, 0, 0, t2") == 1 and b > a
        tile = tile[:a] + tile[b:].splitlines()[0] + "\n" + (HERE/"q4_ready.S").read_text()
    else:
        tile = edit(tile,"    break\n    nop","    jr ra\n    nop")
    return driver + "\n" + tile


def diagnostic(k):
    src = qs.diagnostic(k)
    # Retain the original audit outside timed diagnostics. Inside them
    # the same before/after stamps cover just one ordered fold.
    src = edit(src, "                qr_check(&qr.rows[i],",
               "                if (!qs_on) qr_check(&qr.rows[i],")
    fold = "qr_ordered(&qr.rows[i],in->alpha[i/8],out+8*(i%8));"
    src = edit(src,fold,"{ unsigned a=qs_on?pk_count():0; "+fold+
               " if (qs_on) qs_event('f',i,0,a,a,pk_count(),0); }")
    src = edit(src, "qs_starts!=(arm?1u:n) || qs_sequence!=(arm==2?8u:0u)",
               "qs_starts!=1 || qs_sequence!=8")
    return edit(src,"commands!=(arm?2u:2+slabs+2*n)", "commands!=2")


def checks():
    # Extend the existing host and ISViewer entry entirely in memory.
    src = qs.checks()
    pos = src.index("static unsigned qs_bad_calls(")
    end = src.index("int main(void)", pos)
    return (src[:pos]+base.source(HERE/"check_q4_ready.inc")+"\n"+src[end:])


def build(mode):
    if mode == "ares":
        return base.ares()
    if mode == "linked":
        return base.mac(base.BUILD,"python3","-B","-",data=(HERE/"audit_q4_ready.py").read_text())
    if mode not in ("host","build","rsp","production"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build","mkdir","-p",base.BUILD+"/obj")
    base.mac(base.BUILD,"test","!","-e",base.ROM)
    k=base.source(HERE/"q4_ready.c")
    if mode=="host":
        return base.make("host","#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"+
                         qs.TEST+"#define TB_PK_AUDIT\n"+k+"\n#undef reduce\n"+checks())
    if mode=="production":
        return qs.runner.make_extra("production",k)
    qs.runner.make_extra("q4d",image(False))
    qs.runner.make_extra("q4r",image(True))
    if mode=="rsp":
        return
    qs.runner.make_extra("q4_strip",qs.microcode())
    lean = qs.LEAN+"".join("#define tb_pk_"+s+" lean_"+s+"\n" for s in
                           ("project_q4_dot","project_q4_ready","q4r_guards","q4r_poison"))
    qs.runner.make_extra("lean",lean+qs.TEST+k)
    base.make("kernels",diagnostic(k))
    base.make("check","#define TB_PK_N64_CHECK\n#define TB_PK_AUDIT\n"+qs.TEST+checks())
    embeds = (HERE/"embed.S").read_text()
    for tag in ("q4d","q4r"):
        embeds+='\n#define TB_PK_'+tag.upper()+'_BIN "obj/'+tag+'.bin"\n'
    embeds+='#define TB_PK_Q4S_BIN "obj/q4_strip.bin"\n'
    base.make("embed",embeds+(HERE/"q4_strip_embed.S").read_text()+
              "\n"+(HERE/"q4_ready_embed.S").read_text())
    for target, name in (("sc64aux","sc64aux.c"),("crash_recovery","crash_recovery.c"),
                         ("status","common/t64_status.c")):
        base.make(target,qs.subprocess.check_output(
            [sys.executable,"-B","emit.py","sdk/"+name],
            cwd=HERE.parent/"sol5_submit_v1",text=True))
    qs.runner.make_extra(base.ROM,"")
    base.make("audit")


if __name__=="__main__":
    build(sys.argv[1])
