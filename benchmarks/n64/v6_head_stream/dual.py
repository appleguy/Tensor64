"""Emit a dual-bank Q6 experiment from the pinned scale-only V6H fixture."""
import sys

import bounded
import scales
from emit import HERE, blob, once

BASE = "febf5df8cbde8ea77ade7a94bcf0ae9eabcf6e8a"


def guest():
    src = scales.guest()
    src = once(src,'t64_status_init("v6_head_scales","v6hsc27")',
               't64_status_init("v6_head_dual","v6hdu27")')
    src = once(src,"static sample receipts[20];","static sample receipts[16];")
    src = once(src,"return arm == 'a' ? 128 : arm == 'b' ? 104 : 72;",
               "return arm == 'a' ? 128 : arm == 't' ? 72 : 104;")
    src = once(src,"    if (arm == 'b')\n        return SOURCE_B",
               "    if (arm == 'b' || arm == 'c')\n        return SOURCE_B")
    src = once(src,"    bool scales;","    bool scales, dual;\n    unsigned seed, sp_wait, sp_running, dmem_bad;")
    idx = src.index("static __attribute__((noinline)) spans consume(")
    src = src[:idx]+'\n#line 1 "dual_rsp.inc"\n'+(HERE/"dual_rsp.inc").read_text()+'\n'+src[idx:]
    src = once(src,"        SP_DMEM[CONFIG/4] = 0;\n",
               "        if (!i)\n            sp_band.seed = count()-start;\n"
               "        SP_DMEM[CONFIG/4] = 0;\n")
    src = once(src,"        spans work = consume(n,cached(target(arm,b)),",
               "        sp_band = (sp_timing){0};\n"
               "        spans (*runner)(unsigned,const tile6 *,slot *,float *) = s->dual ? consume_dual : consume;\n"
               "        spans work = runner(n,cached(target(arm,b)),")
    src = once(src,"        t->work = work.wall;",
               "        t->work = work.wall;\n        s->seed += sp_band.seed;\n"
               "        s->sp_wait += sp_band.wait;\n        s->sp_running += sp_band.running;")
    src = once(src,"    check_guards(s);","    check_guards(s);\n    s->dmem_bad = inspect_dmem();")
    src = once(src,"s->guard_bad || s->len_bad)","s->guard_bad || s->len_bad || s->dmem_bad)")
    src = once(src,"    load_setup(p);\n",
               """    unsigned init = count();
    load_setup(p);
    init_setup = count()-init;
    init = count();
    guard_dmem();
    init_guard = count()-init;
""")
    src = once(src,'        s->arm = "abbabaabtt"[i/2];\n'
               '        s->scales = scale_mode = ((i ^ (i/2)) & 1u) != 0;',
               '        s->arm = i < 8 ? \'b\' : i < 12 ? \'t\' : \'c\';\n'
               '        s->dual = "0110100101100110"[i] == \'1\';\n        s->scales = scale_mode = true;')
    src = once(src,"V6H,HEAD,schema=3","V6H,HEAD,schema=4")
    src = once(src,'    debugf("V6H,CLAIM,','    debugf("V6H,INIT,setup=%u,guard=%u\\n",init_setup,init_guard);\n'
               '    debugf("V6H,CLAIM,')
    src = once(src,'policy=%s\\n",','policy=%s,sp=%s\\n",')
    src = once(src,'s->scales ? "scales" : "whole");',
               's->scales ? "scales" : "whole",s->dual ? "dual" : "single");')
    src = once(src,"    for (unsigned b = 0; b < nb; ++b) {\n        if (b > 1",
               r'''    debugf("V6H,SP,id=%u,seed=%u,wait=%u,drain=%u,wait_valid=%u,running=%u\n",
           id,s->seed,s->sp_wait,s->drain,s->dual,s->sp_running);
    debugf("V6H,GUARD,id=%u,bad=%u\n",id,s->dmem_bad);
    for (unsigned b = 0; b < nb; ++b) {
        if (b > 1''')
    return src


if __name__ == "__main__":
    bounded.check_inputs()
    for pin,names in ((scales.BASE,("bounded.py","window.inc")),(BASE,("scales.py","scale_cache.inc"))):
        for name in names:
            if (HERE/name).read_text() != blob(pin,"v6_head_stream/"+name):
                raise ValueError(f"{name} differs from its V6H pin")
    part = sys.argv[1]
    if part == "guest":
        sys.stdout.write(guest())
    elif part == "build":
        sys.stdout.write(bounded.build().replace("v6-head-bounded","v6-head-dual")
                         .replace("v6_head_bounded","v6_head_dual").replace("bounded.py","dual.py"))
    elif part == "rules":
        sys.stdout.write(bounded.emit(part).replace("v6_head_stream","v6_head_dual"))
    else:
        sys.stdout.write(bounded.emit(part))
