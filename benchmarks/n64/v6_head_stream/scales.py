"""Emit the scale-line cache experiment while preserving both earlier pins."""
import sys

import bounded
from emit import HERE, blob, once

BASE = "8a62dfa596ce09b27935a3e21fc579364cc33495"


def guest():
    src = bounded.guest()
    src = once(src,'t64_status_init("v6_head_bounded","v6hbd27")',
               't64_status_init("v6_head_scales","v6hsc27")')
    src = once(src,"static sample receipts[10];","static sample receipts[20];")
    src = once(src,"    char arm;\n    unsigned start","    char arm;\n    bool scales;\n    unsigned cache_lines, cache_count;\n    unsigned start")
    src = once(src,"    unsigned open, join, work, act, drain, select, cmds, first, wait0, sync;",
               "    unsigned open, join, work, act, drain, select, cmds, first, wait0, sync, cache_lines, cache_count;")
    idx = src.index("static bool reserve(void)")
    src = src[:idx]+'\n#line 1 "scale_cache.inc"\n'+(HERE/"scale_cache.inc").read_text()+'\n'+src[idx:]
    src = once(src,"        data_cache_hit_invalidate(cached(dst),invalidate);",
               "        cache_before_pi(dst,invalidate,time);")
    src = once(src,"        s->cmds += t->cmds;","        s->cmds += t->cmds;\n"
               "        s->cache_lines += t->cache_lines;\n        s->cache_count += t->cache_count;")
    src = once(src,"            open_window();\n            complete_band(arm,b,&t,false);",
               "            prime_scale_aliases(target(arm,b),tile_count(p));\n"
               "            open_window();\n            complete_band(arm,b,&t,false);")
    src = once(src,"            const volatile uint8_t *read = ram(target(arm,b));",
               "            check_scale_aliases(target(arm,b),tile_count(p));\n"
               "            const volatile uint8_t *read = ram(target(arm,b));")
    src = once(src,"    make_fixture(p);\n    load_setup(p);","    claim_cache();\n    make_fixture(p);\n    load_setup(p);")
    src = once(src,'        s->arm = "abbabaabtt"[i];',
               '        s->arm = "abbabaabtt"[i/2];\n'
               '        s->scales = scale_mode = ((i ^ (i/2)) & 1u) != 0;')
    src = once(src,"    unsigned transport = check_transport();","    scale_mode = true;\n"
               "    unsigned transport = check_transport();\n"
               "    errors += alias_bad != 0 || alias_changed == 0;")
    src = once(src,"V6H,HEAD,schema=2","V6H,HEAD,schema=3")
    src = once(src,"    for (unsigned i = 0; i < completed; ++i) {\n        emit_window",
               """    debugf("V6H,CLAIM,start=%u,end=%u,count=%u,bytes=%u\\n",
           claim_start,claim_end,claim_end-claim_start,2*(CAPACITY+2*GUARD));
    for (unsigned i = 0; i < completed; ++i) {
        emit_window""")
    src = once(src,'total=%u,start=%u,end=%u\\n",','total=%u,start=%u,end=%u,policy=%s\\n",')
    src = once(src,"s->end-s->start,s->start,s->end);",
               """s->end-s->start,s->start,s->end,s->scales ? "scales" : "whole");
    debugf("V6H,CACHE,id=%u,lines=%u,cache_count=%u\\n",id,s->cache_lines,s->cache_count);""")
    src = once(src,'    debugf("V6H,END,',
               '    debugf("V6H,ALIAS,tiles=%u,changed=%u,bad=%u\\n",alias_tiles,alias_changed,alias_bad);\n'
               '    debugf("V6H,END,')
    return src


if __name__ == "__main__":
    bounded.check_inputs()
    for name in ("bounded.py","window.inc"):
        if (HERE/name).read_text() != blob(BASE,"v6_head_stream/"+name):
            raise ValueError(f"{name} differs from the bounded V6H pin")
    part = sys.argv[1]
    if part == "build":
        sys.stdout.write(bounded.build().replace("v6-head-bounded","v6-head-scales")
                         .replace("v6_head_bounded","v6_head_scales").replace("bounded.py","scales.py"))
    elif part == "guest":
        sys.stdout.write(guest())
    elif part == "rules":
        sys.stdout.write(bounded.emit(part).replace("v6_head_stream","v6_head_scales"))
    else:
        sys.stdout.write(bounded.emit(part))
