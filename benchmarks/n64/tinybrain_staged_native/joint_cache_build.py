"""Matched TBJA direct landing cache preparations with identical reader clocks."""
import argparse
from pathlib import Path

import joint_attention_v8 as attention
import joint_guest_build as guest
from joint_clock import ordinary_clock
from resident_frequency_build import edit

ARMS = {"range":("TBCK",1), "index":("TBCX",2)}
DECL = """
static unsigned dc_prepare(void *,unsigned);
static void dc_account(unsigned,unsigned,unsigned);
"""
IMPL = """
static const volatile unsigned dc_mode=DC_MODE;
static struct dc_bin {
    unsigned calls, bytes, indexed;
    uint64_t ticks;
} dc_bins[5][3];

/* Direct destinations are 16-byte aligned, private whole cache lines. Both
 * arms check SP quiescence before touching any additional cache index. */
static unsigned __attribute__((noinline)) dc_prepare(void *ram,unsigned bytes)
{
    unsigned slot=ram==hp_second ? 1 : ram==tbmd_packet() ? 0 : 2;
    unsigned mode=dc_mode;
    if (slot<2 && (!MR_SP_JOINED || ((uintptr_t)ram&15) || (bytes&15) ||
                   bytes>65536u || (mode!=1 && mode!=2)))
        v8c_retain(&controller,233);
    if (slot<2 && bytes>8192u && mode==2) {
        data_cache_writeback_invalidate_all();
        return slot+4;
    }
    data_cache_hit_writeback_invalidate(ram,bytes);
    return slot;
}

/* No status access or accounting while a split PI is outstanding. */
static void dc_account(unsigned code,unsigned bytes,unsigned ticks)
{
    struct dc_bin *b=&dc_bins[rh.phase][code&3u];
    ++b->calls;
    b->bytes+=bytes;
    b->indexed+=code>>2;
    b->ticks+=ticks;
}

static void dc_report(unsigned end)
{
    for (unsigned i=0;i<end;i++) for (unsigned s=0;s<3;s++) {
        const struct dc_bin *b=&dc_bins[i][s];
        debugf(TAG ",DCACHE,i=%u,slot=%u,calls=%u,bytes=%u,indexed=%u,ticks=%llu\\n",
               i,s,b->calls,b->bytes,b->indexed,(unsigned long long)b->ticks);
    }
}
"""


def native(data, arm):
    tag, mode = ARMS[arm]
    data = ordinary_clock(data).replace("TBJA",tag).replace("tbja29",tag.lower()+"29")
    data = edit(data,"tinybrain_joint_attention_active","tinybrain_cache_"+arm)
    return cache_hooks(data, mode)


def cache_hooks(data, mode):
    """Apply the same cache brackets and bins to an already named guest."""
    data = edit(data,"static inline int v8c_hp_start(",DECL + """
static unsigned dc_split_code,dc_split_ticks;
static inline int v8c_hp_start(""")
    data = edit(data,"    data_cache_hit_writeback_invalidate(ram,sectors*512u);",
                "    unsigned code=dc_prepare(ram,sectors*512u);")
    data = edit(data,"    c->cache_ticks+=clean-t;",
                "    dc_split_code=code; dc_split_ticks=clean-t;\n    c->cache_ticks+=clean-t;")
    data = edit(data,"    v8c_hp.owner=0;",
                "    dc_account(dc_split_code,sectors*512u,dc_split_ticks);\n    v8c_hp.owner=0;")
    data = edit(data,"    data_cache_hit_writeback_invalidate(ram,bytes);",
                "    unsigned code=dc_prepare(ram,bytes);")
    data = edit(data,"    if (head>=3) mr_join(head,hit,bytes);",
                "    dc_account(code,bytes,clean-ready);\n    if (head>=3) mr_join(head,hit,bytes);")
    data = edit(data,"static void report_ops(",IMPL.replace("DC_MODE",str(mode))+"\nstatic void report_ops(")
    return edit(data,"        jva_report(end-1);","        jva_report(end-1);\n        dc_report(end);")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    parser.add_argument("--cache",choices=ARMS,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if (args.output.parent != Path(guest.head.down.ahead.BASE) or args.attention_arm!="early"
            or args.head_grants!=2 or not args.placement or not args.attention_actions
            or any((args.homes,args.carry_policy,args.fill_mode,args.b10_arm,args.pages_arm))):
        parser.error("use a fresh SDK directory and the two-grant TBJA early attention plan")
    cfg = guest.configuration(args)
    actions = args.attention_actions.read_text()

    def adapt(unit,data):
        data = attention.apply(unit,guest.variant(unit,data,**cfg),actions,"early")
        return native(data,args.cache) if unit.name=="native.c" else data

    b = guest.build
    b.NAME,b.MAC = "tinybrain_cache_"+args.cache,str(args.output)
    b.build(mixed=True,adapt=adapt)
    nm = b.remote("cat",f"build/{b.NAME}.nm",directory=args.output,capture=True)
    print("cache landings",attention.verify_link(nm,args.attention_witness))


if __name__=="__main__":
    main()


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
