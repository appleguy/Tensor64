"""Expose the ordinary CPU router's actual decisions without a selection plan."""
from pathlib import Path

from resident_frequency_build import edit

HERE = Path(__file__).parent


def apply(unit, data, *, workload):
    if unit.name not in ("tinybrain.c", "native.c"):
        return data
    n = workload.position
    types = edit((HERE/"joint_router_types.inc").read_text(), "ids[23]", f"ids[{n}]")
    if unit.name == "native.c":
        report = edit((HERE/"joint_router_report.inc").read_text(), "ids[23*6+1]", f"ids[{n}*6+1]")
        report = edit(report, "extern struct jrt_row", "static struct jrt_row")
        report = edit(report, "extern const volatile unsigned jrt_mode;", "enum {jrt_mode=0};")
        # No router overlay, additional landing, or replay of prior ranks.
        anchor = "static void jip_report(unsigned end)"
        data = edit(data, anchor, types + report + r"""
static struct { unsigned ids, score; } jo_warm[JP_STEP_CAP][12];
static unsigned jo_layers[JP_STEP_CAP];
void jo_rank(unsigned l, unsigned ids, unsigned score, unsigned ticks)
{
    if (l>=12 || !rh.phase || rh.phase>JP_PHASES) jrt_fault();
    if (rh.phase==1) {
        struct jrt_row *r=&jrt_rows[l];
        if (r->n>=(l==11 ? 1u : (unsigned)JP_PROMPT_TOKENS)) jrt_fault();
        r->ids[r->n++]=ids;
        r->cpu+=ticks;
        ++r->full;
    } else {
        unsigned step=rh.phase-2;
        if (l!=jo_layers[step]++) jrt_fault();
        jo_warm[step][l].ids=ids;
        jo_warm[step][l].score=score;
    }
}
""" + anchor)
        anchor = "        jvx_report(end-1);"
        return edit(data, anchor, anchor + r"""
        jrt_report();
        for (unsigned s=0;s<steps;++s)
            for (unsigned l=0;l<jo_layers[s];++l)
                debugf(TAG ",RVIEW,i=%u,l=%u,direct=0,ids=%u,row21=%u\n",
                       s+2,l,jo_warm[s][l].ids,jo_warm[s][l].score);""")
    route = "static void route(struct token_state *s) {"
    data = edit(data, route, """extern unsigned jrt_now(void);
extern void jo_rank(unsigned, unsigned, unsigned, unsigned);
static unsigned jo_score;
""" + route)
    anchor = "        weights[e + 1] = y1;"
    data = edit(data, anchor, anchor + "\n        if (e==20) __builtin_memcpy(&jo_score,&y1,4);")
    return edit(data, "tbmt_switch(ROUTER); route(&tile[t]); tbmt_switch(PREP);", """tbmt_switch(ROUTER);
        unsigned jo_begin=jrt_now();
        route(&tile[t]);
        unsigned jo_ticks=jrt_now()-jo_begin, jo_ids=0;
        for (int r=0;r<SELECTED;++r) jo_ids=(jo_ids<<5)|tile[t].ffn.ids[r];
        jo_rank(layer,jo_ids,jo_score,jo_ticks);
        tbmt_switch(PREP);""")


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
