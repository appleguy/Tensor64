"""Observe issued transfers without looking ahead at an evaluation route."""
from pathlib import Path
from resident_frequency_build import edit


_COUNTERS = r"""
struct jo_counts {
    unsigned submits, early, bytes, ready, pi, joined, used, released, kept;
};
static struct jo_phase {
    struct jo_counts split[2];
    unsigned native, native_bytes, compound, compound_bytes;
} jo_total;
"""

_REPORT = r"""
    debugf(TAG ",PLAN_DONE,events=%u\n",(unsigned)life.next);
    for (unsigned p=0; p<end; ++p) {
        const struct jo_phase *lo=jo_edges+p,*hi=lo+1;
        debugf(TAG ",GRANTS,i=%u,native=%u,native_bytes=%u,compound=%u,compound_bytes=%u\n",
               p,hi->native-lo->native,hi->native_bytes-lo->native_bytes,
               hi->compound-lo->compound,hi->compound_bytes-lo->compound_bytes);
        for (unsigned k=0;k<2;k++) {
            const struct jo_counts *a=&lo->split[k],*b=&hi->split[k];
            debugf(TAG ",ISSUE,i=%u,expert=%u,sd=%u,early=%u,bytes=%u,ready=%u,pi=%u,"
                   "joined=%u,used=%u,released=%u,kept=%u\n",
                   p,k,b->submits-a->submits,b->early-a->early,b->bytes-a->bytes,
                   b->ready-a->ready,b->pi-a->pi,b->joined-a->joined,b->used-a->used,
                   b->released-a->released,b->kept-a->kept);
        }
    }
"""


def instrument_controller(source):
    """Leave line numbers in ordinary ROMs intact, including crash metadata."""
    marker = '/* Unwrap the completed prefix'
    source = edit(source, marker, """#ifdef V8C_ROLL_EXPOSURE
/* Single CPU, synchronous observations. Record the first existing LIST
 * sample, without an additional register access or a timer in the loop. */
static unsigned v8c_roll_first;
static void v8c_roll_charge(unsigned path, unsigned first, unsigned ticks,
                            unsigned seq, unsigned lba, unsigned sectors);
#endif

""" + marker)
    marker = '    uint32_t start=v8c_clock(),tail=v8c_roll.posted&63u;\n'
    source = edit(source, marker, marker + """#ifdef V8C_ROLL_EXPOSURE
    bool first=true;
#endif
""")
    marker = '        v8c_roll.head=head;\n'
    source = edit(source, marker, marker + """#ifdef V8C_ROLL_EXPOSURE
        if (first) {
            /* 0 ready, 1 HEAD credit missing, 2 credited but drain pending. */
            v8c_roll_first=head<need ? 1u : (drain && raw!=(V8R_ECHO|(tail<<16)|tail) ? 2u : 0u);
            first=false;
        }
#endif
""")
    marker = '        v8c_roll.serial_wait+=elapsed;\n'
    source = edit(source, marker, marker + """#ifdef V8C_ROLL_EXPOSURE
        v8c_roll_charge(0,v8c_roll_first,elapsed,v8c_roll.posted-1,lba,sectors);
#endif
""")
    marker = '    v8c_roll.wait+=cost;\n'
    source = edit(source, marker, marker + """#ifdef V8C_ROLL_EXPOSURE
    v8c_roll_charge(1,v8c_roll_first,cost,p->seq,lba,sectors);
#endif
""")
    marker = '    v8c_roll.serial_wait+=cost;\n    c->sd_ticks+=cost;\n'
    source = edit(source, marker, marker + """#ifdef V8C_ROLL_EXPOSURE
    v8c_roll_charge(2,v8c_roll_first,cost,v8c_roll.posted-1,t->lba,t->sectors);
#endif
""")
    return source


def sd_exposure(unit, source):
    """Observe first-sample readiness at the three existing SD wait sites."""
    if unit.name != "native.c":
        return source
    source = instrument_controller(source)
    if source.count("v8c_roll_charge(") != 4:
        raise ValueError("missing SD exposure hooks")
    source = "#define V8C_ROLL_EXPOSURE 1\nstatic void jsd_report(unsigned);\n" + source
    source = edit(source, "            jvs_report(end);",
                  "            jvs_report(end);\n            jsd_report(end);")
    return source + "\n" + Path(__file__).with_name("joint_sd_exposure.inc").read_text()


def apply(unit, source):
    if unit.name != "native.c":
        return source
    # Keep declaration above every hook. No communication while SD or PI is
    # owned. Limit snapshots to the same paired edges as the session clocks.
    anchor = "static uint64_t jvs_bytes;"
    source = edit(source, anchor, anchor + _COUNTERS)
    source = edit(source, "static void jvs_capture(unsigned i)",
                  "static struct jo_phase jo_edges[sizeof jvs_edges/sizeof *jvs_edges];\n"
                  "static void jvs_capture(unsigned i)")
    source = edit(source, "    jvs_edges[i]=(struct jvs_sample){",
                  """    jo_edges[i]=jo_total;
    jvs_edges[i]=(struct jvs_sample){""")
    source = edit(source, "    if (!jl_v6_grants()) s->bad=2;",
                  '    if (!jl_v6_grants()) s->bad=2;\n        else debugf(TAG ",PLAN_ARM,grants=1\\n");')
    source = edit(source, "        if (v8c_roll.close) jvs_report(end);",
                  "        if (v8c_roll.close) {\n            jvs_report(end);\n" + _REPORT + "        }")
    for statement, after in (
        ("v8c_roll_native(&controller,lba,sectors,ram);",
         "++jo_total.native; jo_total.native_bytes+=sectors*512u;"),
        ("v8c_roll_fill(&controller,lba,bytes/512u,source,ram);",
         "++jo_total.compound; jo_total.compound_bytes+=bytes;"),
    ):
        source = edit(source, statement, statement + "\n    " + after)
    begin = source.index("static int js_step(")
    end = source.index("static int js_run(", begin)
    code = source[begin:end]
    code = edit(code, "    switch (a->opcode) {",
                """    struct jo_counts *observed=&jo_total.split[js.kind==4];
    switch (a->opcode) {""")
    for statement, after in (
        ("v8c_roll_split_submit(c,&t);",
         "++observed->submits; observed->bytes+=t.sectors*512u;\n"
         "        if (a->request>js.wanted) ++observed->early;"),
        ("v8c_roll_split_ready(c,&t);", "++observed->ready;"),
        ("v8c_roll_split_start(c,&t);", "++observed->pi;"),
        ("v8c_roll_split_join(c,&t);", "++observed->joined;"),
        ("if (!js.consumed) return JG_PAUSE;", "++observed->used;"),
        ("v8c_roll_split_release(c,&t);", "++observed->released;"),
        ("case JG_KEEP:", "++observed->kept;"),
    ):
        code = edit(code, statement, statement + "\n        " + after)
    return source[:begin] + code + source[end:]


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
