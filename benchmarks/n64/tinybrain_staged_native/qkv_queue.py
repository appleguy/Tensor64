"""Keep one producer queue across adjacent cold prompt projections."""
from mixed_direct_build import edit

OPEN = """    unsigned first=rq_index(),turn=0;
    if (owner!=3 || !pa_cold(first,requests)) v8c_retain(&controller,243);
    if (pa_on) {
        /* jva_close drained the preceding RSP kernel. New matrix, same
         * producer, same PI ring and SD scratch-page reuse dependencies. */
        if (first!=pa_next || first+requests>pa_end || vs.held || ov.owed || !MR_SP_JOINED)
            v8c_retain(&controller,243);
        pa_next+=requests;
        return true;
    }
    pa_next=first+requests;
    const unsigned within=first%32u;
    if (((within==0 && requests==12) || (within==12 && requests==4)) &&
        pa_cold(first,20u-within)) requests=20u-within;
    pa_end=first+requests;
    vs_start();"""

def apply(unit,data):
    if unit.name!="native.c":
        return data
    data=edit(data,"static bool pa_open(unsigned requests)\n{",
              "static unsigned pa_next,pa_end;\nstatic bool pa_open(unsigned requests)\n{")
    data=edit(data,"""    unsigned first=rq_index(),turn=0;
    if (pa_on || owner!=3 || !pa_cold(first,requests)) v8c_retain(&controller,243);
    vs_start();""",OPEN)
    return edit(data,"static void pa_close(void)\n{\n    pa_on=false;",
                "static void pa_close(void)\n{\n    if (pa_next<pa_end) return;\n    pa_on=false;")

# t64-kernels-astra · Codex GPT-6 · 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
