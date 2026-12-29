"""Emit selected resident matrix transitions into the linked Tick guest."""
from pathlib import Path
import re
from resident_frequency_build import edit


def apply(unit, data, rows):
    rows = tuple(rows)
    if unit.name == "tinybrain.c":
        return edit(data, '    if (!tb_pk_drain(&packed_sp)) return fail("packed projection drain");',
                    '''    if (!tb_pk_drain(&packed_sp)) {
        if (attention) jva_abort();
        return fail("packed projection drain");
    }''')
    if unit.name != "native.c":
        return data
    table = []
    seen = set()
    for row in rows:
        layer, prior, successor, last, first, source, landing = row
        if (any(type(k) is not int for k in row)
                or not 0 <= layer <= 65535 or not 0 <= last < 65535
                or (prior,successor) not in ((0,1),(1,2)) or first != 0
                or landing not in (0,1) or not 0 < source < 2**32 or source % 8
                or (layer,prior) in seen):
            raise ValueError("invalid resident PI handoff")
        seen.add((layer,prior))
        table.append(f"    [{layer}][{prior}]={{{layer},{last},{prior},{successor},{first},{landing},{source:#x}u}},")
    begin, = re.findall(r"    jv_begin\(JV_ATTN,plan->rows,plan->length,requests,([^;]+)\);", data)
    code = Path(__file__).with_suffix('.inc').read_text()
    code = code.replace("/* RECORDS */", " ".join(table) if table else "    [0][0]={0},")
    data = edit(data, "static void jv_release(void *ctx)",
                "static bool jvh_retiring(void);\nstatic void jv_release(void *ctx)")
    data = edit(data, """    if (rc==JG_DONE) {
        if (v8c_ahead_pending() || v8c_hp_pending()) v8c_retain(&controller,232);""",
                """    if (rc==JG_DONE) {
        if (v8c_ahead_pending() || !jvh_retiring()) v8c_retain(&controller,232);""")
    data = edit(data, "bool jva_open(unsigned layer,unsigned role,unsigned requests)\n{",
                code+"\nbool jva_open(unsigned layer,unsigned role,unsigned requests)\n{")
    data = edit(data, "    if (rh.phase==1) return false;\n    if (rh.phase<2 || rh.phase>4 || owner!=3",
                """    if (rh.phase==1) {
        if (jvh.edge) v8c_retain(&controller,232);
        return false;
    }
    if (rh.phase<2 || rh.phase>4 || owner!=3""")
    data = edit(data, f"    jv_begin(JV_ATTN,plan->rows,plan->length,requests,{begin});",
                f"""    if (jvh.edge) jvh_adopt(plan,layer,role,{begin});
    else jv_begin(JV_ATTN,plan->rows,plan->length,requests,{begin});""")
    data = edit(data, "const void *jva_read(unsigned request) { return jv_read(NULL,request); }",
                """const void *jva_read(unsigned request)
{
    const void *p=jv_read(NULL,request);
    if (request+1==jv.cursor.requests) jvh_launch(request);
    return p;
}""")
    return edit(data, "    if (jv.kind || v8c_hp_pending() || !MR_SP_JOINED) v8c_retain(&controller,232);",
                """    if (jv.kind || !MR_SP_JOINED || !jvh_retiring()) v8c_retain(&controller,232);
    if (jvh.edge) jvh.closed=true;""")


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
