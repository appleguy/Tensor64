"""Matched b18 prefill router on the existing Q6D stock-V reader."""
from pathlib import Path
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "tinybrain_packed_kernels"
LAYOUT = dict(matrix=(36912,16), activation=(1536,16), output=(96,16),
              reference=(96,16), bounds=(192,16))
DIGEST = "07e12a5381e1d3f540901826364ddcd622abacecb721c08a2dd80628d774f0e6"


def assemble(remote, folder, sdk):
    from joint_imem_v8 import assemble_payload
    assemble_payload(remote, folder, sdk, "router", (KERNEL/"router.S").read_text(), DIGEST)


SPACE = """
struct jrt_space {
    struct tb_pk_router matrix;
    _Alignas(16) int16_t act[768];
    _Alignas(16) float out[24], scores[24], bounds[2][24];
};
_Static_assert(sizeof(struct jrt_space)==38832, "router overlay");
_Static_assert(offsetof(struct jrt_space,matrix)==0 && offsetof(struct jrt_space,act)==36912 &&
               offsetof(struct jrt_space,out)==38448 && offsetof(struct jrt_space,scores)==38544 &&
               offsetof(struct jrt_space,bounds)==38640, "router plan offsets");
extern bool tb_rt_certify(float [2][24],const struct tb_pk_router *,const uint8_t *);
extern bool tb_rt_confident(const float [2][24],const float [24],const int [4],float,uint32_t);
extern enum tb_pk_rt_result jrt_scores(struct tb_pk_sp *,struct jrt_space *,
                                      const float *,uint32_t *,struct jrt_row *);
"""
UNION = """
static _Alignas(64) union {
    struct tb_pk_input inputs[TILE];
    struct jrt_space rt;
} jrt_storage __asm__("projection_input");
_Static_assert(sizeof(jrt_storage.inputs)==53760 && sizeof(jrt_storage)==53760,
               "fixed linked projection extent");
#define projection_input jrt_storage.inputs
static int jrt_o_done=-1;
"""
BEGIN = """
    struct jrt_row *jrt=NULL;
    bool attempt=false;
    if (position==0 && (unsigned)layer<12 && count==(layer==11 ? 1 : 23)) {
        jrt=&jrt_rows[layer];
        if (jrt->n) jrt_fault();
        if (jrt_mode==1 && count>1 && jrt_o_done==layer)
            attempt=jrt_pack(jrt);
    }
    jrt_o_done=-1;
"""
END = """
    if (attempt) {
        tbmt_switch(ROUTER);
        unsigned begin=jrt_now();
        if (!jrt_idle() || packed_sp.failed ||
            (packed_sp.loaded && packed_sp.loaded!=7)) jrt_fault();
        /* The last RT_OK joined the score DMA. No projection or selector
         * residency survives the router. Charge the next load to its user. */
        packed_sp.loaded=0;
        jrt->close=jrt_now()-begin;
    }
"""


def driver(source, confidence):
    # Keep the same bare SP and transfer helpers as the projection driver.
    body = (KERNEL/"router.c").read_text().split('#include "router.h"',1)[1]
    body = edit(body, 'static _Alignas(16) int16_t rt_act[768];', '#define rt_act (ws->act)')
    body = edit(body, 'static _Alignas(16) float rt_out[24];', '#define rt_out (ws->out)')
    body = edit(body, """enum tb_pk_rt_result tb_pk_router_scores(struct tb_pk_sp *sp,
    const struct tb_pk_router *matrix, const float *x, float *scores)
{""", """enum tb_pk_rt_result jrt_scores(struct tb_pk_sp *sp, struct jrt_space *ws,
    const float *x, uint32_t *peak_bits, struct jrt_row *b)
{
    const struct tb_pk_router *matrix=&ws->matrix;
    float *scores=ws->scores;""")
    body = edit(body, "    int shift = rt_step(peak);", "    *peak_bits=peak;\n    int shift = rt_step(peak);")
    body = edit(body, "        size_t n = (uintptr_t)tb_pk_rt_end", """        uint32_t start=pk_count();
        size_t n = (uintptr_t)tb_pk_rt_end""")
    body = edit(body, "        sp->loaded = CODE_ROUTER;", """        sp->loaded = CODE_ROUTER;
        b->loads++;
        b->load_ticks+=pk_count()-start;""")
    body = edit(body, "if (!n || n > 4096", "if (n!=504 || n > 4096")
    body = edit(body, "    data_cache_hit_invalidate(rt_out, sizeof rt_out);\n    if (!transfer(0,",
                "    data_cache_hit_writeback_invalidate(rt_out, sizeof rt_out);\n    if (!transfer(0,")
    return source + '\n_Static_assert(CONFIG==0xfc0, "router command");\n' + body + '\n' + confidence


def apply(unit, data, *, mode, confidence):
    types = (HERE/"joint_router_types.inc").read_text()
    if unit.name == "embed.S":
        return data + '\n#define TB_PK_RT_BIN "build/router.bin"\n' + (KERNEL/"router_embed.S").read_text()
    if unit.name == "native.c":
        anchor = "static void jip_report(unsigned end)"
        data = edit(data,anchor,types+(HERE/"joint_router_report.inc").read_text()+anchor)
        return edit(data,"        jvx_report(end-1);","        jvx_report(end-1);\n        jrt_report();")
    if unit.name not in ("tinybrain.c","packed_kernels.c"):
        return data
    header = (KERNEL/"router.h").read_text().replace('#include "packed_kernels.h"', '')
    decl = types + header + SPACE
    if unit.name == "packed_kernels.c":
        return driver(data + '\n' + decl, confidence)
    data = edit(data, 'static _Alignas(64) struct tb_pk_input projection_input[TILE];', decl+UNION)
    data = edit(data, '    ++measured.drains;', '''    ++measured.drains;
    jrt_o_done = role==V8_ATTN_O ? (int)layer : -1;''')
    mix = 'static int mix(int layer, int count) {'
    code = (HERE/"joint_router.inc").read_text().replace('JRT_MODE',str(mode)+'u')
    data = edit(data,mix,code+'\n'+mix)
    read = '    if (tb_read(l->router, buffer, EXPERTS * D * 4)) return -1;'
    data = edit(data,read,read+BEGIN)
    data = edit(data,'tbmt_switch(ROUTER); route(&tile[t]); tbmt_switch(PREP);',
                '''tbmt_switch(ROUTER);
        if (jrt) jrt_route(jrt,&tile[t],attempt);
        else route(&tile[t]);
        tbmt_switch(PREP);''')
    anchor = '    tbmt_switch(GATE);\n    if (packed_reader) {'
    return edit(data,anchor,END+anchor)




def certificate(path):
    import subprocess
    raw = path.read_bytes()
    digest = subprocess.check_output(["zhash","-"],input=raw).decode().split()[0]
    if digest != "c2755c36b684fe854c0bd91af64ea6a8d247c5d2c6b46b1fe793d47d1b161452":
        raise ValueError("unexpected RSP confidence implementation")
    return raw.decode()


def plan(args, memory, nm=None):
    import json
    from joint_precision_v8 import symbols
    from router_workspace_v6 import plan_router_workspace
    linked = symbols(nm if nm is not None else args.router_linked.read_text() if args.router_linked else "")
    plan = plan_router_workspace(json.loads(args.whole_schedule.read_text()),
        json.loads(args.split_schedule.read_text()), linked,
        grant=tuple(args.router_grant) if args.router_grant else None,
        layout=LAYOUT, prefill=[23]*11+[1], memory=memory,
        cold=json.loads(args.cold_schedule.read_text()))

    if plan["mode"]=="validate":
        base=linked["projection_input"][0]
        parts={}
        for name,(size,alignment) in LAYOUT.items():
            parts[name]=[base,base+size]
            base+=size
        if plan["parts"]!=parts or [w["layer"] for w in plan["windows"]]!=list(range(11)):
            return dict(mode="cpu",reason="router offsets or order",parts={})
    return plan

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
