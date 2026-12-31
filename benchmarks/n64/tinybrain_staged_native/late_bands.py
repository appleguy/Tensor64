"""Attention bands that stay in the prompt's memory once the prompt is done.

joint_wave_build.py --late applies this. A decode token uses one position's workspace; the
prompt's other positions (tile, and their input codes) are free from its end on. They get Q4
attention bands that the layout does not keep in RDRAM, spread over the layers but the first,
whose bands start_ahead.py reads when the bus is idle. So is the second half of every router. The first decode token's PI read puts
a band there; later tokens find it there. The memory is taken for good: a program that runs a
second prompt must not use this. What the layout leaves free of the heap goes the same way.
"""
from mixed_direct_build import edit

BANDS = """
/* Homes for more attention bands, free since the prompt ended (late_bands.py). */
extern void *vl_memory(unsigned i,unsigned *bytes);
enum { VL_MOST=128, VL_BAND=28416, VL_CLEAR=RQ_BANDS/MRP_LAYERS };
static struct { uint8_t *home[RQ_BANDS]; bool ready[RQ_BANDS],open; } vl;
static void vl_open(void)
{
    uint8_t *place[VL_MOST];
    unsigned places=0,bands=0,taken=0,seen=0,bytes;
    if (vl.open) return;
    vl.open=true;
    for (unsigned i=0;;i++) {
        uint8_t *ram=vl_memory(i,&bytes);
        if (!ram) break;
        data_cache_hit_writeback_invalidate(ram,bytes);
        uint8_t *at=(uint8_t *)(((uintptr_t)ram+63u)&~(uintptr_t)63u);
        for (;at+VL_BAND<=ram+bytes && places<VL_MOST;at+=VL_BAND) place[places++]=at;
    }
    for (unsigned i=VL_CLEAR;i<RQ_BANDS;i++) bands+=!jpk_by_index[i] && jvt_attn_keys[i].bytes==28672u;
    for (unsigned i=VL_CLEAR;i<RQ_BANDS && taken<places;i++) {
        if (jpk_by_index[i] || jvt_attn_keys[i].bytes!=28672u) continue;
        if (seen++*places/bands>=taken) vl.home[i]=place[taken++];
    }
    debugf("TBDS,LATE,places=%u,bands=%u\\n",places,taken);
}
static bool vl_landing(const void *ram,unsigned bytes)
{
    if (bytes>28672u) return false;
    for (unsigned i=0;i<RQ_BANDS;i++) if (vl.home[i]==ram && ram) return true;
    return false;
}
"""

MEMORY = """
extern void *malloc(size_t);
extern void free(void *);
static const uint8_t *hint_router[LAYERS];       /* router_hint.py */
static bool rt_packed[LAYERS];                  /* queue_rsp.py */
/* What only the prompt uses: late_bands.py. */
void *vl_memory(unsigned i,unsigned *bytes)
{
    switch (i) {
    case 0: *bytes=sizeof tile-2*sizeof tile[0]; return tile+2;     /* hint() uses the second */
    case 1: *bytes=sizeof packed_gate_input-sizeof packed_gate_input[0]; return packed_gate_input+1;
    case 2: *bytes=sizeof projection_input-sizeof projection_input[0]; return projection_input+1;
    case 3+LAYERS: break;
    default:
        if (i>3+LAYERS) return NULL;
        /* A router's packed form took the first half of its place (queue_rsp.py). */
        const struct tb_pk_router *router=(const void *)hint_router[i-3];
        const bool half=router && rt_packed[i-3];
        *bytes=half ? EXPERTS*D*4u-sizeof *router : 0u;
        return half ? (void *)(router+1) : (void *)buffer;
    }
    /* The rest of the heap, less some for the C library. */
    static void *rest;
    static unsigned size;
    if (!rest) {
        void *keep=malloc(8192);
        for (size=100u*28416u+64u;size>28416u && !(rest=malloc(size));size-=28416u);
        free(keep);
    }
    *bytes=size;
    return rest;
}
"""


def native(data):
    data = edit(data, "/* May the CPU take `bytes` at `ram` for a packet? */\n", BANDS + "\n/* May the CPU take `bytes` at `ram` for a packet? */\n")
    data = edit(data, "static bool vs_landing(const void *ram,unsigned bytes)\n{\n",
                "static bool vs_landing(const void *ram,unsigned bytes)\n{\n    if (vl_landing(ram,bytes)) return true;\n")
    data = edit(data, "        uint8_t *home=vs.dense<RQ_BANDS ? NULL : vs_head_home(vs.dense-RQ_BANDS);\n        if (home && vs_head_ready) continue;\n",
                "        const bool late=vs.dense<RQ_BANDS;\n"
                "        uint8_t *home=late ? vl.home[vs.dense] : vs_head_home(vs.dense-RQ_BANDS);\n"
                "        if (home && (late ? vl.ready[vs.dense] : vs_head_ready)) continue;\n")
    data = edit(data, "!vq_pi(home,p->source,p->bytes,0,0)", "!vq_pi(home,p->source,late ? VL_BAND : p->bytes,0,0)")
    data = edit(data, "    if (vq.released&1u) ++counts->slot1; else ++counts->slot0;\n    return vs_dense(p,NULL);\n",
                "    if (vq.released&1u) ++counts->slot1; else ++counts->slot0;\n"
                "    if (vl.ready[rq.visited-1u]) VQ_EVENT(VR_RESIDENT);\n"
                "    return vs_dense(p,vl.ready[rq.visited-1u] ? vl.home[rq.visited-1u] : NULL);\n")
    data = edit(data, "    ++jva_counts[rh.phase].traffic.release;\n    vs_give(jvt_attn_keys[rq.visited-1u].bytes);\n",
                "    ++jva_counts[rh.phase].traffic.release;\n"
                "    if (vl.ready[rq.visited-1u]) {\n        VQ_EVENT_GIVE();\n        VQ_EVENT(VR_CODE);\n        return;\n    }\n"
                "    vl.ready[rq.visited-1u]=vl.home[rq.visited-1u]!=NULL;\n"
                "    vs_give(jvt_attn_keys[rq.visited-1u].bytes);\n")
    begin = "    if (!rq.visited && !vs.token) vs_token();\n" if "static void vs_token(void)" in data else "    if (!rq.visited) {\n        vs_start();\n"
    if "static void vs_token(void)" in data:
        return edit(data, "static void vs_token(void)\n{\n", "static void vs_token(void)\n{\n    vl_open();\n")
    return edit(data, begin, "    if (!rq.visited) vl_open();\n" + begin)


def core(data):
    return edit(data, "static int output_head(const float *x)\n", MEMORY + "static int output_head(const float *x)\n")


def apply(unit, data):
    if unit.name == "native.c":
        return native(data)
    return core(data) if unit.name == "tinybrain.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
