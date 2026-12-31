"""Attention bands that stay in the prompt's memory once the prompt is done.

joint_wave_build.py --late applies this. A decode token uses one position's workspace; the
prompt's other positions (tile, and their input codes) are free from its end on. They get Q4
attention bands that the layout does not keep in RDRAM, spread over the layers but the first,
whose bands start_ahead.py reads when the bus is idle. So is the second half of every router. The first decode token's PI read puts
a band there; later tokens find it there. The memory is taken for good: a program that runs a
second prompt must not use this. What the layout leaves free of the heap goes the same way.

With --pack-dense the norms (3 KB each) move into the ends of the prompt's arrays, too short
for a band, and the packed routers move together: their store then has room for 19 bands in
one piece instead of 12 in the routers' second halves. The heap is used to its end.
"""
from mixed_direct_build import edit

DENSE = False  # --pack-dense: gather the store of norms and routers, which frees six more bands' room

BANDS = """
/* Homes for more attention bands, free since the prompt ended (late_bands.py). */
extern void *vl_memory(unsigned i,unsigned *bytes);
enum { VL_MOST=128, VL_BAND=28416, VL_CLEAR=RQ_BANDS/MRP_LAYERS };
const unsigned vl_band=VL_BAND;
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


PACKED = """
static const uint8_t *hint_norm[LAYERS];
extern const unsigned vl_band;
struct vl_heap { int total,used; };              /* libdragon's heap_stats_t */
extern void sys_get_heap_stats(struct vl_heap *stats);
extern bool jd_pack(uint8_t *(*room)[2],unsigned rooms,uint32_t whole,uint32_t kept,uint8_t **rest,unsigned *bytes);
extern const uint8_t *jd_moved(const uint8_t *view);
void *vl_memory(unsigned i,unsigned *bytes)
{
    enum { PLACES=5 };
    static uint8_t *ram[PLACES];
    static unsigned length[PLACES];
    if (!i) {
        ram[0]=(uint8_t *)(tile+2);             /* hint() uses the second */
        length[0]=sizeof tile-2*sizeof tile[0];
        ram[1]=(uint8_t *)(packed_gate_input+1);
        length[1]=sizeof packed_gate_input-sizeof packed_gate_input[0];
        ram[2]=(uint8_t *)(projection_input+1);
        length[2]=sizeof projection_input-sizeof projection_input[0];
        void *keep=malloc(8192);                /* the C library's */
        struct vl_heap heap;
        sys_get_heap_stats(&heap);
        for (length[3]=(unsigned)(heap.total-heap.used)&~63u;length[3] && !(ram[3]=malloc(length[3]));length[3]-=64u);
        free(keep);
        uint8_t *room[PLACES-1][2];
        for (unsigned r=0;r<PLACES-1;r++) {     /* what vl_open() leaves of each */
            uint8_t *at=(uint8_t *)(((uintptr_t)ram[r]+63u)&~(uintptr_t)63u),*end=ram[r]+length[r];
            if (at>end) at=end;
            room[r][0]=at+(unsigned)(end-at)/vl_band*vl_band;
            room[r][1]=end;
        }
        bool all=true;
        for (int l=0;l<LAYERS;l++) all=all && rt_packed[l] && hint_router[l] && hint_norm[l];
        if (all && jd_pack(room,PLACES-1,EXPERTS*D*4u,sizeof(struct tb_pk_router),&ram[4],&length[4]))
            for (int l=0;l<LAYERS;l++) {
                hint_router[l]=jd_moved(hint_router[l]);
                hint_norm[l]=jd_moved(hint_norm[l]);
            }
    }
    if (i>=PLACES) return NULL;
    *bytes=ram[i] ? length[i] : 0u;
    return ram[i] ? (void *)ram[i] : (void *)buffer;
}
"""

STORE = """
/* Once every record is loaded: records of `whole` bytes, of which `kept` count, move together
 * at the front of the store; the others go into the rooms while those last. The rest of the
 * store is the caller's. No record is read from the card again. */
extern void data_cache_hit_writeback(const volatile void *,unsigned long);
static uint8_t *jd_home[sizeof jd_extents/sizeof *jd_extents];
bool jd_pack(uint8_t *(*room)[2],unsigned rooms,uint32_t whole,uint32_t kept,uint8_t **rest,unsigned *bytes)
{
    enum { N=sizeof jd_extents/sizeof *jd_extents };
    if (jd_active || jd_home[0]) return false;
    for (unsigned i=0;i<N;++i)
        if (!jd_ready[i] || !jd_guard(jd_extents+i,false) || (i && jd_extents[i].start<=jd_extents[i-1].start)) return false;
    for (unsigned i=0;i<N;++i) {
        const struct jd_extent *e=jd_extents+i;
        if (e->useful==whole) continue;
        const unsigned n=(e->useful+15u)&~15u;
        for (unsigned r=0;r<rooms && !jd_home[i];++r) {
            uint8_t *at=(uint8_t *)(((uintptr_t)room[r][0]+15u)&~(uintptr_t)15u);
            if (at+n>room[r][1]) continue;
            memcpy(at,jd_store+e->start+e->offset%SECTOR,e->useful);
            data_cache_hit_writeback(at,n);
            jd_home[i]=at;
            room[r][0]=at+n;
        }
    }
    uint8_t *at=jd_store;
    for (unsigned i=0;i<N;++i) {
        const struct jd_extent *e=jd_extents+i;
        if (jd_home[i]) continue;
        const unsigned size=e->useful==whole ? kept : e->useful,n=(size+15u)&~15u;
        memmove(at,jd_store+e->start+e->offset%SECTOR,size);
        jd_home[i]=at;
        at+=n;
    }
    data_cache_hit_writeback(jd_store,(unsigned)(at-jd_store));
    *rest=at;
    *bytes=(unsigned)(jd_store+sizeof jd_store-at);
    return true;
}
const uint8_t *jd_moved(const uint8_t *view)
{
    for (unsigned i=0;i<sizeof jd_extents/sizeof *jd_extents;++i)
        if (view==jd_store+jd_extents[i].start+jd_extents[i].offset%SECTOR) return jd_home[i];
    return NULL;
}
"""


def dense(data):
    data = edit(data, "const uint8_t *jd_fetch(uint32_t offset,uint32_t bytes,uint8_t *fallback)\n{\n",
                STORE + "\nconst uint8_t *jd_fetch(uint32_t offset,uint32_t bytes,uint8_t *fallback)\n{\n")
    data = edit(data, "        uint8_t *view=jd_store+e->start+offset%SECTOR;\n",
                "        if (jd_home[i]) {\n            jd_account(0,0,bytes);\n            return jd_home[i];\n        }\n"
                "        uint8_t *view=jd_store+e->start+offset%SECTOR;\n")
    return edit(data, "        if ((jd_ready[i] || jd_active==jd_extents+i) &&", "        if (!jd_home[i] && (jd_ready[i] || jd_active==jd_extents+i) &&")


def core(data):
    if DENSE:
        memory = MEMORY[:MEMORY.index("/* What only the prompt uses")] + PACKED.lstrip("\n")
        return edit(data, "static int output_head(const float *x)\n", memory + "static int output_head(const float *x)\n")
    return edit(data, "static int output_head(const float *x)\n", MEMORY + "static int output_head(const float *x)\n")


def apply(unit, data):
    if unit.name == "native.c":
        return native(data)
    if DENSE and unit.name == "v8_staged_file.c":
        return dense(data)
    return core(data) if unit.name == "tinybrain.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
