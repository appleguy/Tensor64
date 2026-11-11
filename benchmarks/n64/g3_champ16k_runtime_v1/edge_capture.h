/* Included after x5v6_trace.h. A diagnostic only; timestamps are CPU
 * observations, not hardware execution or physical bus edges. */
#include "g3_edge_ring.h"
static g3_edge g3_edge_main[640], g3_edge_irq[256];
static g3_edge_ring g3_edges;
static uint32_t g3_edge_counts[2][128];
static volatile bool g3_edge_active, g3_edge_capture;
static unsigned g3_edge_timer_on, g3_edge_enabled;
static uint32_t g3_edge_last_noissue=UINT32_MAX;
#ifdef G3_EDGE_GROUP_COUNT
/* First traced token. IDs 0..6 are WQ..WD, 7..9 routed EG/EU/ED,
 * 10/11 rank factors, 12 Engram, 13 other; layer 255 is global.
 * Path 0 is completed-tile, 1 is synchronous rsp_gemv, and 2/3 are
 * the first/second of two queued expert commands. */
typedef struct { uint8_t matrix, layer, path, reserved; uint16_t rows, cols; uint32_t commands, groups; } g3_group_shape;
static g3_group_shape g3_group_shapes[128];
static unsigned g3_group_shape_count, g3_group_lost;
static unsigned g3_edge_group_shape(uint32_t matrix, uint32_t layer, uint32_t path,
                                    uint32_t rows, uint32_t cols) {
    if (!g3_edge_capture) return UINT32_MAX;
    if (matrix>UINT8_MAX || path>UINT8_MAX || rows>UINT16_MAX || cols>UINT16_MAX ||
        (layer!=UINT32_MAX && layer>=UINT8_MAX)) { ++g3_group_lost; return UINT32_MAX; }
    if (layer==UINT32_MAX) layer=UINT8_MAX;
    unsigned i=0;
    while (i<g3_group_shape_count && (g3_group_shapes[i].matrix!=matrix || g3_group_shapes[i].layer!=layer ||
           g3_group_shapes[i].path!=path || g3_group_shapes[i].rows!=rows || g3_group_shapes[i].cols!=cols)) ++i;
    if (i==g3_group_shape_count) {
        if (i==128) { ++g3_group_lost; return UINT32_MAX; }
        g3_group_shapes[i].matrix=matrix; g3_group_shapes[i].layer=layer; g3_group_shapes[i].path=path;
        g3_group_shapes[i].rows=rows; g3_group_shapes[i].cols=cols; ++g3_group_shape_count;
    }
    return i;
}
static void g3_edge_group_record(unsigned i, uint32_t groups) {
    if (i==UINT32_MAX) return;
    g3_group_shape *s=&g3_group_shapes[i];
    if (s->commands==UINT32_MAX || groups>UINT32_MAX-s->groups) { ++g3_group_lost; return; }
    ++s->commands; s->groups+=groups;
}
#endif
static void g3_edge_event(unsigned event, unsigned id, unsigned detail) {
    if (!g3_edge_active || event>=128) return;
    unsigned irq=x5t_in_isr != 0;
    if (g3_edge_counts[irq][event]!=UINT32_MAX) ++g3_edge_counts[irq][event];
    if (!g3_edge_capture || event==EV_CACHE_BEG || event==EV_CACHE_END) return;
#ifdef G3_EDGE_GROUP_COUNT
    /* Preserve the requested PI and GEMV observations within the fixed ring. */
    if (event!=EV_PI_ISSUE && event!=EV_PI_COMPLETE &&
        event!=EV_RSP_SUBMIT && event!=EV_RSP_WAIT_BEG && event!=EV_RSP_WAIT_END &&
        (event<64+W7_EDGE_SHARED_ISSUE || event>64+W7_EDGE_EXPERT_COMPLETE) &&
        event!=120 && event!=121) return;
#endif
    if (event==64+W7_EDGE_NO_ISSUE) {
        uint32_t key=(id<<8)|detail;
        if (key==g3_edge_last_noissue) return;
        g3_edge_last_noissue=key;
    } else if (event==64+W7_EDGE_SHARED_ISSUE || event==64+W7_EDGE_EXPERT_ISSUE) {
        g3_edge_last_noissue=UINT32_MAX;
    }
    g3_edge_append(irq ? &g3_edges.irq : &g3_edges.main,
                   TICKS_READ(),(uint8_t)event,(uint16_t)id,(uint8_t)detail);
}
#ifdef G3_EDGE_GROUP_COUNT
/* These are CPU enqueue and post-sync observations, not RSP execution edges.
 * Expert completion is observed once for the pair, so both end records are
 * upper bounds and do not establish each command's individual completion. */
static uint32_t g3_edge_command_next;
static uint32_t g3_edge_command_submit(unsigned shape) {
    if (shape==UINT32_MAX) return UINT32_MAX;
    if (g3_edge_command_next >= UINT16_MAX) { ++g3_group_lost; return UINT32_MAX; }
    uint16_t id=(uint16_t)g3_edge_command_next++;
    g3_edge_event(120,id,shape);
    return ((uint32_t)id<<8)|shape;
}
static void g3_edge_command_complete(uint32_t handle) {
    if (handle!=UINT32_MAX) g3_edge_event(121,handle>>8,handle&255u);
}
#endif
static void g3_edge_timer(int overflow) { (void)overflow; }
static bool g3_edge_startup(void) {
    static uint32_t config[4] __attribute__((aligned(16)));
    dma_read_async(config,0x08000000u,sizeof(config)); dma_wait();
    if (config[0]!=0x47334544u || config[1]>3 || config[2]!=(config[1]^0xffffffffu)) {
        debugf("T64EDGE,CONFIG_FAIL,magic=%08x,mode=%08x,check=%08x\n",(unsigned)config[0],(unsigned)config[1],(unsigned)config[2]);
        return false;
    }
    g3_edge_timer_on=config[1]&1u;
    g3_edge_enabled=(config[1]&2u)==0;
    g3_edge_init(&g3_edges,g3_edge_main,640,g3_edge_irq,256);
    timer_init();
    return !g3_edge_timer_on || new_timer(TIMER_TICKS(2000),TF_CONTINUOUS,g3_edge_timer)!=NULL;
}
static void g3_edge_dump(void) {
#ifdef G3_EDGE_GROUP_COUNT
    debugf("T64EDGE,GROUP_META,shapes=%u,lost=%u,coverage=tile_sync_expert_pair,event_filter=pi_rsp\n",g3_group_shape_count,g3_group_lost);
    for (unsigned j=0;j<g3_group_shape_count;j++) {
        const g3_group_shape *s=&g3_group_shapes[j];
        debugf("T64EDGE,GROUP_MATRIX,shape=%u,matrix=%u,layer=%u,path=%u,rows=%u,cols=%u,commands=%u,groups=%u\n",j,(unsigned)s->matrix,(unsigned)s->layer,(unsigned)s->path,(unsigned)s->rows,(unsigned)s->cols,(unsigned)s->commands,(unsigned)s->groups);
    }
#endif
    debugf("T64EDGE,CONFIG,capture=%u,timer=%u\n",g3_edge_enabled,g3_edge_timer_on);
    debugf("T64EDGE,META,timer=%u,main=%u,irq=%u,lost_main=%u,lost_irq=%u\n",
           g3_edge_timer_on,(unsigned)g3_edges.main.used,(unsigned)g3_edges.irq.used,(unsigned)g3_edges.main.lost,(unsigned)g3_edges.irq.lost);
    for (unsigned s=0;s<2;s++) for (unsigned e=0;e<128;e++)
        if (g3_edge_counts[s][e]) debugf("T64EDGE,COUNT,src=%u,event=%u,count=%u\n",s,e,(unsigned)g3_edge_counts[s][e]);
    uint32_t m=0,i=0; g3_edge e; bool irq;
    while (g3_edge_next(&g3_edges,&m,&i,&e,&irq))
        debugf("T64EDGE,EVENT,tick=%u,event=%u,id=%u,detail=%u,irq=%u\n",(unsigned)e.count,(unsigned)e.event,(unsigned)e.id,(unsigned)e.detail,(unsigned)irq);
}
