/* Included after x5v6_trace.h. A diagnostic only; timestamps are CPU
 * observations, not hardware execution or physical bus edges. */
#include "g3_edge_ring.h"
static g3_edge g3_edge_main[640], g3_edge_irq[256];
static g3_edge_ring g3_edges;
static uint32_t g3_edge_counts[2][128];
static volatile bool g3_edge_active, g3_edge_capture;
static unsigned g3_edge_timer_on, g3_edge_enabled;
static uint32_t g3_edge_last_noissue=UINT32_MAX;
#ifdef G3_EDGE_RING_PROBE
static uint32_t g3_ring_last_shared=UINT32_MAX, g3_ring_last_expert=UINT32_MAX;
static uint32_t g3_ring_last_refusal[2]={UINT32_MAX,UINT32_MAX};
#endif
#ifdef G3_EDGE_STAGE_ACC
/* Per-token CPU time by stage and how much of it ran with an RSP command outstanding.
 * Stage ids 0-15 are SOL5's; 16+ are pseudo-stages marked by the G3SA_* macros. Main thread only. */
enum { G3_SA_OTHER=31, G3_SA_N=32, G3_SA_SHAPES=128 };
enum { G3SA_KSUB=16, G3SA_KWAIT, G3SA_SOFT, G3SA_VSUB, G3SA_VWAIT, G3SA_VUNPACK,
       G3SA_ROUTE, G3SA_SELECT, G3SA_FENCE, G3SA_QUANT2, G3SA_RETIRE, G3SA_FFN, G3SA_EXPERT, G3SA_TOKEND };
static uint64_t g3_sa_shape_ticks[G3_SA_SHAPES], g3_sa_shape_busy[G3_SA_SHAPES];
static uint32_t g3_sa_ticks[128][G3_SA_N], g3_sa_busy[128][G3_SA_N];
static uint32_t g3_sa_last, g3_sa_out, g3_sa_shape, g3_sa_tok=UINT32_MAX;
static uint8_t g3_sa_stack[8]; static unsigned g3_sa_depth;
static __attribute__((noinline)) void g3_sa_step(uint32_t now) {
    if (g3_sa_tok>=128) return;
    unsigned b=g3_sa_depth ? g3_sa_stack[g3_sa_depth-1] : G3_SA_OTHER;
    uint32_t dt=now-g3_sa_last;
    g3_sa_ticks[g3_sa_tok][b]+=dt;
    if (g3_sa_out) g3_sa_busy[g3_sa_tok][b]+=dt;
    if (!g3_sa_depth) { g3_sa_shape_ticks[g3_sa_shape]+=dt; if (g3_sa_out) g3_sa_shape_busy[g3_sa_shape]+=dt; }
    g3_sa_last=now;
}
static void g3_sa_begin(unsigned t) { g3_sa_tok=t; g3_sa_last=TICKS_READ(); g3_sa_out=0; g3_sa_depth=0; g3_sa_shape=0; }
static void g3_sa_end(void) { g3_sa_step(TICKS_READ()); g3_sa_tok=UINT32_MAX; }
static void g3_sa_event(unsigned event, unsigned id, unsigned detail) {
    if (event!=EV_STAGE_BEG && event!=EV_STAGE_END && (event<120 || event>123)) return;
    g3_sa_step(TICKS_READ());
    if (event==EV_STAGE_BEG) { if (g3_sa_depth<8) g3_sa_stack[g3_sa_depth++]=(uint8_t)(id<G3_SA_OTHER ? id : G3_SA_OTHER); }
    else if (event==EV_STAGE_END) { if (g3_sa_depth) --g3_sa_depth; }
    else {
        if (event<122) g3_sa_shape=detail<G3_SA_SHAPES-1 ? 1+detail : G3_SA_SHAPES-1;
        unsigned n=event<122 ? 1u : detail;
        if (event==120 || event==122) g3_sa_out+=n; else g3_sa_out-=n<g3_sa_out ? n : g3_sa_out;
    }
}
void g3_sa_mark(unsigned id, unsigned begin) { g3_edge_event(begin ? EV_STAGE_BEG : EV_STAGE_END, id, 0); }
#define G3SA_B(id) g3_edge_event(EV_STAGE_BEG,(id),0);
#define G3SA_E(id) g3_edge_event(EV_STAGE_END,(id),0);
#define G3SA_OUT(n) g3_edge_event(122,0,(n));
#define G3SA_DONE(n) g3_edge_event(123,0,(n));
#define G3SA_KRET(x) ({ rspq_syncpoint_t sp_=(x); G3SA_OUT(1); G3SA_E(G3SA_KSUB); sp_; })
#define G3SA_BEGIN(i) g3_sa_begin(i);
#define G3SA_END() g3_sa_end();
#define G3SA_EVENT() if (!irq) g3_sa_event(event,id,detail);
#define G3SA_DUMP(t) for (unsigned st=0;st<G3_SA_N;st++) if (g3_sa_ticks[t][st]) debugf("T64EDGE,STAGEACC,index=%u,stage=%u,ticks=%u,rsp_busy_ticks=%u\n",t,st,(unsigned)g3_sa_ticks[t][st],(unsigned)g3_sa_busy[t][st]);
#define G3SA_DUMP_SHAPES() for (unsigned k=0;k<G3_SA_SHAPES;k++) if (g3_sa_shape_ticks[k]) debugf("T64EDGE,SHAPEACC,shape=%d,ticks=%u,rsp_busy_ticks=%u\n",(int)k-1,(unsigned)g3_sa_shape_ticks[k],(unsigned)g3_sa_shape_busy[k]);
#else
#define G3SA_B(id)
#define G3SA_E(id)
#define G3SA_OUT(n)
#define G3SA_DONE(n)
#define G3SA_KRET(x) (x)
#define G3SA_BEGIN(i)
#define G3SA_END()
#define G3SA_EVENT()
#define G3SA_DUMP(t)
#define G3SA_DUMP_SHAPES()
#endif
#line 14
#ifdef G3_EDGE_TOKEN_EVENTS
/* Do not drain through PI/USB while the decoder's interrupt chain is active.
 * Both producers get bounded storage for every token; overflow is reported. */
static g3_edge g3_token_main[128][480], g3_token_irq[128][80];
static g3_edge_ring g3_token_rings[128];
static uint32_t g3_token_event_start[128], g3_token_event_elapsed[128];
static void g3_token_event_begin(unsigned index) {
    g3_edge_init(&g3_edges,g3_token_main[index],480,g3_token_irq[index],80);
    g3_token_event_start[index]=TICKS_READ(); G3SA_BEGIN(index)
}
static void g3_token_event_end(unsigned index) { G3SA_END()
    g3_token_event_elapsed[index]=TICKS_READ()-g3_token_event_start[index];
    g3_token_rings[index]=g3_edges;
}
#endif
#ifdef G3_EDGE_TOKEN_SUMMARY
/* Separate main/IRQ accumulators avoid interrupted read-modify-write updates.
 * Offsets are relative to each token start and use unsigned CP0 wraparound. */
typedef struct { uint32_t first, last, count; } g3_token_edge;
#ifdef G3_EDGE_STALL_PROBE
#define G3_TOKEN_EDGE_COUNT 3
/* Separate producers; loss is reported, never silently overwritten. */
enum { G3_STALL_MAIN_CAP = 640, G3_STALL_IRQ_CAP = 128 };
static g3_edge g3_stall_main[3][G3_STALL_MAIN_CAP], g3_stall_irq[3][G3_STALL_IRQ_CAP];
static g3_edge_ring g3_stall_rings[3];
#else
#define G3_TOKEN_EDGE_COUNT 128
#endif
static g3_token_edge g3_token_edges[G3_TOKEN_EDGE_COUNT][2][9];
static uint32_t g3_token_start[128], g3_token_elapsed[128];
static volatile unsigned g3_token_index;

typedef struct {
    uint32_t isr_issued, poll_issued, isr_completed, poll_completed, isr_stale, max_in_flight;
} g3_token_w7;
static g3_token_w7 g3_token_chains[128];
static uint32_t g3_w7_last_isr_issued, g3_w7_last_poll_issued;
static uint32_t g3_w7_last_isr_completed, g3_w7_last_poll_completed, g3_w7_last_isr_stale;

static void g3_token_chain_begin(uint32_t isr_iss, uint32_t poll_iss,
                                 uint32_t isr_comp, uint32_t poll_comp, uint32_t isr_stale) {
    g3_w7_last_isr_issued = isr_iss;
    g3_w7_last_poll_issued = poll_iss;
    g3_w7_last_isr_completed = isr_comp;
    g3_w7_last_poll_completed = poll_comp;
    g3_w7_last_isr_stale = isr_stale;
}

static void g3_token_record_chain(unsigned index, uint32_t isr_iss, uint32_t poll_iss,
                                  uint32_t isr_comp, uint32_t poll_comp,
                                  uint32_t isr_stale, uint32_t max_inf) {
    if (index >= 128) return;
    g3_token_chains[index].isr_issued = isr_iss - g3_w7_last_isr_issued;
    g3_token_chains[index].poll_issued = poll_iss - g3_w7_last_poll_issued;
    g3_token_chains[index].isr_completed = isr_comp - g3_w7_last_isr_completed;
    g3_token_chains[index].poll_completed = poll_comp - g3_w7_last_poll_completed;
    g3_token_chains[index].isr_stale = isr_stale - g3_w7_last_isr_stale;
    g3_token_chains[index].max_in_flight = max_inf;
    g3_w7_last_isr_issued = isr_iss;
    g3_w7_last_poll_issued = poll_iss;
    g3_w7_last_isr_completed = isr_comp;
    g3_w7_last_poll_completed = poll_comp;
    g3_w7_last_isr_stale = isr_stale;
}

static void g3_token_begin(unsigned index) {
    g3_token_index=index;
#ifdef G3_EDGE_STALL_PROBE
    if (index<3) g3_edge_init(&g3_stall_rings[index],g3_stall_main[index],G3_STALL_MAIN_CAP,g3_stall_irq[index],G3_STALL_IRQ_CAP);
#endif
    g3_token_start[index]=TICKS_READ();
}
static void g3_token_end(unsigned index) {
    g3_token_elapsed[index]=TICKS_READ()-g3_token_start[index];
}
static void g3_token_observe(unsigned event, unsigned irq) {
    unsigned slot;
    switch (event) {
    case EV_PI_ISSUE: slot=0; break;
    case EV_PI_COMPLETE: slot=1; break;
    case EV_RSP_SUBMIT: slot=2; break;
    case EV_RSP_WAIT_BEG: slot=3; break;
    case EV_RSP_WAIT_END: slot=4; break;
    case 64+W7_EDGE_SHARED_ISSUE: slot=5; break;
    case 64+W7_EDGE_EXPERT_ISSUE: slot=6; break;
    case 64+W7_EDGE_SHARED_COMPLETE: slot=7; break;
    case 64+W7_EDGE_EXPERT_COMPLETE: slot=8; break;
    default: return;
    }
    unsigned index=g3_token_index;
    if (index>=G3_TOKEN_EDGE_COUNT) return;
    g3_token_edge *e=&g3_token_edges[index][irq][slot];
    uint32_t tick=TICKS_READ()-g3_token_start[index];
    if (!e->count) e->first=tick;
    e->last=tick;
    ++e->count;
}
#endif
#ifdef G3_EDGE_GROUP_COUNT
/* IDs 0..6 are WQ..WD, 7..9 routed EG/EU/ED,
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
#ifdef G3_EDGE_RING_PROBE
    /* Keep only bounded scheduler, pass, fence and SD observations. x5t is
     * also called for every kernel/cache operation, which otherwise fills
     * the ring before the first measured token finishes. */
    if (!(event==EV_FENCE_BEG || event==EV_FENCE_END ||
          event==EV_PASS_BEG || event==EV_PASS_END ||
          event==EV_SD_JOB_BEG || event==EV_SD_JOB_END ||
          event==EV_SD_PI_WAIT_BEG || event==EV_SD_PI_WAIT_END ||
          (event>=64+W7_EDGE_SHARED_ISSUE && event<=64+W7_EDGE_EXPERT_ELIGIBLE) ||
          event==80+W7_RING_SHARED_RETIRED || event==80+W7_RING_RETIRED ||
          (event>=83 && event<=86))) return;
    if (event==64+W7_EDGE_SHARED_ELIGIBLE) {
        if (g3_ring_last_shared==id) return;
        g3_ring_last_shared=id;
    } else if (event==64+W7_EDGE_EXPERT_ELIGIBLE) {
        if (g3_ring_last_expert==id) return;
        g3_ring_last_expert=id;
    } else if (event==85 || event==86) {
        uint32_t key=(id<<8)|detail;
        unsigned which=event-85;
        if (g3_ring_last_refusal[which]==key) return;
        g3_ring_last_refusal[which]=key;
    } else if (event==64+W7_EDGE_SHARED_ISSUE || event==64+W7_EDGE_EXPERT_ISSUE) {
        g3_ring_last_refusal[event-(64+W7_EDGE_SHARED_ISSUE)]=UINT32_MAX;
    }
#endif
    unsigned irq=x5t_in_isr != 0;
#ifdef G3_EDGE_TOKEN_SUMMARY
    g3_token_observe(event,irq);
#ifdef G3_EDGE_STALL_PROBE
    if (g3_edge_capture && g3_token_index<3 &&
        (event==EV_PI_ISSUE || event==EV_PI_COMPLETE ||
         event==EV_RSP_WAIT_BEG || event==EV_RSP_WAIT_END ||
         (event>=64+W7_EDGE_SHARED_ISSUE && event<=64+W7_EDGE_EXPERT_COMPLETE))) {
        g3_edge_ring *r=&g3_stall_rings[g3_token_index];
        g3_edge_append(irq ? &r->irq : &r->main,TICKS_READ(),(uint8_t)event,(uint16_t)id,(uint8_t)detail);
    }
#endif
#endif
    if (g3_edge_counts[irq][event]!=UINT32_MAX) ++g3_edge_counts[irq][event];
    if (!g3_edge_capture || event==EV_CACHE_BEG || event==EV_CACHE_END) return; G3SA_EVENT()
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
#ifdef G3_EDGE_TOKEN_SUMMARY
#ifdef G3_EDGE_STALL_PROBE
    for (unsigned t=0;t<3;t++) {
        g3_edge_ring *r=&g3_stall_rings[t];
        uint32_t m=0,i=0; g3_edge e; bool irq;
        debugf("T64EDGE,STALL_META,index=%u,main=%u,irq=%u,lost_main=%u,lost_irq=%u\n",
               t,(unsigned)r->main.used,(unsigned)r->irq.used,(unsigned)r->main.lost,(unsigned)r->irq.lost);
        while (g3_edge_next(r,&m,&i,&e,&irq))
            debugf("T64EDGE,STALL_EVENT,index=%u,tick=%u,event=%u,id=%u,detail=%u,irq=%u\n",
                   t,(unsigned)e.count,(unsigned)e.event,(unsigned)e.id,(unsigned)e.detail,(unsigned)irq);
    }
#endif
    static const unsigned events[9]={EV_PI_ISSUE,EV_PI_COMPLETE,EV_RSP_SUBMIT,EV_RSP_WAIT_BEG,EV_RSP_WAIT_END,
        64+W7_EDGE_SHARED_ISSUE,64+W7_EDGE_EXPERT_ISSUE,64+W7_EDGE_SHARED_COMPLETE,64+W7_EDGE_EXPERT_COMPLETE};
    for (unsigned t=0;t<128;t++) {
        debugf("T64EDGE,CHAIN,index=%u,isr_issued=%u,poll_issued=%u,isr_completed=%u,poll_completed=%u,isr_stale=%u,max_in_flight=%u\n",
               t,(unsigned)g3_token_chains[t].isr_issued,(unsigned)g3_token_chains[t].poll_issued,
               (unsigned)g3_token_chains[t].isr_completed,(unsigned)g3_token_chains[t].poll_completed,
               (unsigned)g3_token_chains[t].isr_stale,(unsigned)g3_token_chains[t].max_in_flight);
        debugf("T64EDGE,TOKEN,index=%u,start=%u,elapsed=%u\n",t,(unsigned)g3_token_start[t],(unsigned)g3_token_elapsed[t]);
        if (t>=G3_TOKEN_EDGE_COUNT) continue;
        for (unsigned s=0;s<2;s++) for (unsigned k=0;k<9;k++) {
            const g3_token_edge *e=&g3_token_edges[t][s][k];
            if (e->count) debugf("T64EDGE,TOKEN_EVENT,index=%u,src=%u,event=%u,first=%u,last=%u,count=%u\n",t,s,events[k],(unsigned)e->first,(unsigned)e->last,(unsigned)e->count);
        }
    }
#endif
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
#ifdef G3_EDGE_TOKEN_EVENTS
    for (unsigned t=0;t<128;t++) {
        g3_edges=g3_token_rings[t]; m=0; i=0;
        debugf("T64EDGE,TOKEN_BOUNDARY,index=%u,start=%u,elapsed=%u,main=%u,irq=%u,lost_main=%u,lost_irq=%u\n",t,(unsigned)g3_token_event_start[t],(unsigned)g3_token_event_elapsed[t],(unsigned)g3_edges.main.used,(unsigned)g3_edges.irq.used,(unsigned)g3_edges.main.lost,(unsigned)g3_edges.irq.lost);
        while (g3_edge_next(&g3_edges,&m,&i,&e,&irq))
            debugf("T64EDGE,EVENT,tick=%u,event=%u,id=%u,detail=%u,irq=%u\n",(unsigned)e.count,(unsigned)e.event,(unsigned)e.id,(unsigned)e.detail,(unsigned)irq); G3SA_DUMP(t)
    } G3SA_DUMP_SHAPES()
#else
    while (g3_edge_next(&g3_edges,&m,&i,&e,&irq))
        debugf("T64EDGE,EVENT,tick=%u,event=%u,id=%u,detail=%u,irq=%u\n",(unsigned)e.count,(unsigned)e.event,(unsigned)e.id,(unsigned)e.detail,(unsigned)irq);
#endif
}
