/* Opt-in G3 Tick evidence. Included by the STAGED g3_edge_capture.h only.
 * All raw events use the existing bounded main/IRQ journal. Aggregates cover
 * the 128 timed tokens; the detailed journal covers token positions 126,127.
 * CP0 is a CPU clock: RSP sync wait is NOT exclusive RSP execution.
 */
#ifndef G3_TICK_EVIDENCE_H
#define G3_TICK_EVIDENCE_H
enum { G3TK_POLL, G3TK_ISR, G3TK_SUBMIT, G3TK_SYNC_ISSUE, G3TK_FLUSH,
       G3TK_SOFTMAX, G3TK_VREDUCE, G3TK_RSP_WAIT, G3TK_Q6_FLOAT,
       G3TK_CACHE, G3TK_KINDS };
static const char *const g3_tick_names[G3TK_KINDS] = {
    "chain_poll_cpu", "pi_isr_dispatch_cpu", "rsp_submit_cpu",
    "rsp_syncpoint_issue_cpu", "rsp_flush_cpu",
    "softmax_quant_cpu", "value_ordered_reduce_cpu",
    "rsp_sync_wait_inclusive", "expert_q6_convert_cpu", "cache_cpu"
};
/* Aggregates are split by distinct CPU/IRQ call site; begin/end of a
 * dispatch and poll are protected by the upstream interrupt mask. */
static uint64_t g3_tick_ticks[G3TK_KINDS];
static uint32_t g3_tick_calls[G3TK_KINDS];
static uint32_t g3_tick_perturb_stamps, g3_tick_status_samples;
/* Class mask applies to DETAILED edges only. All 10 service aggregates
 * are retained across all 128 tokens regardless of mask. */
static bool g3_tick_edge_allowed(unsigned event) {
    if (event==83 || event==84) return true; /* two token boundaries */
#if G3TK_LIGHT
    return false; /* pass walls + PI lines only: no detail edges */
#endif
    if (event>=96 && event<=115)
        return (G3TK_CLASS_MASK & (1u<<((event-96)/2)))!=0;
    if (event==118 || event==119)
        return (G3TK_CLASS_MASK & (1u<<G3TK_RSP_WAIT))!=0;
    if (!G3TK_ROUTE_DETAIL) return false;
    /* Route-only: omit redundant 2/65/90 and unrelated stage/SD edges.
     * The 66/93 expert and 1/92 shared issue/programmed pairs stay. */
    switch (event) {
    case 1: case 66: case 67: case 68: case 69:
    case 72: case 73: case 81: case 82: case 85: case 86:
    case 91: case 92: case 93: return true;
    default: return false;
    }
}
static unsigned g3_tick_sample_mask(unsigned kind) {
    /* Hot CPU polls/cache operations overflowed the B1 journal.
     * Poll/cache 1:128; ISR 1:8; other classes 1:16. */
    return kind==G3TK_POLL || kind==G3TK_CACHE ? 127u :
           kind==G3TK_ISR ? 7u : 15u;
}
static volatile bool g3_tick_on;
/* t64-tick-calib per-pass probe: CPU-observed spans split by 16-token kv window x pass x class.
 * RSP group start/done are not CPU-visible; sync_wait minus contention-free service is the contention window. */
enum { G3PP_WIN=8, G3PP_PASS=24, G3PP_PI=6, G3PP_PS_SLOTS=6, G3PP_PS_N=7 };
typedef struct { uint32_t off; uint8_t type, k, pass, pad; } g3pp_pi_ev;
/* One 32768-byte block (a multiple of the 4 KB D-cache way): every later .bss symbol keeps its cache colour, so the
 * probe does not move the hot attention/ring buffers relative to the clean build's cache sets. */
typedef struct {
    volatile uint32_t tok, pass, t0, tokt0;
#ifdef G3PP_CLASSES
    uint32_t ticks[G3PP_WIN][G3PP_PASS][G3TK_KINDS], calls[G3PP_WIN][G3PP_PASS][G3TK_KINDS];
#endif
    uint32_t ps[128][G3PP_PS_SLOTS][G3PP_PS_N]; /* in-pass stamps: offsets from token start, 0 = not reached */
    uint32_t wall[G3PP_WIN][G3PP_PASS], first[128], wall_n[G3PP_WIN][G3PP_PASS];
    g3pp_pi_ev pi[128][G3PP_PI]; uint8_t pi_n[128];
} g3pp_core;
static union { g3pp_core c; uint8_t raw[32768]; } g3pp_u; /* zero-init .bss; pass is armed by g3pp_token_begin */
_Static_assert(sizeof(g3pp_core) <= 32768, "probe block exceeds the cache-neutral size");
#define g3pp_tok g3pp_u.c.tok
#define g3pp_pass g3pp_u.c.pass
#define g3pp_t0 g3pp_u.c.t0
#define g3pp_tokt0 g3pp_u.c.tokt0
#ifdef G3PP_CLASSES
#define g3pp_ticks g3pp_u.c.ticks
#define g3pp_calls g3pp_u.c.calls
#endif
#define g3pp_psb g3pp_u.c.ps
#define g3pp_wall g3pp_u.c.wall
#define g3pp_first g3pp_u.c.first
#define g3pp_wall_n g3pp_u.c.wall_n
#define g3pp_pi g3pp_u.c.pi
#define g3pp_pi_n g3pp_u.c.pi_n
/* In-pass stamp e (0 entry, 1 after sd_pass1_ready, 2 after chain_pass_start, 3 after fence, 4 after map, 5 pass begin, 6 after sd_service):
 * slot 0 = pass 1 (closes pass 0), slots 1..5 = passes 4/8/12/16/20 (PI-wait passes). One mfc0 + one store. */
static inline void g3pp_ps(unsigned pidx, unsigned e) {
    int sl = pidx==1 ? 0 : (pidx>=4 && pidx<=20 && (pidx&3)==0) ? (int)(pidx>>2) : -1;
    if (sl<0 || !g3_tick_on || g3pp_tok>=128) return;
    g3pp_psb[g3pp_tok][sl][e]=TICKS_READ()-g3pp_tokt0;
}
static void g3pp_pass_close(uint32_t now) {
    if (g3pp_pass<G3PP_PASS && g3pp_tok<128) { g3pp_wall[g3pp_tok>>4][g3pp_pass]+=now-g3pp_t0; ++g3pp_wall_n[g3pp_tok>>4][g3pp_pass]; }
}
static void g3pp_token_begin(unsigned tok) {
    uint32_t now=TICKS_READ(); if (g3pp_t0) g3pp_pass_close(now);
    g3pp_pass=UINT32_MAX; g3pp_tok=tok<128?tok:127; g3pp_tokt0=now;
}
static void g3pp_pass_begin(unsigned pidx) {
    if (!g3_tick_on) return;
    uint32_t now=TICKS_READ(); g3pp_pass_close(now);
    if (g3pp_pass==UINT32_MAX) g3pp_first[g3pp_tok]=now-g3pp_tokt0;
    g3pp_pass=pidx; g3pp_t0=now; g3pp_ps(pidx,5);
}
static void g3pp_pi_note(unsigned type, unsigned k) {
    if (!g3_tick_on || g3pp_tok>=128 || g3pp_pi_n[g3pp_tok]>=G3PP_PI) return;
    g3pp_pi_ev *e=&g3pp_pi[g3pp_tok][g3pp_pi_n[g3pp_tok]++];
    e->off=TICKS_READ()-g3pp_tokt0; e->type=(uint8_t)type; e->k=(uint8_t)k;
    e->pass=(uint8_t)(g3pp_pass<255?g3pp_pass:255);
}
typedef struct { uint32_t begin; uint16_t sequence; uint8_t emit, active; } g3_tick_mark;
static g3_tick_mark g3_tick_begin(unsigned kind) {
    g3_tick_mark m = {0, 0, 0, 0};
#if G3TK_LIGHT
    (void)kind; return m; /* no per-call hooks (they cost ~1% at long kv) */
#endif
    if (!g3_tick_on || kind>=G3TK_KINDS) return m;
    uint32_t n = ++g3_tick_calls[kind];
    m.sequence = (uint16_t)n;
    m.emit = (uint8_t)(g3_edge_capture &&
        (G3TK_CLASS_MASK & (1u<<kind)) && (n & g3_tick_sample_mask(kind))==0);
    m.active = 1;
    if (m.emit) { g3_edge_event(96+2*kind,m.sequence,0); ++g3_tick_perturb_stamps; }
    m.begin = TICKS_READ();
    return m;
}
static void g3_tick_end(unsigned kind, g3_tick_mark m) {
    if (!m.active) return;
    uint32_t end = TICKS_READ();
    g3_tick_ticks[kind] += (uint32_t)(end - m.begin);
#ifdef G3PP_CLASSES /* per-call class accumulation perturbs the token kv-dependently (r1/r2 +15..+86 ms); off by default */
    { unsigned w=g3pp_tok>>4, ps=g3pp_pass; if (w<G3PP_WIN && ps<G3PP_PASS) { g3pp_ticks[w][ps][kind]+=(uint32_t)(end-m.begin); ++g3pp_calls[w][ps][kind]; } }
#endif
    if (m.emit) { g3_edge_event(97+2*kind,m.sequence,0); ++g3_tick_perturb_stamps; }
}
/* A status sample is a point observation, never an RSP start/end or a
 * completed SP DMA edge. Snapshot SP status, DMA busy/full without polling. */
static void g3_tick_sp_status(unsigned phase) {
    if (!g3_tick_on || !g3_edge_capture || !(G3TK_CLASS_MASK & (1u<<G3TK_RSP_WAIT))) return;
    if ((++g3_tick_status_samples & 15u)!=0) return;
    unsigned status=*(volatile uint32_t *)0xA4040010u;
    unsigned busy=*(volatile uint32_t *)0xA4040018u;
    unsigned full=*(volatile uint32_t *)0xA4040014u;
    unsigned detail=((status & 1u)!=0) | ((busy!=0)<<1) | ((full!=0)<<2);
    g3_edge_event(118+phase,(unsigned)g3_tick_status_samples,detail);
    ++g3_tick_perturb_stamps;
}
static rspq_syncpoint_t g3_tick_sp_new(void) {
    g3_tick_mark m=g3_tick_begin(G3TK_SYNC_ISSUE);
    rspq_syncpoint_t sp=w7_sp_new();
    g3_tick_end(G3TK_SYNC_ISSUE,m);
    return sp;
}
static void g3_tick_rsp_flush(void) {
    g3_tick_mark m=g3_tick_begin(G3TK_FLUSH);
    rspq_flush();
    g3_tick_end(G3TK_FLUSH,m);
}
static void g3_tick_dump(void) {
    debugf("T64TICK,CONFIG,schema=2,timed_tokens=128,detail_positions=126:127,cp0_hz=46875000,journal_main=704,journal_irq=192,detail_mode=%s,detail_class_mask=%u,stamp_calls=%u,status_samples=%u\n",
           G3TK_ROUTE_DETAIL ? "route" : "cpu", (unsigned)G3TK_CLASS_MASK,
           (unsigned)g3_tick_perturb_stamps,(unsigned)g3_tick_status_samples);
    for (unsigned k=0;k<G3TK_KINDS;k++)
        debugf("T64TICK,SERVICE,kind=%u,name=%s,calls=%u,ticks=%llu,scope=%s\n",
               k,g3_tick_names[k],(unsigned)g3_tick_calls[k],
               (unsigned long long)g3_tick_ticks[k],
               k==G3TK_RSP_WAIT ? "cpu_observed_inclusive" : "cpu_software_span");
    for (unsigned w=0;w<G3PP_WIN;w++) for (unsigned ps=0;ps<G3PP_PASS;ps++) {
        if (!g3pp_wall_n[w][ps]) continue;
        debugf("T64PASS,win=%u,tok0=%u,pass=%u,n=%u,wall=%u",w,w*16u,ps,(unsigned)g3pp_wall_n[w][ps],(unsigned)g3pp_wall[w][ps]);
#ifdef G3PP_CLASSES
        for (unsigned k=0;k<G3TK_KINDS;k++) debugf(",k%u=%u/%u",k,(unsigned)g3pp_ticks[w][ps][k],(unsigned)g3pp_calls[w][ps][k]);
#endif
        debugf("\n");
    }
    for (unsigned t=0;t<128;t++) for (unsigned sl=0;sl<G3PP_PS_SLOTS;sl++) {
        debugf("T64PS,tok=%u,pass=%u",t,sl?4u*sl:1u);
        for (unsigned e=0;e<G3PP_PS_N;e++) debugf(",e%u=%u",e,(unsigned)g3pp_psb[t][sl][e]);
        debugf("\n");
    }
    for (unsigned t=0;t<128;t++) {
        debugf("T64PIWIN,tok=%u,first_pass_off=%u,n=%u",t,(unsigned)g3pp_first[t],(unsigned)g3pp_pi_n[t]);
        for (unsigned i=0;i<g3pp_pi_n[t];i++) debugf(",%c%u@%u/p%u",g3pp_pi[t][i].type?'C':'I',(unsigned)g3pp_pi[t][i].k,(unsigned)g3pp_pi[t][i].off,(unsigned)g3pp_pi[t][i].pass);
        debugf("\n");
    }
}
#endif
