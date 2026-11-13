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
static volatile bool g3_tick_on;
typedef struct { uint32_t begin; uint16_t sequence; uint8_t emit, active; } g3_tick_mark;
static g3_tick_mark g3_tick_begin(unsigned kind) {
    g3_tick_mark m = {0, 0, 0, 0};
    if (!g3_tick_on || kind>=G3TK_KINDS) return m;
    uint32_t n = ++g3_tick_calls[kind];
    m.sequence = (uint16_t)n;
    m.emit = (uint8_t)(g3_edge_capture && (((kind<=G3TK_ISR) && (n & 3u)==0) || (n & 15u)==0));
    m.active = 1;
    if (m.emit) { g3_edge_event(96+2*kind,m.sequence,0); ++g3_tick_perturb_stamps; }
    m.begin = TICKS_READ();
    return m;
}
static void g3_tick_end(unsigned kind, g3_tick_mark m) {
    if (!m.active) return;
    uint32_t end = TICKS_READ();
    g3_tick_ticks[kind] += (uint32_t)(end - m.begin);
    if (m.emit) { g3_edge_event(97+2*kind,m.sequence,0); ++g3_tick_perturb_stamps; }
}
/* A status sample is a point observation, never an RSP start/end or a
 * completed SP DMA edge. Snapshot SP status, DMA busy/full without polling. */
static void g3_tick_sp_status(unsigned phase) {
    if (!g3_tick_on || !g3_edge_capture) return;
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
    debugf("T64TICK,CONFIG,schema=1,timed_tokens=128,detail_positions=126:127,cp0_hz=46875000,journal_main=704,journal_irq=192,stamp_calls=%u,status_samples=%u\n",
           (unsigned)g3_tick_perturb_stamps,(unsigned)g3_tick_status_samples);
    for (unsigned k=0;k<G3TK_KINDS;k++)
        debugf("T64TICK,SERVICE,kind=%u,name=%s,calls=%u,ticks=%llu,scope=%s\n",
               k,g3_tick_names[k],(unsigned)g3_tick_calls[k],
               (unsigned long long)g3_tick_ticks[k],
               k==G3TK_RSP_WAIT ? "cpu_observed_inclusive" : "cpu_software_span");
}
#endif
