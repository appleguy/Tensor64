/* Experimental first-token RSP group capture. Drained after the timed window. */
#define G3_RSP_TRACE_CAP 32768u
static uint32_t g3_rsp_trace[G3_RSP_TRACE_CAP * 2u] __attribute__((aligned(16)));
static void g3_rsp_trace_prepare(void) {
    memset(g3_rsp_trace, 0xff, sizeof(g3_rsp_trace));
    kernel_cache_wbi(g3_rsp_trace, sizeof(g3_rsp_trace));
}
static void g3_rsp_trace_set(bool enabled) {
    uint32_t p = enabled ? w7_phys24(g3_rsp_trace) : 0;
    rspq_write(scaled_overlay, 3, p, enabled ? p + sizeof(g3_rsp_trace) : 0);
    rspq_flush();
}
static void g3_rsp_trace_dump(void) {
    rspq_wait();
    kernel_cache_inv(g3_rsp_trace, sizeof(g3_rsp_trace));
    unsigned count = 0;
    while (count < G3_RSP_TRACE_CAP && g3_rsp_trace[count * 2] != UINT32_MAX &&
           g3_rsp_trace[count * 2 + 1] != UINT32_MAX) ++count;
    debugf("T64RSPTRACE,META,count=%u,capacity=%u,expected=27232\n", count, G3_RSP_TRACE_CAP);
    for (unsigned i = 0; i < count; ++i)
        debugf("T64RSPTRACE,GROUP,index=%u,start=%08x,end=%08x\n", i,
               (unsigned)g3_rsp_trace[i * 2], (unsigned)g3_rsp_trace[i * 2 + 1]);
}
