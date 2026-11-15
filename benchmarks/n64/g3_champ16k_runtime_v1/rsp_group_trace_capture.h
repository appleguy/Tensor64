/* Experimental first-token RSP group capture. Drained after the timed window. */
#define G3_RSP_TRACE_CAP 4096u
#define G3_RSP_TRACE_WORDS 26u
#define G3_RSP_COMMAND_CAP 1024u
static uint32_t g3_rsp_trace[G3_RSP_TRACE_CAP * G3_RSP_TRACE_WORDS] __attribute__((aligned(16)));
typedef struct { uint32_t start, end, groups; } g3_rsp_command;
static g3_rsp_command g3_rsp_commands[G3_RSP_COMMAND_CAP];
static unsigned g3_rsp_command_count, g3_rsp_command_lost;
static bool g3_rsp_cpu_capture;
static unsigned g3_rsp_command_begin(unsigned rows, unsigned cols) {
    if (!g3_rsp_cpu_capture) return UINT32_MAX;
    if (g3_rsp_command_count == G3_RSP_COMMAND_CAP || rows % 32 || cols < 64) {
        ++g3_rsp_command_lost; return UINT32_MAX;
    }
    unsigned i=g3_rsp_command_count++;
    g3_rsp_commands[i].groups=(rows/32)*(cols/64);
    g3_rsp_commands[i].start=TICKS_READ();
    return i;
}
static void g3_rsp_command_end(unsigned i) {
    if (i != UINT32_MAX) g3_rsp_commands[i].end=TICKS_READ();
}
static void g3_rsp_trace_prepare(void) {
    memset(g3_rsp_trace, 0xff, sizeof(g3_rsp_trace));
    kernel_cache_wbi(g3_rsp_trace, sizeof(g3_rsp_trace));
}
static void g3_rsp_trace_set(bool enabled) {
    g3_rsp_cpu_capture=enabled;
    uint32_t p = enabled ? w7_phys24(g3_rsp_trace) : 0;
    rspq_write(scaled_overlay, 3, 0, p, enabled ? p + sizeof(g3_rsp_trace) : 0);
    rspq_flush();
}
static void g3_rsp_trace_dump(void) {
    rspq_wait();
    kernel_cache_inv(g3_rsp_trace, sizeof(g3_rsp_trace));
    unsigned chunks=0, count=0;
    while (chunks<G3_RSP_TRACE_CAP && g3_rsp_trace[chunks*G3_RSP_TRACE_WORDS+25]!=UINT32_MAX) {
        const uint32_t *p=&g3_rsp_trace[chunks*G3_RSP_TRACE_WORDS];
        unsigned n=p[25];
        if (!n || n>11) break;
        debugf("T64RSPTRACE,CHUNK,index=%u,groups=%u,prefetch=%08x\n",chunks,n,(unsigned)p[24]);
        for (unsigned i=0;i<n;i++,count++)
            debugf("T64RSPTRACE,GROUP,index=%u,start=%08x,end=%08x\n",count,(unsigned)p[i*2],(unsigned)p[i*2+1]);
        ++chunks;
    }
    debugf("T64RSPTRACE,META,count=%u,capacity=%u,expected=27232\n",count,G3_RSP_TRACE_CAP*11u);
    debugf("T64RSPTRACE,COMMAND_META,count=%u,lost=%u\n",g3_rsp_command_count,g3_rsp_command_lost);
    for (unsigned i=0;i<g3_rsp_command_count;i++)
        debugf("T64RSPTRACE,COMMAND,index=%u,start=%u,end=%u,groups=%u\n",i,
               (unsigned)g3_rsp_commands[i].start,(unsigned)g3_rsp_commands[i].end,(unsigned)g3_rsp_commands[i].groups);
}
