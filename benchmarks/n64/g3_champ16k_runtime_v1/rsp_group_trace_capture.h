/* Experimental first-token RSP group capture. Drained after the timed window. */
#define G3_RSP_TRACE_CAP 4096u
#define G3_RSP_TRACE_WORDS 26u
#define G3_RSP_COMMAND_CAP 1024u
static uint32_t g3_rsp_trace[G3_RSP_TRACE_CAP * G3_RSP_TRACE_WORDS] __attribute__((aligned(16)));
typedef struct { uint32_t start, end, groups; } g3_rsp_command;
static g3_rsp_command g3_rsp_commands[G3_RSP_COMMAND_CAP];
static unsigned g3_rsp_command_count, g3_rsp_command_lost;
static bool g3_rsp_cpu_capture;
/* CPU event stamps (CP0 Count), token 127 only: kind 0/1 token start/end, 2/3 submit
 * (arg 0 rspq_write, 1 rspq_flush), 4/5 sync wait (arg 0 syncpoint, 1 rspq_wait, 2 tile counter,
 * 3 w7_sp_wait), 6/7 cache writeback, 8/9 CPU tail accumulate with overflow check, 10/11 per-op span. */
#define G3_CPU_EV_CAP 16384u
typedef struct { uint32_t tick; uint16_t kind, arg; } g3_cpu_ev_rec;
static g3_cpu_ev_rec g3_cpu_evs[G3_CPU_EV_CAP];
static unsigned g3_cpu_ev_count, g3_cpu_ev_lost;
static inline void g3_cpu_ev(unsigned kind, unsigned arg) {
    if (!g3_rsp_cpu_capture) return;
    if (g3_cpu_ev_count == G3_CPU_EV_CAP) { ++g3_cpu_ev_lost; return; }
    g3_cpu_evs[g3_cpu_ev_count++] = (g3_cpu_ev_rec){TICKS_READ(), (uint16_t)kind, (uint16_t)arg};
}
/* Per-op spans (kind 10/11, arg = op id, see rsp_clock_trace.CPU_OP_NAMES); also callable from e2e_core.c. */
void g3_cpu_ev_ext(unsigned kind, unsigned arg) { g3_cpu_ev(kind, arg); }
#ifndef G3_OP_B
#define G3_OP_B(id) g3_cpu_ev_ext(10,(id))
#define G3_OP_E(id) g3_cpu_ev_ext(11,(id))
#endif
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
    if (!enabled) g3_cpu_ev(1,0);
    g3_rsp_cpu_capture=enabled;
    uint32_t p = enabled ? w7_phys24(g3_rsp_trace) : 0;
    rspq_write(scaled_overlay, 3, 0, p, enabled ? p + sizeof(g3_rsp_trace) : 0);
    rspq_flush();
    g3_cpu_ev(0,0);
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
    debugf("T64RSPTRACE,CPUEV_META,count=%u,lost=%u,capacity=%u\n",g3_cpu_ev_count,g3_cpu_ev_lost,G3_CPU_EV_CAP);
    for (unsigned i=0;i<g3_cpu_ev_count;i++)
        debugf("T64RSPTRACE,CPUEV,index=%u,kind=%u,arg=%u,tick=%u\n",i,
               (unsigned)g3_cpu_evs[i].kind,(unsigned)g3_cpu_evs[i].arg,(unsigned)g3_cpu_evs[i].tick);
}
/* Wrap the traced call sites; these only record while g3_rsp_cpu_capture is set. */
#undef rspq_write
#define rspq_write(ovl_id, cmd_id, ...) ({ g3_cpu_ev(2,0); \
    __PPCAT(_rspq_write, __HAS_VARARGS(__VA_ARGS__)) (ovl_id, cmd_id, ##__VA_ARGS__); g3_cpu_ev(3,0); })
#define rspq_flush() do { g3_cpu_ev(2,1); rspq_flush(); g3_cpu_ev(3,1); } while (0)
#define kernel_cache_wb(p,n) do { g3_cpu_ev(6,0); kernel_cache_wb(p,n); g3_cpu_ev(7,0); } while (0)
#define kernel_cache_wbi(p,n) do { g3_cpu_ev(6,1); kernel_cache_wbi(p,n); g3_cpu_ev(7,1); } while (0)
#define g3_prof_rspq_wait() do { g3_cpu_ev(4,1); g3_prof_rspq_wait(); g3_cpu_ev(5,1); } while (0)
#define g3_prof_sp_wait(sp,acc) ({ g3_cpu_ev(4,0); bool g3_r_=g3_prof_sp_wait(sp,acc); g3_cpu_ev(5,0); g3_r_; })
#define w7_sp_wait(sp,acc) ({ g3_cpu_ev(4,3); bool g3_r_=w7_sp_wait(sp,acc); g3_cpu_ev(5,3); g3_r_; })
