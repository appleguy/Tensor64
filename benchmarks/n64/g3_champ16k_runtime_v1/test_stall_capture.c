/* Host-side check of the P4 bounded, interrupt-separated capture. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#define G3_EDGE_TOKEN_SUMMARY 1
#define G3_EDGE_STALL_PROBE 1
static uint32_t ticks;
#define TICKS_READ() (++ticks)
#define TIMER_TICKS(x) (x)
#define TF_CONTINUOUS 0
static unsigned x5t_in_isr;
enum { EV_PI_ISSUE=1, EV_PI_COMPLETE=2, EV_RSP_SUBMIT=9, EV_RSP_WAIT_BEG=10, EV_RSP_WAIT_END=11, EV_CACHE_BEG=16, EV_CACHE_END=17 };
enum { W7_EDGE_SHARED_ISSUE=1, W7_EDGE_EXPERT_ISSUE, W7_EDGE_SHARED_COMPLETE, W7_EDGE_EXPERT_COMPLETE, W7_EDGE_NO_ISSUE };
static void dma_read_async(void *p, uint32_t a, size_t n) { (void)p; (void)a; (void)n; }
static void dma_wait(void) {}
static void timer_init(void) {}
static void *new_timer(int ticks_, int flags, void (*cb)(int)) { (void)ticks_; (void)flags; (void)cb; return (void *)1; }
static void debugf(const char *format, ...) { (void)format; }
#include "edge_capture.h"
int main(void) {
    g3_edge_enabled=1;
    g3_edge_active=g3_edge_capture=true;
    for (unsigned t=0;t<3;t++) {
        g3_token_begin(t);
        x5t_in_isr=0; g3_edge_event(EV_RSP_WAIT_BEG, t, 0);
        x5t_in_isr=1; g3_edge_event(64+W7_EDGE_EXPERT_ISSUE, t, 0);
        x5t_in_isr=0; g3_edge_event(EV_RSP_WAIT_END, t, 0);
        g3_token_end(t);
        assert(g3_stall_rings[t].main.used==2 && g3_stall_rings[t].irq.used==1);
        assert(g3_stall_rings[t].main.data[0].id==t && g3_stall_rings[t].irq.data[0].id==t);
        assert(g3_stall_rings[t].main.lost==0 && g3_stall_rings[t].irq.lost==0);
    }
    g3_token_begin(3); g3_edge_event(EV_PI_ISSUE, 99, 0); g3_token_end(3);
    assert(g3_stall_rings[2].main.used==2);
    g3_token_begin(0); x5t_in_isr=1;
    for (unsigned n=0;n<G3_STALL_IRQ_CAP+1;n++) g3_edge_event(EV_PI_COMPLETE,n,0);
    assert(g3_stall_rings[0].irq.used==G3_STALL_IRQ_CAP && g3_stall_rings[0].irq.lost==1);
    g3_token_chain_begin(9,10,11,12,13);
    g3_token_record_chain(0,12,14,16,18,20,1);
    assert(g3_token_chains[0].isr_issued==3 && g3_token_chains[0].poll_issued==4);
    assert(g3_token_chains[0].isr_completed==5 && g3_token_chains[0].poll_completed==6);
    assert(g3_token_chains[0].isr_stale==7 && g3_token_chains[0].max_in_flight==1);
    return 0;
}
