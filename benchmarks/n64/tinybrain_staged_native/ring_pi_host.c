/* Run the planner rows through the installed cursor, no device access. */
#define JG_ROLLING_SD
#include "joint_guest_consumer.h"
#include <assert.h>
#include <stdio.h>
#include "ring_pi_cut.inc"
#include "ring_pi_selected.inc"
#include "ring_pi_shape.inc"

struct run {
    struct jg_cursor cursor;
    int fault;
    unsigned early, used, result;
};
static int step(void *ctx,const struct jg_action *a) {
    struct run *r=ctx;
    if(a->opcode==JG_SD_READY || a->opcode==JG_SD_ISSUE)
        assert(!r->cursor.pi);
    if(a->opcode==JG_USE) {
        assert(r->used++==a->request);
        r->early+=r->cursor.pi;
        r->result=r->result*31u+a->request;
        if(r->fault && r->cursor.pi) return JG_FAULT;
    }
    return JG_DONE;
}
static unsigned run(const struct jg_action *a,size_t n,unsigned pages,unsigned slots,
                    unsigned edges,int fault) {
    struct jg_cart cart[pages];
    for(unsigned i=0;i<pages;i++) cart[i]=(struct jg_cart){0};
    struct jg_ram ram[2];
    struct run r={.fault=fault};
    jg_init(&r.cursor,n/6,cart,pages,ram,slots);
    assert(jg_enable_rolling_sd(&r.cursor,pages));
    int rc=jg_run(&r.cursor,a,n,step,&r);
    if(fault) {
        assert(rc==JG_FAULT && r.cursor.pi);
        assert(ram[0].state==JG_READY && ram[1].state==JG_BUSY);
        size_t i=r.cursor.next;
        assert(jg_run(&r.cursor,a,n,step,&r)==JG_FAULT && i==r.cursor.next);
    } else assert(rc==JG_DONE && r.early==edges && r.used==n/6);
    return r.result;
}
#define CHECK(a,...) run(a,sizeof(a)/sizeof(*a),__VA_ARGS__)
#define PAIR(tag) do { \
    unsigned x=CHECK(tag##_control,4,2,0,0); \
    assert(x==CHECK(tag##_single,4,1,0,0)); \
    assert(x==CHECK(tag##_early,4,2,26,0)); \
    assert(x==CHECK(tag##_selected,4,1,0,0)); \
    CHECK(tag##_early,4,2,26,1); \
} while(0)
int main(void) {
    PAIR(jg_roll_half);
    PAIR(jg_roll_q4);
    assert(CHECK(shape_fast,3,2,2,0)==CHECK(shape_costly,3,1,0,0));
    puts("jg_run OK: 2x26 early USE, matched ordinals, sticky pending faults, 3-page price reversal");
}
/* Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1 */
