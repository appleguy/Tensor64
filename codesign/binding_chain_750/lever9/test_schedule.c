/* Execute the actual staged lease and three-phase PI state machine on host.
 * Synthetic bus delays/refusals expose premature reuse, skipped or duplicate
 * phases, generation wrap, FIFO deadlock, and first-loop release mistakes. */
#define G3_RING_REGIONS 1
#define X5V6_G 5
#define X5V6_R 2
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x5v6_chain.h"

enum { TOKENS=6, LOADS=TOKENS*10, FRONT=198144, TAIL=685184, EXPERT=495360 };
static w7_chain c;
static uint8_t front[3][FRONT], tail[4][TAIL], rear[3][EXPERT];
static uint32_t rng, ticks, started[LOADS][3], completed[LOADS][3], refusals[LOADS][3];
static unsigned active_kind, remaining, route_token, attempt;
static uint64_t active_k, bytes;
static unsigned rand32(void) { rng ^= rng<<13; rng ^= rng>>17; rng ^= rng<<5; return rng; }
static uint8_t pattern(uint64_t k, unsigned kind) { return (uint8_t)(1+3*k+kind); }
static bool issue(uint64_t k, unsigned kind) {
    assert(!remaining && k<LOADS);
    if (kind==0 && k/10>route_token) return false;
    if (((k+kind+attempt)%4)==0 && refusals[k][kind]++==0) return false;
    assert(started[k][kind]++==0);
    if (kind==0) {
        assert(k<3 || c.ring.front_finished[k%3]>=(int64_t)k-3);
        assert(k<4 || c.ring.shared_finished[k%4]>=(int64_t)k-4);
    } else if (kind==1) {
        assert(completed[k][0]==1);
        assert(k<4 || c.ring.shared_finished[k%4]>=(int64_t)k-4);
    } else {
        assert(completed[k][1]==1);
        assert(ring_slot_free(&c.ring,k));
    }
    active_kind=kind; active_k=k;
    remaining=1+rand32()%9;
    return true;
}
static bool first(void *p,uint64_t k) { (void)p; return issue(k,0); }
static bool middle(void *p,uint64_t k) { (void)p; return issue(k,1); }
static bool last(void *p,uint64_t k) { (void)p; return issue(k,2); }
static bool busy(void *p) { (void)p; return remaining!=0; }
static void done(void *p,uint64_t k) {
    (void)p; assert(completed[k][0]==1 && completed[k][1]==1 && completed[k][2]==1);
}
static const w7_chain_hw hw={NULL,first,busy,done,last,middle};
static void advance(void) {
    assert(++ticks<1000000);
    if (remaining && --remaining==0) {
        uint8_t *p=active_kind==0?front[active_k%3]:active_kind==1?tail[active_k%4]:rear[active_k%3];
        size_t n=active_kind==0?FRONT:active_kind==1?TAIL:EXPERT;
        memset(p,pattern(active_k,active_kind),n); bytes+=n;
        assert(completed[active_k][active_kind]++==0);
        if (rand32()&1) (void)w7_chain_isr(&c,&hw);
    }
    if (rand32()%5==0) (void)w7_chain_isr(&c,&hw); /* stale/busy IRQ */
    w7_chain_poll(&c,&hw);
    assert(c.max_in_flight<=1 && c.in_flight<=1 && c.finalized<=c.next_load);
}
static void delay(unsigned n) { for(unsigned i=0;i<n;i++) advance(); }
static void verify(const uint8_t *p,size_t n,uint8_t expected) {
    for(size_t i=0;i<n;i++) assert(p[i]==expected);
}
static void directed(void) {
    ring_sched r; ring_init(&r);
    assert(RING_SLOTS==3 && G3_TAIL_SLOTS==4);
    r.prev_valid=true; r.prev_load=0; r.prev_last=false;
    ring_retire_qkv(&r); ring_retire_shared(&r);
    assert(!ring_may_issue(&r,3,LOADS,false));
    r.prev_last=true; ring_retire_qkv(&r);
    assert(ring_may_issue(&r,3,LOADS,false)); /* old tail0 and expert0 still live */
    assert(!ring_slot_free(&r,3));
    r.front_finished[1]=1;
    assert(!ring_may_issue(&r,4,LOADS,false)); /* fourth tail cycles to live tail0 */
    ring_retire_shared(&r);
    assert(ring_may_issue(&r,4,LOADS,false));
    assert(!ring_slot_free(&r,3));
    ring_retire_prev(&r); assert(ring_slot_free(&r,3));
    assert(!ring_may_issue(&r,4,LOADS,true));
}
static void replay(unsigned seed) {
    memset(started,0,sizeof started); memset(completed,0,sizeof completed);
    memset(refusals,0,sizeof refusals); memset(front,0,sizeof front);
    memset(tail,0,sizeof tail); memset(rear,0,sizeof rear);
    rng=seed; ticks=0; remaining=0; bytes=0; route_token=0;
    w7_chain_init(&c,LOADS); w7_chain_poll(&c,&hw);
    for(unsigned token=0;token<TOKENS;token++) {
        for(unsigned g=0;g<5;g++) for(unsigned loop=0;loop<2;loop++) for(unsigned l=0;l<2;l++) {
            uint64_t k=ring_load_id(token,g,l);
            ring_pass_start(&c.ring,token,g,loop,l); w7_chain_poll(&c,&hw);
            while(c.finalized<=k) advance();
            verify(front[k%3],FRONT,pattern(k,0));
            delay(2+rand32()%12); /* Q/K/V stays live until completion */
            verify(front[k%3],FRONT,pattern(k,0));
            if(loop==1) { ring_retire_qkv(&c.ring); w7_chain_poll(&c,&hw); }
            c.sd_hold=(rand32()%7==0); delay(5); c.sd_hold=0;
            delay(10+rand32()%25); /* attention/output/shared FFN */
            verify(tail[k%4],TAIL,pattern(k,1));
            ring_retire_shared(&c.ring); w7_chain_poll(&c,&hw);
            delay(2+rand32()%20); /* expert rear outlives tail */
            verify(rear[k%3],EXPERT,pattern(k,2));
        }
        ring_token_end(&c.ring); route_token=token+1; w7_chain_poll(&c,&hw);
    }
    assert(c.finalized==LOADS && c.next_load==LOADS && !c.pending && !remaining);
    assert(bytes==(uint64_t)LOADS*(FRONT+TAIL+EXPERT));
    for(unsigned k=0;k<LOADS;k++) for(unsigned kind=0;kind<3;kind++)
        assert(started[k][kind]==1 && completed[k][kind]==1);
}
int main(void) {
    directed();
    for(attempt=0;attempt<32;attempt++) replay(12345+attempt*7919);
    printf("PASS: 32 schedules x %u loads, three phases exactly once, %u bytes/load, early front/tail/expert lifetimes\n",LOADS,FRONT+TAIL+EXPERT);
    return 0;
}
