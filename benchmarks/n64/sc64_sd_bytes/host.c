/* Control-flow test only. Inject the exact guest through execute() at the
 * include below, then compile on the analysis host. No PI timing model. */
#include <assert.h>
#include <stdint.h>
#include <setjmp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { CART=0x12000200, BASE=CART-512, FAST=1, A1=2, LIST=3, TAIL=4,
       RING=0x1fff0800, ON=0x80000000u, BUSY=0x8000u };
typedef struct { unsigned issue,idle; } trial;
static unsigned desc[12], fault, ticks, mode, jobs, polls, opened, staged, release;
static uint8_t gate[205*512], router[146*512], cart[262144];
#define TICKS_FROM_MS(ms) ((ms)*10u)
static unsigned stamp(void) { return ++ticks; }
static jmp_buf held;
static unsigned rc;
static void retain(unsigned why) { rc=why; longjmp(held,1); }
static bool mapping(unsigned *v) { *v=0; return true; }
static bool command_sc(unsigned c,unsigned x,unsigned y) {
    assert(c=='i' && !x && !opened && !mode);
    if(!y) release++;
    return true;
}
static void data_cache_hit_writeback_invalidate(void *p,unsigned n) { (void)p; (void)n; }
static void arm(void) { assert(!mode); mode=6; }
static void disarm(void) { assert(mode==6 && !opened); mode=0; }
static void stop_list(trial *t) {
    (void)t;
    assert(jobs && polls>=3 && fault!=2 && fault!=3 && fault!=7);
    jobs=opened=0;
}
static bool stage_sd(unsigned lba,unsigned dst,unsigned n) {
    bool large=lba>=15864053;
    unsigned offset=lba-(large?15864053:15736517);
    assert(offset+n<=(large?205u:146u) && n && n<=204);
    assert(dst>=BASE && dst-BASE<=sizeof cart-512*n && !(dst%512));
    assert((dst>>17)==((dst+512*n-1)>>17));
    memcpy(cart+ (dst-BASE),(large?gate:router)+offset*512,n*512);
    return true;
}
static void poke(unsigned addr,unsigned value) {
    assert(mode==6);
    if(addr==LIST) {assert(!opened && value==0x5353); opened=1; polls=0; return;}
    assert(opened);
    if(addr==TAIL) {
        jobs=value;
        assert(jobs==2 || jobs==3);
        for(unsigned i=0;i<jobs;i++) {
            unsigned *d=desc+4*i,n=(d[0]>>4)+1,dst=d[1]+0x10000000;
            assert(n<=128 && (d[0]&15)==5 && d[2]==512*n && dst>=BASE+131072);
            if(fault!=5) assert(stage_sd(d[3],dst,n));
            if(fault==1) cart[dst-BASE+300]^=1;
            if(fault==4) cart[dst-BASE-1]^=1;
        }
        staged++;
        return;
    }
    assert(addr>=RING && addr-RING<sizeof desc && addr%4==0);
    desc[(addr-RING)/4]=value;
}
static unsigned peek(unsigned addr) {
    if(addr==A1) return 7;
    if(addr==FAST) return (0x5b00u|mode)<<16;
    if(addr==LIST) {
        if(!opened) return 0;
        if(!jobs) return ON;
        if(fault==2) return ON|0x10000000|jobs;
        if(fault==7 && polls>2) return ON|BUSY|jobs;
        if(fault==3 || polls++<2) return ON|BUSY|jobs;
        return ON|(jobs<<16)|jobs;
    }
    assert(addr>=BASE && addr-BASE<=sizeof cart-4);
    unsigned v;
    memcpy(&v,cart+(addr-BASE),4);
    return v;
}
static bool payload(trial *t,void *dst,unsigned src,unsigned n) {
    assert(mode==6 && n && n<=65536 && !(src%16) && !(n%16) && !((uintptr_t)dst%16));
    assert(src>=BASE && src-BASE<=sizeof cart-n);
    if(src>=BASE+131072) assert(!opened);
    t->issue=stamp();
    memcpy(dst,cart+(src-BASE),n);
    if(fault==6 && staged && opened) ((uint8_t *)dst)[0]^=1;
    t->idle=stamp();
    return true;
}
#include "guest.inc"

int main(void) {
    assert(fread(gate,1,sizeof gate,stdin)==sizeof gate);
    assert(fread(router,1,sizeof router,stdin)==sizeof router);
    const unsigned expected[]={0,24,143,143,24,24,23,143};
    for(fault=0;fault<sizeof expected/sizeof *expected;fault++){
        memset(runs,0,sizeof runs);
        memset(cart,0,sizeof cart);
        release=staged=mode=opened=jobs=0;
        if(!setjmp(held)) rc=execute();
        printf("mock fault=%u bad=%u expected=%u lists=%u release=%u\n",
               fault,rc,expected[fault],staged,release);
        assert(rc==expected[fault]);
        if(rc==143) assert(!release && mode && opened && jobs);
        else assert(release==1 && !mode && !opened && !jobs);
        if(!fault) {
            assert(staged==8);
            for(unsigned i=0;i<8;++i) {
                record *r=&runs[i];
                assert(r->polls==3 && r->sum==examples[i/4].sum);
                assert((r->head>r->a_end)==(i%4==1 || i%4==2));
            }
        }
    }
    return 0;
}
