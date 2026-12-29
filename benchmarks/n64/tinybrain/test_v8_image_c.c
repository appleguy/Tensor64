/* Offline register model for the native staged backend and file adapter.
 * Link with v8_staged_file.c. All file contents are generated in memory. */
#include <assert.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "v8_staged_file.h"

#define V8C_HOST_TEST
#define MEMORY_BARRIER() ((void)0)
#define C0_INTERRUPT_CART 0x800u
#define C0_STATUS() (cart_irq ? C0_INTERRUPT_CART : 0u)
#define TICKS_FROM_MS(n) ((unsigned)(n)*4u)
#define PI_STATUS (&pi_status)
struct v8_image_c;
static uint32_t v8c_clock(void);
static uint32_t v8c_tuple(void);
static uint32_t v8c_read(uint32_t);
static void v8c_write(uint32_t,uint32_t);
static void v8c_tune(uint32_t);
static bool v8c_pi_enabled(void);
static bool v8c_landing(void *,uint32_t);
static _Noreturn void v8c_retain(struct v8_image_c *,uint32_t);
static int sc64aux_ready(void) { return 1; }
static uint32_t sc64aux_pi_reset_count(void) { return 0; }
static void data_cache_hit_writeback_invalidate(void *,unsigned);
static void dma_read_raw_async(void *,unsigned,unsigned);
static bool cart_irq, pi_irq;
static uint32_t pi_status;
static void set_CART_interrupt(bool v) { cart_irq=v; }
static void set_PI_interrupt(bool v) { pi_irq=v; }
#include "v8_image_c.h"

static struct v8_image_c ctx;
static _Alignas(64) uint8_t landing[V8C_MAX*512];
static _Alignas(64) uint8_t decoder[0x19a00];
static uint8_t out[70000];
static uint32_t tuple, mode, arg0, arg1, sector, staged, posted, consumed, ticks;
static unsigned command, busy_reads, read_delay, select_delay;
static bool lock, clean, status_error, expect_direct;
static enum { NORMAL, BAD_INIT, BAD_SD, NO_ARM, NO_BUSY, PI_ERROR, STUCK,
              NO_RESTORE, NO_RELEASE, NO_DISARM } fault;
static jmp_buf retained;
#ifdef V8C_ENABLE_PACKED
#include "v8_image_c_ahead.h"
#include "v8_image_c_list.h"
#ifdef V8C_AHEAD_SLOT
#define V8C_TEST_SLOT
static uint32_t slot_source, slot_lba, slot_count, slot_key;
static inline uint32_t v8c_ahead_slot_key(struct v8_image_c *c, uint32_t lba,
                                           uint32_t sectors, uint32_t source) {
    return c==&ctx && source==slot_source && lba==slot_lba && sectors==slot_count ? slot_key : 0;
}
#endif
static unsigned ring[32],head,tail,concurrent;
static bool list_on,stalled;
#endif

static uint32_t v8c_clock(void) {
    ++ticks;
    if (pi_status==2) pi_status=0;
    if (pi_status==1 && fault!=STUCK) pi_status=8;
    return ticks;
}
static uint32_t v8c_tuple(void) { return tuple; }
static bool v8c_pi_enabled(void) { return pi_irq; }
static bool v8c_landing(void *dst,uint32_t n) {
    uintptr_t addr=(uintptr_t)dst;
    return n<=sizeof landing && (dst==landing ||
        (!(addr&15) && addr>=(uintptr_t)decoder && addr-(uintptr_t)decoder<=sizeof decoder-n));
}
static _Noreturn void v8c_retain(struct v8_image_c *c,uint32_t code) {
    assert(!c->quiesced);
    longjmp(retained,(int)code);
}
static void v8c_tune(uint32_t v) {
    assert(!cart_irq && !pi_irq && !(pi_status&7));
    assert(mode==0x5b06 || (v==V8C_BOOT && tuple==V8C_BOOT && fault==NO_ARM));
    if (v!=V8C_BOOT || fault!=NO_RESTORE) tuple=v;
}
static uint32_t v8c_read(uint32_t a) {
    assert(tuple==V8C_BOOT && !cart_irq && !pi_irq);
    switch(a) {
    case V8C_CMD:
        if (busy_reads) {
            --busy_reads;
            return command | 0x80000000u;
        }
        return command | (status_error ? 0x40000000u : 0);
    case V8C_ARG1: return arg1;
    case V8C_MODE: return mode<<16;
    case V8C_LIST:
#ifdef V8C_ENABLE_PACKED
        if (list_on) {
            if (!stalled) head=tail;
            return V8L_ON|(head<<16)|tail|(head!=tail ? V8L_BUSY : 0);
        }
        return 0;
    case V8L_GATE+V8L_PAGE: case V8L_UP-4: case V8L_UP+V8L_PAGE:
#endif
        return 0;
    default: assert(a==V8C_CART-4 || a==V8C_CART+sizeof landing); return 0xa55a;
    }
}
static void v8c_write(uint32_t a,uint32_t v) {
    assert(tuple==V8C_BOOT && !cart_irq && !pi_irq);
    assert(!busy_reads);
#ifdef V8C_ENABLE_PACKED
    if (a==V8C_LIST) {
        assert(lock && mode==0x5b06 && head==tail);
        assert((list_on && !v) || (!list_on && v==0x5353));
        list_on=!!v;
        head=tail=0;
        return;
    }
    if (a>=V8L_RING && a<V8L_RING+128) {
        assert(list_on && !tail);
        ring[(a-V8L_RING)/4]=v;
        return;
    }
    if (a==V8L_TAIL) {
        assert(list_on && head==tail && v==tail+1 && v<=8);
        assert(ring[4*tail]==(111*16+5) && ring[4*tail+2]==57344);
        assert(ring[4*tail+1]==((tail&1)?V8L_UP:V8L_GATE)-0x10000000);
        assert(ring[4*tail+3]==V8C_PACKED_FIRST+112*tail);
        tail=v;
        return;
    }
#endif
    if (a==V8C_MODE) {
        assert(v==0x53430006 || v==0x53430000);
        if ((v&6) && fault!=NO_ARM) mode=0x5b06;
        if (!(v&6) && fault!=NO_DISARM) mode=0x5b00;
    } else if (a==V8C_ARG0) arg0=v;
    else if (a==V8C_ARG1) arg1=v;
    else {
        assert(a==V8C_CMD && mode==0x5b00);
        command=v;
        busy_reads=v=='I' ? select_delay : v=='s' ? read_delay : 0;
        status_error=false;
        switch(v) {
        case 'c': arg1=arg0==1 ? 4 : 0; break;
        case 'i':
            if (arg1==1) { lock=true; status_error=fault==BAD_INIT; }
            else if (arg1==2) { assert(lock); arg1=15; }
            else { assert(arg1==0 && lock); status_error=fault==NO_RELEASE; lock=status_error; }
            break;
        case 'I': assert(lock && !staged); sector=arg0; break;
        case 's':
#ifdef V8C_TEST_SLOT
            if (slot_source) assert(lock && arg0==slot_source && arg1==slot_count && sector==slot_lba);
            else
#endif
            assert(lock && arg0==V8C_CART && v8c_admitted(sector,arg1));
            ++posted;
            if (fault==BAD_SD) status_error=true;
            else staged=arg1;
            break;
        default: assert(false);
        }
    }
}
static void data_cache_hit_writeback_invalidate(void *p,unsigned n) {
#ifdef V8C_ENABLE_PACKED
    if (list_on) {
        assert(p==decoder && n==V8L_VALID && !clean);
        clean=true;
        return;
    }
#endif
    assert(v8c_landing(p,n) && n==staged*512 && !clean);
    clean=true;
}
static uint8_t pattern(uint32_t pos) { return (uint8_t)((pos*17u)^(pos>>9)); }
static void dma_read_raw_async(void *p,unsigned src,unsigned n) {
#ifdef V8C_ENABLE_PACKED
    if (list_on) {
        unsigned i=consumed++;
        assert(lock && clean && !cart_irq && !pi_irq && tuple==V8C_PWD0 && mode==0x5b06);
        assert(head>2*(i/4)+(i&1) && tail==2*(i/4)+2);
        assert(p==decoder && n==V8L_VALID);
        assert(src==((i&1)?V8L_UP:V8L_GATE)+((i>>1)&1)*28672);
        if (head!=tail) { assert(!(i&3)); ++concurrent; }
        clean=false;
        pi_status=1;
        return;
    }
#endif
    assert((p!=landing)==expect_direct);
    assert(lock && clean && src==V8C_CART && v8c_landing(p,n) && n==staged*512 &&
           tuple==V8C_PWD0 && mode==0x5b06 && !cart_irq && !pi_irq);
    for (unsigned i=0;i<n;i++) ((uint8_t *)p)[i]=pattern((sector-V8C_FIRST)*512+i);
    ++consumed;
    staged=0;
    clean=false;
    pi_status=fault==PI_ERROR ? 4 : fault==NO_BUSY ? 0 : 1;
}
static void reset_mock(unsigned scenario) {
    command=busy_reads=read_delay=select_delay=0;
    memset(&ctx,0,sizeof ctx);
    mode=0x5b00;
    tuple=V8C_BOOT;
    fault=scenario;
    cart_irq=pi_irq=true;
    lock=clean=status_error=false;
    pi_status=posted=consumed=staged=0;
}
static void transfer(uint32_t start,size_t n) {
    memset(out,0xea,sizeof out);
    assert(!v8_staged_read_at(start,out+1,n));
    assert(out[0]==0xea && out[1+n]==0xea);
    for (size_t i=0;i<n;i++) assert(out[1+i]==pattern(start+i));
}
static void test_read(void) {
    reset_mock(NORMAL);
    struct v8_staged_extent span={0,V8C_FIRST,V8C_COUNT};
    struct v8_staged_file f={.file_bytes=239386336,.extents=&span,.extent_count=1,
        .scratch=landing,.scratch_bytes=sizeof landing,.max_sectors=128,
        .context=&ctx,.read_sectors=v8_image_c_read_sectors};
    assert(!v8_image_c_begin(&ctx) && !v8_staged_bind(&f));
    transfer(0,1024);
    transfer(511,67501);
    transfer(239386335,1);
    assert(sector==16135775 && consumed==4 && posted==4 && ctx.calls==4);
    assert(v8_staged_read_at(239386335,out,2));
    assert(!v8_image_c_finish(&ctx) && ctx.quiesced && !v8_staged_unbind(ctx.quiesced));
    assert(!lock && tuple==V8C_BOOT && mode==0x5b00 && pi_irq && cart_irq);
}
static void failure(unsigned which,unsigned expected) {
    reset_mock(which);
    int reason=setjmp(retained);
    if (reason) {
        assert(reason==(int)expected && !ctx.quiesced && !cart_irq && !pi_irq);
        return;
    }
    if (!v8_image_c_begin(&ctx)) {
        int rc=v8_image_c_read_sectors(&ctx,V8C_FIRST,1,landing);
        if (!expected) {
            assert(rc && v8_image_c_read_sectors(&ctx,V8C_FIRST,1,landing));
            assert(posted==1);
        }
    }
    int done=v8_image_c_finish(&ctx);
    assert(!expected && done && ctx.quiesced && !lock && pi_irq && cart_irq);
}
static void test_ranges(void) {
    assert(!v8c_admitted(V8C_FIRST,0) && !v8c_admitted(UINT32_MAX,2));
    assert(v8c_admitted(16135775,1) && !v8c_admitted(16135775,2));
    assert(!v8c_admitted(16136447,2) && !v8c_admitted(16616489,2));
    assert(!v8c_admitted(16616490,1) && !v8c_admitted(16136448,129));
#ifdef V8C_ENABLE_PACKED
    assert(v8c_admitted(16136448,128) && v8c_admitted(16616489,1));
    reset_mock(NORMAL);
    struct v8_staged_extent a={0,15668224,467552},b={0,16136448,480042};
    struct v8_staged_file native={.file_bytes=239386336,.extents=&a,.extent_count=1,
        .scratch=landing,.scratch_bytes=sizeof landing,.max_sectors=128,
        .context=&ctx,.read_sectors=v8_image_c_read_sectors};
    struct v8_staged_file packed=native;
    packed.file_bytes=245781504;
    packed.extents=&b;
    assert(!v8_image_c_begin(&ctx) && !v8_staged_bind_pair(&native,&packed));
    transfer(239386335,1);
    assert(!v8_staged_read_packed_at(0,out,65536) && sector==16136448);
    assert(!v8_staged_read_packed_at(245781503,out,1) && sector==16616489);
    assert(out[0]==pattern((sector-V8C_FIRST)*512+511));
    transfer(0,1024);
    assert(consumed==4 && posted==4 && ctx.calls==4);
    assert(!v8_image_c_finish(&ctx) && ctx.quiesced && !v8_staged_unbind(ctx.quiesced));
#else
    assert(!v8c_admitted(16136448,1) && !v8c_admitted(16616489,1));
#endif
}
static void test_direct(void) {
    reset_mock(NORMAL);
    struct v8_staged_extent span={0,V8C_FIRST,V8C_COUNT};
    struct v8_staged_file f={.file_bytes=239386336,.extents=&span,.extent_count=1,
        .scratch=landing,.scratch_bytes=sizeof landing,.max_sectors=V8C_MAX,
        .context=&ctx,.read_sectors=v8_image_c_read_sectors};
    struct v8_staged_grant grant={.base=decoder,.bytes=sizeof decoder};
    assert(!v8_image_c_begin(&ctx) && !v8_staged_bind_direct(&f,&grant));
    expect_direct=true;
    assert(!v8_staged_read_at(0,decoder,sizeof decoder));
    assert(consumed==(205+V8C_MAX-1)/V8C_MAX);
    for (unsigned i=0;i<sizeof decoder;i++) assert(decoder[i]==pattern(i));
    memset(decoder,0xa7,512);
    assert(!v8_staged_read_at(512,decoder+512,sizeof decoder-512));
    for (unsigned i=0;i<sizeof decoder;i++) assert(decoder[i]==(i<512?0xa7:pattern(i)));
    assert(consumed==posted && posted==2*((205+V8C_MAX-1)/V8C_MAX));
    expect_direct=false;
    assert(!v8_image_c_finish(&ctx) && ctx.quiesced && !v8_staged_unbind(ctx.quiesced));
}
#ifdef V8C_ENABLE_PACKED
static void test_list(unsigned scenario) {
    reset_mock(NORMAL);
    concurrent=head=tail=0;
    list_on=stalled=false;
    struct v8c_list s={0};
    uint32_t lba[8];
    for (unsigned j=0;j<8;j++) lba[j]=V8C_PACKED_FIRST+112*j;
    assert(!v8_image_c_begin(&ctx));
    if (scenario==4) {
        lba[7]--;
        assert(v8c_list_begin(&s,&ctx,decoder,lba,true) && !list_on);
        assert(v8_image_c_finish(&ctx) && ctx.quiesced);
        return;
    }
    assert(!v8c_list_begin(&s,&ctx,decoder,lba,scenario!=0));
    for (unsigned i=0;i<16;i++) {
        unsigned sector=lba[2*(i/4)+(i&1)]+56*((i>>1)&1);
        assert(!v8c_list_read(&s,sector,decoder));
        if (scenario>=2) {
            assert(tail==2 && head==1);
            assert(v8c_list_read(&s,sector,decoder)); /* wrong logical band */
            stalled=scenario==3;
            int code=setjmp(retained);
            if (code) {
                assert(code==141 && stalled && list_on && head!=tail && lock && !cart_irq && !pi_irq);
                return;
            }
            assert(v8c_list_finish(&s) && s.handback && !list_on && !stalled);
            assert(v8_image_c_finish(&ctx) && ctx.quiesced);
            return;
        }
    }
    assert(!v8c_list_finish(&s) && s.handback && !list_on && consumed==16);
    assert(concurrent==(scenario ? 4 : 0));
    assert(!v8_image_c_finish(&ctx) && ctx.quiesced);
}
#endif
#ifdef V8C_ENABLE_PACKED
static void test_ahead(unsigned scenario, int reason) {
    const unsigned lba=V8C_PACKED_FIRST+512;
    reset_mock(NORMAL);
    memset(&v8c_ahead,0,sizeof v8c_ahead);
    assert(!v8_image_c_begin(&ctx));
    v8c_ahead_expect(&ctx,V8C_FIRST,1); /* ordinary reader, no pending key */
    int caught=setjmp(retained);
    if (caught) {
        assert(caught==reason && lock && !ctx.quiesced && !consumed);
        return;
    }
    unsigned n=scenario==13 || scenario==15 ? 37 : scenario==14 || scenario==16 ? 53 : 56;
    bool reject=scenario==1 || scenario==17;
#ifndef V8C_AHEAD_DOWN
    reject=reject || n!=56;
#endif
    if (reject) {
        assert(v8c_ahead_submit(&ctx,scenario==1 ? V8C_FIRST : lba,scenario==17 ? 52 : n)<0 && !posted);
        assert(!v8c_ahead_pending() && v8_image_c_finish(&ctx)<0 && ctx.quiesced);
        return;
    }
    select_delay=3;
    read_delay=scenario==2 ? 0 : 4;
    ticks=UINT32_MAX-60u;
    assert(!v8c_ahead_submit(&ctx,lba,n));
    assert(v8c_ahead_pending() && sector==lba && staged==n && posted==1 && busy_reads==read_delay);
    assert(ctx.stages==0 && !ctx.select_ticks && !ctx.sd_ticks && !clean);
    switch (scenario) {
    case 3: v8c_ahead_join(&ctx,lba+1,56); break;
    case 4: v8c_ahead_join(&ctx,lba,55); break;
    case 5: v8c_ahead_submit(&ctx,lba,56); break;
    case 6: v8c_ahead_finish(&ctx); break;
    case 7: command='I'; break;
    case 8: busy_reads=0; status_error=true; break;
    case 9: ticks=v8c_ahead.posted+TICKS_FROM_MS(6500); break;
    case 10: ++ctx.epoch; break;
    case 11: busy_reads=0; assert(v8c_ahead_poll(&ctx)); busy_reads=1; break;
    case 12: tuple=V8C_PWD0; break;
    case 15: v8c_ahead_join(&ctx,lba,53); break;
    case 16: v8c_ahead_expect(&ctx,lba,56); break;
    default:
        assert(v8c_ahead_poll(&ctx)==(scenario==2));
        ticks+=1000; /* consumer time is outside the reader */
        assert(v8c_ahead_pending() && !ctx.stages && !ctx.sd_ticks);
    }
    assert(!v8c_ahead_join(&ctx,lba,n));
    assert(!reason && !busy_reads && !v8c_ahead_pending() && ctx.stages==1);
    assert(ctx.sd_ticks && ctx.sd_ticks<1000 && !ctx.armed && !consumed);
    v8c_ahead_finish(&ctx);
    /* The helper stops at SDRAM readiness. Finish cannot claim a PI read. */
    assert(v8_image_c_finish(&ctx)<0 && ctx.failure==10 && !lock);
}

#ifdef V8C_TEST_SLOT
static void test_slot(unsigned scenario, int reason) {
    reset_mock(NORMAL);
    memset(&v8c_ahead,0,sizeof v8c_ahead);
    slot_source=0;
    assert(!v8_image_c_begin(&ctx));
    if (scenario!=1)
        assert(!v8_image_c_read_sectors(&ctx,V8C_PACKED_FIRST,56,landing));
    unsigned initial=posted;
    slot_lba=V8C_PACKED_FIRST+1024;
    slot_source=0x10100800u+28672;
    slot_count=56;
    slot_key=0x02030701u;
    read_delay=3;
    int caught=setjmp(retained);
    if (caught) {
        assert(reason && reason==caught && lock && !ctx.quiesced && consumed==initial);
        assert(v8c_ahead_pending() && posted==initial+1);
        return;
    }
    switch (scenario) {
    case 2: slot_source=V8C_CART; break;
    case 3: slot_source=0x11fffe00u; break; /* straddles scratch */
    case 4: slot_source=0xfffffe00u; break;
    case 5: slot_source+=4; break;
    case 6: slot_key=0; break;
    case 7: --slot_key; break; /* synchronous first gate */
    case 8: slot_key+=15; slot_count=53; break; /* synchronous first down */
    case 9: slot_key+=16; break; /* 56 sectors for down */
    case 10: slot_key-=0x1000000u; break; /* cold */
    case 11: slot_key+=27; break;
    case 12: slot_key+=16; slot_count=37; break;
    case 13: slot_key+=26; slot_count=53; read_delay=0; break;
    }
    int rc=v8c_ahead_submit_slot(&ctx,slot_lba,slot_count,slot_source);
    bool reject=scenario>=1 && scenario<=11;
#ifndef V8C_AHEAD_DOWN
    reject=reject || slot_count!=56;
#endif
    if (reject) {
        assert(rc && posted==initial && !v8c_ahead_pending() && ctx.failure==213);
        assert(v8_image_c_finish(&ctx) && ctx.quiesced && !lock);
        return;
    }
    assert(!rc && posted==initial+1 && ctx.stages==initial);
    v8c_ahead_expect_slot(&ctx,slot_lba,slot_count,slot_source);
    if (scenario==14) v8c_ahead_join_slot(&ctx,slot_lba,slot_count,slot_source);
    if (scenario==15) v8c_ahead_submit(&ctx,slot_lba,56);
    if (scenario==16) v8c_ahead_finish(&ctx);
    if (scenario==17) status_error=true;
    while (!v8c_ahead_poll(&ctx)) {}
    assert(!busy_reads && v8c_ahead_pending() && ctx.stages==initial);
    switch (scenario) {
    case 18: v8c_ahead_join(&ctx,slot_lba,slot_count); break;
    case 19: slot_source+=512; break;
    case 20: ++slot_key; break;
    case 21: ++slot_lba; break;
    case 22: slot_count=53; break;
    case 23: ++ctx.epoch; break;
    case 24: slot_key+=0x1000000u; break;
    case 25: slot_key+=256; break;
    case 26: busy_reads=1; break;
    }
    assert(!v8c_ahead_join_slot(&ctx,slot_lba,slot_count,slot_source));
    assert(!reason && ctx.stages==initial+1 && !v8c_ahead_pending() && consumed==initial);
    /* No PI is simulated after the claim, so no successful handback. */
    assert(v8_image_c_finish(&ctx) && ctx.failure==10 && ctx.quiesced);
}
#endif

#include "../tinybrain_staged_native/resident.inc"
#if defined(V8C_ATTENTION_PI) && V8C_ATTENTION_PI
/* Synthetic non-adjacent file extents. Exercise the production cart layout
 * independently of the manifest generator. */
#define TEST_RQ_PI
#define RQ_BASE (V8C_PACKED_FIRST+40890u)
#define RQ_FOUR(i) RQ_BASE+(i)*128u, RQ_BASE+((i)+1)*128u, RQ_BASE+((i)+2)*128u, RQ_BASE+((i)+3)*128u
#define RQ_SIXTEEN(i) RQ_FOUR(i), RQ_FOUR((i)+4), RQ_FOUR((i)+8), RQ_FOUR((i)+12)
#define RQ_LAYER(i) RQ_SIXTEEN((i)*32), RQ_SIXTEEN((i)*32+16)
#define RQ_DEPLOYED_LBAS RQ_LAYER(0), RQ_LAYER(1), RQ_LAYER(2), RQ_LAYER(3), \
    RQ_LAYER(4), RQ_LAYER(5), RQ_LAYER(6), RQ_LAYER(7), RQ_LAYER(8), RQ_LAYER(9), RQ_LAYER(10), RQ_LAYER(11)
#include "../tinybrain_staged_native/resident_attention.inc"
static unsigned expected_source, expected_bytes;
#endif
static uint32_t hp_clock(void) { return ++ticks; }
static void hp_dma(void *dst,unsigned source,unsigned bytes) {
    assert(clean && !staged && lock && !cart_irq && !pi_irq);
    assert(tuple==V8C_PWD0 && mode==0x5b06);
#ifdef TEST_RQ_PI
    if (owner==3) {
        assert(source==expected_source && bytes==expected_bytes);
    } else
#endif
    {
        assert(source==RH_CART+rh.visited*65536u);
        assert(bytes==(rh.visited==307 ? 45568u : 65536u));
    }
    for (unsigned j=0;j<bytes;++j) ((uint8_t *)dst)[j]=pattern(source+j);
    clean=false;
    ++consumed;
    pi_status=fault==PI_ERROR ? 4 : fault==NO_BUSY ? 0 : 1;
}
static void hp_cache(void *dst,unsigned bytes) {
    assert(v8c_landing(dst,bytes) && !clean && !pi_status && tuple==V8C_BOOT);
    clean=true;
}
/* Allow the test to choose whether PI completes during the consumer.
 * The idle loop still uses the ordinary status-advancing mock clock. */
#define v8c_clock hp_clock
#define dma_read_raw_async hp_dma
#define data_cache_hit_writeback_invalidate hp_cache
#include "v8_image_c_head_pi.h"
#undef data_cache_hit_writeback_invalidate
#undef dma_read_raw_async
#undef v8c_clock

static void test_head_pi(unsigned scenario, int reason) {
    reset_mock(NORMAL);
#ifdef TEST_RQ_PI
    owner=9;
#endif
    memset(&v8c_hp,0,sizeof v8c_hp);
    memset(&rh,0,sizeof rh);
    rh.phase=2;
    rh.filled=308;
    assert(!v8_image_c_begin(&ctx));
    int caught=setjmp(retained);
    if (caught) {
        assert(caught==reason && lock && !ctx.quiesced && !ctx.calls && v8c_hp_pending());
        return;
    }
    if (scenario>=1 && scenario<=4) {
        if (scenario==1) rh.phase=1;
        if (scenario==2) --rh.filled;
        assert(v8c_hp_start(&ctx,RH_LBA,scenario==3 ? 89 : 128,
                            RH_CART+(scenario==4 ? 512 : 0),landing)<0);
        assert(!v8c_hp_pending() && !consumed && !ctx.armed && tuple==V8C_BOOT);
        return;
    }
    if (scenario==5) fault=NO_ARM;
    if (scenario==6) fault=NO_BUSY;
    if (scenario==7) fault=PI_ERROR;
    ticks=UINT32_MAX-100;
    for (unsigned i=0;i<308;++i) {
        unsigned n=i==307 ? 89 : 128, lba=RH_LBA+i*128, source=RH_CART+i*65536;
        uint8_t *dst=i%2 ? landing : decoder+16;
        memset(dst,0xaa,65536);
        uint64_t prior=ctx.pi_ticks;
        assert(!v8c_hp_start(&ctx,lba,n,source,dst));
        assert(v8c_hp_pending() && ctx.armed==i+1 && ctx.calls==i && ctx.restored==i);
        assert(tuple==V8C_PWD0 && !posted && pi_status==1 && rh.visited==i);
        switch (scenario) {
        case 8: v8c_hp_start(&ctx,lba,n,source,dst); break;
        case 9: v8c_hp_finish(&ctx); break;
        case 10: ++lba; break;
        case 11: n=89; break;
        case 12: source+=512; break;
        case 13: dst=landing; break;
        case 14: fault=STUCK; break;
        case 15: fault=NO_RESTORE; break;
        case 16: fault=NO_DISARM; break;
        case 17: ++ctx.epoch; break;
        case 18: pi_status=4; break;
        }
        ticks+=1000;
        if (i%2) pi_status=8;
        assert(!v8c_hp_join(&ctx,lba,n,source,dst));
        assert(!reason && !v8c_hp_pending() && tuple==V8C_BOOT && mode==0x5b00);
        assert(ctx.calls==i+1 && ctx.restored==i+1 && rh.visited==i);
        assert(v8c_hp.busy==!(i%2) && v8c_hp.wait>0 && v8c_hp.span>1000);
        assert(ctx.pi_ticks-prior>=v8c_hp.wait && ctx.pi_ticks-prior<1000);
        rh_publish(true,n*512);
        assert(dst[0]==pattern(source) && dst[n*512-1]==pattern(source+n*512-1));
        if (n==89) assert(dst[n*512]==0xaa && dst[65535]==0xaa);
    }
    assert(rh.hits==308 && rh.hit_bytes==20165120 && ctx.sectors==RH_N && !ctx.stages);
    v8c_hp_finish(&ctx);
}
#ifdef TEST_RQ_PI
static void test_attention_pi(unsigned scenario) {
    reset_mock(NORMAL);
    memset(&v8c_hp,0,sizeof v8c_hp);
    memset(&rq,0,sizeof rq);
    rh.phase=2;
    rh.filled=308;
    rh.visited=0;
    rq.filled=RQ_BANDS;
    owner=3;
    assert(!v8_image_c_begin(&ctx));
    int reason=setjmp(retained);
    if (reason) {
        assert(scenario>=9 && reason==227 && v8c_hp_pending() && lock && !ctx.quiesced);
        assert(ctx.armed==1 && !ctx.restored && !ctx.calls && tuple==V8C_PWD0);
        return;
    }
    if (scenario && scenario<9) {
        unsigned lba=RQ_BASE, n=56, source=RQ_CART;
        switch (scenario) {
        case 1: rh.phase=1; rq.filled=0; break;
        case 2: --rq.filled; break;
        case 3: lba+=128; break;
        case 4: n=102; break;
        case 5: source+=512; break;
        case 6: owner=7; break;
        case 7: owner=9; break;
        case 8: lba=RH_LBA; n=128; source=RH_CART; break;
        }
        assert(v8c_hp_start(&ctx,lba,n,source,landing)<0);
        assert(!ctx.armed && !consumed && !v8c_hp_pending() && tuple==V8C_BOOT);
        return;
    }
    expected_source=RQ_CART;
    for (unsigned i=0;i<RQ_BANDS;i++) {
        unsigned lba=RQ_BASE+i*128u, n=i%32>=16 && i%32<20 ? 102 : 56;
        uint8_t *dst=i%2 ? decoder+16 : landing;
        expected_bytes=n*512;
        dst[expected_bytes]=0x5a;
        assert(!v8c_hp_start(&ctx,lba,n,expected_source,dst));
        assert(v8c_hp_pending() && rq.visited==i && ctx.calls==i);
        if (scenario==9) ++rq.visited;
        if (scenario==10) owner=9;
        if (scenario==11) --rq.filled;
        if (i%2) pi_status=8;
        assert(!v8c_hp_join(&ctx,lba,n,expected_source,dst));
        assert(!scenario && !v8c_hp_pending() && tuple==V8C_BOOT && mode==0x5b00);
        assert(rq.visited==i && v8c_hp.busy==!(i%2));
        assert(dst[0]==pattern(expected_source) && dst[expected_bytes]==0x5a);
        ++rq.visited;
        expected_source+=expected_bytes;
    }
    assert(expected_source==RQ_END && !rh.visited && !ctx.stages && !posted);
    assert(ctx.calls==384 && ctx.armed==384 && ctx.restored==384 && ctx.sectors==23712);
    v8c_hp_finish(&ctx);
}
#endif
#endif

int main(void) {
    test_direct();
    test_ranges();
    test_read();
    for (unsigned i=0;i<4;i++) {
        reset_mock(NORMAL);
        assert(!v8_image_c_begin(&ctx));
        assert(v8_image_c_read_sectors(&ctx,i==0?V8C_FIRST-1:i==1?V8C_FIRST+V8C_COUNT:V8C_FIRST,
                                       i==2?V8C_MAX+1:1,i==3?landing+1:landing));
        assert(!posted && v8_image_c_finish(&ctx) && ctx.quiesced);
    }
    failure(BAD_INIT,0); failure(BAD_SD,0); failure(NO_ARM,0); failure(NO_BUSY,0);
    failure(PI_ERROR,113); failure(STUCK,101); failure(NO_RESTORE,108);
    failure(NO_RELEASE,111); failure(NO_DISARM,109);
    puts("PASS native adapter, aligned staging, EOF, split, mapping bounds, drained and retained faults");
#ifdef V8C_ENABLE_PACKED
    for (unsigned i=0;i<5;i++) test_list(i);
    puts("PASS grouped pages, serial, overlap, pending-HEAD drain, retention, malformed run");
    const int reasons[]={0,0,0,210,210,212,218,216,216,217,211,217,211,0,0,210,210,0};
    for (unsigned i=0;i<sizeof reasons/sizeof *reasons;++i) test_ahead(i,reasons[i]);
    puts("PASS ordinary ahead busy/ready, exposed wait, mismatch, timeout and custody");
    const int hp_reasons[]={0,0,0,0,0,224,226,226,220,220,227,227,227,227,101,229,230,230,228};
    for (unsigned i=0;i<sizeof hp_reasons/sizeof *hp_reasons;++i) test_head_pi(i,hp_reasons[i]);
    puts("PASS resident head PI full scan, alternating release, tail, counters and retained faults");
#ifdef TEST_RQ_PI
    for (unsigned i=0;i<=11;i++) test_attention_pi(i);
    puts("PASS hot Q/K/V/O PI, alternating landings, exact source, cold rejection and fault custody");
#endif
#ifdef V8C_TEST_SLOT
    const int slot_reasons[]={0,0,0,0,0,0,0,0,0,0,0,0,0,0,215,212,218,216,
                              210,210,210,210,210,211,210,210,217};
    for (unsigned i=0;i<sizeof slot_reasons/sizeof *slot_reasons;++i)
        test_slot(i,slot_reasons[i]);
    puts("PASS replacement slot post, exact claim, guard exclusions and retained faults");
#endif
#endif
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
