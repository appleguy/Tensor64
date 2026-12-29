/* Register-level test for two alternating, nonresident ordinary pages.
 * The generated guest separately exercises the actual PI reader. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <setjmp.h>

#define V8C_HOST_TEST
#define V8C_ENABLE_PACKED
#define TICKS_FROM_MS(n) ((uint32_t)(n))
#define MEMORY_BARRIER() ((void)0)
#define C0_INTERRUPT_CART 1u
#define C0_STATUS() 0u
#define PI_STATUS (&pi_status)
static uint32_t pi_status, ticks, tuple, epoch, cmd, arg0, arg1, busy, delay;
static uint32_t posted, polls, guard, flags, mode, fills[2], selected;
static bool hp;
static jmp_buf retained;
struct v8_image_c;
static _Noreturn void v8c_retain(struct v8_image_c *, uint32_t);
static uint32_t v8c_read(uint32_t);
static void v8c_write(uint32_t, uint32_t);
static uint32_t v8c_clock(void) { return ++ticks; }
static uint32_t v8c_tuple(void) { return tuple; }
static void v8c_tune(uint32_t value) { tuple=value; }
static uint32_t sc64aux_pi_reset_count(void) { return epoch; }
static bool v8c_hp_pending(void) { return hp; }
static bool v8c_pi_enabled(void) { return false; }
static bool sc64aux_ready(void) { return true; }
#define set_CART_interrupt(x) ((void)(x))
#define set_PI_interrupt(x) ((void)(x))
#define v8c_landing(p,n) ((p)!=NULL)
#define data_cache_hit_writeback_invalidate(p,n) ((void)(p),(void)(n))
#define dma_read_raw_async(p,s,n) assert(false)
#include "v8_image_c.h"
#include "v8_image_c_ahead.h"
#include "v8_image_c_pages.h"

static struct v8_image_c ctx;
static _Noreturn void v8c_retain(struct v8_image_c *c, uint32_t code)
{
    assert(c==&ctx && c->active && !c->quiesced);
    c->failure=code;
    longjmp(retained,1);
}

static uint32_t v8c_read(uint32_t addr)
{
    assert(tuple==V8C_BOOT && !pi_status);
    if (addr==V8C_CMD) {
        ++polls;
        if (busy) { --busy; return cmd|0x80000000u; }
        return cmd|flags;
    }
    if (addr==V8C_MODE) return mode;
    assert(!busy);
    if (addr==V8C_LIST) return 0;
    if (addr==V8C_ARG1) return arg1;
    if (addr==V8C_PAGE_B+V8C_PAGE_BYTES) return guard;
    assert(addr==V8C_CART-4 || addr==V8C_CART+65536 || addr==V8C_PAGE_B-4);
    return 42;
}

static void v8c_write(uint32_t addr, uint32_t value)
{
    assert(tuple==V8C_BOOT && !pi_status);
    if (addr==V8C_MODE) {
        assert(value==0x53430006 || value==0x53430000);
        mode=0x5b000004u|((value&7u)<<16);
        return;
    }
    assert(!busy && mode>>16==0x5b00);
    if (addr==V8C_ARG0) arg0=value;
    else if (addr==V8C_ARG1) arg1=value;
    else {
        assert(addr==V8C_CMD);
        cmd=value;
        if (cmd=='I') { selected=arg0; busy=2; }
        else if (cmd=='s') {
            assert(arg0==V8C_CART || arg0==V8C_PAGE_B);
            assert(v8c_admitted(selected,arg1));
            fills[arg0==V8C_PAGE_B]=selected;
            ++posted;
            busy=delay;
        } else if (cmd=='i') arg1=7;
        else assert(cmd=='c');
    }
}

static void start(void)
{
    ctx=(struct v8_image_c){0};
    v8c_pages.owner=NULL;
    v8c_pages.state=V8P_EMPTY;
    v8c_pages.pending.key=0;
    v8c_pages.held.key=0;
    mode=0x5b000000u;
    tuple=V8C_BOOT;
    cmd=flags=busy=guard=posted=pi_status=epoch=0;
    hp=false;
    delay=3;
    assert(!v8_image_c_begin(&ctx));
    v8c_pages_begin(&ctx);
}

enum { KEY=0x01020b00u, LBA=V8C_PACKED_FIRST+18000 };
static void wave(unsigned first, unsigned n, bool early)
{
    unsigned end=first==0 ? 16 : 28;
    uint32_t base=LBA+first*n;
    v8c_pages_submit(&ctx,KEY+first,base,n,0);
    for (unsigned i=first;i<end;i++) {
        uint32_t lba=LBA+i*n, key=KEY+i;
        bool next=i+1<end;
        v8c_pages_ready(&ctx,key,lba,n,i&1);
        if (early && next) v8c_pages_submit(&ctx,key+1,lba+n,n,1-(i&1));
        uint32_t before=polls;
        uint32_t source=v8c_pages_claim(&ctx,key,lba,n);
        assert(source==((i&1) ? V8C_PAGE_B : V8C_CART) && fills[i&1]==lba);
        assert(v8c_pages_pending()==(early && next));
        v8c_poke(&ctx,V8C_MODE,0x53430006);
        ++ctx.armed;
        v8c_tune(V8C_PWD0);
        pi_status=1;
        assert(!next || !early || !delay || busy);
        pi_status=0;
        v8c_tune(V8C_BOOT);
        ctx.last_mode=v8c_peek(&ctx,V8C_MODE);
        v8c_poke(&ctx,V8C_MODE,0x53430000);
        ++ctx.restored;
        ++ctx.calls;
        v8c_pages_join(&ctx,key);
        assert(polls==before);
        if (!early && next) v8c_pages_submit(&ctx,key+1,lba+n,n,1-(i&1));
        v8c_pages_release(&ctx,key);
    }
    assert(!v8c_pages_live());
}

#define EXPECT(code, action) do { \
    if (!setjmp(retained)) { action; assert(false); } \
    assert(ctx.failure==(code) && ctx.acquired && v8c_pages.owner==&ctx); \
    ctx.failure=0; /* reset the mock between independent fault injections */ \
} while (0)

int main(void)
{
    for (unsigned early=0;early<2;early++) {
        start();
        ticks=UINT32_MAX-8;
        wave(0,56,early);
        wave(16,37,early);
        delay=0;
        wave(16,53,early);
        assert(posted==40 && ctx.stages==40 && ctx.calls==40 && ctx.sd_ticks);
        v8c_pages_finish(&ctx);
        assert(!v8_image_c_finish(&ctx) && ctx.quiesced);
    }
    start();
    EXPECT(241,v8c_pages_submit(&ctx,KEY,LBA,53,0));
    EXPECT(241,v8c_pages_submit(&ctx,KEY,LBA,56,1));
    EXPECT(241,v8c_pages_submit(&ctx,KEY,V8C_FIRST,56,0));
    EXPECT(242,v8c_pages_submit(&ctx,KEY+2,LBA,56,0));
    assert(!posted);
    v8c_pages_submit(&ctx,KEY,LBA,56,0);
    EXPECT(244,v8c_pages_ready(&ctx,KEY,LBA+1,56,0));
    flags=0x40000000u;
    EXPECT(245,v8c_pages_ready(&ctx,KEY,LBA,56,0));
    assert(v8c_pages_pending());
    start();
    v8c_pages_submit(&ctx,KEY,LBA,56,0);
    ticks+=6500;
    EXPECT(245,v8c_pages_ready(&ctx,KEY,LBA,56,0));
    start();
    v8c_pages_submit(&ctx,KEY,LBA,56,0);
    v8c_pages_ready(&ctx,KEY,LBA,56,0);
    EXPECT(242,v8c_pages_submit(&ctx,KEY+3,LBA+56,56,1));
    v8c_pages_submit(&ctx,KEY+1,LBA+56,56,1);
    uint32_t before=polls;
    EXPECT(241,v8c_pages_submit(&ctx,KEY+2,LBA+112,56,0));
    EXPECT(244,v8c_pages_ready(&ctx,KEY+1,LBA+56,56,1));
    EXPECT(246,v8c_pages_claim(&ctx,KEY,LBA+56,56));
    EXPECT(248,v8c_pages_release(&ctx,KEY));
    EXPECT(249,v8c_pages_finish(&ctx));
    assert(v8c_pages_claim(&ctx,KEY,LBA,56)==V8C_CART);
    EXPECT(247,v8c_pages_join(&ctx,KEY));
    tuple=V8C_PWD0;
    EXPECT(211,v8c_pages_ready(&ctx,KEY+1,LBA+56,56,1));
    tuple=V8C_BOOT;
    ++epoch;
    EXPECT(211,v8c_pages_join(&ctx,KEY));
    assert(v8c_pages.pending.key==KEY+1 && v8c_pages.held.key==KEY &&
           v8c_pages.state==V8P_CLAIMED && polls==before && posted==2);
    start();
    hp=true;
    EXPECT(240,v8c_pages_submit(&ctx,KEY,LBA,56,0));
    hp=false;
    ++guard;
    EXPECT(250,v8c_pages_finish(&ctx));
    puts("Image C pages: matched gate and both down shapes, 80 joins, faults retained");
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79 */
