/* Instrumented host exercise of exactly the guest's common row, timing and
 * guard code. Synthetic register reads impose ordering, never a PI price. */
#include <assert.h>
#include "fixture.h"
static uint32_t now, dram_addr, cart_addr, wr_len, command;
static unsigned calls, polls, ready_after, fault;
static kernel current;
static enum mode mode;
#define PI_DRAM_ADDR (&dram_addr)
#define PI_CART_ADDR (&cart_addr)
#define PI_WR_LEN (&wr_len)
#define PI_STATUS (&command)
#define MEMORY_BARRIER() ((void)0)
static uint32_t count_read(void) { return ++now; }
static void invoke(uint8_t *arg)
{
    assert(calls++ == 0);
    assert(mode == SERIAL ? command == 2 : polls == 0);
    if (mode == OVERLAP) assert(wr_len && dram_addr && cart_addr);
    current(arg);
    now += 10;
}
static uint32_t host_status(void)
{
    if (polls++ == 0) {
        assert(calls == (mode == OVERLAP));
        assert(wr_len && dram_addr && cart_addr);
        uint32_t *d = (uint32_t *)at(dram_addr);
        for (unsigned j=0; j <= wr_len/4; ++j)
            d[j] = pattern((cart_addr-PI_CART)/4+j);
    }
    return fault ? 4u : polls <= ready_after ? 1u : 8u;
}
#include "measure.h"

static void reset(enum mode m, unsigned busy, bool fail)
{
    now = UINT32_MAX - 5;
    calls = polls = dram_addr = cart_addr = wr_len = command = 0;
    mode = m;
    ready_after = busy;
    fault = fail;
}

static bool earlier(uint32_t a, uint32_t b) { return (b-a) > 0 && (b-a) < 100; }

static void case_check(unsigned i)
{
    plan p = build_plan(i), mirror = build_plan(CASES-i-1);
    assert(mirror.mode == p.mode && mirror.shift == p.shift && mirror.bytes == p.bytes);
    assert(p.bytes == 0 || ((p.cart & 0x1ffff) + p.bytes <= 0x20000 &&
           ((p.cart|p.dram)&2047) == 0 && p.dram+p.bytes <= Q0+Q_BYTES));
    current = p.shift ? combine_shift : combine_orig;
    result r = {0};
    work(&p,true,&r);
    current(at(ROW+10400));
    work(&p,true,&r);
    reset(p.mode, i < 32 ? 3 : 0, false);
    stamp s = {0};
    assert(measure(&s,p.mode,p.bytes,p.cart,p.dram,invoke,at(ROW+10400),80));
    assert(earlier(s.start,s.end));
    if (p.mode == CPU_ONLY) {
        assert(!polls && !s.launch_lo && !s.len_lo && !s.launch_hi && !s.poll_lo &&
               !s.status && !s.busy_lo && !s.idle_hi && !s.final && !s.join_hi);
    } else {
        assert(polls == ready_after + 1 && s.final == 8 && command == 2);
        assert(s.status == (ready_after ? 1 : 8));
        assert(earlier(s.start,s.launch_lo) && earlier(s.launch_lo,s.len_lo) &&
               earlier(s.len_lo,s.launch_hi) && earlier(s.launch_hi,s.poll_lo) &&
               earlier(s.busy_lo,s.idle_hi) && earlier(s.idle_hi,s.join_hi) &&
               earlier(s.join_hi,s.end));
        if (!ready_after) assert(s.busy_lo == s.poll_lo);
        assert(dram_addr == p.dram && cart_addr == p.cart && wr_len+1 == p.bytes);
    }
    if (p.mode == PI_ONLY) {
        assert(!calls && !s.combine_lo && !s.combine_hi);
    } else {
        assert(calls == 1 && earlier(s.start,s.combine_lo) &&
               earlier(s.combine_lo,s.combine_hi) && earlier(s.combine_hi,s.end));
        if (p.mode == OVERLAP)
            assert(earlier(s.launch_hi,s.combine_lo) && earlier(s.combine_hi,s.poll_lo));
        if (p.mode == SERIAL)
            assert(earlier(s.join_hi,s.combine_lo));
    }
    work(&p,false,&r);
    frame(false,&r);
    assert(passed(&r));
}

int main(void)
{
    static uint16_t mock_hud[320*128];
    base = 0x49000;
    assert(fits(base,0x800000,0x32000));
    assert(!fits(ROW,0x800000,0x32000) && !fits(base,0x800000,base-1));
    arena = malloc(ALLOCATION);
    assert(arena);
    hud = mock_hud;
    result r = {0};
    frame(true,&r);
    unsigned requests = 0, combines = 0, bytes = 0;
    for (unsigned i=0; i<CASES; ++i) {
        plan p = build_plan(i);
        case_check(i);
        requests += p.bytes != 0;
        combines += p.mode != PI_ONLY;
        bytes += p.bytes;
    }
    for (unsigned i=6; i<=7; ++i) {
        plan p = build_plan(i);
        work(&p,true,&r);
        host_combine(at(ROW),10240+p.shift,true);
        result reverse = {0};
        work(&p,false,&reverse);
        assert(reverse.output_bad == REVERSE_DIFF);
    }
    plan p = build_plan(10);
    for (unsigned i=0; i<2; ++i) {
        work(&p,true,&r);
        reset(p.mode,100,i!=0);
        stamp s = {0};
        current = combine_orig;
        assert(!measure(&s,p.mode,p.bytes,p.cart,p.dram,invoke,at(ROW+10400),20));
        assert(command == 3 && s.final == (i ? 4u : 1u));
    }
    *at(Q0-1)^=1; *at(Q0+4096)^=1; *at(Q0+Q_BYTES)^=1;
    *at(ROW)^=1; *at(ROW-1)^=1; *at(ROW+22544)^=1;
    *at(FRAME)^=1; *at(FRAME-1)^=1;
    work(&p,false,&r);
    frame(false,&r);
    assert(!passed(&r) && r.pi_bad==1 && r.pi_guard==2 && r.row_guard==2 &&
           r.output_bad==1 && r.row_bad==1 && r.frame_bad==1 && r.frame_guard==1);
    printf("COMB,HOST,cases=%u,requests=%u,bytes=%u,combines=%u,outputs=%u,reverse_diff=%u,"
           "guards=ok,wrap=ok,timeout=ok,error=ok,order=ok\n",
           CASES,requests,bytes,combines,combines*ELEMENTS,REVERSE_DIFF);
    free(arena);
    return 0;
}
