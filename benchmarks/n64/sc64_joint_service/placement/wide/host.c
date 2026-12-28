/* Compile with sanitizers, exercising the same issue and VI switching code. */
#include "wide.h"
#include <assert.h>

static uint32_t dram, cart, len, status, ticks, regs[14];
static unsigned polls, failure, old_frames;
static plan p;
static uint16_t original[320*128];
static _Alignas(16) uint8_t memory[ALLOCATION];
static uint8_t visited[MAX_TRANSFERS][4];

#define PI_DRAM_ADDR (&dram)
#define PI_CART_ADDR (&cart)
#define PI_WR_LEN (&len)
#define PI_STATUS (&status)
#define MEMORY_BARRIER() ((void)0)
#define READ_VI(i) regs[i]
static uint32_t count_read(void) { return ++ticks; }
static uint32_t current_line(void) { return READ_VI(4); }
static uint32_t host_status(void);
#include "train.h"
#include "display.h"

static uint32_t host_status(void)
{
    const unsigned i = completed, slot = (i + p.rotation) % 4;
    assert(dram == windows[slot] + i/4*p.stride && len+1 == p.bytes);
    assert(dram + p.bytes <= windows[slot]+REGION);
    assert(cart == PI_CART + i/p.per_page * PAGE + i%p.per_page*p.stride);
    assert(cart / PAGE == (cart+len) / PAGE && cart+len < PI_CART + 0x400000);
    assert(!((dram | cart) & (PAD-1)));
    if (failure == 1) return 4;
    if (failure == 2) return 1;
    if ((polls++ % 3) < 2) return 1;
    ++visited[i][slot];
    uint32_t *out = (uint32_t *)at(dram);
    for (unsigned j = 0; j < p.bytes/4; ++j)
        out[j] = pattern((cart - PI_CART)/4 + j);
    return 8;
}

static void draw_stock(void) { ++old_frames; }

int main(void)
{
    base = 0x48000;
    arena = memory;
    hud = original;
    for (unsigned i = 0; i < sizeof(original)/2; ++i) original[i] = (uint16_t)i;
    assert(fits(base,0x800000,0x32dc0));
    assert(!fits(base,0x400000,0x32dc0) && !fits(0x60000,0x800000,0x32dc0));
    assert(!fits(0x30000,0x800000,0x12000) && !fits(base,0x800000,0x38000));
    stock = draw_stock;
    scan.saved = 0x32dc0;
    regs[0] = 0x3202;
    regs[6] = 525;
    regs[13] = 1024;
    select_frame(0);
    wide_vblank();
    assert(old_frames == 1 && mode_ok(scan.saved, false));
    result initial = {0};
    frames_check(true, &initial);
    unsigned total = 0;
    for (unsigned pass=0; pass<CASES; ++pass) {
        p = build_plan(pass);
        const unsigned n = pass < 36 ? pass : 71-pass;
        assert(p.frame == n%3 && p.rotation == n/3%4);
        assert(p.count == (n<12 ? 64u : n<24 ? 16u : 32u));
        assert(p.bytes == (n<12 ? 27648u : n<24 ? 80640u : 52224u));
        assert(p.stride == (n<12 ? 28672u : n<24 ? 81920u : 53248u));
        uint32_t previous = regs[1];
        scan.request = frames[p.frame];
        regs[4] = 194;
        wide_vblank();
        assert(regs[1] == previous);
        regs[4] = 2;
        wide_vblank();
        assert(old_frames == 1 && mode_ok(frames[p.frame], true));
        completed = polls = 0;
        ticks = UINT32_MAX - 18;
        result r = {0};
        windows_check(&p,true,&r);
        regs[4] = TARGET_LINE;
        assert(pi_train(p.count,p.bytes,250) && completed == p.count && polls == 3*p.count);
        for (unsigned i=0; i<p.count; ++i) {
            const pi_stamp *s = stamps+i;
            assert(s->vi == TARGET_LINE && s->vi_hi-s->join_hi == 1);
            assert(s->poll_lo-s->launch_hi == 1 && s->busy_lo-s->poll_lo == 1);
            assert(s->idle_hi-s->busy_lo == 2 && s->final == 8 && s->status == 1);
            assert(s->len_lo-s->launch_lo == 1 && s->launch_hi-s->len_lo == 1);
        }
        total += completed;
        windows_check(&p,false,&r);
        frames_check(false,&r);
        assert(passed(&r));
        if (pass % 12 == 11) {
            for (unsigned j=0; j<MAX_TRANSFERS; ++j)
                for (unsigned k=0; k<4; ++k)
                    assert(visited[j][k] == (j<p.count ? 3 : 0));
            memset(visited,0,sizeof visited);
        }
        if (!pass) {
            at(WINDOW0)[0] ^= 1;
            at(WINDOW2)[-1] ^= 1;
            at(WINDOW3)[p.bytes] ^= 1;
            at(WINDOW6)[REGION] ^= 1;
            at(A)[SCREEN] ^= 1;
            at(B)[SCREEN] ^= 1;
            at(C)[-1] ^= 1;
            at(B)[0] ^= 1;
            windows_check(&p,false,&r);
            frames_check(false,&r);
            assert(r.pi_bad == 1 && r.pi_guard == 3 && r.frame_bad == 1 && r.frame_guard == 3);
            frames_check(true,&r);
        }
    }
    assert(total == 2688);
    scan.request = 0;
    regs[4] = 2;
    wide_vblank();
    wide_vblank();
    assert(old_frames == 2 && mode_ok(scan.saved,false));
    for (failure=1; failure<=2; ++failure) {
        completed = 0;
        ticks = UINT32_MAX - 15;
        assert(!pi_train(p.count,p.bytes,250) && completed == 1 && status == 3);
    }
    puts("WIDE,HOST,cases=72,fragments=2688,rotation=ok,frame=ok,restore=ok,guards=ok,wrap=ok,error=ok,timeout=ok");
}
