#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "pattern.h"
#include "oracle.h"
#include "kernel.h"

enum {
    ROW = 0x5d760, ROW_BYTES = 22560, Q0 = 0x63000, Q_BYTES = 27648,
    GAP = Q0 - ROW - ROW_BYTES, PAD = 2048,
    LOW = ROW - PAD, WORK = Q0 + Q_BYTES + PAD - LOW,
    FRAME = 0x2dda40, SCREEN = 640*240*2, ALLOCATION = 0x310000,
    PI_CART = 0x10080000, PI_START = 0x1009f000, PI_ALIGNED = 0x100a0000,
    TARGET_LINE = 194, CASES = 64, ELEMENTS = 768
};
_Static_assert(GAP == 128 && !(ROW & 15) && !(Q0 & 2047), "canonical geometry");
_Static_assert(Q0 + Q_BYTES + PAD < 0x100000 && LOW+WORK < FRAME-PAD, "separate ranges");

enum mode { PI_ONLY, CPU_ONLY, SERIAL, OVERLAP };
typedef struct {
    enum mode mode;
    unsigned shift, bytes;
    uint32_t cart, dram;
} plan;
typedef struct {
    unsigned pi_bad, pi_guard, row_bad, row_guard, output_bad, frame_bad, frame_guard;
} result;

static uint8_t *arena;
static uint32_t base;
static const uint16_t *hud;
static uint8_t *at(uint32_t addr) { return arena + (addr - base); }

static bool fits(uint32_t first, uint32_t memory, uint32_t original)
{
    return !(first & (PAD-1)) && first <= LOW &&
           FRAME + SCREEN + PAD <= first + ALLOCATION && first + ALLOCATION <= memory &&
           original && original < first && original + 320*128*2 <= first;
}

static plan build_plan(unsigned arm)
{
    static const unsigned widths[8] = {4096,23552,27648,0,23552,23552,27648,27648};
    static const enum mode modes[8] = {
        PI_ONLY,PI_ONLY,PI_ONLY,CPU_ONLY,SERIAL,OVERLAP,SERIAL,OVERLAP
    };
    unsigned k = arm % 32;
    if (k >= 16) k = 31-k;
    unsigned bytes = widths[k/2];
    return (plan){modes[k/2], (k&1)*16, bytes,
                  !bytes ? 0 : bytes == 4096 ? PI_START : PI_ALIGNED,
                  !bytes ? 0 : bytes == 23552 ? Q0+4096 : Q0};
}

static uint32_t sample(unsigned plane, unsigned i)
{
    uint32_t x = 0x71624d09u + (plane*ELEMENTS+i)*0x9e3779b1u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return (x & 0x81ffffffu) | 0x3e000000u;
}

static unsigned check_words(uint32_t *p, unsigned bytes, bool setup)
{
    unsigned errors = 0;
    for (unsigned i=0; i < bytes/4; ++i) {
        if (setup)
            p[i] = 0xbadcafe5u;
        else
            errors += p[i] != 0xbadcafe5u;
    }
    return errors;
}

static void work(const plan *p, bool setup, result *r)
{
    static const uint32_t probs[4] = {0x3ebdf3b6,0x3e93f7cf,0x3e4fdf3b,0x3e0c49ba};
    static const uint32_t ids[4] = {9, 1, 14, 6};
    const unsigned offsets = 10240 + p->shift, id = p->shift ? 10240 : 22528;
    uint32_t *row = (uint32_t *)at(ROW);
    unsigned gap_bad = check_words((uint32_t *)at(ROW+ROW_BYTES), GAP, setup);
    r->row_guard += check_words((uint32_t *)at(LOW), PAD, setup) + gap_bad;
    r->pi_guard += check_words((uint32_t *)at(Q0+Q_BYTES), PAD, setup) + gap_bad;
    for (unsigned i=0; i < ROW_BYTES; i+=4) {
        uint32_t x;
        if (i < 3072)
            x = (!setup && p->mode != PI_ONLY) ? expected[i/4] : sample(0, i/4);
        else if (i < 10240)
            x = 0xd1ce0000u + i;
        else if (i >= 22544)
            x = probs[(i-22544)/4];
        else if (i >= id && i < id+16)
            x = ids[(i-id)/4];
        else
            x = sample(1 + (i-offsets)/3072, ((i-offsets)/4)%ELEMENTS);
        if (setup)
            row[i/4] = x;
        else if (i < 3072)
            r->output_bad += row[i/4] != x;
        else
            r->row_bad += row[i/4] != x;
    }
    uint32_t *q = (uint32_t *)at(Q0);
    for (unsigned i=0; i<Q_BYTES; i+=4) {
        uint32_t addr = Q0+i;
        if (addr >= p->dram && addr < p->dram + p->bytes) {
            uint32_t x = pattern((p->cart-PI_CART + addr-p->dram)/4);
            if (setup) q[i/4] = ~x;
            else r->pi_bad += q[i/4] != x;
        } else {
            /* Model piece one already in Q0, without an extra PI command. */
            uint32_t x = p->bytes == 23552 ? pattern((PI_START-PI_CART+i)/4) : 0x5a110000u+i;
            if (setup) q[i/4] = x;
            else r->pi_guard += q[i/4] != x;
        }
    }
}

static void frame(bool setup, result *r)
{
    r->frame_guard += check_words((uint32_t *)at(FRAME-PAD), PAD, setup);
    r->frame_guard += check_words((uint32_t *)at(FRAME+SCREEN), PAD, setup);
    uint32_t *dst = (uint32_t *)at(FRAME);
    for (int y=0; y<240; ++y) {
        const uint16_t *line = y >= 56 && y < 184 ? hud + (y-56)*320 : NULL;
        for (unsigned x=0; x<320; ++x) {
            uint32_t px = line ? line[x] : 0x1085u;
            uint32_t pair = px | (px << 16);
            if (setup) *dst = pair;
            else r->frame_bad += *dst != pair;
            ++dst;
        }
    }
}

static bool passed(const result *r)
{
    return !(r->pi_bad || r->pi_guard || r->row_bad || r->row_guard ||
             r->output_bad || r->frame_bad || r->frame_guard);
}
