#ifndef V6_HEAD_STREAM_PLAN_H
#define V6_HEAD_STREAM_PLAN_H
#include <stdbool.h>
#include <stdint.h>

enum {
    PAGE = 131072, CAP = 65536, TILE = 1680, ROW_BYTES = 630,
    NROW = 1664, NTILE = NROW/8*3, MAX_BANDS = 16,
    CART = 0x10000000, ASSET = 0x81000, SOURCE_A = 0xa0000,
    SOURCE_B = 0x1a0000, SOURCE_T = 0x2a0000 + 65520,
    ROM_END = SOURCE_T + 72*ROW_BYTES,
    TARGET = 0x600040, STRIDE = 0x20000, GUARD = 64,
    CAPACITY = 128*ROW_BYTES,
    RESERVATION = TARGET + STRIDE + CAPACITY + GUARD,
};

static unsigned bands(char arm) { return arm == 'a' ? 13 : arm == 'b' ? 16 : 1; }
static unsigned rows(char arm) { return arm == 'a' ? 128 : arm == 'b' ? 104 : 72; }

static unsigned source(char arm, unsigned b)
{
    if (arm == 'a')
        return SOURCE_A + b*CAPACITY;
    if (arm == 'b')
        return SOURCE_B + b/2*PAGE + b%2*104*ROW_BYTES;
    return SOURCE_T;
}

static unsigned target(char arm, unsigned b)
{
    return TARGET + ((arm == 't' ? 307 : b)%2)*STRIDE;
}

static unsigned fragment(unsigned src, unsigned n)
{
    unsigned page = PAGE - src%PAGE;
    if (n > CAP)
        n = CAP;
    return n > page ? page : n;
}

static bool legal(unsigned src, unsigned dst, unsigned n)
{
    return !((src|dst|n)&7u) && n && n <= CAP &&
           src >= SOURCE_A && src+n <= ROM_END &&
           src/PAGE == (src+n-1)/PAGE &&
           ((dst >= TARGET && dst+n <= TARGET+CAPACITY) ||
            (dst >= TARGET+STRIDE && dst+n <= TARGET+STRIDE+CAPACITY));
}
#endif
