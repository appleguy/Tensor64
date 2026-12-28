#ifndef HAIDASS_VOCAB_PIPELINE_H
#define HAIDASS_VOCAB_PIPELINE_H

#include <stdbool.h>
#include "window.h"

enum {
    PIPE_BANDS = 9, PIPE_READY = PIPE_BANDS + 1, PIPE_WIRES = 14,
    PIPE_CASES = 8, RING_LO = 6962928, RING_HI = END,
};
static const char pipe_arms[] = "sppsspps";

/* First ten held b39 destinations from the frozen .220 calendar. After the
 * first seven leases, its slot origin shifts. Retire means F count, not W. */
static const unsigned landing[PIPE_READY] = {
    7284912, 7350960, 7417008, 6962928, 7028976,
    7095024, 7161072, 7227120, 7293168, 7359216,
};
static const unsigned release[PIPE_READY] = {0, 0, 0, 0, 0, 0, 0, 1, 2, 3};

typedef struct { unsigned band, offset, bytes; } wire;
static const wire wires[PIPE_WIRES] = {
    {1, 0, 27552}, {1, 27552, 38496}, {2, 0, BAND},
    {3, 0, 26528}, {3, 26528, 39520}, {4, 0, BAND},
    {5, 0, 25504}, {5, 25504, 40544}, {6, 0, BAND},
    {7, 0, 24480}, {7, 24480, 41568}, {8, 0, BAND},
    {9, 0, 23456}, {9, 23456, 42592},
};

static inline unsigned wire_cart(wire w)
{
    return CART0 + w.band * BAND + w.offset;
}

static inline unsigned wire_dest(wire w)
{
    return landing[w.band] + w.offset;
}

static inline unsigned raw_addr(unsigned band)
{
    return RAW + (band % 2) * RAW_BYTES;
}

static inline unsigned score_addr(unsigned band)
{
    return SCORE + (band % 2) * ROWS * 4;
}

typedef struct {
    uint32_t tuple, pi_before, pi_after, fast, trace;
    bool armed, irq_before, irq_after, reads_ok, ok;
} boot_receipt;

static inline bool boot_audit_ok(const boot_receipt *r, uint32_t boot, bool image_c)
{
    return !r->armed && r->tuple == boot && !((r->pi_before | r->pi_after) & 15u)
        && r->irq_before == r->irq_after && r->reads_ok
        && (image_c ? r->fast >> 16 == 0x5b00u && r->trace >> 16 == 0x0800u
                    : r->fast == 0 && r->trace == 0);
}

#endif
