/* Offline-buildable, read-only calibration. Not a sampler or a flasher. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <libdragon.h>
#include <libcart/cart.h>

typedef struct {
    uint32_t lba, offset, useful, sector_crc, useful_crc;
} sd_case_t;
#include "cases.h"

#define BYTES (SECTORS * SECTOR_BYTES)
#define NCASES (sizeof(cases) / sizeof(cases[0]))
#define ROUNDS 4u
static uint8_t direct_dst[BYTES] __attribute__((aligned(16)));
static uint8_t bounce[BYTES] __attribute__((aligned(16)));
static uint8_t warm_dst[BYTES] __attribute__((aligned(16)));
static uint8_t output[BYTES + 16u] __attribute__((aligned(16)));
static volatile uint32_t *const pi = (volatile uint32_t *)0xa4600000u;

typedef struct {
    uint32_t cart, raw, wrapper, sector, useful;
    int rc;
} sample_t;
static sample_t history[NCASES][ROUNDS][2];

static uint32_t crc32(const uint8_t *p, uint32_t n)
{
    uint32_t crc = UINT32_MAX;
    while (n--) {
        crc ^= *p++;
        for (unsigned i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static bool timing_ok(void)
{
    return pi[5] == 5u && pi[6] == 4u && pi[7] == 15u && pi[8] == 0u;
}

static bool init_sd(void)
{
    if (cart_init() != 0 || cart_type != CART_SC) return false;
    pi[5] = 0x40u; pi[6] = 0x12u; pi[7] = 7u; pi[8] = 3u;
    if (cart_card_init() != 0 || cart_card_rd_dram(warm_dst, 0u, 1u) != 0)
        return false;
    data_cache_hit_invalidate(warm_dst, SECTOR_BYTES);
    pi[5] = 5u; pi[6] = 5u; pi[7] = 15u; pi[8] = 1u;
    disable_interrupts();
    uint32_t start = TICKS_READ();
    while (pi[4] & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > (uint32_t)TICKS_PER_SECOND / 2u) {
            enable_interrupts();
            return false;
        }
    }
    pi[5] = 5u; pi[6] = 4u; pi[7] = 15u; pi[8] = 0u;
    enable_interrupts();
    return timing_ok();
}

static bool measure(const sd_case_t *c, bool direct, sample_t *s)
{
    /* Same-LBA primer before each arm; deliberately a warmed microbenchmark. */
    if (!timing_ok()) { s->rc = -100; return false; }
    if ((s->rc = cart_card_rd_dram(warm_dst, c->lba, SECTORS)) != 0) return false;
    data_cache_hit_invalidate(warm_dst, BYTES);
    if (!timing_ok()) { s->rc = -101; return false; }

    uint8_t *dst = direct ? direct_dst : bounce;
    uint8_t *out = output + (c->offset & 15u);
    uint32_t t0 = TICKS_READ();
    if (direct) data_cache_hit_writeback_invalidate(dst, BYTES);
    uint32_t t1 = TICKS_READ();
    s->rc = cart_card_rd_dram(dst, c->lba, SECTORS);
    uint32_t t2 = TICKS_READ();
    if (!s->rc) {
        data_cache_hit_invalidate(dst, BYTES);
        if (!direct) memcpy(out, dst + c->offset, c->useful);
    }
    uint32_t t3 = TICKS_READ();
    s->cart = t2 - t1;
    s->raw = t2 - t0; /* includes direct pre-DMA writeback, like decoder */
    s->wrapper = t3 - t0;
    if (s->rc) return false;
    if (!timing_ok()) { s->rc = -102; return false; }
    s->sector = crc32(dst, BYTES);
    s->useful = crc32(direct ? dst + c->offset : out, c->useful);
    return s->sector == c->sector_crc && s->useful == c->useful_crc;
}

int main(void)
{
    if (!debug_init_usblog()) return 1;
    debugf("T64SD16,BEGIN,plan=%s,cases=%u,rounds=%u,tick_hz=%lu\n",
           CASE_PLAN_SHA, (unsigned)NCASES, ROUNDS, (unsigned long)TICKS_PER_SECOND);
    if (!init_sd()) {
        debugf("T64SD16,END,pass=0,reason=init,samples=0\n");
        return 1;
    }
    unsigned n = 0;
    bool ok = true;
    /* Keep USB out of the timed batch, including the interval between arms. */
    for (unsigned i = 0; ok && i < NCASES; ++i) {
        for (unsigned r = 0; ok && r < ROUNDS; ++r) {
            for (unsigned pos = 0; ok && pos < 2; ++pos) {
                bool direct = pos == (r & 1u);
                ok = measure(&cases[i], direct, &history[i][r][pos]);
                ++n;
            }
        }
    }
    for (unsigned j = 0; j < n; ++j) {
        unsigned i = j / (2u * ROUNDS), r = (j / 2u) % ROUNDS, pos = j % 2u;
        const sample_t *s = &history[i][r][pos];
        debugf("T64SD16,ROW,case=%u,round=%u,pos=%u,arm=%s,lba=%" PRIu32
               ",cart=%" PRIu32 ",raw=%" PRIu32 ",wrapper=%" PRIu32
               ",sector=%08" PRIx32 ",useful=%08" PRIx32 ",rc=%d\n",
               i, r, pos, pos == (r & 1u) ? "direct" : "bounce", cases[i].lba,
               s->cart, s->raw, s->wrapper, s->sector, s->useful, s->rc);
    }
    debugf("T64SD16,END,pass=%u,reason=%s,samples=%u\n",
           ok ? 1u : 0u, ok ? "none" : "read_timing_or_crc", n);
    return ok ? 0 : 1;
}
