/* Read-only SD transport replay; no model, no flash action, no console admission. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <libdragon.h>
#include <libcart/cart.h>

typedef struct { uint32_t lba; uint16_t skip, useful; uint8_t sectors, direct; } cmd_t;
typedef struct { const char *name; uint32_t first, n, sector, useful; } part_t;
#include "plan.h"

#define BYTES (16u * 512u)
#define PARTS (sizeof(parts) / sizeof(parts[0]))
static uint8_t direct_dst[BYTES] __attribute__((aligned(16)));
static uint8_t bounce[BYTES] __attribute__((aligned(16)));
static uint8_t output[BYTES + 16u] __attribute__((aligned(16)));
static volatile uint32_t *const pi = (volatile uint32_t *)0xa4600000u;

typedef struct {
    uint64_t raw, wrapper;
    uint32_t sector_crc, useful_crc, n;
    int rc;
} result_t;

static uint32_t crc_table[256];

static uint32_t fold_crc(uint32_t crc, const uint8_t *p, uint32_t n)
{
    while (n--) crc = (crc >> 8) ^ crc_table[(crc ^ *p++) & 255u];
    return crc;
}

static bool timing_ok(void)
{
    return pi[5] == 5u && pi[6] == 4u && pi[7] == 15u && pi[8] == 0u;
}

/* Same raw-SD init and nominal PI tuple as the paired SD16 probe. */
static bool init_sd(void)
{
    if (cart_init() != 0 || cart_type != CART_SC) return false;
    pi[5] = 0x40u; pi[6] = 0x12u; pi[7] = 7u; pi[8] = 3u;
    if (cart_card_init() != 0 || cart_card_rd_dram(bounce, 0u, 1u) != 0)
        return false;
    data_cache_hit_invalidate(bounce, 512u);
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

static result_t replay(const part_t *part, bool integrity)
{
    result_t r = {.sector_crc = UINT32_MAX, .useful_crc = UINT32_MAX};
    if (!timing_ok()) { r.rc = -100; return r; }
    for (uint32_t i = 0; i < part->n; ++i) {
        const cmd_t *c = &commands[part->first + i];
        uint8_t *dst = c->direct ? direct_dst : bounce;
        uint8_t *out = output + (c->skip & 15u);
        uint32_t bytes = c->sectors * 512u;
        uint32_t t0 = integrity ? 0 : TICKS_READ();
        if (c->direct) data_cache_hit_writeback_invalidate(dst, bytes);
        r.rc = cart_card_rd_dram(dst, c->lba, c->sectors);
        uint32_t t1 = integrity ? 0 : TICKS_READ();
        if (r.rc) return r;
        data_cache_hit_invalidate(dst, bytes);
        if (!c->direct) {
            memcpy(out, dst + c->skip, c->useful);
            /* The control must actually pay the copy even in the non-CRC pass. */
            __asm__ volatile ("" : : "r"(out) : "memory");
        }
        if (!integrity) {
            uint32_t t2 = TICKS_READ();
            r.raw += (uint32_t)(t1 - t0);
            r.wrapper += (uint32_t)(t2 - t0);
        } else {
            r.sector_crc = fold_crc(r.sector_crc, dst, bytes);
            r.useful_crc = fold_crc(r.useful_crc, c->direct ? dst : out, c->useful);
        }
        ++r.n;
    }
    r.sector_crc = ~r.sector_crc;
    r.useful_crc = ~r.useful_crc;
    if (!timing_ok()) r.rc = -101;
    if (integrity && (r.sector_crc != part->sector || r.useful_crc != part->useful)) r.rc = -102;
    return r;
}

int main(void)
{
    if (!debug_init_usblog()) return 1;
    debugf("T64SDREPLAY,BEGIN,plan=%s,parts=%u,tick_hz=%lu\n",
           REPLAY_PLAN_SHA, (unsigned)PARTS, (unsigned long)TICKS_PER_SECOND);
    result_t timed[PARTS] = {0}, checked[PARTS] = {0};
    bool ok = init_sd();
    for (unsigned i = 0; ok && i < PARTS; ++i) {
        timed[i] = replay(&parts[i], false);
        ok = timed[i].rc == 0;
    }
    /* Hash bytes in a separate pass, never between timed commands. */
    for (unsigned b = 0; ok && b < 256u; ++b) {
        uint32_t x = b;
        for (unsigned i = 0; i < 8u; ++i) x = (x >> 1) ^ (0xedb88320u & (0u - (x & 1u)));
        crc_table[b] = x;
    }
    for (unsigned i = 0; ok && i < PARTS; ++i) {
        checked[i] = replay(&parts[i], true);
        ok = checked[i].rc == 0;
    }
    for (unsigned i = 0; i < PARTS; ++i)
        debugf("T64SDREPLAY,ROW,part=%u,name=%s,timed=%" PRIu32 ",checked=%" PRIu32
               ",raw=%" PRIu64 ",wrapper=%" PRIu64 ",sector=%08" PRIx32
               ",useful=%08" PRIx32 ",timed_rc=%d,check_rc=%d\n", i, parts[i].name,
               timed[i].n, checked[i].n, timed[i].raw, timed[i].wrapper,
               checked[i].sector_crc, checked[i].useful_crc, timed[i].rc, checked[i].rc);
    debugf("T64SDREPLAY,END,pass=%u\n", ok ? 1u : 0u);
    return ok ? 0 : 1;
}
