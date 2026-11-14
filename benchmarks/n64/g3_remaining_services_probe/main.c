#include <libdragon.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"
#include "../kernels/t64_kernels.h"
#include "../g3_champ16k_runtime_v1/input_row.h"

enum { MAX_DIM = 1024, REPS = 8 };

static float x_buf[MAX_DIM] __attribute__((aligned(16)));
static float se_buf[MAX_DIM] __attribute__((aligned(16)));
static float out_buf[G3_INPUT_DIM] __attribute__((aligned(16)));
static uint8_t pi_buf[1024] __attribute__((aligned(16)));
static float cos_tab[128][32] __attribute__((aligned(16)));
static float sin_tab[128][32] __attribute__((aligned(16)));

static uint32_t crc32(const void *ptr, unsigned bytes) {
    const uint8_t *p = (const uint8_t *)ptr;
    uint32_t crc = 0xffffffffu;
    while (bytes--) {
        crc ^= *p++;
        for (unsigned k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0xedb88320u & -(crc & 1u));
    }
    return ~crc;
}

static void init_step_embed(unsigned pat, unsigned n) {
    for (unsigned i = 0; i < n; i++) {
        if (pat == 0) {
            x_buf[i] = ((int)(i % 31) - 15) / 16.0f;
            se_buf[i] = ((int)((i * 7) % 29) - 14) / 32.0f;
        } else {
            x_buf[i] = ((i & 1) ? -1.0f : 1.0f) * (0.25f + (i % 13) / 16.0f);
            se_buf[i] = ((i % 3) - 1) * 0.125f + (i % 11) / 64.0f;
        }
    }
}

static void init_rope_tables(void) {
    for (unsigned p = 0; p < 128; p++) {
        for (unsigned j = 0; j < 32; j++) {
            int32_t c = (int32_t)((p * 13 + j * 7) % 63) - 31;
            int32_t s = (int32_t)((p * 11 + j * 5) % 63) - 31;
            cos_tab[p][j] = (float)c / 32.0f;
            sin_tab[p][j] = (float)s / 32.0f;
        }
    }
}

static void init_rope_x(unsigned pat, unsigned heads) {
    for (unsigned i = 0; i < heads * 64; i++) {
        if (pat == 0)
            x_buf[i] = ((int)(i % 23) - 11) / 8.0f;
        else
            x_buf[i] = ((i & 1) ? 0.5f : -0.5f) * (1.0f + (i % 9) / 16.0f);
    }
}

static int run_step_embed(unsigned pat, unsigned n, unsigned rep) {
    init_step_embed(pat, n);
    uint32_t start = TICKS_READ();
    for (unsigned d = 0; d < n; d++)
        x_buf[d] = x_buf[d] + se_buf[d];
    uint32_t ticks = TICKS_READ() - start;
    bool ok = true;
    for (unsigned d = 0; d < n; d++)
        if (!isfinite(x_buf[d])) ok = false;
    uint32_t crc = crc32(x_buf, n * sizeof(float));
    debugf("T64REM,SAMPLE,op=step_embed,pat=%u,n=%u,rep=%u,ticks=%" PRIu32 ",crc=%08" PRIx32 ",ok=%u\n",
           pat, n, rep, ticks, crc, (unsigned)ok);
    return ok;
}

static int run_input_pi(unsigned pat, unsigned n, unsigned rep) {
    uint32_t rom_src = 0x10001000u + pat * 4096u;
    memset(pi_buf, 0xA5, sizeof(pi_buf));
    unsigned aligned = (n + 15u) & ~15u;
    uint32_t reset_count = sc64aux_pi_reset_count();
    uint32_t start = TICKS_READ();
    data_cache_hit_writeback_invalidate(pi_buf, aligned);
    dma_read(pi_buf, rom_src, n);
    data_cache_hit_invalidate(pi_buf, aligned);
    uint32_t ticks = TICKS_READ() - start;
    bool ok = (sc64aux_pi_reset_count() == reset_count);
    uint32_t crc = crc32(pi_buf, n);
    debugf("T64REM,SAMPLE,op=input_pi,pat=%u,n=%u,rep=%u,ticks=%" PRIu32 ",crc=%08" PRIx32 ",ok=%u\n",
           pat, n, rep, ticks, crc, (unsigned)ok);
    if (n == G3_INPUT_ROW_BYTES) {
        uint32_t dec_start = TICKS_READ();
        g3_input_decode(pi_buf, out_buf);
        uint32_t dec_ticks = TICKS_READ() - dec_start;
        bool dec_ok = ok;
        for (unsigned c = 0; c < G3_INPUT_DIM; c++)
            if (!isfinite(out_buf[c])) dec_ok = false;
        uint32_t dec_crc = crc32(out_buf, G3_INPUT_DIM * sizeof(float));
        debugf("T64REM,SAMPLE,op=input_decode,pat=%u,n=%u,rep=%u,ticks=%" PRIu32 ",crc=%08" PRIx32 ",ok=%u\n",
               pat, n, rep, dec_ticks, dec_crc, (unsigned)dec_ok);
        ok = ok && dec_ok;
    }
    return ok;
}

static int run_rope(unsigned pat, unsigned heads, unsigned rep) {
    unsigned pos = pat == 0 ? 17u : 73u;
    init_rope_x(pat, heads);
    uint32_t start = TICKS_READ();
    t64_rope(x_buf, heads, pos, cos_tab, sin_tab);
    uint32_t ticks = TICKS_READ() - start;
    bool ok = true;
    for (unsigned i = 0; i < heads * 64u; i++)
        if (!isfinite(x_buf[i])) ok = false;
    uint32_t crc = crc32(x_buf, heads * 64u * sizeof(float));
    debugf("T64REM,SAMPLE,op=rope,pat=%u,n=%u,rep=%u,ticks=%" PRIu32 ",crc=%08" PRIx32 ",ok=%u\n",
           pat, heads, rep, ticks, crc, (unsigned)ok);
    return ok;
}

int main(void) {
    t64_crash_recovery_install();
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    t64_status_init("g3_remaining_services_probe", T64_BUILD_SHA);
    init_rope_tables();
    wait_ms(3000);

    bool ok = true;
    const unsigned embed_sizes[] = {256, 512, 768, 1024};
    for (unsigned pat = 0; pat < 2; pat++)
        for (unsigned s = 0; s < 4; s++)
            for (unsigned r = 0; r < REPS; r++) {
                ok &= run_step_embed(pat, embed_sizes[s], r);
                sc64aux_poll();
            }

    const unsigned pi_sizes[] = {128, 272, 512, 1024};
    for (unsigned pat = 0; pat < 2; pat++)
        for (unsigned s = 0; s < 4; s++)
            for (unsigned r = 0; r < REPS; r++) {
                ok &= run_input_pi(pat, pi_sizes[s], r);
                sc64aux_poll();
            }

    const unsigned rope_heads[] = {2, 4, 8, 12};
    for (unsigned pat = 0; pat < 2; pat++)
        for (unsigned s = 0; s < 4; s++)
            for (unsigned r = 0; r < REPS; r++) {
                ok &= run_rope(pat, rope_heads[s], r);
                sc64aux_poll();
            }

    debugf("T64REM,DONE,ok=%u\n", (unsigned)ok);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
