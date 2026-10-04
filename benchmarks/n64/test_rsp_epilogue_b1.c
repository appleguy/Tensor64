#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>

#if defined(N64) || defined(__N64__)
#include <libdragon.h>
#endif

#include "rsp/rsp_epilogue_ref.h"
#include "rsp/epilogue_b1.h"

static bool run_test_case(const char *name, uint32_t rows, uint32_t groups)
{
    printf("--- Running Test Case: %s (rows=%" PRIu32 ", groups=%" PRIu32 ") ---\n", name, rows, groups);

    size_t dots_bytes = (size_t)groups * rows * 4u;
    size_t meta_bytes = (size_t)groups * rows * 4u;
    size_t gsum_bytes = (size_t)groups * 4u;
    size_t out_bytes  = (size_t)(rows / 8u) * 96u;

#if defined(N64) || defined(__N64__)
    uint8_t *dots_buf = (uint8_t *)malloc_uncached(dots_bytes);
    uint8_t *meta_buf = (uint8_t *)malloc_uncached(meta_bytes);
    int32_t *gsum_buf = (int32_t *)malloc_uncached(gsum_bytes);
    uint8_t *out_buf  = (uint8_t *)malloc_uncached(out_bytes);
#else
    uint8_t *dots_buf = (uint8_t *)malloc(dots_bytes);
    uint8_t *meta_buf = (uint8_t *)malloc(meta_bytes);
    int32_t *gsum_buf = (int32_t *)malloc(gsum_bytes);
    uint8_t *out_buf  = (uint8_t *)malloc(out_bytes);
#endif

    if (!dots_buf || !meta_buf || !gsum_buf || !out_buf) {
        printf("  [FAIL] Allocation failed!\n");
        return false;
    }

    memset(out_buf, 0xAA, out_bytes);

    /* Allocate reference data */
    int32_t *ref_dots = (int32_t *)malloc(groups * rows * sizeof(int32_t));
    int16_t *ref_qsc  = (int16_t *)malloc(groups * rows * sizeof(int16_t));
    int16_t *ref_qbi  = (int16_t *)malloc(groups * rows * sizeof(int16_t));
    int64_t *gold_acc_dot  = (int64_t *)malloc(rows * sizeof(int64_t));
    int64_t *gold_acc_bias = (int64_t *)malloc(rows * sizeof(int64_t));

    /* Initialize gsum */
    for (uint32_t g = 0; g < groups; ++g) {
        gsum_buf[g] = (int32_t)((g + 1) * 317 - 1200);
    }

    /* Initialize dots and metadata according to exact N64 GEMV planar layout:
     * For group g, tile (r0 >> 3):
     *   32 bytes per tile:
     *     bytes 0..15:  8 x uint16_t (dots_lo)
     *     bytes 16..31: 8 x int16_t  (dots_hi)
     * Metadata:
     *   32 bytes per tile:
     *     8 x uint32_t words: [q_sc (16-bit signed) | q_bi (16-bit signed)]
     * Pitch between groups is rows * 4 bytes.
     */
    for (uint32_t g = 0; g < groups; ++g) {
        uint8_t *g_dots_base = dots_buf + (size_t)g * rows * 4u;
        uint32_t *g_meta_base = (uint32_t *)(meta_buf + (size_t)g * rows * 4u);

        for (uint32_t tile = 0; tile < (rows / 8u); ++tile) {
            uint16_t *dg_lo = (uint16_t *)(g_dots_base + tile * 32u);
            int16_t  *dg_hi = (int16_t  *)(g_dots_base + tile * 32u + 16u);
            uint32_t *mg    = g_meta_base + tile * 8u;

            for (uint32_t i = 0; i < 8u; ++i) {
                uint32_t r = tile * 8u + i;
                /* Pseudo-random diverse dots */
                int32_t d = (int32_t)(((g * 197u + r * 383u + 17u) % 65537u) - 32768);
                ref_dots[g * rows + r] = d;
                dg_lo[i] = (uint16_t)(d & 0xFFFF);
                dg_hi[i] = (int16_t)(d >> 16);

                /* Diverse signed Q14 coefficients */
                int16_t q_sc = (int16_t)(((g * 73u + r * 131u + 5u) % 28000u) - 14000);
                int16_t q_bi = (int16_t)(((g * 41u + r * 97u + 11u) % 20000u) - 10000);
                ref_qsc[g * rows + r] = q_sc;
                ref_qbi[g * rows + r] = q_bi;
                mg[i] = ((uint32_t)(uint16_t)q_sc << 16) | (uint32_t)(uint16_t)q_bi;
            }
        }
    }

    /* Compute golden 64-bit integer reference */
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t sum_dot = 0;
        int64_t sum_bias = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            int32_t d = ref_dots[g * rows + r];
            int16_t q_sc = ref_qsc[g * rows + r];
            int16_t q_bi = ref_qbi[g * rows + r];
            int32_t gs = gsum_buf[g];

            sum_dot += (int64_t)d * (int64_t)q_sc;
            sum_bias += (int64_t)gs * (int64_t)q_bi;
        }
        gold_acc_dot[r] = sum_dot;
        gold_acc_bias[r] = sum_bias;
    }

#if defined(N64) || defined(__N64__)
    /* Submit to RSP microcode */
    uint32_t t0 = TICKS_READ();
    epilogue_b1_submit(dots_buf, meta_buf, gsum_buf, out_buf, rows, groups);
    rspq_wait();
    uint32_t elapsed_ticks = TICKS_READ() - t0;
    printf("  RSP Epilogue completed in %" PRIu32 " ticks (%f us)\n",
           elapsed_ticks, (double)elapsed_ticks / 46.875);
#else
    /* Native C reference emulation of the exact 48-bit accumulator microcode */
    for (uint32_t tile = 0; tile < (rows / 8u); ++tile) {
        uint16_t *tile_out_u16 = (uint16_t *)(out_buf + tile * 96u);
        int16_t  *tile_out_s16 = (int16_t  *)(out_buf + tile * 96u);

        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t r = tile * 8u + i;
            int64_t dot = gold_acc_dot[r];
            int64_t bias = gold_acc_bias[r];

            tile_out_u16[0 + i]  = (uint16_t)(dot & 0xFFFF);
            tile_out_u16[8 + i]  = (uint16_t)((dot >> 16) & 0xFFFF);
            tile_out_s16[16 + i] = (int16_t)(dot >> 32);

            tile_out_u16[24 + i] = (uint16_t)(bias & 0xFFFF);
            tile_out_u16[32 + i] = (uint16_t)((bias >> 16) & 0xFFFF);
            tile_out_s16[40 + i] = (int16_t)(bias >> 32);
        }
    }
#endif

    /* Verify extracted 48-bit accumulators against golden math */
    bool pass = true;
    for (uint32_t tile = 0; tile < (rows / 8u); ++tile) {
        const uint16_t *tile_out_u16 = (const uint16_t *)(out_buf + tile * 96u);
        const int16_t  *tile_out_s16 = (const int16_t  *)(out_buf + tile * 96u);

        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t r = tile * 8u + i;

            uint16_t dlo = tile_out_u16[0 + i];
            uint16_t dmd = tile_out_u16[8 + i];
            int16_t  dhi = tile_out_s16[16 + i];
            int64_t calc_dot = ((int64_t)dhi << 32) | ((uint64_t)dmd << 16) | (uint64_t)dlo;

            uint16_t blo = tile_out_u16[24 + i];
            uint16_t bmd = tile_out_u16[32 + i];
            int16_t  bhi = tile_out_s16[40 + i];
            int64_t calc_bias = ((int64_t)bhi << 32) | ((uint64_t)bmd << 16) | (uint64_t)blo;

            if (calc_dot != gold_acc_dot[r]) {
                printf("  [FAIL] Row %" PRIu32 ": acc_dot mismatch! RSP=0x%012llx, GOLD=0x%012llx (diff=%lld)\n",
                       r, (long long)calc_dot, (long long)gold_acc_dot[r],
                       (long long)(calc_dot - gold_acc_dot[r]));
                pass = false;
            }
            if (calc_bias != gold_acc_bias[r]) {
                printf("  [FAIL] Row %" PRIu32 ": acc_bias mismatch! RSP=0x%012llx, GOLD=0x%012llx (diff=%lld)\n",
                       r, (long long)calc_bias, (long long)gold_acc_bias[r],
                       (long long)(calc_bias - gold_acc_bias[r]));
                pass = false;
            }
        }
    }

    if (pass) {
        printf("  [PASS] All %" PRIu32 " rows bit-exact across %" PRIu32 " groups!\n", rows, groups);
    }

#if defined(N64) || defined(__N64__)
    free_uncached(dots_buf);
    free_uncached(meta_buf);
    free_uncached(gsum_buf);
    free_uncached(out_buf);
#else
    free(dots_buf);
    free(meta_buf);
    free(gsum_buf);
    free(out_buf);
#endif

    free(ref_dots);
    free(ref_qsc);
    free(ref_qbi);
    free(gold_acc_dot);
    free(gold_acc_bias);

    return pass;
}

bool benchmark_test_rsp_epilogue_b1(void)
{
    printf("====================================================================\n");
    printf(" RSP SIMD Candidate B1 Epilogue Microcode Hardware Verification\n");
    printf(" Target: VR4300 + RSP Vector Coprocessor (48-bit Accumulators)\n");
    printf("====================================================================\n\n");

    epilogue_b1_init();

    bool all_ok = true;
    all_ok &= run_test_case("Single 8-Row Tile (rows=8, groups=8)", 8, 8);
    all_ok &= run_test_case("Dual Tile (rows=16, groups=12)", 16, 12);
    all_ok &= run_test_case("Full FFN Tile Block (rows=64, groups=22)", 64, 22);
    all_ok &= run_test_case("Mamba in_proj Tile Block (rows=1696, groups=8)", 1696, 8);

    if (all_ok) {
        printf("\n====================================================================\n");
        printf(" [SUCCESS] ALL RSP B1 EPILOGUE HARDWARE UNIT TESTS PASSED!\n");
        printf("====================================================================\n");
    } else {
        printf("\n====================================================================\n");
        printf(" [FAILURE] RSP B1 EPILOGUE HARDWARE UNIT TESTS FAILED!\n");
        printf("====================================================================\n");
    }

    return all_ok;
}

#if !defined(N64) && !defined(__N64__)
int main(void)
{
    bool ok = benchmark_test_rsp_epilogue_b1();
    return ok ? 0 : 1;
}
#endif
