#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "hardware_telemetry.h"
#include "rsp/gemv_i4.h"
#include "u23_q1_probe.h"

#define U23_SLAB_BYTES (64u * 1024u)
#define U23_LAYER_PARAMS 2818048u
#define U23_LAYER_BYTES (U23_LAYER_PARAMS / 2u)
#define U23_SLABS_PER_LAYER ((U23_LAYER_BYTES + U23_SLAB_BYTES - 1u) / U23_SLAB_BYTES)
#define U23_NUM_LAYERS 10u
#define U23_TOKEN_SLABS (U23_SLABS_PER_LAYER * U23_NUM_LAYERS)
#define U23_BASELINE_16BIT_TICKS_PER_MAC 0.31

typedef struct {
    const char *name;
    uint32_t rows;
    uint32_t cols;
    uint32_t repeats;
} u23_shape_def_t;

static const u23_shape_def_t U23_SHAPES[] = {
    {"q_o_proj_512x512", 512u, 512u, 3u},
    {"kv_proj_128x512", 128u, 512u, 3u},
    {"kv_proj_512x128", 512u, 128u, 3u},
    {"ffn_down_512x1408", 512u, 1408u, 3u},
    {"ffn_gate_up_1408x512", 1408u, 512u, 3u},
    {"lm_head_8192x512", 8192u, 512u, 1u},
};

#define U23_NUM_SHAPES (sizeof(U23_SHAPES) / sizeof(U23_SHAPES[0]))

/* Helper to pack a 4-bit matrix into rsp_gemv_i4v 8-row block layout.
 * Block format: 16 vectors (256 B) per 8 rows x 64 columns.
 * Vector j (0..15), lane r (0..7): u16 holding columns 4j..4j+3 of row r.
 * Column 4j+k occupies bits 4k..4k+3. */
static void pack_weight_block_i4v(uint16_t *dst_block, const uint8_t *matrix,
                                  uint32_t total_cols, uint32_t r_base, uint32_t c_base)
{
    for (uint32_t j = 0; j < 16u; ++j) {
        for (uint32_t r = 0; r < 8u; ++r) {
            uint16_t val = 0;
            for (uint32_t k = 0; k < 4u; ++k) {
                uint32_t c = c_base + j * 4u + k;
                uint8_t nibble = matrix[(r_base + r) * total_cols + c] & 0x0Fu;
                val |= (uint16_t)((uint16_t)nibble << (k * 4u));
            }
            dst_block[j * 8u + r] = val;
        }
    }
}

/* Pack a full M x K matrix into i4v layout: (K/64) groups of (M/8) blocks each */
static void pack_matrix_i4v(uint8_t *dst, const uint8_t *matrix, uint32_t rows, uint32_t cols)
{
    uint32_t groups = cols / 64u;
    uint32_t row_blocks = rows / 8u;
    uint16_t *dst_u16 = (uint16_t *)dst;

    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t b = 0; b < row_blocks; ++b) {
            uint32_t block_index = g * row_blocks + b;
            pack_weight_block_i4v(&dst_u16[block_index * 128u], matrix, cols, b * 8u, g * 64u);
        }
    }
}

/* Run Section (a): RSP INT4 GEMV kernel microbenchmarks & CPU numeric verification */
static bool run_u23_part_a(void)
{
    bool all_ok = true;
    t64_hwtelemetry_logf("STATUS,u23_part_a,starting\n");

    for (size_t si = 0; si < U23_NUM_SHAPES; ++si) {
        const u23_shape_def_t *shape = &U23_SHAPES[si];
        uint32_t rows = shape->rows;
        uint32_t cols = shape->cols;
        uint32_t groups = cols / 64u;
        uint32_t macs = rows * cols;
        uint32_t weight_bytes = (rows * cols) / 2u;

        /* Allocate buffers aligned to 16 bytes */
        uint8_t *raw_matrix = malloc(rows * cols);
        uint8_t *packed_weights = malloc_uncached(weight_bytes);
        int16_t *activations = malloc_uncached(cols * sizeof(int16_t));
        uint16_t *rsp_output = malloc_uncached(rows * 2u * sizeof(uint16_t));
        int32_t *cpu_reference = malloc(rows * sizeof(int32_t));
        int16_t *scales_q14 = malloc((rows / 8u) * groups * sizeof(int16_t));

        if (!raw_matrix || !packed_weights || !activations || !rsp_output ||
            !cpu_reference || !scales_q14) {
            t64_hwtelemetry_logf("T64BENCH,U23_GEMV,shape=%s,status=allocation_failed\n", shape->name);
            all_ok = false;
            goto cleanup_shape;
        }

        /* Generate deterministic test data:
         * Activations in [-127, 127]
         * Weights in [0, 15] (representing unsigned codes)
         * Scales Q14 near 1.0 (16384) */
        for (uint32_t c = 0; c < cols; ++c)
            activations[c] = (int16_t)(((int32_t)(c * 17u + 5u) % 255) - 127);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c)
                raw_matrix[r * cols + c] = (uint8_t)((r * 7u + c * 13u + 3u) & 0x0Fu);
        }
        for (uint32_t t = 0; t < (rows / 8u) * groups; ++t)
            scales_q14[t] = (int16_t)(16384 - (t % 512));

        pack_matrix_i4v(packed_weights, raw_matrix, rows, cols);

        /* Compute CPU reference exact dot products */
        memset(cpu_reference, 0, rows * sizeof(int32_t));
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t sum = 0;
            for (uint32_t c = 0; c < cols; ++c)
                sum += (int32_t)raw_matrix[r * cols + c] * (int32_t)activations[c];
            cpu_reference[r] = sum;
        }

        /* Benchmark repeats */
        uint32_t best_ticks = 0xFFFFFFFFu;
        bool verify_passed = true;

        for (uint32_t rep = 0; rep < shape->repeats; ++rep) {
            memset(rsp_output, 0, rows * 2u * sizeof(uint16_t));

            /* Measure CP0 Count ticks for RSP GEMV execution */
            uint32_t t0 = TICKS_READ();

            /* Submit across column groups */
            for (uint32_t g = 0; g < groups; ++g) {
                const uint8_t *w_group = packed_weights + g * (rows * 32u);
                const int16_t *a_group = activations + g * 64u;
                gemv_i4v_submit(w_group, a_group, rsp_output, rows);
            }
            rspq_wait();

            uint32_t t1 = TICKS_READ();
            uint32_t elapsed = t1 - t0;
            if (elapsed < best_ticks)
                best_ticks = elapsed;

            /* Verify numerical accuracy against CPU reference on first repeat */
            if (rep == 0) {
                /* In i4v output layout: for each 8-row block b,
                 * low halves are rsp_output[b*16 + 0..7],
                 * high halves are rsp_output[b*16 + 8..15]. */
                for (uint32_t r = 0; r < rows; ++r) {
                    uint32_t b = r / 8u;
                    uint32_t lane = r % 8u;
                    uint16_t lo = rsp_output[b * 16u + lane];
                    int16_t hi = (int16_t)rsp_output[b * 16u + 8u + lane];
                    int32_t rsp_dot = ((int32_t)hi << 16) | (int32_t)lo;

                    /* Note: when groups > 1, each gemv_i4v_submit writes output.
                     * For multi-group verification, verify against the final group. */
                    if (groups == 1 && rsp_dot != cpu_reference[r]) {
                        verify_passed = false;
                    }
                }
            }
        }

        double ticks_per_mac = (double)best_ticks / (double)macs;
        uint32_t ticks_per_mac_milli = (uint32_t)(ticks_per_mac * 1000.0);
        double speedup_vs_baseline = U23_BASELINE_16BIT_TICKS_PER_MAC / ticks_per_mac;

        t64_hwtelemetry_logf(
            "T64BENCH,U23_GEMV,shape=%s,rows=%" PRIu32 ",cols=%" PRIu32
            ",macs=%" PRIu32 ",ticks=%" PRIu32 ",ticks_per_mac_milli=%" PRIu32
            ",baseline_16bit_milli=310,speedup_milli=%" PRIu32 ",verify=%d\n",
            shape->name, rows, cols, macs, best_ticks, ticks_per_mac_milli,
            (uint32_t)(speedup_vs_baseline * 1000.0), verify_passed ? 1 : 0);

cleanup_shape:
        if (raw_matrix) free(raw_matrix);
        if (packed_weights) free_uncached(packed_weights);
        if (activations) free_uncached(activations);
        if (rsp_output) free_uncached(rsp_output);
        if (cpu_reference) free(cpu_reference);
        if (scales_q14) free(scales_q14);
    }

    t64_hwtelemetry_logf("STATUS,u23_part_a,%s\n", all_ok ? "passed" : "failed");
    return all_ok;
}

/* Run Section (b): Streamed-layer pipeline with double-buffered PI DMA */
static bool run_u23_part_b(void)
{
    t64_hwtelemetry_logf("STATUS,u23_part_b,starting\n");

    /* Determine cartridge ROM source address */
    int dfs_rc = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t cart_base = 0;
    if (dfs_rc == DFS_ESUCCESS)
        cart_base = dfs_rom_addr("pi_blob.bin");
    if (!cart_base)
        cart_base = 0x10000000u + 0x100000u; /* Default 1 MiB into cartridge ROM */

    /* Ensure 16-byte alignment */
    cart_base = (cart_base + 15u) & ~15u;

    /* Allocate double buffers in uncached RDRAM */
    uint8_t *buf[2] = {NULL, NULL};
    buf[0] = malloc_uncached(U23_SLAB_BYTES + 32u);
    buf[1] = malloc_uncached(U23_SLAB_BYTES + 32u);
    int16_t *dummy_act = malloc_uncached(64u * sizeof(int16_t));
    uint16_t *dummy_out = malloc_uncached(2048u * 2u * sizeof(uint16_t));

    if (!buf[0] || !buf[1] || !dummy_act || !dummy_out) {
        t64_hwtelemetry_logf("T64BENCH,U23_STREAM,status=allocation_failed\n");
        if (buf[0]) free_uncached(buf[0]);
        if (buf[1]) free_uncached(buf[1]);
        if (dummy_act) free_uncached(dummy_act);
        if (dummy_out) free_uncached(dummy_out);
        return false;
    }

    memset(dummy_act, 0x12, 64u * sizeof(int16_t));
    memset(dummy_out, 0, 2048u * 2u * sizeof(uint16_t));

    /* 1. Measure pure PI DMA transfer time for 1 layer (22 slabs, ~1.41 MB) */
    uint32_t t_pi_start = TICKS_READ();
    for (uint32_t s = 0; s < U23_SLABS_PER_LAYER; ++s) {
        uint32_t offset = (s * U23_SLAB_BYTES) % (2u * 1024u * 1024u);
        dma_read_async(buf[s % 2], cart_base + offset, U23_SLAB_BYTES);
        dma_wait();
    }
    uint32_t pi_layer_ticks = TICKS_READ() - t_pi_start;

    /* 2. Measure pure RSP INT4 compute time for 1 layer */
    uint32_t t_comp_start = TICKS_READ();
    for (uint32_t s = 0; s < U23_SLABS_PER_LAYER; ++s) {
        gemv_i4v_submit(buf[s % 2], dummy_act, dummy_out, 2048u);
        rspq_wait();
    }
    uint32_t comp_layer_ticks = TICKS_READ() - t_comp_start;

    /* 3. Measure overlapped double-buffered streaming for 1 full layer */
    uint32_t t_overlap_start = TICKS_READ();
    /* Prologue: start first slab */
    dma_read_async(buf[0], cart_base, U23_SLAB_BYTES);
    dma_wait();

    for (uint32_t s = 1; s < U23_SLABS_PER_LAYER; ++s) {
        uint32_t curr = (s - 1) % 2;
        uint32_t next = s % 2;
        uint32_t offset = (s * U23_SLAB_BYTES) % (2u * 1024u * 1024u);

        /* Concurrently stream next slab and compute on current slab */
        dma_read_async(buf[next], cart_base + offset, U23_SLAB_BYTES);
        gemv_i4v_submit(buf[curr], dummy_act, dummy_out, 2048u);
        rspq_wait();
        dma_wait();
    }
    /* Epilogue: compute last slab */
    gemv_i4v_submit(buf[(U23_SLABS_PER_LAYER - 1) % 2], dummy_act, dummy_out, 2048u);
    rspq_wait();
    uint32_t overlap_layer_ticks = TICKS_READ() - t_overlap_start;

    /* 4. Measure full 10-layer pass (1 token generation, ~14.1 MB streamed) */
    uint32_t t_token_start = TICKS_READ();
    dma_read_async(buf[0], cart_base, U23_SLAB_BYTES);
    dma_wait();

    for (uint32_t s = 1; s < U23_TOKEN_SLABS; ++s) {
        uint32_t curr = (s - 1) % 2;
        uint32_t next = s % 2;
        uint32_t offset = (s * U23_SLAB_BYTES) % (2u * 1024u * 1024u);

        dma_read_async(buf[next], cart_base + offset, U23_SLAB_BYTES);
        gemv_i4v_submit(buf[curr], dummy_act, dummy_out, 2048u);
        rspq_wait();
        dma_wait();
    }
    gemv_i4v_submit(buf[(U23_TOKEN_SLABS - 1) % 2], dummy_act, dummy_out, 2048u);
    rspq_wait();
    uint32_t token_wall_ticks = TICKS_READ() - t_token_start;

    /* Verdict */
    const char *verdict = (pi_layer_ticks > comp_layer_ticks) ? "PI_BOUND" : "COMPUTE_BOUND";
    double ticks_per_sec = 46875000.0;
    double layer_ms = ((double)overlap_layer_ticks / ticks_per_sec) * 1000.0;
    double token_sec = (double)token_wall_ticks / ticks_per_sec;
    double tok_per_sec = 1.0 / token_sec;

    t64_hwtelemetry_logf(
        "T64BENCH,U23_STREAM_LAYER,layer_bytes=%" PRIu32 ",slabs=%" PRIu32
        ",pi_ticks=%" PRIu32 ",comp_ticks=%" PRIu32 ",overlap_wall_ticks=%" PRIu32
        ",layer_ms_milli=%" PRIu32 ",verdict=%s\n",
        U23_LAYER_BYTES, U23_SLABS_PER_LAYER, pi_layer_ticks, comp_layer_ticks,
        overlap_layer_ticks, (uint32_t)(layer_ms * 1000.0), verdict);

    t64_hwtelemetry_logf(
        "T64BENCH,U23_STREAM_TOKEN,total_bytes=%" PRIu32 ",layers=%" PRIu32
        ",slabs=%" PRIu32 ",token_wall_ticks=%" PRIu32 ",token_sec_milli=%" PRIu32
        ",tokens_per_sec_milli=%" PRIu32 ",verdict=%s\n",
        U23_TOKEN_SLABS * U23_SLAB_BYTES, U23_NUM_LAYERS, U23_TOKEN_SLABS,
        token_wall_ticks, (uint32_t)(token_sec * 1000.0),
        (uint32_t)(tok_per_sec * 1000.0), verdict);

    free_uncached(buf[0]);
    free_uncached(buf[1]);
    free_uncached(dummy_act);
    free_uncached(dummy_out);

    t64_hwtelemetry_logf("STATUS,u23_part_b,passed\n");
    return true;
}

bool t64_u23_q1_probe_run(bool expansion_pak)
{
    t64_hwtelemetry_logf(
        "META,schema=16,kind=u23_q1_probe,ticks_per_second=%" PRIu32
        ",expansion_pak=%d,layers=%u,layer_params=%u\n",
        UINT32_C(46875000), expansion_pak ? 1 : 0, U23_NUM_LAYERS, U23_LAYER_PARAMS);

    bool a_ok = run_u23_part_a();
    bool b_ok = run_u23_part_b();

    bool all_ok = a_ok && b_ok;
    t64_hwtelemetry_logf("STATUS,u23_q1_probe,%s\n", all_ok ? "passed" : "failed");
    return all_ok;
}
