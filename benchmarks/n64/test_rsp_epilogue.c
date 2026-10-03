#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "rsp/rsp_epilogue_ref.h"

static const char *get_pack_path(void)
{
    const char *p = getenv("T64_PACK");
    if (p) return p;
    FILE *f = fopen("data/falcon-h1-tiny-90m-g64.t64f", "rb");
    if (f) { fclose(f); return "data/falcon-h1-tiny-90m-g64.t64f"; }
    f = fopen("../../data/falcon-h1-tiny-90m-g64.t64f", "rb");
    if (f) { fclose(f); return "../../data/falcon-h1-tiny-90m-g64.t64f"; }
    return "data/falcon-h1-tiny-90m-g64.t64f";
}

int main(void)
{
    printf("====================================================================\n");
    printf(" RSP SIMD Fixed-Point Epilogue Verification Test\n");
    printf(" Model: Falcon-H1-Tiny-90M (g64 INT4 + FP32/BF16 metadata)\n");
    printf(" Q-Formats: Scale Q%d, Zero-Point Q%d, Output Shift %d\n",
           T64_EPI_Q_SCALE, T64_EPI_Q_ZERO, T64_EPI_OUT_SHIFT);
    printf("====================================================================\n\n");

    const char *pack_path = get_pack_path();
    FILE *f = fopen(pack_path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open model pack at %s\n", pack_path);
        return 1;
    }

    uint8_t hdr[128];
    if (fread(hdr, 1, 128, f) != 128) {
        fprintf(stderr, "Error: Failed to read model header\n");
        fclose(f);
        return 1;
    }

    uint32_t dir_off = ((uint32_t)hdr[52] << 24) | ((uint32_t)hdr[53] << 16) |
                       ((uint32_t)hdr[54] << 8)  | (uint32_t)hdr[55];
    uint32_t tcount  = ((uint32_t)hdr[56] << 24) | ((uint32_t)hdr[57] << 16) |
                       ((uint32_t)hdr[58] << 8)  | (uint32_t)hdr[59];

    printf("[1/3] Verifying numerical accuracy across model tensors and real weights...\n");

    double sum_sq_err = 0.0;
    double max_err = 0.0;
    double max_dyn_range = 262144.0; /* 32768 * 8 (16-bit unscaled fixed-point dynamic range) */
    uint64_t total_tested = 0;

    /* Pseudo-random activations with realistic distribution (mean ~ 0, std ~ 120) */
    int16_t sample_acts[4][64];
    for (int a = 0; a < 4; ++a) {
        for (int c = 0; c < 64; ++c) {
            int32_t val = (int32_t)(((c * 17 + a * 31 + 13) % 251) - 125);
            sample_acts[a][c] = (int16_t)(val * 2);
        }
    }

    /* Test across 24 layers */
    uint32_t tested_tensors = 0;
    for (uint32_t t = 1; t < tcount && tested_tensors < 32; t += (tcount / 32)) {
        if (fseek(f, dir_off + t * 32, SEEK_SET) != 0) break;
        uint8_t rec[32];
        if (fread(rec, 1, 32, f) != 32) break;

        uint32_t rows       = ((uint32_t)rec[0] << 24) | ((uint32_t)rec[1] << 16) | ((uint32_t)rec[2] << 8) | (uint32_t)rec[3];
        uint32_t offset     = ((uint32_t)rec[16] << 24) | ((uint32_t)rec[17] << 16) | ((uint32_t)rec[18] << 8) | (uint32_t)rec[19];
        uint32_t code_bytes = ((uint32_t)rec[24] << 24) | ((uint32_t)rec[25] << 16) | ((uint32_t)rec[26] << 8) | (uint32_t)rec[27];

        uint32_t meta_off = offset + code_bytes;
        if (fseek(f, meta_off, SEEK_SET) != 0) break;

        uint32_t *meta_words = (uint32_t *)malloc(rows * sizeof(uint32_t));
        if (!meta_words) break;
        for (uint32_t i = 0; i < rows; ++i) {
            uint8_t buf[4];
            if (fread(buf, 1, 4, f) != 4) { free(meta_words); fclose(f); return 1; }
            meta_words[i] = ((uint32_t)buf[0] << 24) | ((uint32_t)buf[1] << 16) | ((uint32_t)buf[2] << 8) | (uint32_t)buf[3];
        }

        /* Read packed weights for first few blocks */
        uint32_t num_blocks = (rows < 64) ? (rows / 8) : 8;
        uint8_t *w_bytes = (uint8_t *)malloc(num_blocks * 256);
        if (!w_bytes) { free(meta_words); break; }
        if (fseek(f, offset, SEEK_SET) == 0) {
            if (fread(w_bytes, 1, num_blocks * 256, f) == num_blocks * 256) {
                for (int a = 0; a < 4; ++a) {
                    const int16_t *act = sample_acts[a];
                    int32_t gsum = 0;
                    for (int c = 0; c < 64; ++c) gsum += act[c];

                    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
                        int16_t sq[8], zq[8];
                        float s_flt[8], b_flt[8];
                        int32_t dots[8];

                        for (int r_idx = 0; r_idx < 8; ++r_idx) {
                            uint32_t row = blk * 8 + r_idx;
                            uint32_t mw = meta_words[row];
                            rsp_epilogue_meta_to_fixed(mw, &sq[r_idx], &zq[r_idx]);
                            s_flt[r_idx] = rsp_epilogue_bf16_to_f32((uint16_t)(mw >> 16));
                            b_flt[r_idx] = rsp_epilogue_bf16_to_f32((uint16_t)(mw & 0xFFFFu));

                            /* Compute exact int4 dot product */
                            int32_t d = 0;
                            for (uint32_t j = 0; j < 16; ++j) {
                                size_t w_idx = blk * 256 + j * 16 + r_idx * 2;
                                uint16_t w_word = ((uint16_t)w_bytes[w_idx] << 8) | w_bytes[w_idx + 1];
                                for (uint32_t k = 0; k < 4; ++k) {
                                    uint32_t code = (w_word >> (4 * k)) & 0xFu;
                                    d += (int32_t)code * (int32_t)act[4 * j + k];
                                }
                            }
                            dots[r_idx] = d;
                        }

                        int16_t out_fixed[8];
                        rsp_epilogue_ref_block8(dots, gsum, sq, zq, out_fixed);

                        for (int r_idx = 0; r_idx < 8; ++r_idx) {
                            float v_flt = s_flt[r_idx] * (float)dots[r_idx] + b_flt[r_idx] * (float)gsum;
                            float v_fix = rsp_epilogue_fixed_to_unscaled(out_fixed[r_idx]);
                            double err = fabs((double)v_flt - (double)v_fix);
                            if (err > max_err) max_err = err;
                            sum_sq_err += err * err;
                            total_tested++;
                        }
                    }
                }
            }
        }

        free(w_bytes);
        free(meta_words);
        tested_tensors++;
    }

    fclose(f);

    double mse = sum_sq_err / (double)total_tested;
    double psnr = 10.0 * log10((max_dyn_range * max_dyn_range) / mse);

    printf("  - Total test evaluations: %llu\n", (unsigned long long)total_tested);
    printf("  - Maximum absolute error: %.4f (threshold: < 5.0)\n", max_err);
    printf("  - Peak Signal-to-Noise Ratio (PSNR): %.2f dB (threshold: > 70.0 dB)\n", psnr);

    bool err_pass = (max_err < 5.0);
    bool psnr_pass = (psnr > 70.0);

    printf("  - Metric Status: Max Error %s, PSNR %s\n\n",
           err_pass ? "PASS" : "FAIL", psnr_pass ? "PASS" : "FAIL");

    printf("[2/3] Verifying 8-lane vector block bit-faithfulness...\n");
    int32_t test_dots[8] = {-30000, -15000, -5000, 0, 5000, 15000, 30000, 45000};
    int16_t test_sq[8] = {4500, -3200, 1100, -890, 5500, -4200, 2800, -1500};
    int16_t test_zq[8] = {15360, 14800, 16100, 15500, 14900, 16200, 15100, 15800};
    int32_t test_gsum = 3500;
    int16_t blk_out[8];
    rsp_epilogue_ref_block8(test_dots, test_gsum, test_sq, test_zq, blk_out);

    bool blk_pass = true;
    for (int k = 0; k < 8; ++k) {
        int16_t lane_out = rsp_epilogue_ref_lane(test_dots[k], test_gsum, test_sq[k], test_zq[k]);
        if (lane_out != blk_out[k]) {
            printf("  - Mismatch at lane %d: lane=%d block=%d\n", k, lane_out, blk_out[k]);
            blk_pass = false;
        }
    }
    printf("  - 8-lane vector consistency: %s\n\n", blk_pass ? "PASS" : "FAIL");

    printf("[3/3] End-to-end golden check: NOT covered here; run the native_falcon harness with the epilogue flag wired in.\n\n");

    if (err_pass && psnr_pass && blk_pass) {
        printf("====================================================================\n");
        printf(" RESULT: ALL TESTS PASSED SUCCESSFULLY\n");
        printf("====================================================================\n");
        return 0;
    } else {
        printf("====================================================================\n");
        printf(" RESULT: VERIFICATION FAILED\n");
        printf("====================================================================\n");
        return 1;
    }
}
