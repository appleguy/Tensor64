#include <stdio.h>
#include <string.h>
#include "../kernels/t64_kernels.h"
#include "q6_contract.h"
#include "q6_mailbox_wire.h"

int main(void)
{
    static uint8_t codes[T64MP_CODE_BYTES];
    static uint8_t scales[T64MP_SCALE_BYTES];
    static int16_t act[T64MP_MAX_POSITIONS][T64MP_COLS];
    static int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS];
    static int32_t oracle[T64MP_ROWS];
    static int32_t production[T64MP_ROWS];
    static int32_t fixture_output[T64MP_MAX_POSITIONS * T64MP_ROWS];
    const unsigned m_values[] = { 1, 2, 4, 8 };
    unsigned comparisons = 0;

    /* The production RSP command stores eight low halves followed by eight
     * high halves. This captured first group began C084 87AD ..., which the
     * old row-major int32 read reported as 0xC08487AD instead of row0 0xC084. */
    static uint8_t production_raw[T64MP_OUTPUT_BYTES];
    static int32_t unpacked[T64MP_ROWS];
    t64mp_build_fixture(0, codes, scales, act, sums);
    if (!t64mp_oracle(codes, scales, act[0], oracle) ||
        oracle[0] != 49284 || oracle[1] != 34733) {
        fprintf(stderr, "fixture 0 does not reproduce the captured first two low halves\n");
        return 1;
    }
    const uint32_t captured_word = ((uint32_t)oracle[0] << 16) | (uint16_t)oracle[1];
    const int64_t captured_word_signed = captured_word <= INT32_MAX ? (int64_t)captured_word :
                                         (int64_t)captured_word - INT64_C(0x100000000);
    if (captured_word_signed != INT64_C(-1065056339)) {
        fprintf(stderr, "fixture 0 no longer reproduces the captured row-major read\n");
        return 1;
    }
    for (unsigned r = 0; r < T64MP_ROWS; ++r) {
        const int32_t expected = oracle[r];
        const uint32_t bits = (uint32_t)expected;
        const size_t group = (size_t)(r / 8u) * 32u;
        t64mp_be16(production_raw + group + (r % 8u) * 2u, (uint16_t)bits);
        t64mp_be16(production_raw + group + 16u + (r % 8u) * 2u,
                   (uint16_t)(bits >> 16));
    }
    if (!t64mp_unpack_production_output(production_raw, T64MP_ROWS, unpacked)) {
        fprintf(stderr, "production RSP planar output decoder rejected 32 rows\n");
        return 1;
    }
    for (unsigned r = 0; r < T64MP_ROWS; ++r) {
        if (unpacked[r] != oracle[r]) {
            fprintf(stderr, "production RSP planar decode mismatch row=%u expected=%d got=%d\n",
                    r, oracle[r], unpacked[r]);
            return 1;
        }
    }
    printf("PASS production RSP planar decoder reproduces captured row-major mismatch\n");
    if (t64mp_unpack_production_output(production_raw, 31, unpacked)) {
        fprintf(stderr, "production RSP planar decoder accepted a partial 8-row group\n");
        return 1;
    }

    for (unsigned fixture = 0; fixture < 4; ++fixture) {
        t64mp_build_fixture(fixture, codes, scales, act, sums);
        const t64_mat matrix = { T64MP_ROWS, T64MP_COLS, codes, scales };
        for (unsigned mi = 0; mi < sizeof(m_values) / sizeof(m_values[0]); ++mi) {
            const unsigned m = m_values[mi];
            for (unsigned p = 0; p < m; ++p) {
                if (!t64mp_oracle(codes, scales, act[p], oracle)) {
                    fprintf(stderr, "fixture %u position %u exceeds checked int32\n", fixture, p);
                    return 1;
                }
                const t64_quant q = { act[p], sums[p], 1.0f, T64MP_COLS };
                if (!t64_gemv_i4_q6(&matrix, &q, production)) {
                    fprintf(stderr, "production CPU GEMV rejected fixture %u position %u\n", fixture, p);
                    return 1;
                }
                for (unsigned r = 0; r < T64MP_ROWS; ++r) {
                    if (oracle[r] != production[r]) {
                        fprintf(stderr,
                                "mismatch fixture=%u m=%u position=%u row=%u oracle=%d production=%d\n",
                                fixture, m, p, r, oracle[r], production[r]);
                        return 1;
                    }
                    fixture_output[p * T64MP_ROWS + r] = oracle[r];
                    ++comparisons;
                }
            }
        }
        for (unsigned mi = 0; mi < sizeof(m_values) / sizeof(m_values[0]); ++mi) {
            const unsigned m = m_values[mi];
            printf("Q6GOLDEN,fixture=%u,m=%u,hash=%08x\n", fixture, m,
                   t64q6mb_hash_i32_be(fixture_output, m * T64MP_ROWS));
        }
    }

    static int32_t zeros[T64MP_MAX_POSITIONS * T64MP_ROWS];
    for (unsigned mi = 0; mi < sizeof(m_values) / sizeof(m_values[0]); ++mi) {
        const unsigned m = m_values[mi];
        printf("Q6ZERO,m=%u,hash=%08x\n", m,
               t64q6mb_hash_i32_be(zeros, m * T64MP_ROWS));
    }

    /* The larger scale combined with the +/-8191 fixture is intentionally
     * rejected because its eight-group sum exceeds the production int32 ABI. */
    t64mp_build_fixture(3, codes, scales, act, sums);
    for (size_t i = 0; i < T64MP_SCALE_BYTES; i += 2)
        t64mp_be16(scales + i, 65535);
    const t64_mat overflow_matrix = { T64MP_ROWS, T64MP_COLS, codes, scales };
    const t64_quant overflow_q = { act[0], sums[0], 1.0f, T64MP_COLS };
    if (t64mp_oracle(codes, scales, act[0], oracle) ||
        t64_gemv_i4_q6(&overflow_matrix, &overflow_q, production)) {
        fprintf(stderr, "overflow fixture was not rejected by both int32 implementations\n");
        return 1;
    }
    printf("PASS q6 oracle == production CPU GEMV: %u row comparisons across M=1/2/4/8\n",
           comparisons);
    printf("PASS q6 oracle and production CPU GEMV both reject int32 overflow\n");
    return 0;
}
