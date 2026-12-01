#ifndef T64_RSP_MULTIPOS_Q6_PROBE_FIXTURES_H
#define T64_RSP_MULTIPOS_Q6_PROBE_FIXTURES_H

/* T7/T8 discriminating fixtures for the Q6 RSP probe (q6-test-plan.md).
 *
 * T7: every packed weight nibble is 8 (centered zero) with nonzero
 *     activations. A correct unpack/dot is exactly 0 for every row at every
 *     M; any nonzero row isolates the unpack/dot path.
 * T8: every 64-column activation group sums to zero with scale=512, so the
 *     correction is exactly zero and the scale is identity; the output must
 *     equal the raw dot.
 *
 * These builders are separate from t64mp_build_fixture() so the committed
 * fixtures 0..3 and the candidate ROM contract are untouched.
 */

#include <stdint.h>
#include <string.h>

#include "q6_contract.h"
#include "q6_mailbox_wire.h"

enum {
    T64MP_PROBE_T7 = 0,
    T64MP_PROBE_T8 = 1,
    T64MP_PROBE_COUNT = 2,
};

static inline void t64mp_probe_activations(unsigned kind,
                                           int16_t act[T64MP_MAX_POSITIONS][T64MP_COLS],
                                           int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS])
{
    for (unsigned p = 0; p < T64MP_MAX_POSITIONS; ++p) {
        for (unsigned c = 0; c < T64MP_COLS; ++c) {
            int value;
            if (kind == T64MP_PROBE_T7) {
                value = (int)((c * 173u + p * 97u + 41u) % 4093u) - 2046;
            } else {
                const unsigned j = c % T64MP_GROUP;
                const unsigned g = c / T64MP_GROUP;
                const int magnitude =
                    (int)(((j / 2u) * 29u + p * 7u + g * 13u) % 97u) + 1;
                value = (j & 1u) ? -magnitude : magnitude;
            }
            act[p][c] = (int16_t)value;
        }
        for (unsigned g = 0; g < T64MP_GROUPS; ++g) {
            int32_t sum = 0;
            for (unsigned c = g * T64MP_GROUP; c < (g + 1) * T64MP_GROUP; ++c)
                sum += act[p][c];
            sums[p][g] = sum;
        }
    }
}

static inline void t64mp_build_probe_fixture(unsigned kind,
                                             uint8_t codes[T64MP_CODE_BYTES],
                                             uint8_t scales[T64MP_SCALE_BYTES],
                                             int16_t act[T64MP_MAX_POSITIONS][T64MP_COLS],
                                             int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS])
{
    memset(codes, 0, T64MP_CODE_BYTES);
    for (size_t i = 0; i < T64MP_SCALE_BYTES; i += 2) t64mp_be16(scales + i, 512);
    t64mp_probe_activations(kind, act, sums);
    for (unsigned r = 0; r < T64MP_ROWS; ++r) {
        for (unsigned c = 0; c < T64MP_COLS; ++c) {
            const unsigned nibble = kind == T64MP_PROBE_T7 ? 8u :
                (((r * 7u + c * 11u + (r ^ c) * 3u + 5u) >> 1) & 15u);
            t64mp_store_code(codes, r, c, nibble);
        }
    }
}

/* Host-oracle expected output hash for one fixture and M. Returns 0 if the
 * independent int64 oracle overflows int32 (not expected for these fixtures). */
static inline uint32_t t64mp_probe_expected_hash(unsigned kind,
                                                 const uint8_t codes[T64MP_CODE_BYTES],
                                                 const uint8_t scales[T64MP_SCALE_BYTES],
                                                 const int16_t act[T64MP_MAX_POSITIONS][T64MP_COLS],
                                                 unsigned m,
                                                 int32_t out[T64MP_MAX_POSITIONS][T64MP_ROWS])
{
    (void)kind;
    for (unsigned p = 0; p < m; ++p)
        if (!t64mp_oracle(codes, scales, act[p], out[p])) return 0;
    return t64q6mb_hash_i32_be(&out[0][0], m * T64MP_ROWS);
}

#endif
