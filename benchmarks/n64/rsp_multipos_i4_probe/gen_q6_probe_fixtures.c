/* Host fixture generator and oracle for the Q6 T7/T8 probes.
 *
 * Build:  cc -std=c11 -O2 -Wall -Wextra -Werror -I. -I../kernels \
 *            gen_q6_probe_fixtures.c -o obj_q6/gen_q6_probe_fixtures
 * Run:    obj_q6/gen_q6_probe_fixtures
 *
 * Writes obj_q6/q6_probe_t7.bin and obj_q6/q6_probe_t8.bin (codes 8192 B,
 * scales 64 B, activations 8192 B, sums 256 B; 16,704 B each) and prints the
 * host-oracle expected hash for M=1/2/4/8. The ROM builds the same fixtures
 * from q6_probe_fixtures.h, so the bytes are identical by construction.
 */
#include <stdio.h>
#include <string.h>

#include "q6_contract.h"
#include "q6_probe_fixtures.h"

static uint8_t codes[T64MP_CODE_BYTES];
static uint8_t scales[T64MP_SCALE_BYTES];
static int16_t act[T64MP_MAX_POSITIONS][T64MP_COLS];
static int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS];
static int32_t out[T64MP_MAX_POSITIONS][T64MP_ROWS];

static int write_fixture(const char *path)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    if (fwrite(codes, 1, sizeof(codes), f) != sizeof(codes) ||
        fwrite(scales, 1, sizeof(scales), f) != sizeof(scales) ||
        fwrite(act, 1, sizeof(act), f) != sizeof(act) ||
        fwrite(sums, 1, sizeof(sums), f) != sizeof(sums)) {
        perror(path);
        fclose(f);
        return 1;
    }
    fclose(f);
    return 0;
}

int main(void)
{
    const unsigned m_values[] = { 1, 2, 4, 8 };
    int rc = 0;

    for (unsigned kind = 0; kind < T64MP_PROBE_COUNT; ++kind) {
        const char *name = kind == T64MP_PROBE_T7 ? "t7" : "t8";
        char path[64];
        t64mp_build_probe_fixture(kind, codes, scales, act, sums);

        unsigned nonzero_sums = 0;
        for (unsigned p = 0; p < T64MP_MAX_POSITIONS; ++p)
            for (unsigned g = 0; g < T64MP_GROUPS; ++g)
                nonzero_sums += sums[p][g] != 0;

        unsigned nonzero_oracle = 0;
        for (unsigned p = 0; p < T64MP_MAX_POSITIONS; ++p) {
            if (!t64mp_oracle(codes, scales, act[p], out[p])) {
                fprintf(stderr, "oracle overflow fixture=%s position=%u\n", name, p);
                return 1;
            }
            for (unsigned r = 0; r < T64MP_ROWS; ++r)
                nonzero_oracle += out[p][r] != 0;
        }

        snprintf(path, sizeof(path), "obj_q6/q6_probe_%s.bin", name);
        if (write_fixture(path)) return 1;

        printf("T64MPQ,FIXTURE,name=%s,bytes=%zu,nonzero_group_sums=%u,"
               "nonzero_oracle_rows=%u,file=%s\n",
               name, sizeof(codes) + sizeof(scales) + sizeof(act) + sizeof(sums),
               nonzero_sums, nonzero_oracle, path);
        printf("T64MPQ,FIXTURE_CHECK,name=%s,t7_all_zero=%u,t8_sums_zero=%u\n",
               name, kind == T64MP_PROBE_T7 ? (unsigned)(nonzero_oracle == 0) : 0u,
               kind == T64MP_PROBE_T8 ? (unsigned)(nonzero_sums == 0) : 0u);
        if (kind == T64MP_PROBE_T7 && nonzero_oracle != 0) {
            fprintf(stderr, "T7 oracle is not all zero\n");
            rc = 1;
        }
        if (kind == T64MP_PROBE_T8 && nonzero_sums != 0) {
            fprintf(stderr, "T8 group sums are not all zero\n");
            rc = 1;
        }

        for (unsigned mi = 0; mi < sizeof(m_values) / sizeof(m_values[0]); ++mi) {
            const unsigned m = m_values[mi];
            const uint32_t hash = t64mp_probe_expected_hash(kind, codes, scales, act, m, out);
            printf("T64MPQ,EXPECT,name=%s,m=%u,hash=%08x", name, m, hash);
            if (m == 1) {
                printf(",row0=%d,row1=%d,row2=%d,row3=%d",
                       out[0][0], out[0][1], out[0][2], out[0][3]);
            }
            printf("\n");
        }
    }
    return rc;
}
