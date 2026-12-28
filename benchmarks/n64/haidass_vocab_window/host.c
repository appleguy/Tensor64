#include "window.h"
#include <assert.h>
#include <stdio.h>

int main(void)
{
    unsigned histogram[3] = {0};
    for (unsigned i = 0; i < CASES; i++) {
        unsigned arm = arm_index(arms[i]);
        histogram[arm]++;
        assert(arms[i] == arms[(i / 6) * 6 + (5 - i % 6)]);
        unsigned ready = BAND;
        unsigned retired = 0;
        for (unsigned p = 0; p < 3; p++) {
            cut q = cuts[arm == 2][p];
            unsigned cart = CART0 + q.offset;
            assert(q.offset == ready && q.bytes > 0);
            assert((cart % PAGE) + q.bytes <= PAGE);
            assert(((BASE + q.offset) | cart | q.bytes) % 16 == 0);
            for (unsigned op = W0; op <= F1; op <<= 1) {
                if (!(work[arm][p] & op))
                    continue;
                unsigned band = op >= W1;
                assert(ready >= (band + 1) * BAND);
                assert(retired == op - 1);
                retired |= op;
            }
            ready += q.bytes;
        }
        assert(retired == 15 && ready == 3 * BAND);
    }
    assert(histogram[0] == 4 && histogram[1] == 4 && histogram[2] == 4);
    assert(cuts[0][2].bytes == 66048 && cuts[1][1].bytes == 53248);
    static int32_t raw[GROUPS * ROWS];
    float out[ROWS], scale[ROWS], peak = -0x1p120f, ref_peak = peak;
    unsigned winner = 999, ref_winner = winner;
    for (unsigned band = 0; band < 2; band++) {
        for (unsigned r = 0; r < ROWS; r++) {
            scale[r] = fp32(scale_bits(band, r));
            for (unsigned g = 0; g < GROUPS; g++)
                raw[g * ROWS + r] = ref_group(band, r, g) * 256;
        }
        scaled_rows(raw, scale, out, band, &winner, &peak);
        for (unsigned r = 0; r < ROWS; r++) {
            int64_t dot = 0;
            for (unsigned col = 0; col < COLS; col++) {
                unsigned index = band * BAND + ((col / GROUP) * ROWS + r) * GROUP + col % GROUP;
                int w = expected_byte(index);
                dot += (w < 128 ? w : w - 256) * (int64_t)activation(col);
            }
            float ref = (float)dot * (scale[r] * ACT_SCALE);
            assert(memcmp(out + r, &ref, 4) == 0);
            if (ref > ref_peak) {
                ref_peak = ref;
                ref_winner = band * ROWS + r;
            }
        }
    }
    assert(winner == ref_winner);
    assert(expected_byte(BAND - 1) != expected_byte(BAND));
    printf("host geometry=12 heads=24 full_dots=256 raw_groups=4096 winner=%u\n", winner);
}
