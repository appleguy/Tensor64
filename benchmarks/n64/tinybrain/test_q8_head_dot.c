#include "q8_head_dot.h"

#include <assert.h>
#include <stdio.h>

_Static_assert(Q8_HEAD_COLUMNS == 768 && Q8_HEAD_ROW_BYTES == 816, "native head shape");

static uint32_t float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static float oracle_half(uint16_t half)
{
    int exponent = (half >> 10) & 31;
    int fraction = half & 1023;
    float magnitude = exponent == 0 ? ldexpf((float)fraction, -24)
                                     : ldexpf((float)(1024 + fraction), exponent - 25);
    return half & 0x8000u ? -magnitude : magnitude;
}

static void set_half(uint8_t *block, uint16_t half)
{
    block[0] = (uint8_t)half;
    block[1] = (uint8_t)(half >> 8);
}

static void test_preparation_and_integer_edges(void)
{
    float x[768] = {127.0f, -127.0f, 0.5f, -0.5f, 1.5f, -1.5f, -0.0f};
    int8_t codes[768];
    float scales[24];
    const int8_t expected[] = {127, -127, 1, -1, 2, -2, 0};
    memset(codes, 0x55, sizeof(codes));
    q8_head_prepare(x, codes, scales);
    assert(memcmp(codes, expected, sizeof(expected)) == 0);
    assert(scales[0] == 1.0f);
    for (int i = (int)sizeof(expected); i < 768; ++i)
        assert(codes[i] == 0);
    for (int block = 1; block < 24; ++block)
        assert(float_bits(scales[block]) == 0);

    uint8_t row[816] = {0};
    set_half(row, 0x3c00u);
    memset(codes, 0, sizeof(codes));
    memset(row + 2, 0x80, 32);
    for (int lane = 0; lane < 32; ++lane)
        codes[lane] = INT8_MIN;
    assert(q8_head_dot(row, codes, scales) == 524288.0f);
    memset(row + 2, 0x7f, 32);
    assert(q8_head_dot(row, codes, scales) == -520192.0f);
    memset(x, 0, sizeof(x));
    x[0] = -0.0f;
    q8_head_prepare(x, codes, scales);
    set_half(row, 0xfa0bu);
    assert(float_bits(q8_head_dot(row, codes, scales)) == 0);

    x[0] = 0x1p-149f;
    x[32] = 180.0f * 0x1p-149f;
    x[33] = -x[32];
    q8_head_prepare(x, codes, scales);
    assert(float_bits(scales[0]) == 0 && codes[0] == 0);
    assert(float_bits(scales[1]) == 1 && codes[32] == INT8_MAX && codes[33] == INT8_MIN);
}

static void test_reduction_order(void)
{
    uint8_t row[816] = {0};
    int8_t codes[768] = {1, [32] = 1, [64] = -1};
    float scales[24] = {0x1p24f, 1.0f, 0x1p24f};
    for (int block = 0; block < 3; ++block) {
        set_half(row + block * 34, 0x3c00u);
        row[block * 34 + 2] = 1;
    }
    /* The middle 1 rounds away when added to +2^24 before cancellation. */
    assert(float_bits(q8_head_dot(row, codes, scales)) == 0);
}

static uint32_t draw(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static void test_matched_band(void)
{
    static const uint16_t signed_scales[] = {
        0, 0x8000, 1, 0x8001, 0x017b, 0x817b, 0x03ff, 0x83ff,
        0x0400, 0x8400, 0x3a19, 0xba19, 0x7bff, 0xfbff,
    };
    static const uint16_t positive_scales[] = {0x041d, 0x0ae5, 0x1a71, 0x2b35, 0x3437, 0x3a19, 0x7a0b};
    static const int expected_winner[] = {80, 83, 89};
    uint32_t state = 0x50524131u;
    float x[768], scales[24];
    int8_t codes[768];
    for (int i = 0; i < 768; ++i)
        x[i] = ((int)(draw(&state) & 2047u) - 1024) / 1024.0f;
    q8_head_prepare(x, codes, scales);

    /* Check preparation against the wider integer path used by .6. */
    int16_t wide_codes[768];
    float reference_scales[24];
    for (int block = 0; block < 24; ++block) {
        float peak = 0.0f;
        for (int lane = 0; lane < 32; ++lane) {
            float magnitude = fabsf(x[block * 32 + lane]);
            if (magnitude > peak)
                peak = magnitude;
        }
        reference_scales[block] = (float)((double)peak / 127.0);
        assert(float_bits(scales[block]) == float_bits(reference_scales[block]));
        for (int lane = 0; lane < 32; ++lane) {
            int column = block * 32 + lane;
            float quotient = (float)((double)x[column] / reference_scales[block]);
            wide_codes[column] = (int16_t)(float)((double)quotient + copysign(0.5, quotient));
            assert(codes[column] == wide_codes[column]);
        }
    }

    int winners[3] = {0};
    float best[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int index = 0; index < 128; ++index) {
        _Alignas(2) uint8_t storage[817];
        uint8_t *row = storage + 1;
        int32_t dots[24] = {0};
        for (int block = 0; block < 24; ++block) {
            for (int lane = 0; lane < 32; ++lane) {
                int weight = (int)(draw(&state) >> 24) - 128;
                row[block * 34 + 2 + lane] = (uint8_t)weight;
                dots[block] += wide_codes[block * 32 + lane] * weight;
            }
        }
        for (int fixture = 0; fixture < 3; ++fixture) {
            float expected = 0.0f;
            for (int block = 0; block < 24; ++block) {
                int tile_scale = (index / 8) * 192 + block * 8 + index % 8;
                uint16_t patterns[] = {
                    (uint16_t)(0x2000 - 0x0400 * ((index + block) % 4)),
                    signed_scales[tile_scale % 14],
                    positive_scales[tile_scale % 7],
                };
                uint16_t half = patterns[fixture];
                set_half(row + block * 34, half);
                float product = (float)((double)reference_scales[block] * oracle_half(half));
                float contribution = (float)((double)dots[block] * product);
                expected = (float)((double)expected + contribution);
            }
            float actual = q8_head_dot(row, codes, scales);
            assert(float_bits(actual) == float_bits(expected));
            if (actual > best[fixture]) {
                best[fixture] = actual;
                winners[fixture] = index;
            }
        }
    }
    for (int fixture = 0; fixture < 3; ++fixture)
        assert(winners[fixture] == expected_winner[fixture]);
}

int main(void)
{
    for (unsigned half = 0; half < 65536; ++half)
        if ((half & 0x7c00u) != 0x7c00u)
            assert(float_bits(q8_head_half((uint16_t)half)) ==
                   float_bits(oracle_half((uint16_t)half)));
    test_preparation_and_integer_edges();
    test_reduction_order();
    test_matched_band();
    puts("Q8_HEAD,OK,finite_half=63488,band_logits=384,winners=80/83/89");
    return 0;
}
