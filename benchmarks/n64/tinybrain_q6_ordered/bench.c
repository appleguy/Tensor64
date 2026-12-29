__attribute__((noinline))
float q6_control(const uint8_t *row, const float *in, int cols)
{
    return tb_v8_dot_q6(row, in, cols);
}

__attribute__((noinline))
float q6_candidate(const uint8_t *row, const float *in, int cols)
{
    return tb_q6_fixed(row, in, cols);
}

#ifndef Q6_OBJECT_ONLY
#include <assert.h>
#include <stdio.h>
#include <time.h>

enum { ROWS = 128, REPEATS = 128, FIXTURES = 32 };
static _Alignas(16) uint8_t weights[ROWS * 630];
static float in[768], scores[ROWS];
static volatile unsigned sink;
static uint32_t rng = 0x3e5cdc79;

static unsigned next(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static uint32_t bits(float value)
{
    uint32_t out;
    memcpy(&out, &value, sizeof out);
    return out;
}

static void fixture(int cols, unsigned which)
{
    const int blocks = cols / 256;
    const uint16_t factors[] = {0, 0x8000, 1, 0x8001, 0x3555, 0xb555, 0x7bff, 0xfbff};
    for (int row = 0; row < ROWS; ++row) {
        for (int g = 0; g < blocks; ++g) {
            uint8_t *block = weights + (row * blocks + g) * 210;
            for (int i = 0; i < 208; ++i)
                block[i] = (uint8_t)next();
            if (which < 4) {
                memset(block, which & 1 ? 255 : 0, 192);
                for (int i = 192; i < 208; ++i)
                    block[i] = i & 1 ? 127 : 128;
            }
            const uint16_t h = factors[(which + row + g) % 8];
            block[208] = h;
            block[209] = h >> 8;
        }
    }
    for (int i = 0; i < cols; ++i)
        in[i] = which == 0 ? -0.0f : ((int)(next() & 65535) - 32768) * 0x1p-13f;
}

static uint64_t stamp(void)
{
    struct timespec now;
    assert(!clock_gettime(CLOCK_MONOTONIC_RAW, &now));
    return (uint64_t)now.tv_sec * 1000000000 + (unsigned long)now.tv_nsec;
}

static uint64_t timing(int cols, float (*dot)(const uint8_t *, const float *, int))
{
    const int stride = cols / 256 * 210;
    const uint64_t start = stamp();
    for (int rep = 0; rep < REPEATS; ++rep) {
        for (int r = 0; r < ROWS; ++r)
            scores[r] = dot(weights + r * stride, in, cols);
        sink ^= bits(scores[rep % ROWS]);
    }
    return stamp() - start;
}

int main(void)
{
    for (int cols = 512; cols <= 768; cols += 256) {
        const int stride = cols / 256 * 210;
        for (unsigned n = 0; n < FIXTURES; ++n) {
            fixture(cols, n);
            for (int r = 0; r < ROWS; ++r) {
                const uint8_t *row = weights + r * stride;
                assert(bits(q6_control(row, in, cols)) == bits(q6_candidate(row, in, cols)));
            }
        }
        printf("Q6,EXACT,cols=%d,rows=%d,bad=0\n", cols, ROWS * FIXTURES);
#ifdef Q6_TIME
        for (int pair = 0; pair < 4; ++pair) {
            const int reverse = pair & 1;
            const uint64_t first = timing(cols, reverse ? q6_candidate : q6_control);
            const uint64_t second = timing(cols, reverse ? q6_control : q6_candidate);
            printf("Q6,HOST_NS,cols=%d,pair=%d,reverse=%d,rows=%d,control=%llu,candidate=%llu\n",
                   cols, pair, reverse, ROWS * REPEATS,
                   (unsigned long long)(reverse ? second : first),
                   (unsigned long long)(reverse ? first : second));
        }
#endif
    }
}
#endif
