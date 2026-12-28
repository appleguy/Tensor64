#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "unpack.inc"
#include "fp16.inc"

enum { COLS = 512, GROUPS = COLS/64, ROWS = 224, CHANNELS = 64, CTX = 128,
       GUARD = 64, REPS = 8, CASES = 16 };
#define ACT_SCALE 0.003125f
#define NOINLINE __attribute__((noinline))
#define ALIGN __attribute__((aligned(64)))

typedef struct { unsigned rows, live; bool overlap; } plan;

static plan make_plan(unsigned id)
{
    return (plan){id < 8 ? 32 : 224, id & 4 ? 32 : 16,
                  id % 4 == 1 || id % 4 == 2};
}

/* Input and output spans each start on their own 64-byte boundary. */
static struct {
    uint8_t lo[GUARD];
    uint16_t codes[ROWS*COLS/4] ALIGN;
    uint16_t scales[ROWS*GROUPS/8] ALIGN;
    int16_t act[COLS] ALIGN;
    int32_t sums[GROUPS] ALIGN;
    uint8_t hi[GUARD] ALIGN;
} weights ALIGN;

static struct {
    uint8_t lo[GUARD];
    uint16_t k[CTX][CHANNELS] ALIGN;
    float q[CHANNELS] ALIGN;
    uint8_t hi[GUARD] ALIGN;
} kv ALIGN;

static struct {
    uint8_t lo[GUARD];
    uint16_t raw[ROWS*2] ALIGN;
    uint8_t hi[GUARD] ALIGN;
} output ALIGN;

static struct {
    uint8_t lo[GUARD];
    int32_t dots[ROWS] ALIGN;
    float scaled[ROWS] ALIGN;
    float scores[CTX] ALIGN;
    uint8_t hi[GUARD] ALIGN;
} cpu ALIGN;

static int code(unsigned row, unsigned col)
{
    uint32_t x = (row*COLS + col + 1) * UINT32_C(0x9e3779b1);
    return (int)((x ^ (x >> 13) ^ (x >> 26)) & 15);
}

static int activation(unsigned col) { return (int)((col*239u + col/7*121u) % 4093) - 2046; }
static unsigned scale15(unsigned tile, unsigned g) { return 5089 + (g*1511 + tile*1031) % 20573; }
static int query(unsigned c) { return (int)((c*13 + c/5) % 23) - 11; }
static int key(unsigned t, unsigned c)
{
    unsigned v = (t*137 + c*59 + t*c*7 + c/3*13) ^ (t + 7*c);
    int mag = 16 + (int)(v & 15);
    return v & 0x40 ? -mag : mag;
}

static void prepare_inputs(unsigned rows)
{
    memset(&weights, 0xa5, sizeof(weights));
    memset(&kv, 0xa5, sizeof(kv));
    for (unsigned g = 0; g < GROUPS; ++g) {
        int sum = 0;
        for (unsigned j = 0; j < 64; ++j) {
            unsigned col = 64*g + j;
            weights.act[col] = activation(col);
            sum += weights.act[col];
        }
        weights.sums[g] = sum;
        for (unsigned tile = 0; tile < rows/8; ++tile) {
            unsigned block = g*(rows/8) + tile;
            weights.scales[block] = scale15(tile, g);
            for (unsigned j = 0; j < 64; j += 4)
                for (unsigned lane = 0; lane < 8; ++lane) {
                    unsigned word = 0;
                    for (unsigned n = 0; n < 4; ++n)
                        word |= (unsigned)code(tile*8 + lane, g*64 + j+n) << (4*n);
                    weights.codes[block*128 + (j/4)*8 + lane] = word;
                }
        }
    }
    for (unsigned c = 0; c < CHANNELS; ++c)
        kv.q[c] = query(c) / 16.0f;
    for (unsigned t = 0; t < CTX; ++t)
        for (unsigned c = 0; c < CHANNELS; ++c) {
            const int v = key(t,c);
            const unsigned mag = v < 0 ? -v : v;
            kv.k[t][c] = (v < 0 ? 0xb800u : 0x3800u) | ((mag - 16) << 6);
        }
}

static NOINLINE void attention(unsigned live)
{
    for (unsigned t = 0; t < live; ++t) {
        float sum = 0.0f;
        for (unsigned c = 0; c < CHANNELS; ++c)
            sum += e_fp16_to_fp32(kv.k[t][c]) * kv.q[c];
        cpu.scores[t] = sum;
    }
}

static NOINLINE void scale_output(unsigned rows)
{
    const float scale = ACT_SCALE / 64.0f;
    for (unsigned r = 0; r < rows; r += 8) {
        cpu.scaled[r+0] = (float)cpu.dots[r+0] * scale;
        cpu.scaled[r+1] = (float)cpu.dots[r+1] * scale;
        cpu.scaled[r+2] = (float)cpu.dots[r+2] * scale;
        cpu.scaled[r+3] = (float)cpu.dots[r+3] * scale;
        cpu.scaled[r+4] = (float)cpu.dots[r+4] * scale;
        cpu.scaled[r+5] = (float)cpu.dots[r+5] * scale;
        cpu.scaled[r+6] = (float)cpu.dots[r+6] * scale;
        cpu.scaled[r+7] = (float)cpu.dots[r+7] * scale;
    }
}

static int32_t oracle_dot(unsigned row)
{
    int64_t sum = 0;
    for (unsigned g = 0; g < GROUPS; ++g) {
        int32_t dot = 0;
        for (unsigned c = 64*g; c < 64*(g+1); ++c)
            dot += (code(row,c)-8) * activation(c);
        const int64_t z = (int64_t)dot * scale15(row/8,g);
        sum += z/512 - (z%512 < 0);
    }
    return (int32_t)sum;
}

static float oracle_score(unsigned t)
{
    int sum = 0;
    for (unsigned c = 0; c < CHANNELS; ++c)
        sum += key(t,c) * query(c);
    return sum / 512.0f;
}

static unsigned poison_bad(const void *p, unsigned bytes)
{
    const uint8_t *q = p;
    unsigned bad = 0;
    for (unsigned i = 0; i < bytes; ++i)
        bad += q[i] != 0xa5;
    return bad;
}

static void prepare_outputs(void)
{
    memset(&output, 0xa5, sizeof(output));
    memset(&cpu, 0xa5, sizeof(cpu));
}

typedef struct { unsigned dot_bad, scale_bad, score_bad, guards; } check;

static check verify_outputs(plan p, const void *raw)
{
    check c = {0};
    for (unsigned r = 0; r < p.rows; ++r) {
        const int32_t dot = oracle_dot(r);
        c.dot_bad += cpu.dots[r] != dot;
        c.scale_bad += cpu.scaled[r] != (float)dot * (ACT_SCALE / 64.0f);
    }
    for (unsigned t = 0; t < p.live; ++t)
        c.score_bad += cpu.scores[t] != oracle_score(t);
    c.guards = poison_bad(weights.lo, GUARD) + poison_bad(weights.hi, GUARD) +
               poison_bad(kv.lo, GUARD) + poison_bad(kv.hi, GUARD) +
               poison_bad(raw, GUARD) + poison_bad((const uint8_t *)raw + GUARD + p.rows*4,
                       sizeof(output.raw) - p.rows*4 + GUARD) +
               poison_bad(cpu.lo, GUARD) + poison_bad(cpu.hi, GUARD) +
               poison_bad(cpu.dots + p.rows, (ROWS-p.rows)*4) +
               poison_bad(cpu.scaled + p.rows, (ROWS-p.rows)*4) +
               poison_bad(cpu.scores + p.live, (CTX-p.live)*4);
    return c;
}
