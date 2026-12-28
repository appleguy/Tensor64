#include <stddef.h>
#define main tb_q4_original_test
#include "../../test.c"
#undef main
#include "traversal.h"

enum { KV = 256, CAPACITY = 241 };
struct token {
    float residual[COLS], x[COLS], q[COLS], k[KV], v[KV], attended[COLS];
    uint8_t unused[22560-(4*COLS+2*KV)*sizeof(float)];
};
_Static_assert(sizeof(struct token) == 22560, "native stride");
_Static_assert(offsetof(struct token, x) == 0xc00, "native x");
_Static_assert(offsetof(struct token, q) == 0x1800, "native q");
_Static_assert(offsetof(struct token, k) == 0x2400, "native k");
_Static_assert(offsetof(struct token, attended) == 0x2c00, "native attended");
static struct token tokens[INPUTS];
static uint8_t payload[CAPACITY*WEIGHT_BYTES];
static uint32_t truth[INPUTS][COLS];

struct fixture {
    char kind;
    int first, base;
    int next[INPUTS], errors;
};

static float *activation(char kind, int t)
{
    return kind == 'o' ? tokens[t].attended : tokens[t].x;
}

static float *output(char kind, int t)
{
    return kind == 'k' ? tokens[t].k : tokens[t].q;
}

static void numerics(void *arg, int begin, int end, int a, int b)
{
    struct fixture *f = arg;
    a += f->first;
    if (b >= 0) b += f->first;
    for (int r = begin; r < end; ++r) {
        int out = f->base+r;
        const uint8_t *w = payload + r*WEIGHT_BYTES;
        f->errors += f->next[a]++ != out;
        float *x = activation(f->kind, a), *u = output(f->kind, a) + out;
        if (b < 0) {
            *u = scalar768(w, x);
        } else {
            f->errors += f->next[b]++ != out;
            pair768(w, x, activation(f->kind, b), u, output(f->kind, b) + out);
        }
    }
}

static void make_band(int base)
{
    uint32_t seed = 111 + (unsigned)base;
    for (int r = 0; r < CAPACITY; ++r) {
        for (int i = 0; i < WEIGHT_BYTES; ++i)
            payload[r*WEIGHT_BYTES+i] = rand32(&seed) >> 24;
        for (int block = 0; block < 3; ++block)
            memcpy(payload + r*WEIGHT_BYTES + block*144,
                   weights + ((r+base)%ROWS)*WEIGHT_BYTES + block*144, 4);
    }
}

static unsigned check(char kind, int first, int n, int width, enum tb_q4_band_policy policy)
{
    struct fixture f = {.kind=kind, .first=first};
    int rows = kind == 'k' ? KV : COLS;
    unsigned errors = 0;
    for (int t = 0; t < INPUTS; ++t)
        for (int r = 0; r < rows; ++r)
            output(kind, t)[r] = 1234567;
    for (int base = 0; base < rows; base += CAPACITY) {
        make_band(base);
        int height = rows-base < CAPACITY ? rows-base : CAPACITY;
        f.base = base;
        for (int t = first; t < first+n; ++t)
            for (int r = 0; r < height; ++r)
                truth[t][base+r] = code(scalar768(payload+r*WEIGHT_BYTES, activation(kind, t)));
        tb_q4_band_visit_rows(height, n, width ? width : height, policy, numerics, &f);
    }
    for (int t = 0; t < INPUTS; ++t) {
        int active = t >= first && t < first+n;
        errors += f.next[t] != (active ? rows : 0);
        for (int r = 0; r < rows; ++r)
            errors += code(output(kind, t)[r]) != (active ? truth[t][r] : code(1234567));
    }
    return errors + f.errors;
}

int main(void)
{
    init(weights, 3);
    for (int t = 0; t < INPUTS; ++t) {
        for (int i = 0; i < COLS; ++i) {
            tokens[t].x[i] = slots[t].x[i];
            tokens[t].attended[i] = -slots[t].x[COLS-1-i];
        }
    }
    static const struct { int width; enum tb_q4_band_policy policy; } arms[] = {
        {1, TB_Q4_SCALAR}, {1, TB_Q4_ADJACENT}, {1, TB_Q4_SPACED},
        {4, TB_Q4_SPACED}, {16, TB_Q4_SPACED}, {32, TB_Q4_SPACED},
        {0, TB_Q4_ADJACENT}, {0, TB_Q4_SPACED},
    };
    static const char kinds[] = {'q', 'k', 'o'};
    static const int counts[] = {1, 2, 3, 4, 23};
    unsigned errors = 0, words = 0, cases = 0;
    for (unsigned k = 0; k < sizeof kinds; ++k) {
        for (unsigned i = 0; i < sizeof counts / sizeof counts[0]; ++i) {
            int n = counts[i];
            int first = n == 1 ? 22 : 0;
            for (unsigned p = 0; p < sizeof arms / sizeof arms[0]; ++p) {
                errors += check(kinds[k], first, n, arms[p].width, arms[p].policy);
                words += n*(kinds[k] == 'k' ? KV : COLS);
                ++cases;
            }
        }
    }
    printf("Q4BANDS,END,cases=%u,words=%u,errors=%u\n", cases, words, errors);
    return errors != 0;
}
