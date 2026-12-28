/* Data line replay of the linked Q4 loops. Virtual KSEG0 addresses are
 * sufficient for line identity here because the KSEG0 mapping is linear. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "order.h"

enum { WEIGHT, INPUT, OUTPUT, KINDS, LINES = 512 };
enum { STRIDE = 22560, ROW = 432 };
static const uint32_t tile = 0x8005a300u, buffer = 0x8028a700u;
struct line {
    uint32_t tag;
    unsigned kind, dirty;
};
struct cache {
    struct line slots[LINES];
    uint64_t fill[KINDS], evict[KINDS][KINDS], dirty;
};

static inline void touch(struct cache *c, uint32_t address, unsigned kind)
{
    uint32_t tag = address >> 4;
    struct line *l = &c->slots[tag % LINES];
    if (l->tag != tag) {
        ++c->fill[kind];
        if (l->tag) ++c->evict[l->kind][kind];
        c->dirty += l->dirty;
        *l = (struct line){.tag=tag, .kind=kind};
    }
    if (kind == OUTPUT) l->dirty = 1;
}

/* All model band starts, Q4 block starts and activation quanta are aligned.
 * Consecutive loads of the same line collapse to one reference. Each paired
 * LWC1 quantum alternates x/y in both linked nibble loops. */
static void dot(struct cache *c, uint32_t w, uint32_t x, uint32_t y)
{
    for (int block = 0; block < 3; ++block, w += 144, x += 1024) {
        touch(c, w, WEIGHT);  /* d and dmin bytes 0..3 */
        for (int group = 0; group < 8; ++group) {
            touch(c, w + 4, WEIGHT);  /* scale/min metadata bytes 4..15 */
            for (int j = 0; j < 32; j += 4) {
                touch(c, w + 16 + group/2*32 + j, WEIGHT);
                const uint32_t delta = group*128 + j*4;
                for (int lane = 0; lane < (y ? 4 : 1); ++lane) {
                    touch(c, x + delta, INPUT);
                    if (y) touch(c, y + block*1024 + delta, INPUT);
                }
            }
        }
    }
}

struct row_job {
    struct cache *cache;
    uint32_t w, x, out;
};

static void visit(void *state, int a, int b)
{
    struct row_job *r = state;
    dot(r->cache, r->w, r->x + a*STRIDE, b < 0 ? 0 : r->x + b*STRIDE);
    touch(r->cache, r->out + a*STRIDE, OUTPUT);
    if (b >= 0) touch(r->cache, r->out + b*STRIDE, OUTPUT);
}

static void project(char kind, unsigned first, unsigned n, unsigned skip, int policy)
{
    struct cache cache = {0};
    unsigned rows = kind == 'k' ? 256 : 768;
    struct row_job job = {.cache=&cache,
        .x=tile + first*STRIDE + (kind == 'o' ? 0x2c00 : 0xc00),
        .out=tile + first*STRIDE + (kind == 'k' ? 0x2400 : 0x1800)};
    uint64_t compulsory_weight = 0;
    for (unsigned band = 0; band < rows;) {
        unsigned height = rows-band > 241 ? 241 : rows-band;
        unsigned bytes = height*ROW;
        /* New payload in the shared buffer. Retain x and output residency;
         * invalidate only the range occupied by this band. Weight lines are clean. */
        for (unsigned i = 0; i < LINES; ++i) {
            uint32_t addr = cache.slots[i].tag << 4;
            if (addr >= buffer && addr < buffer + skip + bytes)
                cache.slots[i] = (struct line){0};
        }
        compulsory_weight += bytes/16;
        for (unsigned r = 0; r < height; ++r) {
            job.w = buffer + skip + r*ROW;
            job.out = tile + first*STRIDE + (kind == 'k' ? 0x2400 : 0x1800) + (band+r)*4;
            if (policy == 2) {
                tb_q4_pair_spaced(n, visit, &job);
            } else {
                unsigned t = 0;
                if (policy == 1)
                    for (; t+1 < n; t+=2) visit(&job, t, t+1);
                for (; t<n; ++t) visit(&job, t, -1);
            }
        }
        band += height;
        skip = (skip + bytes) % 512;
    }
    printf("%c,%u,%u,%d", kind, first, n, policy);
    printf(",%"PRIu64",%u,%u", compulsory_weight, n*192, n*rows/4);
    for (int i = 0; i < KINDS; ++i) printf(",%"PRIu64, cache.fill[i]);
    printf(",%"PRIu64, cache.dirty);
    for (int i = 0; i < KINDS; ++i)
        for (int j = 0; j < KINDS; ++j) printf(",%"PRIu64, cache.evict[i][j]);
    puts("");
}

int main(void)
{
    char kind;
    unsigned first, n, skip;
    while (scanf(" %c %u %u %u", &kind, &first, &n, &skip) == 4) {
        if (!strchr("qko", kind) || first + n > 32 || !n || skip >= 512 || skip % 16)
            return 2;
        for (int policy = 0; policy < 3; ++policy) project(kind, first, n, skip, policy);
    }
    return feof(stdin) ? 0 : 2;
}
