/* Reuse the .343 line model, linked dot trace, and placement constants. */
#define main tb_q4_row_major_replay
#include "../cache.c"
#undef main
#include "traversal.h"

struct band_job {
    struct row_job row;
    uint32_t weights, output;
};

static void replay_rows(void *arg, int begin, int end, int a, int b)
{
    struct band_job *band = arg;
    for (int r = begin; r < end; ++r) {
        band->row.w = band->weights + r*ROW;
        band->row.out = band->output + r*4;
        visit(&band->row, a, b);
    }
}

static void replay(char kind, int first, int n, unsigned skip, unsigned width,
                   enum tb_q4_band_policy policy)
{
    struct cache cache = {0};
    struct band_job job = {.row={.cache=&cache,
        .x=tile + first*STRIDE + (kind == 'o' ? 0x2c00 : 0xc00)}};
    unsigned rows = kind == 'k' ? 256 : 768;
    for (unsigned base = 0; base < rows;) {
        unsigned height = rows-base > 241 ? 241 : rows-base;
        unsigned bytes = height*ROW;
        for (unsigned i = 0; i < LINES; ++i) {
            uint32_t addr = cache.slots[i].tag << 4;
            if (addr >= buffer && addr < buffer + skip + bytes)
                cache.slots[i] = (struct line){0};
        }
        job.weights = buffer + skip;
        job.output = tile + first*STRIDE + (kind == 'k' ? 0x2400 : 0x1800) + base*4;
        tb_q4_band_visit_rows(height, n, width ? width : height,
                              policy, replay_rows, &job);
        base += height;
        skip = (skip + bytes) % 512;
    }
    unsigned dirty_remaining = 0;
    for (unsigned i = 0; i < LINES; ++i) dirty_remaining += cache.slots[i].dirty;
    printf("%c,%d,%d,%d,%u,%"PRIu64",%"PRIu64",%"PRIu64",%"PRIu64",%u\n",
           kind, first, n, policy, width, cache.fill[WEIGHT], cache.fill[INPUT],
           cache.fill[OUTPUT], cache.dirty, dirty_remaining);
}

int main(void)
{
    static const unsigned widths[] = {1, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 0};
    char kind;
    unsigned first, n, skip;
    while (scanf(" %c %u %u %u", &kind, &first, &n, &skip) == 4) {
        if (!strchr("qko", kind) || first >= 32 || !n || n > 32-first ||
                skip >= 512 || skip % 16)
            return 2;
        replay(kind, first, n, skip, 1, TB_Q4_SCALAR);
        for (unsigned i = 0; i < sizeof widths / sizeof widths[0]; ++i) {
            replay(kind, first, n, skip, widths[i], TB_Q4_ADJACENT);
            replay(kind, first, n, skip, widths[i], TB_Q4_SPACED);
        }
    }
    return feof(stdin) ? 0 : 2;
}
