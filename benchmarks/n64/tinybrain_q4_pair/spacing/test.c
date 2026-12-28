/* Reuse the .341 synthetic initializer and exact scalar/pair implementations. */
#define main tb_q4_original_test
#include "../test.c"
#undef main
#include "order.h"

enum { MAX_BAND = 241 };
static uint8_t band[MAX_BAND * WEIGHT_BYTES];
static float scalar[INPUTS][MAX_BAND];

struct row_job {
    const uint8_t *weights;
    int row;
};

static void project_visit(void *state, int a, int b)
{
    struct row_job *job = state;
    if (b < 0)
        slots[a].q[job->row] = scalar768(job->weights, slots[a].x);
    else
        pair768(job->weights, slots[a].x, slots[b].x,
                &slots[a].q[job->row], &slots[b].q[job->row]);
}

static void mark(void *state, int a, int b)
{
    unsigned *seen = state;
    ++seen[a];
    if (b >= 0) ++seen[b];
}

int main(void)
{
    for (int n = 0; n <= 32; ++n) {
        unsigned seen[32] = {0};
        tb_q4_pair_spaced(n, mark, seen);
        for (int i = 0; i < 32; ++i)
            if (seen[i] != (unsigned)(i < n)) return 1;
    }
    init(weights, 3);
    for (int r = 0; r < MAX_BAND; ++r)
        memcpy(band + r * WEIGHT_BYTES, weights + r % ROWS * WEIGHT_BYTES, WEIGHT_BYTES);
    unsigned words = 0;
    for (int n = 1; n <= INPUTS; ++n) {
        for (int r = 0; r < MAX_BAND; ++r) {
            struct row_job job = {.weights = band + r * WEIGHT_BYTES, .row = r};
            for (int t = 0; t < INPUTS; ++t) {
                scalar[t][r] = 1234567;
                slots[t].q[r] = 1234567;
            }
            for (int t = 0; t < n; ++t)
                scalar[t][r] = scalar768(job.weights, slots[t].x);
            for (int policy = 0; policy < 2; ++policy) {
                if (policy == 0) {
                    int t = 0;
                    for (; t + 1 < n; t += 2) project_visit(&job, t, t + 1);
                    if (t < n) project_visit(&job, t, -1);
                } else {
                    for (int t = 0; t < INPUTS; ++t) slots[t].q[r] = 1234567;
                    tb_q4_pair_spaced(n, project_visit, &job);
                }
                for (int t = 0; t < INPUTS; ++t) {
                    if (code(slots[t].q[r]) != code(scalar[t][r])) return 1;
                    words += t < n;
                }
            }
        }
    }
    printf("Q4SPACING,END,words=%u,errors=0\n", words);
    return 0;
}
