/* Small synthetic host checks for the tied head comparison. */
#define Q8_HEAD_TEST
#include "q8_head_probe.c"
#include <assert.h>

static int compare_routes(int change)
{
    char trace[512];
    int n = snprintf(trace, sizeof(trace), "STEP\tT\t8\tfree\t0\t55\t12\t");
    position = 2;
    for (int t = 0; t < position; ++t)
        for (int l = 0; l < LAYERS; ++l)
            for (int k = 0; k < SELECTED; ++k) {
                int v = (t * LAYERS + l + k) % EXPERTS;
                selected[t][l][k] = v + (change && t == 0 && l == 1 && k == 2);
                n += snprintf(trace + n, sizeof(trace) - n, "%s%d",
                              t || l || k ? "," : "", v);
            }
    n += snprintf(trace + n, sizeof(trace) - n, "\t0\t0\n");
    assert(n > 0 && (size_t)n < sizeof(trace));
    FILE *f = fmemopen(trace, n, "r");
    assert(f);
    int result = match_trace(f, "T", 0, 55, 12, 0);
    fclose(f);
    return result;
}

int main(void)
{
    (void)generate;
    const uint8_t model[] = {0, 15, 23};
    uint8_t sample[2];
    model_bytes = model;
    assert(!read_model(1, sample, sizeof(sample)) && sample[0] == 15 && sample[1] == 23);
    struct candidate top[TOP];
    for (int i = 0; i < TOP; ++i) top[i] = (struct candidate){-1, -INFINITY};
    for (int id = 7; id >= 0; --id)
        insert(top, TOP, (struct candidate){id, id == 5 ? -1.0f : -2.0f});
    assert(top[0].id == 5 && top[1].id == 0 && top[2].id == 1 && top[3].id == 2);
    assert(compare_routes(0) == 0);
    assert(compare_routes(1) < 0);  /* A prefill route, before the final vector. */
    puts("Q8 head ties and prefill routes passed");
    return 0;
}
