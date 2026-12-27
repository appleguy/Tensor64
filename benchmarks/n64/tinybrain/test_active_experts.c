/* Synthetic checks of the host hook without a checkpoint or console. */
#include <assert.h>
#define ACTIVE_EXPERTS_TEST
#include "active_experts.c"

static void prepare(int slot, const float *prob) {
    struct token_state *s = &tile[slot];
    const int ids[] = {2, 9, 4, 5};
    memcpy(s->ffn.ids, ids, sizeof(ids));
    memcpy(s->ffn.prob, prob, sizeof(s->ffn.prob));
    for (int rank = 0; rank < SELECTED; ++rank)
        for (int i = 0; i < D; ++i)
            s->ffn.result[rank][i] = rank + 1;
}

static void apply(int pos, int slot) {
    capture(pos, 0, tile[slot].ffn.ids, tile[slot].ffn.prob);
}

int main(void) {
    const float spread[] = {.4f, .3f, .24f, .06f};
    const float sharp[] = {.5f, .3f, .16f, .04f};
    assert(retained(MASS95, spread) == 4);
    assert(retained(MASS95, sharp) == 3);
    prepare(0, spread);
    policy = NATIVE;
    apply(0, 0);
    assert(!memcmp(tile[0].ffn.prob, spread, sizeof(spread)));
    assert(tile[0].ffn.ids[3] == 5 && tile[0].ffn.result[3][0] == 4);
    assert(selections == 4 && bundles == 4);

    memset(seen, 0, sizeof(seen));
    selections = bundles = 0;
    policy = 2;
    prepare(0, spread);
    apply(0, 0);
    prepare(1, sharp);
    apply(1, 1);
    assert(selections == 4 && bundles == 2);
    assert(fabsf(tile[0].ffn.prob[0] + tile[0].ffn.prob[1] - 1) < 1e-6f);
    for (int rank = 2; rank < SELECTED; ++rank) {
        assert(tile[0].ffn.ids[rank] == -1 && tile[0].ffn.prob[rank] == 0);
        for (int i = 0; i < D; ++i) assert(tile[0].ffn.result[rank][i] == 0);
    }

    policy = MASS95;
    prepare(0, sharp);
    apply(TILE, 0);
    assert(selections == 7 && bundles == 5);
    assert(tile[0].ffn.ids[2] == 4 && tile[0].ffn.result[2][0] == 3);
    assert(tile[0].ffn.ids[3] == -1 && tile[0].ffn.result[3][D-1] == 0);
    puts("active expert hooks passed");
    return 0;
}

/* Author: tensor64-console-active-experts, Codex GPT-6,
 * 01a2b940-b277-7f71-b448-cd0915ad0de2, trial-dlq.12.45.11.17. */
