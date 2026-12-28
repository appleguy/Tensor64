/* Standalone arithmetic test, never linked into tinybrain.z64. Use the
 * decoder's internal layer descriptors to exercise the big-endian target
 * without a cartridge. The real file parser is tested by the host run. */
#ifdef TB_N64_TEST
#include <libdragon.h>
#endif
#include "tinybrain.c"
#include "prompts.h"

#define CHECK(cond) do { if (!(cond)) return __LINE__; } while (0)
enum {
    NORM = 0, ROUTER = 4096, ATTN = 1 << 20,
    GATE = 2 << 20, UP = 12 << 20, DOWN = 22 << 20, TABLE = 32 << 20,
    MATRIX = D * HIDDEN / GROUP * BLOCK,
    ROW = D / GROUP * BLOCK
};
static const int active[] = { 2, 6, 17, 23 };
static int hits[3][EXPERTS];

/* Generate bands of synthetic little-endian Q8_0 and F32 in place. */
static int synthetic(uint32_t offset, void *dst, size_t size) {
    uint8_t *p = dst;
    memset(p, 0, size);
    if (offset == NORM) {
        CHECK(size == D * 4);
        for (int i = 0; i < D; ++i) {
            p[4*i+2] = 0x80;
            p[4*i+3] = 0x3f; /* +1 */
        }
        return 0;
    }
    if (offset == ROUTER) {
        CHECK(size == EXPERTS * D * 4);
#ifdef TB_N64_TEST
        static int routers;
        debugf("TB_TEST,router,%d/%d\n", ++routers, 5 * LAYERS);
#endif
        for (int i = 0; i < SELECTED; ++i)
            p[active[i]*D*4+3] = 0x3c + i;
        return 0;
    }
    int stride = ROW;
    int code = 1;
    if (offset >= TABLE) {
        CHECK((offset - TABLE) % ROW == 0 && size % ROW == 0);
        for (unsigned i = 0; i < size / ROW; ++i) {
            unsigned token = (offset - TABLE) / ROW + i;
            p[i*ROW+1] = 0x38; /* scale 0.5 */
            p[i*ROW+2] = token == 12345 ? 7 : token == 10 ? 2 : 1;
            p[i*ROW+3] = (uint8_t)-1;
        }
        return 0;
    }
    CHECK(offset >= ATTN);
    if (offset >= GATE) {
        int op = offset >= DOWN ? 2 : offset >= UP ? 1 : 0;
        int id = (offset - (op == 2 ? DOWN : op ? UP : GATE)) / MATRIX;
        CHECK(id >= 0 && id < EXPERTS);
        ++hits[op][id];
        if (op == 2) stride = HIDDEN / GROUP * BLOCK;
        code = 1 + id % 3;
    }
    CHECK(size % stride == 0);
    for (unsigned i = 0; i < size; i += stride) {
        p[i+1] = 0x28; /* scale 1/32 */
        p[i+2] = (uint8_t)code;
    }
    return 0;
}

static int test_core(void) {
    CHECK(tb_reply_budget(0) == 0 && tb_reply_budget(-1) == 0);
    CHECK(tb_reply_budget(TB_CONTEXT - 1) == 1);
    CHECK(tb_reply_budget(TB_CONTEXT) == 0 && tb_reply_budget(TB_CONTEXT + 1) == 0);
    CHECK(tb_reply_budget(TB_PROMPT_COUNT) + TB_PROMPT_COUNT == TB_CONTEXT);
    CHECK(tb_reply_budget(TB_MIRROR_COUNT) + TB_MIRROR_COUNT == TB_CONTEXT);
    for (unsigned h = 0; h <= 0xffff; ++h)
        if ((h & 0x7c00) != 0x7c00) CHECK(to_half(from_half(h)) == h);
    CHECK(to_half(1.00048828125f) == 0x3c00);
    CHECK(to_half(1.00146484375f) == 0x3c02);
    CHECK(to_half(-1e10f) == 0xfbff);
    uint8_t row[BLOCK] = {0x00, 0x38, 0x80, 0x7f};
    float input[GROUP] = {1, -1};
    CHECK(dot(row, input, GROUP) == -127.5f);
    CHECK(tb_step(1) < 0);
    CHECK(tb_init(synthetic) < 0);
    reader = synthetic;
    initialized = 1;
    table = TABLE;
    final_norm = NORM;
    for (int i = 0; i < LAYERS; ++i)
        layers[i] = (struct layer){.k=ATTN, .q=ATTN, .v=ATTN, .o=ATTN,
            .ffn_norm=NORM, .attn_norm=NORM, .router=ROUTER,
            .gate=GATE, .up=UP, .down=DOWN};
    for (int i = 0; i < DIM / 2; ++i) frequency[i] = powf(10000.f, -2.f*i/DIM);
    tb_reset();
    CHECK(tb_step(-1) < 0 && tb_step(1) < 0);
    tb_reset();
    CHECK(tb_prompt_step(NULL, 1) < 0);
    tb_reset();
    const int prompt[] = { 10, 11 };
    CHECK(tb_prompt_step(prompt, TB_CONTEXT) < 0);
    tb_reset();
    CHECK(tb_prompt_step(prompt, TB_CONTEXT + 1) < 0);
    tb_reset();
    CHECK(tb_prompt_step(prompt, 2) == 12345);
    CHECK(position == 2);
    for (int op = 0; op < 3; ++op)
        for (int e = 0; e < EXPERTS; ++e) {
            int wanted = 0;
            for (int r = 0; r < SELECTED; ++r) wanted |= active[r] == e;
            CHECK(hits[op][e] == (wanted ? 4 * LAYERS : 0));
        }
    CHECK(tile[0].residual[0] > 0.5f && isfinite(tile[0].residual[0]));
    CHECK(keys[LAYERS-1][0][1][0] != 0);
    CHECK(keys[0][0][0][0] != keys[0][0][1][0]);
    float batched[D];
    memcpy(batched, tile[0].residual, sizeof(batched));
    tb_reset();
    CHECK(tb_prefill(10) == 0);
    CHECK(tb_step(11) == 12345);
    CHECK(!memcmp(batched, tile[0].residual, sizeof(batched)));
    tb_reset();
    position = TB_CONTEXT - 2;
    CHECK(tb_step(11) == 12345);
    CHECK(position == TB_CONTEXT - 1);
    CHECK(tb_step(11) < 0 && position == TB_CONTEXT - 1);
    tb_reset();
    position = TB_CONTEXT - 1;
    CHECK(tb_prefill(11) == 0 && position == TB_CONTEXT);
    CHECK(tb_prefill(11) < 0);
    tb_reset();
    CHECK(position == 0);
    return 0;
}

int main(void) {
#ifdef TB_N64_TEST
    console_init();
    debug_init(DEBUG_FEATURE_LOG_EMU);
    puts("TinyBrainBot v6 synthetic math test");
    debugf("TB_TEST,synthetic,start\n");
    int rc = test_core();
    printf("Synthetic math %s (line %d)\n", rc ? "FAIL" : "PASS", rc);
    debugf("TB_TEST,synthetic,%s,line=%d\n", rc ? "FAIL" : "PASS", rc);
    for (;;) wait_ms(20);
#else
    int rc = test_core();
    printf("TB_TEST,synthetic,%s,line=%d\n", rc ? "FAIL" : "PASS", rc);
    return rc != 0;
#endif
}
