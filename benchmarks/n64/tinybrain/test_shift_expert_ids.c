/* Exercise the production norm, router, dispatch, up/gate/down and combine.
 * Supply one nonzero Q8 coefficient per output to get an independent oracle. */
#include <assert.h>
#include <stddef.h>
#include "tinybrain.c"

#ifndef TB_SHIFT_EXPERT_IDS
#define TB_SHIFT_EXPERT_IDS 0
#endif
_Static_assert(sizeof(tile[0]) == 22560 && sizeof(tile) == 721920, "row/array size");
_Static_assert(offsetof(struct token_state, ffn.up) == 8192, "up moved");
_Static_assert(offsetof(struct token_state, ffn.ids) ==
               (TB_SHIFT_EXPERT_IDS ? 10240 : 22528), "IDs moved");
_Static_assert(offsetof(struct token_state, ffn.result) ==
               (TB_SHIFT_EXPERT_IDS ? 10256 : 10240), "result moved");
_Static_assert(offsetof(struct token_state, ffn.prob) == 22544, "probabilities moved");

enum { NORM = 0, ROUTER = 4096, GATE = 1<<20, UP = 11<<20, DOWN = 21<<20,
       MATRIX = D * HIDDEN / GROUP * BLOCK };
static int reads[3][EXPERTS];

static void put_float(uint8_t *p, float x)
{
    uint32_t v = bits_of(x);
    for (int b=0; b<4; ++b) p[b] = (uint8_t)(v >> (8*b));
}

static int code(int op, int e, int row)
{
    int z = 3 + ((row*37 + e*19 + op*17) % 61);
    return ((row*13 + e*5 + op) & 2) ? -z : z;
}

static int input_column(int op, int e, int row)
{
    return op == 2 ? (7*row + 11*e) % HIDDEN : 24+op;
}

static float router_weight(int e) { return (1 + e%8) * 0.125f; }

static int generated(uint32_t offset, void *dst, size_t size)
{
    uint8_t *p = dst;
    memset(p,0,size);
    if (offset == NORM) {
        assert(size == 4*D);
        for (int i=0; i<D; ++i) put_float(p+4*i,1.0f);
    } else if (offset == ROUTER) {
        assert(size == 4*D*EXPERTS);
        for (int e=0; e<EXPERTS; ++e)
            put_float(p+4*(e*D+e),router_weight(e));
    } else {
        int op = offset >= DOWN ? 2 : offset >= UP ? 1 : 0;
        unsigned relative = offset - (op == 2 ? DOWN : op ? UP : GATE);
        unsigned e = relative / MATRIX;
        assert(e < EXPERTS && size == BAND && relative % BAND == 0);
        assert(reads[op][e]++ == (int)(relative % MATRIX / BAND));
        int stride = (op == 2 ? HIDDEN : D) / GROUP * BLOCK;
        int row = relative % MATRIX / stride;
        for (unsigned j=0; j<size; j+=stride,++row) {
            int c = input_column(op,e,row);
            uint8_t *b = p+j+(c/GROUP)*BLOCK;
            b[1] = 0x28;  /* FP16 1/32 */
            b[2+c%GROUP] = (uint8_t)code(op,e,row);
        }
    }
    return 0;
}

static int chosen(int t, int e)
{
    int k = (e + EXPERTS - (t*5)%EXPERTS) % EXPERTS;
    return k == 2 || k == 7 || k == 18 || k == 23;
}

static float residual(int t, int j, int shared)
{
    if (j<EXPERTS) return chosen(shared ? 0 : t,j) ? 1 : -1;
    return ((t*13+j*7) & 4) ? 1 : -1;
}

static float down(int t, int e, int i, float inv)
{
    int c = input_column(2,e,i);
    float a = residual(t,24,0) * inv * code(0,e,c) * 0x1p-5f;
    float u = residual(t,25,0) * inv * code(1,e,c) * 0x1p-5f;
    float z = expf(-fabsf(a));
    float g = (a < 0 ? z : 1.0f) / (1.0f + z);
    return (u * (a*g)) * code(2,e,i) * 0x1p-5f;
}

static void exercise(int count, int shared)
{
    memset(reads,0,sizeof(reads));
    memset(tile,0xa5,sizeof(tile));
    for (int t=0; t<count; ++t)
        for (int i=0; i<D; ++i)
            tile[t].residual[i] = residual(t,i,shared);
    assert(mix(0,count) == 0);
    if (count < TILE) {
        const uint8_t *q = (const uint8_t *)&tile[count];
        for (unsigned i=0; i<sizeof(tile[0]); ++i) assert(q[i] == 0xa5);
    }
    int selected[EXPERTS]={0}, changed = 0;
    float inv = 1.0f/sqrtf(1.0f + 1.0e-5f);
    printf("SHIFT,%d,%d,",count,shared);
    for (int t=0; t<count; ++t) {
        int ids[SELECTED], n = 0;
        /* Equal router logits must resolve to ascending expert number. */
        for (int key=7; key>=0; --key)
            for (int e=key; e<EXPERTS; e+=8)
                if (chosen(shared ? 0 : t,e)) ids[n++] = e;
        assert(n == SELECTED);
        float p[SELECTED], denom = 0;
        for (int r=0; r<SELECTED; ++r) {
            assert(tile[t].ffn.ids[r] == ids[r]);
            selected[ids[r]] = 1;
            putchar('A'+ids[r]);
            p[r] = expf(inv*router_weight(ids[r])-inv*router_weight(ids[0]));
            denom += p[r];
        }
        for (int r=0; r<SELECTED; ++r) {
            p[r] *= 1.0f/denom;
            assert(bits_of(p[r]) == bits_of(tile[t].ffn.prob[r]));
        }
        for (int i=0; i<D; ++i) {
            float product[SELECTED], sum = 0, reverse = 0;
            for (int r=0; r<SELECTED; ++r) {
                float y = down(t,ids[r],i,inv);
                assert(bits_of(y) == bits_of(tile[t].ffn.result[r][i]));
                product[r] = p[r]*y;
                sum += product[r];
            }
            for (int r=SELECTED-1; r>=0; --r) reverse += product[r];
            float initial = residual(t,i,shared);
            assert(bits_of(initial+sum) == bits_of(tile[t].residual[i]));
            changed += bits_of(initial+reverse) != bits_of(initial+sum);
        }
    }
    for (int op=0; op<3; ++op)
        for (int e=0; e<EXPERTS; ++e)
            assert(reads[op][e] == selected[e] * (MATRIX/BAND));
    assert(changed > 0);
    printf(",%d\n",changed);
}

int main(void)
{
    reader = generated;
    layers[0] = (struct layer){.ffn_norm=NORM,.router=ROUTER,.gate=GATE,.up=UP,.down=DOWN};
    exercise(1,0);
    exercise(7,0);
    exercise(TILE,0);
    exercise(TILE,1);
    return 0;
}
