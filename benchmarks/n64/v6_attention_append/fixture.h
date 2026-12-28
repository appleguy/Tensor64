#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "oracle.inc"
#include "append_conversion.inc"
#include "v6_fp16_attention.h"
#include "expanded.h"

enum { HEADS = KV*GROUP, OUT = HEADS*WIDTH, GUARD = 64 };
static const int live_cases[] = {4,8,16,32,64,65,96,127,128};
static const uint8_t poison = 0xa5;
typedef struct {
    block_kv low;
    uint8_t seam[GUARD];
    block_kv high;
} expanded_cache;

static _Alignas(64) struct {
    uint8_t pre[GUARD];
    union {
        uint16_t half[2][KV][CAP][WIDTH];
        expanded_cache wide;
    } data;
    uint8_t post[GUARD];
} arena;

static _Alignas(64) float query[OUT], want[OUT], result[OUT], scores[GROUP*CAP];
static _Alignas(64) float incoming[2][KV][WIDTH];
static unsigned seed = 0x527d8b13u;

_Static_assert(sizeof arena.data.half == 131072 && sizeof(block_kv) == 131072 &&
               sizeof arena == 262336, "one layer with a guarded two-block overlay");

static uint32_t random_word(unsigned index)
{
    uint32_t r = seed + 0x9e3779b9u*(index+1);
    r = (r^(r>>16))*0x7feb352du;
    r = (r^(r>>15))*0x846ca68bu;
    return r^(r>>16);
}

static float input_word(unsigned side, unsigned kv, unsigned pos, unsigned dim)
{
    static const uint32_t edges[] = {
        0x00000000, 0x80000000, 0x33000000, 0xb3000000, 0x33000001, 0xb3000001,
        0x33800000, 0xb3800000, 0x387fc000, 0xb87fc000, 0x38800000, 0xb8800000,
        0x3f801000, 0xbf801000, 0x3f803000, 0xbf803000,
    };
    if (dim < sizeof edges/sizeof *edges && (pos+kv+side)%4 == 0)
        return from_bits(edges[dim]);
    const uint32_t bits = random_word(((side*KV+kv)*CAP+pos)*WIDTH+dim);
    const int magnitude = (int)(bits&0xffff)-32768;
    return magnitude*0x1p-16f;
}

static void input_row(int pos)
{
    for (unsigned side = 0; side < 2; ++side)
        for (unsigned kv = 0; kv < KV; ++kv)
            for (unsigned i = 0; i < WIDTH; ++i)
                incoming[side][kv][i] = input_word(side,kv,(unsigned)pos,i);
}

static __attribute__((noinline)) void append_h(int pos)
{
    for (int h = 0; h < KV; ++h)
        for (int i = 0; i < WIDTH; ++i) {
            arena.data.half[0][h][pos][i] = to_half(incoming[0][h][i]);
            arena.data.half[1][h][pos][i] = to_half(incoming[1][h][i]);
        }
}

static __attribute__((noinline)) void append_f(int pos)
{
    block_kv *target = pos < BLOCK ? &arena.data.wide.low : &arena.data.wide.high;
    for (int h = 0; h < KV; ++h)
        for (int i = 0; i < WIDTH; ++i) {
            (*target)[0][h][pos%BLOCK][i] = from_half(to_half(incoming[0][h][i]));
            (*target)[1][h][pos%BLOCK][i] = from_half(to_half(incoming[1][h][i]));
        }
}

static void append(char arm, int pos)
{
    if (arm == 'h')
        append_h(pos);
    else
        append_f(pos);
}

static void install_history(char arm, int live)
{
    memset(&arena,poison,sizeof arena);
    for (int pos = 0; pos < live; ++pos) {
        input_row(pos);
        append(arm,pos);
    }
}

static void set_query(void)
{
    for (int i = 0; i < OUT; ++i)
        query[i] = ((int)(random_word((unsigned)i+2*KV*CAP*WIDTH)&255)-128)*0x1p-7f;
}

static void make_oracle(int live)
{
    install_history('h',live);
    oracle(query,&arena.data.half[0][0][0][0],&arena.data.half[1][0][0][0],
           CAP,live,want,scores);
}

static __attribute__((noinline)) void lean_h(int live)
{
    tb_v6_grouped(query,&arena.data.half[0][0][0][0],&arena.data.half[1][0][0][0],
                  CAP,live,result,scores);
}

static inline __attribute__((always_inline)) void expanded_keys(const float *q, int kv, int live, int unroll)
{
    const int low = live > BLOCK ? BLOCK : live;
    expanded_qk(q,arena.data.wide.low[0][kv][0],low,scores,unroll);
    if (live > BLOCK)
        expanded_qk(q,arena.data.wide.high[0][kv][0],live-BLOCK,scores+BLOCK,unroll);
}

static inline __attribute__((always_inline)) void expanded_values(float *dst, int kv, int live, int unroll)
{
    const int low = live > BLOCK ? BLOCK : live;
    memset(dst,0,GROUP*WIDTH*sizeof(float));
    expanded_av(arena.data.wide.low[1][kv][0],low,dst,scores,unroll);
    if (live > BLOCK)
        expanded_av(arena.data.wide.high[1][kv][0],live-BLOCK,dst,scores+BLOCK,unroll);
}

static inline __attribute__((always_inline)) void expanded_lean(int live, int unroll)
{
    for (int kv = 0; kv < KV; ++kv) {
        expanded_keys(query+kv*GROUP*WIDTH,kv,live,unroll);
        tb_v6_grouped_softmax(scores,CAP,live);
        expanded_values(result+kv*GROUP*WIDTH,kv,live,unroll);
    }
}
static __attribute__((noinline)) void lean_f(int live) { expanded_lean(live,0); }
static __attribute__((noinline)) void lean_u(int live) { expanded_lean(live,1); }

static unsigned guard_bad(const uint8_t *p, size_t size)
{
    unsigned bad = 0;
    for (size_t i = 0; i < size; ++i)
        bad += p[i] != poison;
    return bad;
}

static unsigned check_kv(char arm, int live)
{
    unsigned bad = guard_bad(arena.pre,sizeof arena.pre)+guard_bad(arena.post,sizeof arena.post);
    if (arm != 'h')
        bad += guard_bad(arena.data.wide.seam,sizeof arena.data.wide.seam);
    else
        bad += guard_bad((const uint8_t *)&arena.data+sizeof arena.data.half,
                         sizeof arena.data-sizeof arena.data.half);
    for (int side = 0; side < 2; ++side)
        for (int kv = 0; kv < KV; ++kv)
            for (int pos = 0; pos < CAP; ++pos) {
                const block_kv *block = pos < BLOCK ? &arena.data.wide.low : &arena.data.wide.high;
                for (int i = 0; i < WIDTH; ++i) {
                    const unsigned is_live = pos < live;
                    const uint16_t h = is_live ? to_half(input_word(side,kv,pos,i)) : 0xa5a5u;
                    if (arm == 'h')
                        bad += arena.data.half[side][kv][pos][i] != h;
                    else {
                        const uint32_t expected = is_live ? bits_of(from_half(h)) : 0xa5a5a5a5u;
                        bad += bits_of((*block)[side][kv][pos%BLOCK][i]) != expected;
                    }
                }
            }
    return bad;
}

static unsigned check_result(void)
{
    unsigned bad = 0;
    for (int i = 0; i < OUT; ++i)
        bad += bits_of(result[i]) != bits_of(want[i]);
    return bad;
}
