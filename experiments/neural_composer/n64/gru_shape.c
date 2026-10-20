/* Synthetic fully resident INT8 two-layer 128-wide GRU SHAPE PROBE.
 * Performs 3 input/hidden GEMVs for each layer and a 512x128 classifier GEMV.
 * No trained weights or faithful GRU gating: numerics deliberately approximate.
 * It measures CPU/memory pressure, NOT an RSP INT8 inference kernel.
 */
#include "gru_shape.h"
#include <string.h>

static int8_t clamp8(int32_t value) {
    if (value > 127) return 127;
    if (value < -127) return -127;
    return (int8_t)value;
}
static uint32_t lcg(uint32_t *s) {
    *s = *s * UINT32_C(1664525) + UINT32_C(1013904223);
    return *s;
}
bool t64_gru_shape_init(t64_gru_shape_t *s, int8_t *arena, size_t n, uint32_t seed)
{
    if (!s || !arena || n < T64_GRU_PARAM_COUNT) return false;
    memset(s, 0, sizeof(*s));
    s->weights = arena;
    for (size_t i = 0; i < T64_GRU_PARAM_COUNT; ++i)
        arena[i] = (int8_t)((lcg(&seed) >> 24) & 127) - 64;
    return true;
}
void t64_gru_shape_step(t64_gru_shape_t *s, const uint8_t row[4])
{
    if (!s || !s->weights || !row) return;
    int8_t embed[T64_GRU_EMBED];
    int8_t next[T64_GRU_H];
    for (unsigned i = 0; i < T64_GRU_EMBED; ++i)
        embed[i] = (int8_t)((((int)row[i & 3] + (int)i*13) & 127)-64);
    const int8_t *weights = s->weights;
    for (unsigned layer = 0; layer < 2; ++layer) {
        const unsigned in_size = layer ? T64_GRU_H : T64_GRU_EMBED;
        const int8_t *input = layer ? s->hidden[0] : embed;
        int8_t *hidden = s->hidden[layer];
        const int8_t *wi = weights;
        const int8_t *wh = wi + T64_GRU_GATES * T64_GRU_H * in_size;
        weights = wh + T64_GRU_GATES * T64_GRU_H * T64_GRU_H;
        /* GRU-like 3-gate compute shape; checksum controls optimizer pruning.
         * This is NOT a numerically faithful trained-GRU implementation.
         */
        for (unsigned r = 0; r < T64_GRU_H; ++r) {
            int32_t acc = 0;
            for (unsigned g = 0; g < T64_GRU_GATES; ++g) {
                const unsigned k = g * T64_GRU_H + r;
                const int8_t *w_in = wi + k * in_size;
                const int8_t *w_state = wh + k * T64_GRU_H;
                int32_t gate = 0;
                for (unsigned c = 0; c < in_size; ++c)
                    gate += (int)w_in[c] * (int)input[c];
                for (unsigned c = 0; c < T64_GRU_H; ++c)
                    gate += (int)w_state[c] * (int)hidden[c];
                acc += (gate >> 10);
            }
            next[r] = clamp8(acc >> 3);
        }
        memcpy(hidden, next, T64_GRU_H);
    }
    uint32_t signature = s->checksum;
    for (unsigned r = 0; r < T64_GRU_CLASSES; ++r) {
        const int8_t *w = weights + r * T64_GRU_H;
        int32_t acc = 0;
        for (unsigned c = 0; c < T64_GRU_H; ++c)
            acc += (int)w[c] * (int)s->hidden[1][c];
        signature = (signature << 5) ^ (signature >> 27) ^ (uint32_t)acc;
    }
    s->checksum = signature;
    s->steps++;
}
