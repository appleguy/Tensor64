/* The fixture is checked before timing. Both consumers use the same
 * positive-normal binary16 expansion and scalar FP32 operation order. */
static inline float issue_positive_scale(uint16_t half)
{
    uint32_t bits = UINT32_C(0x38000000) + ((uint32_t)half << 13);
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return scale;
}

#include "q8_packet_dot.inc"

/* Specialize the same eight-lane body at compile time. There is no
 * packet-mode branch or function call in the per-block loop. */
#define ISSUE_LANES(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
#define ISSUE_LOAD(l) float acc##l = logits[l];
#define ISSUE_SAVE(l) logits[l] = acc##l;
#define ISSUE_ADD(l, dot) do {                                              \
    float scale = xs * issue_positive_scale(scales[b * LANES + l]);         \
    acc##l += dot(b, l) * scale;                                           \
} while (0);
#define ISSUE_ADD_SLICE(l) ISSUE_ADD(l, issue_slice_dot)
#define ISSUE_ADD_PACKET(l) ISSUE_ADD(l, issue_packet_dot)
#define ISSUE_REDUCER(name, add)                                           \
static void __attribute__((noinline)) name(int row, int first, const uint16_t *scales) \
{                                                                          \
    float *logits = &timed_logits[row];                                    \
    const float *xs_base = &active_scale[first];                            \
    ISSUE_LANES(ISSUE_LOAD)                                                \
    for (int b = 0; b < SLAB; ++b) {                                       \
        float xs = xs_base[b];                                \
        ISSUE_LANES(add)                                                   \
    }                                                                      \
    ISSUE_LANES(ISSUE_SAVE)                                                \
}
ISSUE_REDUCER(issue_reduce_slices, ISSUE_ADD_SLICE)
ISSUE_REDUCER(issue_reduce_packet, ISSUE_ADD_PACKET)
#undef ISSUE_REDUCER
#undef ISSUE_ADD_PACKET
#undef ISSUE_ADD_SLICE
#undef ISSUE_ADD
#undef ISSUE_SAVE
#undef ISSUE_LOAD
#undef ISSUE_LANES
