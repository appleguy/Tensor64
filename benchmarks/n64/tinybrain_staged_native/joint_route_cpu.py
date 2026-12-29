"""Select an ordered V6 router CPU implementation on the native byte stream."""
from resident_frequency_build import edit

DOT = """    for (int e = 0; e < EXPERTS; ++e) {
        float y = 0;
        const uint8_t *w = buffer + e * D * 4;
        for (int i = 0; i < D; ++i) y += s->x[i] * from_bits(u32(w + i * 4));
        weights[e] = y;
    }"""

PAIRED = """    _Static_assert(EXPERTS % 2 == 0, "paired V6 route shape");
    for (int e = 0; e < EXPERTS; e += 2) {
        const uint8_t *w0 = buffer + e * D * 4;
        const uint8_t *w1 = w0 + D * 4;
        float y0 = 0.0f, y1 = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float x = s->x[i];
            y0 += x * route_weight_le(w0 + i * 4);
            y1 += x * route_weight_le(w1 + i * 4);
        }
        weights[e] = y0;
        weights[e + 1] = y1;
    }"""

LOAD = """static inline float route_weight_le(const uint8_t *p) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    float value;
    memcpy(&value, p, sizeof(value));
    return value;
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    /* The staging buffer is 64-byte aligned, and every weight is a word. */
    uint32_t word;
    memcpy(&word, __builtin_assume_aligned(p, 4), sizeof(word));
    uint32_t neighbors = ((word & 0x00ff00ffu) << 8) | ((word >> 8) & 0x00ff00ffu);
    return from_bits((neighbors << 16) | (neighbors >> 16));
#else
    return from_bits(u32(p));
#endif
}
"""


def apply(unit, data):
    if unit.name != "tinybrain.c":
        return data
    return edit(edit(data, "static void route(struct token_state *s) {",
                     LOAD + "\nstatic void route(struct token_state *s) {"), DOT, PAIRED)
