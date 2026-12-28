/* Out-of-window signed extrema. Rows 0,1 tie at maximal shifted words.
 * Row 2 reaches the minimum. The other rows contain deliberate wraps. */
static inline int16_t edge_act(unsigned k)
{
    switch (k % GROUP) {
    case 0: case 1: return INT16_MIN;
    case 2: case 3: return INT16_MAX;
    case 4: return 1;
    case 5: return -1;
    default: return (k / GROUP) & 1 ? INT16_MAX : INT16_MIN;
    }
}

static inline int8_t edge_code(unsigned g, unsigned r, unsigned k)
{
    if (r <= 2) {
        if (k < 2) return INT8_MIN;
        return (r < 2 && k == 4) ? -1 : 0;
    }
    if (r == 3) return INT8_MIN;
    if (r == 4) return INT8_MAX;
    return (int8_t)((int)(fixture_mix(1 + g * CODES + r * GROUP + k) >> 24) - 128);
}

/* Return a mathematical, sign-extended low 24-bit dot without relying
 * on implementation-defined signed casts or signed right shifts. */
static inline int32_t edge_dot(unsigned g, unsigned r)
{
    int64_t d = 0;
    for (unsigned k = 0; k < GROUP; k++)
        d += (int64_t)edge_code(g, r, k) * edge_act(g * GROUP + k);
    return (int32_t)(((uint32_t)d & 0xffffffu) ^ 0x800000u) - 0x800000;
}

static inline int32_t edge_sum(unsigned r)
{
    int32_t s = 0;
    for (unsigned g = 0; g < GROUPS; g++)
        s += edge_dot(g, r);
    return s;
}

// sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
