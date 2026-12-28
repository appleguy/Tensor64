enum {
    RANKS = 4, BANDS = 12, WIDTH = 768, BAND_ROWS = 64,
    DOWN_TILES = 16, GATE_TILES = 24, DOWN_BYTES = DOWN_TILES * sizeof(tile4),
    GATE_BYTES = GATE_TILES * sizeof(tile4), CARRIER_AT = 0x10081000,
    CARRIER_END = 0x10127000, GUARD = 64, D0 = 0x600040, D1 = 0x610040,
    IDENTITY = 228
};

#define ARMS "cxddxccxddxc"

static const unsigned keys[RANKS] = {4, 18, 17, 11};
static volatile uint8_t published_depths[RANKS] = {4, 4, 3, 4};
static const float prob[RANKS] = {0.41f, 0.27f, 0.19f, 0.13f};
static const unsigned gate_cart[RANKS] = {0x100c8000, 0x100e8000, 0x100b1a00, 0x100a0000};
static const unsigned down_cart[RANKS] = {0x100c1e00, 0x100e1e00, 0x10101e00, 0x10121e00};

_Static_assert(DOWN_BYTES == 18944 && GATE_BYTES == 28416 && WIDTH == BANDS * BAND_ROWS,
               "Q4 packet geometry");

typedef struct {
    int32_t raw[2][LANES];
} Dot;

typedef struct {
    _Alignas(64) tile4 down_weights[RANKS][BANDS][DOWN_TILES];
    _Alignas(64) tile4 gate_weights[RANKS][GATE_TILES];
    _Alignas(16) act4 activation[RANKS + 1][MAX_SLABS];
    float scale[RANKS + 1][MAX_SLABS];
    Dot down_raw[RANKS][BANDS][DOWN_TILES];
    Dot gate_raw[RANKS][GATE_TILES];
    float planes[RANKS][WIDTH], gates[RANKS][BAND_ROWS];
} Fixture;

static Fixture fixture;

static void capture_band(shape p, unsigned seed, unsigned a, tile4 *weights, Dot *raw, float *out)
{
    fixture_seed = seed;
    make_fixture(p);
    fixture_seed = a + 1000;
    for (unsigned s = 0; s < p.slabs; ++s) {
        for (unsigned j = 0; j < K; ++j)
            inputs[s][j] = ((int)(pattern(0,s,j,0)&2047) - 1024) * 0x1p-10f;
        inputs[s][0] = s == 1 ? -1.0f : 1.0f;
    }
    fixture_seed = seed;
    repack(p);
    prepare(p);
    reference(p);
    memcpy(weights, packed.q4, tile_count(p) * sizeof *weights);
    memcpy(raw, oracle, tile_count(p) * sizeof *raw);
    memcpy(out, expected, BAND_ROWS * sizeof *out);
    memcpy(fixture.activation[a], acts4, p.slabs * sizeof(act4));
    memcpy(fixture.scale[a], alpha, p.slabs * sizeof(float));
}

static void prepare_fixture(void)
{
    for (unsigned r = 0; r < RANKS; ++r) {
        capture_band(shapes[0], 64 + keys[r], RANKS, fixture.gate_weights[r],
                     fixture.gate_raw[r], fixture.gates[r]);
        for (unsigned b = 0; b < BANDS; ++b)
            capture_band(shapes[1], 1024 + 16 * keys[r] + b, r, fixture.down_weights[r][b],
                         fixture.down_raw[r][b], fixture.planes[r] + b * BAND_ROWS);
    }
}

static unsigned band_bytes(bool gate) { return gate ? GATE_BYTES : DOWN_BYTES; }
static unsigned cart_addr(bool gate, unsigned logical)
{
    return gate ? gate_cart[logical] : down_cart[logical];
}
static unsigned dram_addr(bool gate) { return gate ? D0 : D1; }

static const tile4 *source_packet(bool gate, unsigned logical)
{
    return gate ? fixture.gate_weights[logical] : fixture.down_weights[logical][BANDS-1];
}

static bool geometry(void)
{
    for (unsigned i = 0; i < 2 * RANKS; ++i) {
        bool gate = i < RANKS;
        const unsigned first = cart_addr(gate, i % RANKS);
        const unsigned end = first + band_bytes(gate);
        if (first < CARRIER_AT || end > CARRIER_END || (first & 15) ||
            (first >> 17) != ((end - 1) >> 17))
            return false;
        for (unsigned j = 0; j < i; ++j) {
            const unsigned other = cart_addr(j < RANKS, j % RANKS);
            if (first < other + band_bytes(j < RANKS) && other < end)
                return false;
        }
    }
    return (gate_cart[2] & 0x1ffffu) == 0x11a00 && !(gate_cart[3] & 0x1ffffu);
}

static __attribute__((noinline)) unsigned choose(char arm)
{
    if (arm == 'c')
        return IDENTITY;
    const unsigned index = 125u * published_depths[0] + 25u * published_depths[1] +
                           5u * published_depths[2] + published_depths[3];
    /* Force the same indexed memory read in the identity bridge. */
    const unsigned packed_order = ((const volatile uint8_t *)depth_table)[index];
    return arm == 'x' ? IDENTITY : packed_order;
}

static void combine(float *dst, const float planes[RANKS][WIDTH])
{
    for (unsigned i = 0; i < WIDTH; ++i) {
        float sum = 0;
        for (unsigned r = 0; r < RANKS; ++r)
            sum += prob[r] * planes[r][i];
        dst[i] += sum;
    }
}

static float residual_word(unsigned i) { return ((int)(i % 31) - 15) * 0x1p-8f; }
