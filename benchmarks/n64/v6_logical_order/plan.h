
enum {
    RANKS = 4, ROWS = 768, BAND = 64, BANDS = ROWS/BAND,
    PHASES = RANKS*BANDS, PACKET = 26880, TILES = 16,
    GUARD = 64, PI_PAGE = 0x20000, ASSET = 0x81000, ROM_FIRST = 0xa0000,
    CART = 0x10000000, DRAM_FIRST = 0x600040, DRAM_STRIDE = 0x20000,
    CASES = 32,
};
static const uint8_t depths[RANKS] = {3,3,2,0};
static const uint8_t keys[RANKS] = {21,15,19,5};
static const float prob[RANKS] = {0.437375f,0.302625f,0.1665f,0.0935f};

typedef struct {
    uint32_t low[GUARD/4];
    float plane[RANKS][ROWS];
    uint32_t high[GUARD/4];
} planes;

_Static_assert(PACKET == TILES*sizeof(tile6) && sizeof(planes) == 12288+2*GUARD,
               "signed packet and four contiguous logical planes");
_Static_assert(ROM_FIRST%PI_PAGE == 0 && PACKET < PI_PAGE && PACKET%16 == 0 &&
               DRAM_FIRST%GUARD == 0 && PACKET + 2*GUARD < DRAM_STRIDE,
               "whole PI with disjoint guarded parity");

static unsigned select_order(const volatile uint8_t *d, unsigned down)
{
    unsigned index = d[0];
    for (unsigned r = 1; r < RANKS; ++r)
        index = index*5+d[r];
    return (down == 420 ? table420 : table288)[index];
}

static unsigned logical(unsigned order, unsigned service)
{
    return (order >> (2*service)) & 3;
}

static unsigned source(unsigned rank)
{
    return ROM_FIRST + rank*PI_PAGE;
}

static unsigned target(unsigned index)
{
    return DRAM_FIRST+(index&1)*DRAM_STRIDE;
}

static void packet(unsigned r)
{
    edge_fixture = true;
    fixture_salt = 0x5d3a701bu*keys[r];
    make_fixture(shapes[0]);
    repack(shapes[0]);
    prepare(shapes[0]);
}

static float start_residual(unsigned row)
{
    return ((int)(row%47)-23)*0.0625f;
}

static void __attribute__((noinline)) combine(float *out, const planes *p)
{
    for (unsigned i = 0; i < ROWS; ++i) {
        float sum = 0.0f;
        for (unsigned r = 0; r < RANKS; ++r)
            sum += prob[r]*p->plane[r][i];
        out[i] += sum;
    }
}

static float oracle_score(const float ref[RANKS][BAND], unsigned i)
{
    const unsigned j = i % BAND;
    const float p0 = prob[0]*ref[0][j];
    const float p1 = prob[1]*ref[1][j];
    const float p2 = prob[2]*ref[2][j];
    const float p3 = prob[3]*ref[3][j];
    return start_residual(i)+((((0.0f+p0)+p1)+p2)+p3);
}
