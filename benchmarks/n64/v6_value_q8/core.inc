enum { GROUP = 32, BLOCK = 34, COLS = 768, ROWS = 64,
       STRIDE = COLS/GROUP*BLOCK, PAYLOAD = ROWS*STRIDE, GUARD = 64,
       PI_PAGE = 131072, CART = 0x10000000, ASSET = 0x81000,
       TARGET = 0x600040, CAPACITY = 65536,
       RESERVATION = TARGET+CAPACITY+GUARD, CASES = 16 };

typedef struct {
    uint8_t before[GUARD], vox[PAYLOAD], after[GUARD];
} band;
typedef struct {
    uint8_t before[GUARD];
    float vox[COLS];
    uint8_t after[GUARD];
} input_vector;
typedef struct {
    uint8_t before[GUARD];
    float vox[ROWS];
    uint8_t after[GUARD];
} output_vector;

static _Alignas(64) band current;
static _Alignas(64) input_vector input;
static _Alignas(64) output_vector output;
static float expected[ROWS];

_Static_assert(PAYLOAD == 52224 && (ASSET & (PI_PAGE-1)) + PAYLOAD <= PI_PAGE &&
               !(TARGET%16) && !(PAYLOAD%16) && !(ASSET%16), "aligned PI next band");
_Static_assert(offsetof(band,vox) == GUARD && offsetof(input_vector,vox) == GUARD &&
               offsetof(output_vector,vox) == GUARD, "cache-line guards");


static uint32_t sample(unsigned index, uint32_t salt)
{
    uint32_t x = index*UINT32_C(0x9e3779b9) ^ salt;
    x ^= x >> 16;
    x *= UINT32_C(0x7feb352d);
    x ^= x >> 15;
    x *= UINT32_C(0x846ca68b);
    return x ^ (x >> 16);
}

static uint8_t payload_byte(unsigned index, bool next)
{
    const unsigned group = index/BLOCK, j = index%BLOCK;
    const uint32_t salt = next ? UINT32_C(0xca395d82) : UINT32_C(0x71b6e4f3);
    if (j >= 2) {
        if (!next && group == 0)
            return (uint8_t)(j&1 ? 127 : 128);
        if (!next && group == 1)
            return 0;
        return (uint8_t)sample(index,salt);
    }
    static const uint16_t edges[] = { 0x0000,0x8000,0x0001,0x8001,
                                       0x03ff,0x83ff,0x0400,0x8400 };
    const unsigned k = sizeof edges/sizeof *edges;
    const uint32_t u = sample(group,salt);
    const uint16_t h = group < k ? edges[group]
        : (uint16_t)((u&0x8000u) | 0x1800u | (u&0x3ffu));
    return (uint8_t)(h >> (8*j));
}

static float input_word(unsigned i)
{
    if (i < 2)
        return i ? -0.0f : 0.0f;
    const uint32_t x = sample(i,UINT32_C(0x512b627d));
    return from_bits((x&UINT32_C(0x807fffff)) | ((121u+(x>>27)%9u)<<23));
}

static void prepare(void)
{
    memset(&current,0xa5,sizeof current);
    memset(&input,0xa5,sizeof input);
    for (unsigned i = 0; i < PAYLOAD; ++i)
        current.vox[i] = payload_byte(i,false);
    for (unsigned i = 0; i < COLS; ++i)
        input.vox[i] = input_word(i);
}

static float oracle_scale(const uint8_t *b)
{
    const uint16_t f = b[0] | (b[1]<<8);
    const int e = (f >> 10)&31, m = f&1023;
    const float v = ldexpf((float)(m + (e ? 1024 : 0)),e ? e-25 : -24);
    return f&0x8000 ? -v : v;
}

static float oracle_row(const uint8_t *row, const float *x)
{
    float out = 0.0f;
    for (unsigned offset = 0; offset < COLS; offset += GROUP, row += BLOCK) {
        float partial[4] = {0};
        for (unsigned lane = 0; lane < 4; ++lane) {
            for (unsigned i = lane; i < GROUP; i += 4) {
                const unsigned u = row[2+i];
                const int w = (int)u - (u >= 128 ? 256 : 0);
                const float p = x[offset+i]*(float)w;
                partial[lane] = partial[lane]+p;
            }
        }
        const float left = partial[0]+partial[1], right = partial[2]+partial[3];
        const float scaled = (left+right)*oracle_scale(row);
        out = out+scaled;
    }
    return out;
}

static inline float dot_table(const uint8_t *row, const float *in, int cols)
{
    float sum = 0.0f;
    for (int i = 0; i < cols; i += GROUP, row += BLOCK) {
        float a = 0, b = 0, c = 0, d = 0;
        const uint8_t *w = row+2;
        for (int j = 0; j < GROUP; j += 8) {
            a += in[i+j]   * byte_float[w[j]];
            b += in[i+j+1] * byte_float[w[j+1]];
            c += in[i+j+2] * byte_float[w[j+2]];
            d += in[i+j+3] * byte_float[w[j+3]];
            a += in[i+j+4] * byte_float[w[j+4]];
            b += in[i+j+5] * byte_float[w[j+5]];
            c += in[i+j+6] * byte_float[w[j+6]];
            d += in[i+j+7] * byte_float[w[j+7]];
        }
        sum += ((a+b)+(c+d))*scale_of(row);
    }
    return sum;
}
