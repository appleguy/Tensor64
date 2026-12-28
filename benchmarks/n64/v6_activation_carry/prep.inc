
#line 1 "prep.inc"
#include <math.h>

enum { DOWN_ASSET = 0x81000, DOWN_PI_PAGE = 0x20000, DOWN_CART = 0x10000000,
       DOWN_TARGET = 0x600040, DOWN_CAP = 32768, DOWN_GUARD = 64, SLABS = 2 };
static const char schedule[] = "saassaas";
static shape down_shape(bool q6) { return (shape){q6 ? "dn6" : "dn4",64,SLABS,1,q6}; }
static unsigned down_source(bool q6) { return DOWN_ASSET+(q6 ? 0 : 2*DOWN_PI_PAGE); }
static unsigned down_bytes(bool q6) { return q6 ? 26880 : 18944; }

static bool down_packet(bool q6)
{
    const shape p = down_shape(q6);
    fixture_salt = 0x5d3a701bu ^ (q6 ? 0 : 2*0x1234567u);
    edge_fixture = q6;
    make_fixture(p);
    if (!q6)
        for (unsigned r = 0; r < p.rows; ++r)
            for (unsigned s = 0; s < p.slabs; ++s)
                native[(r*p.slabs+s)*144+1] |= 0x20; /* V6B normal Q4 d. */
    repack(p);
    if (q6)
        for (unsigned s = 0; s < p.slabs; ++s)
            for (unsigned r = 0; r < p.rows; ++r) {
                const uint8_t *block = native+(r*p.slabs+s)*210;
                int16_t units;
                if (!t64_q6_scale_pack_le(block+208,&units))
                    return false;
                memcpy(packed.q6[s*tile_rows(p)+r/LANES].halves+Q6_DMA/2+r%LANES,&units,sizeof units);
            }
    return tile_count(p)*(q6 ? sizeof(tile6) : sizeof(tile4)) == down_bytes(q6) &&
           down_source(q6)%DOWN_PI_PAGE+down_bytes(q6) <= DOWN_PI_PAGE;
}

static uint8_t down_byte(bool q6, unsigned index)
{
    const unsigned tile = q6 ? sizeof(tile6) : sizeof(tile4);
    const unsigned dma = q6 ? Q6_DMA : Q4_DMA;
    const unsigned i = index/tile, j = index%tile;
    const uint8_t *data = q6 ? packed.q6[i].bytes : packed.q4[i].bytes;
    const uint16_t *meta = q6 ? packed.q6[i].halves : packed.q4[i].halves;
    return j < dma ? data[j] : (uint8_t)(meta[j/2] >> (j%2 ? 0 : 8));
}

/* Same last gate operation as TinyBrain, on deterministic synthetic gate
 * and up rows. These final FP32 stores make the input hot for either arm. */
static void final_gate(void)
{
    for (unsigned s = 0; s < SLABS; ++s)
        for (unsigned i = 0; i < K; ++i) {
            const unsigned j = s*K+i;
            const float gate = ((int)((j*149u+71u)%1531u)-765) * 0x1p-7f;
            float up = ((int)((j*263u+7u)%1019u)-509) * 0x1p-8f;
            const float absolute = fabsf(gate);
            const float t = absolute > 80.0f ? 0.0f : expf(-absolute);
            const float sigmoid = (gate >= 0.0f ? 1.0f : t)/(1.0f+t);
            up *= gate*sigmoid;
            inputs[s][i] = up;
        }
}

typedef union { act4 q4[SLABS]; act6 q6[SLABS]; } encoded;
static encoded expected_activation;
static float expected_alpha[SLABS], expected_coeff[SLABS];

/* Independent ties-to-even quantizer and packet indexing. */
static void prep_oracle(bool q6)
{
    memset(&expected_activation,0,sizeof expected_activation);
    for (unsigned s = 0; s < SLABS; ++s) {
        float peak = 0.0f;
        for (unsigned i = 0; i < K; ++i)
            if (fabsf(inputs[s][i]) > fabsf(peak))
                peak = inputs[s][i];
        const float inv = peak == 0.0f ? 0.0f : -127.0f/peak;
        expected_alpha[s] = inv == 0.0f ? 0.0f : 1.0f/inv;
        expected_coeff[s] = expected_alpha[s]*0x1p-24f;
        int code[K];
        for (unsigned i = 0; i < K; ++i) {
            const float x = inputs[s][i]*inv;
            int q = (int)x;
            const float remainder = x-(float)q;
            if (remainder > 0.5f || (remainder == 0.5f && q%2))
                ++q;
            if (remainder < -0.5f || (remainder == -0.5f && q%2))
                --q;
            code[i] = q > 127 ? 127 : q;
        }
        if (q6) {
            act6 *out = expected_activation.q6+s;
            for (unsigned g = 0; g < 16; ++g) {
                int sum = 0;
                for (unsigned j = g*16; j < (g+1)*16; ++j) {
                    out->code[j] = code[j];
                    sum += code[j];
                }
                out->correction[g] = -4*sum;
            }
        } else {
            act4 *out = expected_activation.q4+s;
            for (unsigned g = 0; g < 16; ++g)
                for (unsigned l = 0; l < 8; ++l) {
                    const unsigned i = g*16+l*2;
                    out->pair[g*16+l] = code[i+1];
                    out->pair[g*16+8+l] = 16*code[i]-code[i+1];
                    out->sum[g/2] += code[i]+code[i+1];
                }
        }
    }
}

static const void *activation(bool q6) { return q6 ? (const void *)acts6 : acts4; }
static unsigned activation_bytes(bool q6) { return SLABS*(q6 ? sizeof(act6) : sizeof(act4)); }

static unsigned check_bytes(const volatile void *p, const void *q, unsigned n)
{
    const volatile uint8_t *got = p;
    const uint8_t *want = q;
    unsigned bad = 0;
    for (unsigned i = 0; i < n; ++i)
        bad += got[i] != want[i];
    return bad;
}

static unsigned check_coeff(bool q6, const float *coefficient)
{
    unsigned bad = 0;
    for (unsigned s = 0; s < SLABS; ++s) {
        bad += bits(alpha[s]) != bits(expected_alpha[s]);
        if (q6)
            bad += bits(coefficient[s]) != bits(expected_coeff[s]);
    }
    return bad;
}
