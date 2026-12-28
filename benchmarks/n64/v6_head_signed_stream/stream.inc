
#line 1 "stream.inc"
enum {
    PAGE = 0x20000, STREAM_CART = 0x10000000, STREAM_ASSET = 0x81000,
    SOURCE_B = 0x1a0000, SOURCE_T = 0x2afff0,
    STREAM_TARGET = 0x600040, STRIDE = 0x20000, STREAM_GUARD = 64,
    STREAM_CAPACITY = 80640, ROW_BYTES = 630, STREAM_BANDS = 16, STREAM_ROWS = 1664,
    STREAM_TILES = STREAM_ROWS / LANES * 3,
};
static const char implementations[] = "dppdpddpdd";
static const char stream_arms[] = "bbbbbbbbtt";

static unsigned stream_bands(char arm) { return arm == 't' ? 1 : STREAM_BANDS; }
static shape stream_shape(char arm) { return (shape){"head6", arm == 't' ? 72 : 104, 3, 1, true}; }
static unsigned stream_source(char arm, unsigned b)
{
    return arm == 't' ? SOURCE_T : SOURCE_B + b/2*PAGE + b%2*65520;
}
static unsigned stream_target(char arm, unsigned b)
{
    return STREAM_TARGET + (arm == 't' ? 1 : b%2)*STRIDE;
}

static bool stream_legal(char arm, unsigned b, unsigned n)
{
    if (b >= stream_bands(arm) || n != stream_shape(arm).rows*ROW_BYTES || n > 65536)
        return false;
    const unsigned src = stream_source(arm,b);
    const unsigned dst = stream_target(arm,b);
    return !((src|dst|n)&15u) && src/PAGE == (src+n-1)/PAGE &&
           dst+n <= dst+STREAM_CAPACITY && n % sizeof(tile6) == 0;
}

static void stream_inputs(shape p)
{
    const uint32_t salt = fixture_salt;
    fixture_salt = 0; /* Fixed .93 resident activation regardless of packet. */
    for (unsigned s = 0; s < p.slabs; ++s) {
        for (unsigned j = 0; j < K; ++j)
            inputs[s][j] = ((int)(pattern(0,s,j,0)&2047) - 1024) * 0x1p-10f;
        inputs[s][0] = s == 1 ? -1.0f : 1.0f;
    }
    fixture_salt = salt;
}

static void stream_native(char arm, unsigned b)
{
    const shape p = stream_shape(arm);
    fixture_salt = b*0x5d3a701bu + (arm == 't' ? 0x6281ac4bu : 0);
    edge_fixture = true;
    make_fixture(p);
    stream_inputs(p);
    // Rotate one original binary16 scale lane sample to exercise repeated alias.
    // The first band remains the original signed .93 fixture.
    for (unsigned s = 0; s < p.slabs; ++s) {
        const unsigned r = b + (arm == 't' ? 17 : 0);
        uint8_t *block = native + s*210;
        const uint16_t d = b || arm == 't' ? (uint16_t)(1u+r) : outer(0,s);
        block[208] = d & 255;
        block[209] = d >> 8;
    }
}

static bool stream_pack(char arm, unsigned b)
{
    const shape p = stream_shape(arm);
    stream_native(arm,b);
    repack(p);
    prepare(p);
    return select_format(p,true);
}

/* Decode native standalone blocks, never the PI/SP packet format. Compute
 * each signed integer dot with an independently rounded fixture activation. */
static void native_oracle(shape p)
{
    memset(expected,0,sizeof expected);
    for (unsigned s = 0; s < p.slabs; ++s) {
        int a[K];
        const int inverse = s == 1 ? 127 : -127;
        for (unsigned j = 0; j < K; ++j) {
            const int scaled = (int)(inputs[s][j]*1024.0f) * inverse;
            const int abs_scaled = scaled < 0 ? -scaled : scaled;
            int q = abs_scaled/1024;
            const int rem = abs_scaled%1024;
            q += rem > 512 || (rem == 512 && q%2);
            a[j] = scaled < 0 ? -q : q;
        }
        for (unsigned r = 0; r < p.rows; ++r) {
            const uint8_t *w = native+(r*p.slabs+s)*210;
            int32_t dot = 0;
            for (unsigned j = 0; j < K; ++j) {
                const unsigned half_block = j/128, quarter = j/32%4, lane = j%32;
                const unsigned lo = (w[64*half_block+32*(quarter%2)+lane] >> (4*(quarter/2))) & 15;
                const unsigned hi = (w[128+32*half_block+lane] >> (2*quarter)) & 3;
                dot += ((int)(lo+16*hi)-32) * a[j] * signed_byte(w[192+j/16]);
            }
            oracle[s*tile_rows(p)+r/LANES][0][r%LANES] = dot;
            const float da = 1.0f/(float)inverse;
            const float dw = ieee_reference(read16(w+208));
            expected[r] += (float)dot*(da*dw);
        }
    }
}

static uint8_t packet_byte(unsigned i)
{
    const unsigned off = i % sizeof(tile6);
    const tile6 *tile = packed.q6+i/sizeof(tile6);
    if (off < Q6_DMA)
        return tile->bytes[off];
    const unsigned halfword = tile->halves[off/2];
    return (uint8_t)(off%2 ? halfword : halfword >> 8);
}
