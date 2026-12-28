enum {
    LANES = 8, GROUPS = 8, STRIPS = COLS/GROUP/GROUPS, TILES = ROWS/LANES,
    WEIGHT_BYTES = GROUPS*GROUP*LANES, SCALE_BYTES = GROUPS*LANES*2,
    ACT_AT = 0x800, OUT_AT = 0xa00, OUTPUT_BYTES = GROUPS*LANES*4,
};
typedef struct {
    uint8_t weight[GROUPS][GROUP][LANES];
    uint8_t scale[GROUPS][LANES][2];
} packet;
typedef struct {
    int16_t hi[LANES];
    uint16_t mid[LANES];
} dot_group;
typedef struct {
    dot_group groups[GROUPS];
} dot_strip;

_Static_assert(sizeof(packet)*TILES*STRIPS == PAYLOAD && WEIGHT_BYTES == ACT_AT &&
               ACT_AT+GROUPS*GROUP*2 == OUT_AT && OUT_AT+OUTPUT_BYTES <= 4096 &&
               sizeof(dot_strip) == OUTPUT_BYTES, "Q8 packet/DMEM geometry");

static _Alignas(64) struct {
    uint8_t before[GUARD];
    packet tile[STRIPS][TILES];
    uint8_t after[GUARD];
} packed;
static _Alignas(64) struct {
    uint8_t before[GUARD];
    dot_strip tile[STRIPS][TILES];
    uint8_t after[GUARD];
} raw;
static _Alignas(64) int16_t activation[STRIPS][GROUPS][GROUP];
static _Alignas(64) int8_t codes[COLS];
static _Alignas(64) float scales[COLS/GROUP];
static int32_t oracle_dots[COLS/GROUP][ROWS];

static unsigned fixture;
static unsigned guard_errors(const uint8_t *a, const uint8_t *b)
{
    unsigned errors = 0;
    for (unsigned i = 0; i < GUARD; ++i)
        errors += (a[i] != 0xa5) + (b[i] != 0xa5);
    return errors;
}

static void pack_band(const uint8_t *native, packet dst[STRIPS][TILES])
{
    for (unsigned s = 0; s < STRIPS; ++s)
        for (unsigned t = 0; t < TILES; ++t)
            for (unsigned g = 0; g < GROUPS; ++g)
                for (unsigned r = 0; r < LANES; ++r) {
                    const uint8_t *b = native+(t*LANES+r)*STRIDE+(s*GROUPS+g)*BLOCK;
                    memcpy(dst[s][t].scale[g][r],b,2);
                    for (unsigned c = 0; c < GROUP; ++c)
                        dst[s][t].weight[g][c][r] = b[c+2];
                }
}

static unsigned pack_errors(const uint8_t *native, const packet src[STRIPS][TILES])
{
    unsigned bad = 0;
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned g = 0; g < COLS/GROUP; ++g) {
            const uint8_t *b = native+r*STRIDE+g*BLOCK;
            const packet *p = &src[g/GROUPS][r/LANES];
            bad += memcmp(p->scale[g%GROUPS][r%LANES],b,2) != 0;
            for (unsigned c = 0; c < GROUP; ++c)
                bad += p->weight[g%GROUPS][c][r%LANES] != b[2+c];
        }
    return bad;
}

static float fixture_input(unsigned i)
{
    if (!fixture)
        return input_word(i);
    if (i < GROUP)
        return i&1 ? -0.0f : 0.0f;
    if (i < 2*GROUP)
        return -1.0f;
    if (i < 3*GROUP)
        return 1.0f;
    return input_word(i);
}

static void prepare_fixture(void)
{
    memset(&current,0xa5,sizeof current);
    memset(&input,0xa5,sizeof input);
    memset(&packed,0xa5,sizeof packed);
    for (unsigned i = 0; i < PAYLOAD; ++i)
        current.vox[i] = payload_byte(i,false);
    if (fixture) {
        /* Maximum positive/negative dots for normal signed activation scales.
         * Rows 0 and 1 exercise -128/127 and negative-zero weight scales. */
        for (unsigned r = 0; r < 2; ++r)
            for (unsigned g = 1; g < 3; ++g) {
                uint8_t *b = current.vox+r*STRIDE+g*BLOCK;
                b[0] = 0;
                b[1] = g == 1 ? 0x3c : 0x80;
                memset(b+2,r ? 127 : 128,GROUP);
            }
    }
    for (unsigned i = 0; i < COLS; ++i)
        input.vox[i] = fixture_input(i);
    pack_band(current.vox,packed.tile);
}

static void prepare_activation(void)
{
    q8_head_prepare(input.vox,codes,scales);
    for (unsigned s = 0; s < STRIPS; ++s)
        for (unsigned g = 0; g < GROUPS; ++g)
            for (unsigned c = 0; c < GROUP; ++c)
                activation[s][g][c] = codes[(s*GROUPS+g)*GROUP+c];
}

static void reference(void)
{
    for (unsigned r = 0; r < ROWS; ++r) {
        const uint8_t *row = current.vox+r*STRIDE;
        expected[r] = q8_head_dot(row,codes,scales);
        for (unsigned g = 0; g < COLS/GROUP; ++g) {
            const uint8_t *block = row+g*BLOCK;
            int32_t value = 0;
            for (unsigned c = 0; c < GROUP; ++c)
                value += ((int32_t)block[2+c]-(block[2+c] >= 128 ? 256 : 0))*codes[g*GROUP+c];
            oracle_dots[g][r] = value;
        }
    }
}

static void reduce_strip(unsigned s, unsigned t)
{
    const packet *p = &packed.tile[s][t];
    const dot_strip *d = &raw.tile[s][t];
    float *out = &output.vox[t*LANES];
    for (unsigned g = 0; g < GROUPS; ++g) {
        const float scale = scales[s*GROUPS+g];
        for (unsigned r = 0; r < LANES; ++r) {
            const uint8_t *b = p->scale[g][r];
            const int32_t dot = (int32_t)d->groups[g].hi[r]*256+(d->groups[g].mid[r] >> 8);
            const float combined = scale * q8_head_half((uint16_t)(b[0] | b[1]<<8));
            const float contribution = (float)dot * combined;
            out[r] += contribution;
        }
    }
}

typedef struct { unsigned dots, logits, guards, inputs; } checks;

static checks verify(void)
{
    checks c = {0};
    for (unsigned r = 0; r < ROWS; ++r) {
        c.logits += bits_of(expected[r]) != bits_of(output.vox[r]);
        for (unsigned g = 0; g < COLS/GROUP; ++g) {
            const dot_group *d = &raw.tile[g/GROUPS][r/LANES].groups[g%GROUPS];
            const int32_t want = oracle_dots[g][r];
            const int32_t scaled = (int32_t)d->hi[r%LANES]*65536+d->mid[r%LANES];
            c.dots += scaled != want*256;
        }
    }
    c.guards = guard_errors(current.before,current.after)+guard_errors(input.before,input.after)+
               guard_errors(output.before,output.after)+guard_errors(packed.before,packed.after)+
               guard_errors(raw.before,raw.after);
    c.inputs = pack_errors(current.vox,packed.tile);
    for (unsigned i = 0; i < COLS; ++i) {
        c.inputs += bits_of(input.vox[i]) != bits_of(fixture_input(i));
        c.inputs += activation[i/(GROUPS*GROUP)][(i/GROUP)%GROUPS][i%GROUP] != codes[i];
    }
    return c;
}
