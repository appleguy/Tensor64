enum { K_BYTES = 28416, LEASE_GUARD = 64, PAGE = 131072,
       BUS = 0x10000000, CARRIER = 0x81000,
       V0_DST = 0x641f00, V1_DST = 0x64ff00, VLOW = 17408, VHIGH = 34816,
       ARENA_END = V1_DST+PAYLOAD+LEASE_GUARD,
       K2_DST = 0x27df00, K3_DST = 0x477f00, K3_SRC = 0xc8100 };
enum part { K2, K3, V0, V1H, V1L, PARTS };
typedef struct { const char *name; unsigned src, dst, bytes; } packet;
static const packet packets[] = {
    [K2] = {"k2",0xc1200,K2_DST,K_BYTES},
    [K3] = {"k3",K3_SRC,K3_DST,K_BYTES},
    [V0] = {"v0",0xcf000,V0_DST,PAYLOAD},
    [V1H] = {"v1h",0xe0000,V1_DST+VLOW,VHIGH},
    [V1L] = {"v1l",0xdbc00,V1_DST,VLOW},
};
static const enum part owners[] = {K2,K3,V0,V1L};
static const char arms[] = "cpllpcpcllcp";
_Static_assert(STRIPE == 32 && PAYLOAD == 52224 && GROUPS == 24 &&
               VLOW+VHIGH == PAYLOAD && 24*sizeof(tile4) == K_BYTES, "full shape");

static bool valid_packets(void)
{
    for (unsigned i = 0; i < PARTS; ++i) {
        const packet a = packets[i];
        if ((a.src|a.dst|a.bytes)&63u || a.src < CARRIER || !a.bytes ||
            (a.src % PAGE)+a.bytes > PAGE || a.dst+a.bytes > ARENA_END-LEASE_GUARD)
            return false;
        for (unsigned j = 0; j < i; ++j) {
            const packet b = packets[j];
            if ((a.src < b.src+b.bytes && b.src < a.src+a.bytes) ||
                (a.dst < b.dst+b.bytes && b.dst < a.dst+a.bytes))
                return false;
        }
    }
    return packets[V1L].src+VLOW == packets[V1H].src &&
           packets[V1L].dst+VLOW == packets[V1H].dst &&
           sizeof owners/sizeof owners[0] == 4 && sizeof arms-1 == 12;
}
static unsigned extent(enum part i)
{
    return i == V1L ? PAYLOAD : packets[i].bytes;
}

static void k_fixture(shape p, bool next)
{
    fixture_class = 2;
    fixture_salt = salt_case(2,next);
    make_fixture(p);
    repack(p);
    // K2, K3 and V0 consume the same earlier normalized input.
    fixture_salt = salt_case(2,false);
    for (unsigned s = 0; s < p.slabs; ++s) {
        for (unsigned j = 0; j < K; ++j)
            inputs[s][j] = ((int)(pattern(0,s,j,0)&2047)-1024)*0x1p-10f;
        inputs[s][0] = s == 1 ? -1.0f : 1.0f;
    }
    fixture_salt = salt_case(2,next);
}

static unsigned expected_k_byte(unsigned offset)
{
    const tile4 *tile = &packed.q4[offset/sizeof(tile4)];
    const unsigned i = offset % sizeof(tile4);
    if (i < Q4_DMA)
        return tile->bytes[i];
    return (tile->halves[i/2] >> ((1-(i%2))*8))&255u;
}

static uint8_t projected_v_byte(unsigned offset, bool next)
{
    const unsigned block = offset/BLOCK;
    const unsigned row = block/(STRIPE*GROUPS)*STRIPE+block%STRIPE;
    const unsigned g = block/STRIPE%GROUPS;
    return payload_byte(row*STRIDE+g*BLOCK+offset%BLOCK,next);
}

static void set_value_fixture(void)
{
    memcpy(vmap.x,inputs,sizeof vmap.x);
    for (unsigned i = 0; i < 256; ++i)
        byte_float[i] = (float)((int)i-(i >= 128 ? 256 : 0));
    memset(vmap.middle,0xa5,sizeof vmap.middle);
    memset(vmap.high,0xa5,sizeof vmap.high);
    memset(vmap.guard,0xa5,sizeof vmap.guard);
}

static unsigned v_oracle(const float *out, bool next)
{
    unsigned bad = 0;
    for (unsigned r = 0; r < ROWS; ++r) {
        uint8_t row[STRIDE];
        for (unsigned i = 0; i < STRIDE; ++i)
            row[i] = payload_byte(r*STRIDE+i,next);
        bad += bits(oracle_row(row,vmap.x)) != bits(out[r]);
    }
    return bad;
}
