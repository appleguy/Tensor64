/* Included by q4_words.consumer. The wire words are BE int32 P[8], N[8].
 * Aligned memcpy avoids aliasing the shared uint16_t return array. */
static inline int32_t q4w_dot(const uint16_t *raw, unsigned lane)
{
    int32_t x;
    memcpy(&x, raw + 2*lane, 4);
    return x;
}

#ifdef TB_PK_HOST_TEST
/* The synthetic host tile produces the old high/low planes. */
static void q4w_model(uint16_t *raw)
{
    int32_t w[16];
    for (unsigned i=0;i<16;++i) w[i]=raw_word(raw+(i/8)*16,i%8);
    memcpy(raw,w,sizeof w);
}
#endif

#ifdef TB_PK_AUDIT
static void q4w_audit(const uint16_t *raw)
{
    uint16_t plane[32];
    for (unsigned i=0;i<16;++i) {
        unsigned l=i%8+16*(i/8);
        uint32_t x=(uint32_t)q4w_dot(raw,i);
        plane[l]=x>>16;
        plane[l+8]=x;
    }
    tb_pk_audit_tile(plane,true);
}
#endif

static inline uint16_t q4w_half(const uint8_t *p)
{
#ifdef TB_PK_HOST_TEST
    return read_be(p);
#else
    uint16_t h;
    memcpy(&h, __builtin_assume_aligned(p,2), 2);
    return h;
#endif
}

static inline uint64_t q4w_normals(const uint8_t *p)
{
    /* One independent test per half. Neither sum can carry into the next
     * lane. The sign bit is set exactly for 0x400 <= magnitude < 0x7c00.
     * The conjunction across all four loads is byte-order independent. */
    uint64_t x;
#ifdef TB_PK_HOST_TEST
    x=0;
    for (int i=0;i<4;i++) x=(x<<16)|q4w_half(p+2*i);
#else
    memcpy(&x, __builtin_assume_aligned(p,8), 8);
#endif
    x &= UINT64_C(0x7fff7fff7fff7fff);
    return (x+UINT64_C(0x7c007c007c007c00)) & ~(x+UINT64_C(0x0400040004000400));
}

static inline float q4w_normal(uint16_t h)
{
    uint32_t u = (((h & 0x7fffu) << 13) + UINT32_C(0x38000000)) |
                 ((uint32_t)(h & 0x8000u) << 16);
    float v;
    memcpy(&v, &u, sizeof v);
    return v;
}

/* The all-normal path has no per-element exponent branches. A zero or
 * subnormal anywhere selects the original half conversion for this tile.
 * Exceptional encodings get the original conversion too, not new FP rules. */
static __attribute__((noinline,cold)) void q4w_special(
    float alpha, const uint8_t *meta, const uint16_t *raw, float *out)
{
    for (unsigned i=0;i<8;++i) {
        float p=half_float(q4w_half(meta+2*i))*(float)q4w_dot(raw,i);
        float n=half_float(q4w_half(meta+16+2*i))*(float)q4w_dot(raw,i+8);
        out[i]+=alpha*(p-n);
    }
}

static __attribute__((noinline)) void q4w_reduce(
    const struct tb_pk_input *input, unsigned slab, const uint8_t *restrict meta,
    const uint16_t *restrict raw, float *restrict out)
{
    float a=input->alpha[slab];
    const uint64_t mask=UINT64_C(0x8000800080008000);
    uint64_t ok=q4w_normals(meta)&q4w_normals(meta+8)&
                q4w_normals(meta+16)&q4w_normals(meta+24);
    if (__builtin_expect((ok&mask)!=mask,0)) {
        q4w_special(a,meta,raw,out);
        return;
    }
    raw=__builtin_assume_aligned(raw,16);
    for (unsigned j=0;j<8;j+=2) {
        float p0=q4w_normal(q4w_half(meta+2*j))*(float)q4w_dot(raw,j);
        float p1=q4w_normal(q4w_half(meta+2*j+2))*(float)q4w_dot(raw,j+1);
        float n0=q4w_normal(q4w_half(meta+2*j+16))*(float)q4w_dot(raw,j+8);
        float n1=q4w_normal(q4w_half(meta+2*j+18))*(float)q4w_dot(raw,j+9);
        out[j]+=a*(p0-n0);
        out[j+1]+=a*(p1-n1);
    }
}
