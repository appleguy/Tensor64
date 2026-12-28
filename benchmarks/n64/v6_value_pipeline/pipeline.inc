static unsigned sp_setup_count;

static const uint8_t *stripe(unsigned batch)
{
    return current.vox + (batch / BATCHES_PER_PAIR) * 2 * STRIDE
                       + (batch % BATCHES_PER_PAIR) * STRIPE_BYTES;
}

#ifdef N64
extern const uint8_t expand_start[], expand_end[];

#define SP_REG(addr) (*(volatile uint32_t *)(0xa4040000u + (addr)))
#define SP_PC_REG (*(volatile uint32_t *)0xa4080000u)
#define SP_STATUS_REG SP_REG(0x10)
#define SP_PARAMS ((volatile uint32_t *)0xa4000e20u)

static uint32_t sp_phys(const void *p)
{
    return (uintptr_t)p & 0x00ffffffu;
}

static bool sp_wait_mask(uint32_t mask, uint32_t value)
{
    const unsigned start = count();
    while ((SP_STATUS_REG & mask) != value)
        if (count() - start > TICKS_FROM_MS(25))
            return false;
    return true;
}

static void sp_abort(void)
{
    SP_STATUS_REG = 2; /* Set HALT, then drain any DMA already issued. */
    sp_wait_mask(0x0c, 0);
}

static void sp_wait(uint32_t mask, uint32_t value)
{
    if (!sp_wait_mask(mask, value))
        fail("sp_timeout");
    MEMORY_BARRIER();
}

static void sp_load(unsigned mem, const void *src, unsigned len)
{
    SP_REG(0) = mem;
    SP_REG(4) = sp_phys(src);
    MEMORY_BARRIER();
    SP_REG(8) = len - 1;
    sp_wait(0x0c, 0);
}

static unsigned sp_code_bytes(void)
{
    return (uintptr_t)expand_end - (uintptr_t)expand_start;
}

static void sp_prepare(void)
{
    const unsigned start = SNAPSHOT(sp_prep_start);
    sp_wait(0x0d, 1);
    SP_STATUS_REG = 0x008a; /* HALT, clear interrupt, clear interrupt-on-break. */
    sp_load(0x1000, expand_start, sp_code_bytes());
    sp_load(0, byte_float, sizeof byte_float);
    sp_setup_count = SNAPSHOT(sp_prep_end) - start;
}

static void launch_expand(const uint8_t *src, expanded_slot *dst)
{
    SP_PARAMS[0] = sp_phys(src);
    SP_PARAMS[1] = sp_phys(dst->vox);
    SP_PC_REG = 0;
    MEMORY_BARRIER();
    SP_STATUS_REG = 5; /* Clear HALT and BROKE. */
}

static void join_expand(expanded_slot *dst)
{
    sp_wait(0x0f, 3);
    data_cache_hit_invalidate(dst->vox, sizeof dst->vox);
}

static unsigned sp_idle(void)
{
    return (SP_STATUS_REG & 0x0d) == 1;
}
#else
static void sp_prepare(void) {}

static void launch_expand(const uint8_t *src, expanded_slot *dst)
{
    for (unsigned row = 0; row < 2; ++row)
        for (unsigned group = 0; group < STRIPE_GROUPS; ++group)
            for (unsigned j = 0; j < GROUP; ++j)
                dst->vox[row * STRIPE_CODES + group * GROUP + j] =
                    byte_float[src[row * STRIDE + group * BLOCK + 2 + j]];
}

static void join_expand(expanded_slot *dst) { (void)dst; }
#endif

static void reduce_stripe(const uint8_t *src, const float *expanded, const float *x,
                          float *out0, float *out1)
{
    float sum0 = *out0, sum1 = *out1;
    const float *other = expanded + STRIPE_CODES;
    for (unsigned i = 0; i < STRIPE_CODES; i += GROUP, src += BLOCK) {
        float a0=0, a1=0, a2=0, a3=0, b0=0, b1=0, b2=0, b3=0;
        for (unsigned j = i; j < i + GROUP; j += 4) {
            const float v0 = x[j+0], v1 = x[j+1], v2 = x[j+2], v3 = x[j+3];
            a0 += v0 * expanded[j+0];
            b0 += v0 * other[j+0];
            a1 += v1 * expanded[j+1];
            b1 += v1 * other[j+1];
            a2 += v2 * expanded[j+2];
            b2 += v2 * other[j+2];
            a3 += v3 * expanded[j+3];
            b3 += v3 * other[j+3];
        }
        sum0 += ((a0+a1)+(a2+a3))*scale_of(src);
        sum1 += ((b0+b1)+(b2+b3))*scale_of(src+STRIDE);
    }
    *out0 = sum0;
    *out1 = sum1;
}

static void __attribute__((noinline)) project_pipeline(void)
{
    sp_prepare();
    launch_expand(stripe(0), &stage[0]);
    float sum0 = 0, sum1 = 0;
    for (unsigned batch = 0; batch < BATCHES; ++batch) {
        expanded_slot *const ready = &stage[batch & 1];
        join_expand(ready);
        if (batch + 1 < BATCHES)
            launch_expand(stripe(batch + 1), &stage[(batch + 1) & 1]);
        const unsigned part = batch % BATCHES_PER_PAIR;
        reduce_stripe(stripe(batch), ready->vox, input.vox + part * STRIPE_CODES, &sum0, &sum1);
        if (part == BATCHES_PER_PAIR - 1) {
            const unsigned row = (batch / BATCHES_PER_PAIR) * 2;
            output.vox[row] = sum0;
            output.vox[row+1] = sum1;
            sum0 = sum1 = 0;
        }
    }
}

static unsigned check_words(unsigned batch, const expanded_slot *slot)
{
    const uint8_t *src = stripe(batch);
    unsigned bad = 0;
    for (unsigned row = 0; row < 2; ++row)
        for (unsigned group = 0; group < STRIPE_GROUPS; ++group)
            for (unsigned j = 0; j < GROUP; ++j) {
                const unsigned code = src[row * STRIDE + group * BLOCK + 2 + j];
                const float want = (float)((int)code - (code >= 128 ? 256 : 0));
                bad += bits_of(slot->vox[row * STRIPE_CODES + group * GROUP + j]) != bits_of(want);
            }
    return bad;
}

static unsigned check_stage(void)
{
    unsigned bad = 0;
    for (unsigned slot = 0; slot < 2; ++slot)
        bad += guard_errors(stage[slot].before, stage[slot].after);
    return bad;
}

static void reset_stage(void)
{
    sp_setup_count = 0;
    memset(stage, 0xa5, sizeof stage);
#ifdef N64
    data_cache_hit_writeback_invalidate(stage, sizeof stage);
#endif
}

static unsigned verify_expand(void)
{
    sp_prepare();
    unsigned bad = 0;
    for (unsigned i = 0; i < BATCHES; ++i) {
        expanded_slot *const dst = &stage[i & 1];
        launch_expand(stripe(i), dst);
        join_expand(dst);
        bad += check_words(i, dst);
    }
    return bad;
}
