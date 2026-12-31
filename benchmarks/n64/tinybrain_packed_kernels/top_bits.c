/* First pass of the output layer: the top two bits of every weight, 16 rows at a time.
 * top_bits.S writes 16-bit scores that rank the rows; the best ones are scored again
 * with all six bits (../tinybrain_staged_native/top_bits_head.inc). Appended to
 * packed_kernels.c by top_bits_head.py, which also supplies top_words. */
enum { CODE_TOP = 11, TOP_INPUT = 0x6e0, TOP_FACTOR = 0x6d0 / 2, TOP_COMMAND = 0xfc0,
       TOP_GROUP_LIMIT = 1337 };
static _Alignas(16) int16_t top_input[TOP_INPUT / 2];
unsigned tb_pk_top_halved;

/* Codes and biases of one token. The sum of a group's code magnitudes must stay under
 * the limit; a slab that breaks it runs at half scale. */
bool tb_pk_top_begin(struct tb_pk_sp *sp, const struct tb_pk_input *input)
{
    static const int16_t constants[8] = {0x3003, (int16_t)0xc00c, 2048, 1, (int16_t)0x8000, 32, 0, 0};
    if (!sp || sp->failed || !input || input->format != TB_PK_Q6_HALF || input->cols != 768)
        return false;
    int16_t *coefficient = top_input, *bias = top_input + 768;
    float peak = 0.0f;
    unsigned halved = 0;
    for (unsigned slab = 0; slab < 3; ++slab) {
        const float alpha = input->alpha[slab], size = alpha < 0.0f ? -alpha : alpha;
        if (size > peak) peak = size;
        for (unsigned again = 0; again < 2; ++again) {
            const int8_t *q = input->act.q6[slab].code;
            int16_t *c = coefficient, *b = bias;
            unsigned worst = 0;
            for (unsigned g = 0; g < 16; ++g) {
                int even = 0, odd = 0;
                unsigned size16 = 0;
                for (unsigned j = 0; j < 8; ++j, q += 2, c += 2) {
                    const int x = q[0] / (int)(again + 1), y = q[1] / (int)(again + 1);
                    c[0] = (int16_t)(16 * x);
                    c[1] = (int16_t)(4 * y);
                    even += x;
                    odd += y;
                    size16 += (unsigned)(x < 0 ? -x : x) + (unsigned)(y < 0 ? -y : y);
                }
                const int s = -49 * (even + odd);
                *b++ = (int16_t)(s >> 1);
                *b++ = (int16_t)(-2 * ((s + 64 * odd + 16) >> 5));
                if (size16 > worst) worst = size16;
            }
            if (worst <= TOP_GROUP_LIMIT) break;
            halved |= 1u << slab;
        }
        coefficient += 256;
        bias += 32;
    }
    const float unit = peak > 0.0f ? 32767.0f / peak : 0.0f;
    for (unsigned slab = 0; slab < 3; ++slab) {
        float f = input->alpha[slab] * unit;
        if (halved && !(halved >> slab & 1)) f *= 0.5f;
        top_input[TOP_FACTOR + slab] = (int16_t)(f < 0.0f ? f - 0.5f : f + 0.5f);
    }
    tb_pk_top_halved += halved != 0;
    for (unsigned i = 0; i < 8; ++i) top_input[0x6c0 / 2 + i] = constants[i];
    data_cache_hit_writeback(top_input, sizeof top_input);
    if (!transfer(0x1000, top_words, sizeof top_words, false)) goto fault;
    sp->loaded = CODE_TOP;
    if (!transfer(0, top_input, sizeof top_input, false)) goto fault;
    return true;
fault:
    sp->failed = true;
    return false;
}

/* 16 blocks of 16 rows; `out` gets 256 scores, then for each block a bit for every
 * score of at least `threshold`. */
bool tb_pk_top_start(struct tb_pk_sp *sp, const void *packet, int16_t *out, int threshold)
{
    if (sp->failed || sp->loaded != CODE_TOP || ((uintptr_t)packet & 7) || ((uintptr_t)out & 15) ||
        !wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED)) {
        sp->failed = true;
        return false;
    }
    SP_DMEM[TOP_FACTOR / 2 + 1] = (uint32_t)(uint16_t)top_input[TOP_FACTOR + 2] << 16 | (uint16_t)threshold;
    SP_DMEM[TOP_COMMAND / 4] = PhysicalAddr(packet);
    SP_DMEM[TOP_COMMAND / 4 + 1] = PhysicalAddr(out);
    SP_DMEM[TOP_COMMAND / 4 + 2] = 16;
    start_tile(0);
    return true;
}

bool tb_pk_top_wait(struct tb_pk_sp *sp, int16_t *out)
{
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(done | DMA_MASK, done)) {
        sp->failed = true;
        return false;
    }
    data_cache_hit_invalidate(out, 544);
    return true;
}
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
