/* Output layer with its first pass in RDRAM: four RSP programs, one after the other.
 *   preview_rotate.S  256 sums of 768 input codes times 4-bit codes, in three parts
 *   preview_scan.S    16-bit scores of 256 rows from 2-bit codes, and which reach a limit
 *   preview_rows.S    exact integer sums of single rows of the shipped six-bit weights
 *   preview_short.S   the same rows by the top two bits of their weights, at half the time
 * Byte formats and exact models: ../tinybrain_staged_native/preview_head.py, which appends
 * this file and preview_words.inc to packed_kernels.c. */
enum { CODE_PV_ROTATE = 12, CODE_PV_SCAN, CODE_PV_ROWS, CODE_PV_SHORT, PV_COMMAND = 0xfc0, PV_LIMIT = 0x254 };
static _Alignas(16) union { int16_t half[832]; int8_t byte[1664]; } pv_input;

static bool pv_begin(struct tb_pk_sp *sp, unsigned code, const uint32_t *words, unsigned size, unsigned input)
{
    if (!sp || sp->failed) return false;
    data_cache_hit_writeback(&pv_input, sizeof pv_input);
    if (!transfer(0x1000, words, size, false) || !transfer(0, &pv_input, input, false)) {
        sp->failed = true;
        return false;
    }
    sp->loaded = code;
    return true;
}

/* `count` is in the program's own unit. The previous job must be joined. */
static void pv_start(const void *in, void *out, unsigned count)
{
    SP_DMEM[PV_COMMAND / 4] = PhysicalAddr(in);
    SP_DMEM[PV_COMMAND / 4 + 1] = PhysicalAddr(out);
    SP_DMEM[PV_COMMAND / 4 + 2] = count;
    start_tile(0);
}

/* Join the job and drop the lines of its output. */
bool tb_pv_wait(struct tb_pk_sp *sp, void *out, unsigned bytes)
{
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (sp->failed || !wait_sp(done | DMA_MASK, done)) {
        sp->failed = true;
        return false;
    }
    data_cache_hit_invalidate(out, bytes);
    return true;
}

/* out: for each 8 outputs and each 256 inputs, 8 high and 8 low halves of
 * 2048 x sum((code + 8) x input). */
bool tb_pv_rotate(struct tb_pk_sp *sp, const struct tb_pk_input *input, const void *codes, uint16_t *out)
{
    static const _Alignas(16) int16_t masks[8] = {0x0780, 0x7800};
    if (!input || input->format != TB_PK_Q6_HALF || input->cols != 768) return false;
    for (unsigned slab = 0, n = 0; slab < 3; ++slab)
        for (const int8_t *q = input->act.q6[slab].code, *end = q + 256; q != end; q += 2, n += 2) {
            pv_input.half[n] = (int16_t)(16 * q[0]);
            pv_input.half[n + 1] = q[1];
        }
    if (!pv_begin(sp, CODE_PV_ROTATE, pv_rotate_words, sizeof pv_rotate_words, 1536)) return false;
    data_cache_hit_writeback(masks, sizeof masks);
    if (!transfer(0xe80, masks, sizeof masks, false)) return false;
    pv_start(codes, out, 96);
    return tb_pv_wait(sp, out, 3072);
}

/* q: 256 codes of at most 80. Score = sum x al / 2^15 x row factor + bias x beta, see scan() in the model. */
bool tb_pv_scan_begin(struct tb_pk_sp *sp, const int8_t *q, int al, int beta)
{
    static const int16_t constants[8] = {0x3003, (int16_t)0xc00c, 2048, 1, (int16_t)0x8000, 32, 0, 0};
    int16_t *c = pv_input.half, *b = pv_input.half + 256;
    for (unsigned g = 0; g < 16; ++g) {
        int even = 0, odd = 0;
        for (unsigned j = 0; j < 8; ++j, q += 2, c += 2) {
            c[0] = (int16_t)(16 * q[0]);
            c[1] = (int16_t)(4 * q[1]);
            even += q[0];
            odd += q[1];
        }
        const int s = -49 * (even + odd);
        *b++ = (int16_t)(s >> 1);
        *b++ = (int16_t)(-2 * ((s + 64 * odd + 16) >> 5));
    }
    for (unsigned i = 0; i < 8; ++i) pv_input.half[0x240 / 2 + i] = constants[i];
    for (unsigned i = 0; i < 8; ++i) pv_input.half[0x250 / 2 + i] = 0;
    pv_input.half[0x250 / 2] = (int16_t)al;
    pv_input.half[0x250 / 2 + 1] = (int16_t)beta;
    return pv_begin(sp, CODE_PV_SCAN, pv_scan_words, sizeof pv_scan_words, 0x260);
}

/* 16 blocks of 16 rows; out gets 256 scores, then a halfword a block with a bit for every
 * score of at least `limit`: 544 bytes. */
bool tb_pv_scan(struct tb_pk_sp *sp, const void *blocks, int16_t *out, int limit)
{
    if (sp->failed || sp->loaded != CODE_PV_SCAN) return false;
    SP_DMEM[PV_LIMIT / 4] = (uint16_t)limit;
    pv_start(blocks, out, 16);
    return true;
}

bool tb_pv_rows_begin(struct tb_pk_sp *sp, const struct tb_pk_input *input)
{
    static const int16_t constants[16] = {0x0780, 0x7800, 0x0180, 0x0600, 0x1800, 0x6000, 256, 1,
                                          4096, 1024, 4096, 1024, 4096, 1024, 4096, 1024};
    int8_t *first = pv_input.byte;
    int16_t *second = pv_input.half + 0x180 / 2, *sum = pv_input.half + 0x480 / 2;
    for (unsigned slab = 0; slab < 3; ++slab) {
        const int8_t *q = input->act.q6[slab].code;
        for (unsigned g = 0; g < 16; ++g, q += 16) {
            int s = 0;
            for (unsigned k = 0; k < 8; ++k) {
                *first++ = q[k];
                *second++ = (int16_t)(16 * q[8 + k]);
                s += q[k] + q[8 + k];
            }
            *sum++ = (int16_t)(-16 * s);
        }
    }
    for (unsigned i = 0; i < 16; ++i) pv_input.half[0x4e0 / 2 + i] = constants[i];
    return pv_begin(sp, CODE_PV_ROWS, pv_rows_words, sizeof pv_rows_words, 0x500);
}

/* n <= 32 rows, 632 bytes apart. out: 24 bytes a row: the sums of its three parts, its
 * three factors (s16), 6 bytes unused. */
bool tb_pv_rows(struct tb_pk_sp *sp, const void *rows, void *out, unsigned n)
{
    if (sp->failed || sp->loaded != CODE_PV_ROWS || !n || n > 32) return false;
    pv_start(rows, out, n);
    return true;
}
/* Rows by the top two bits of their weights: 248 bytes, from byte 384 of a row. */
bool tb_pv_short_begin(struct tb_pk_sp *sp, const struct tb_pk_input *input)
{
    static const int16_t constants[8] = {4096, 0x7800, 0x0180, 0x0600, 0x1800, 0x6000, 512, 1};
    int16_t *out = pv_input.half, *sum = pv_input.half + 0x600 / 2;
    for (unsigned slab = 0; slab < 3; ++slab) {
        const int8_t *q = input->act.q6[slab].code;
        for (unsigned pair = 0; pair < 8; ++pair, q += 32, out += 32) {
            int first = 0, second = 0;
            for (unsigned k = 0; k < 8; ++k) {
                out[k] = (int16_t)(256 * q[k]);
                out[8 + k] = (int16_t)(64 * q[16 + k]);
                out[16 + k] = (int16_t)(16 * q[8 + k]);
                out[24 + k] = (int16_t)(4 * q[24 + k]);
                first += q[k] + q[8 + k];
                second += q[16 + k] + q[24 + k];
            }
            *sum++ = (int16_t)(-49 * first >> 2);
            *sum++ = (int16_t)(-49 * second >> 2);
        }
    }
    for (unsigned i = 0; i < 8; ++i) pv_input.half[0x660 / 2 + i] = constants[i];
    return pv_begin(sp, CODE_PV_SHORT, pv_short_words, sizeof pv_short_words, 0x670);
}

/* n <= 32 rows, 248 bytes apart; out as in tb_pv_rows. */
bool tb_pv_short(struct tb_pk_sp *sp, const void *rows, void *out, unsigned n)
{
    if (sp->failed || sp->loaded != CODE_PV_SHORT || !n || n > 32) return false;
    pv_start(rows, out, n);
    return true;
}
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
