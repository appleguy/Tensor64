/* Role 7 only. Reuse the scheduled signed strip (page 3, PC 0), never
 * the tied head's result/selector state. The caller owns all leases until
 * success or a successful fault drain. No input permutation on the CPU. */
_Static_assert(JPD_STRIP_ACTIVATION_ADDR == 0 && JPD_STRIP_ACTIVATION_BYTES == 288 &&
               JPD_STRIP_WEIGHT_ADDR == 0x240 && JPD_STRIP_ALTERNATE_WEIGHT_ADDR == 0x8c0 &&
               JPD_STRIP_CONFIG_ADDR == 0xfc0 && JPD_STRIP_PC == 0 &&
               JPD_STRIP_TILE_STRIDE == 1680 && JPD_STRIP_WEIGHT_BYTES == 1664 &&
               JPD_STRIP_RAW_BYTES == 32 && JPD_STRIP_RETURN_STRIDE == 96, "Q6D ABI");

static inline float q6d_scale(uint16_t h)
{
    unsigned mag = h & 0x7fffu;
    uint32_t bits;
    if (mag >= 0x7c00) return half_float(h);
    if (mag >= 0x400) {
        bits = (mag << 13) + UINT32_C(0x38000000);
    } else {
        /* No FP32 subnormal here. The ten-bit magnitude times 2^-24
         * is exact, including zero. Restore the original sign below. */
        float tiny = (float)(int)mag * 0x1p-24f;
        memcpy(&bits, &tiny, 4);
    }
    bits |= (uint32_t)(h & 0x8000u) << 16;
    float value;
    memcpy(&value, &bits, 4);
    return value;
}

static void q6d_fold(const struct tb_pk_input *input, unsigned slab,
                     unsigned first, unsigned end, const uint8_t *packet, float *out)
{
    const float alpha = input->alpha[slab];
    for (unsigned i = first; i < end; ++i) {
        const uint8_t *tile = packet + (8 * slab + i) * JPD_STRIP_TILE_STRIDE;
#ifdef TB_PK_HOST_TEST
        uint16_t words[16];
        tb_pk_test_tile(input, slab, tile, words);
#else
        uint16_t *words = strip_raw[slab][i].words;
        data_cache_hit_invalidate(words, STRIP_RAW_BYTES);
#endif
#ifdef TB_PK_AUDIT
        tb_pk_audit_tile(words, false);
#endif
        const uint8_t *meta = tile + JPD_STRIP_WEIGHT_BYTES;
        for (unsigned lane = 0; lane < 8; ++lane) {
            uint16_t h;
#ifdef TB_PK_HOST_TEST
            h = read_be(meta + lane * 2);
#else
            memcpy(&h, __builtin_assume_aligned(meta + lane * 2, 2), 2);
#endif
            float coefficient = alpha * q6d_scale(h);
            out[8*i + lane] += (float)raw_word(words, lane) * coefficient;
        }
    }
}

#ifdef JCOST_FOLD
#define Q6D_FOLD(expr) JCOST_FOLD(expr)
#else
#define Q6D_FOLD(expr) do { expr; } while (0)
#endif

bool tb_pk_project_q6_down(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                           const void *packet, size_t bytes, unsigned rows, float *out)
{
    if (!sp || sp->failed || !input || !packet || !out ||
        (((uintptr_t)input | (uintptr_t)packet) & 15u) || ((uintptr_t)out & 3u) ||
        rows != 64 || input->format != TB_PK_Q6_HALF || input->cols != 512 ||
        bytes != 16 * JPD_STRIP_TILE_STRIDE) return false;
#ifndef TB_PK_HOST_TEST
    if (!upload_code(sp, CODE_STRIP)) goto fault;
    for (unsigned s = 0; s < 2; ++s)
        data_cache_hit_writeback_invalidate(strip_raw[s], 8 * STRIP_RAW_STRIDE);
#endif
    memset(out, 0, 64 * sizeof *out);
    for (unsigned s = 0; s < 2; ++s) {
#ifndef TB_PK_HOST_TEST
        const uint8_t *src = (const uint8_t *)packet + s * 8 * JPD_STRIP_TILE_STRIDE;
        const void *act = &input->act.q6[s];
        data_cache_hit_writeback(act, JPD_STRIP_ACTIVATION_BYTES);
        if (!transfer(JPD_STRIP_ACTIVATION_ADDR, act, JPD_STRIP_ACTIVATION_BYTES, false) ||
            !transfer(JPD_STRIP_WEIGHT_ADDR, src, JPD_STRIP_WEIGHT_BYTES, false)) goto fault;
        SP_DMEM[CONFIG / 4] = PhysicalAddr(src);
        SP_DMEM[CONFIG / 4 + 1] = PhysicalAddr(strip_raw[s][0].words);
        SP_DMEM[CONFIG / 4 + 2] = 8;
        SP_DMEM[CONFIG / 4 + 3] = JPD_STRIP_ACTIVATION_ADDR;
#ifdef JCOST_FOLD
        unsigned issued = pk_count();
#endif
        *SP_PC = JPD_STRIP_PC;
        MEMORY_BARRIER();
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                     SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR |
                     SP_WSTATUS_CLEAR_SIG0 | SP_WSTATUS_CLEAR_SIG1;
#ifdef JCOST_FOLD
        jcost_launch(issued);
#endif
#endif
        if (s) {
            Q6D_FOLD(q6d_fold(input, 0, 0, 8, packet, out));
#ifndef TB_PK_HOST_TEST
            /* Eight tiles: remaining == 4 after tile 4 math and the joined
             * return of tile 3. No SIG0. SIG1 releases exactly [0,4). */
            if (!wait_sp(SP_STATUS_SIG1, SP_STATUS_SIG1)) goto fault;
            MEMORY_BARRIER();
#endif
            Q6D_FOLD(q6d_fold(input, 1, 0, 4, packet, out));
        }
#ifndef TB_PK_HOST_TEST
        unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
        if (!wait_sp(done | DMA_MASK, done)) goto fault;
        MEMORY_BARRIER();
#endif
    }
    Q6D_FOLD(q6d_fold(input, 1, 4, 8, packet, out));
    return true;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed = true;
    return false;
#endif
}
#undef Q6D_FOLD
