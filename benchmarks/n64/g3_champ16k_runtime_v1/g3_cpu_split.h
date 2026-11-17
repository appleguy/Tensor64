/* Exact CPU suffix for the optional 32-row shared/expert split.  The RSP
 * handles the prefix, using the original matrix row stride. */
static bool g3_cpu_split_matrix(const e_mat *m) {
    for (unsigned l = 0; l < E_LAYERS; ++l) {
        if (m == &model.w[l][M_WG] || m == &model.w[l][M_WU] || m == &model.w[l][M_WD]) return true;
        for (unsigned i = 0; i < 3; ++i) if (m == &model.moe_w[l][i]) return true;
    }
    return false;
}
static bool g3_cpu_suffix(const e_mat *m, const e_quant *q, unsigned first, int32_t *out) {
    if (m->scale_exp > 1) return false;
    const unsigned groups = (m->cols + 63u) / 64u;
    /* PI owns these source lines before this callback; RSP only reads them. */
    for (unsigned g = 0; g < groups; ++g) {
        unsigned width = m->cols - g * 64u; if (width > 64u) width = 64u;
        size_t base = (size_t)g * (m->rows / 8u) * 256u + (size_t)(first / 8u) * width * 4u;
        uintptr_t c = (uintptr_t)(m->codes + base), ce = c + (size_t)(m->rows-first) * width / 2u;
        uintptr_t sc = (uintptr_t)(m->scales + (size_t)g * (m->rows / 4u) + first / 4u), se = sc + (m->rows-first) / 4u;
        uintptr_t cb = c & ~(uintptr_t)15, sb = sc & ~(uintptr_t)15;
        kernel_cache_inv((void *)cb, ((ce + 15u) & ~(uintptr_t)15) - cb);
        kernel_cache_inv((void *)sb, ((se + 15u) & ~(uintptr_t)15) - sb);
    }
    for (unsigned row = first; row < m->rows; ++row) {
        int64_t total = 0;
        for (unsigned g = 0; g < groups; ++g) {
            unsigned width = m->cols - g * 64u; if (width > 64u) width = 64u;
            int32_t dot = 0;
            const uint8_t *codes = m->codes + (size_t)g * (m->rows / 8u) * 256u
                + (size_t)(row / 8u) * width * 4u + (row % 8u) * 2u;
            const int16_t *act = q->act + g * 64u;
            for (unsigned j = 0; j < width; j += 4) {
                unsigned w = ((unsigned)codes[0] << 8) | codes[1]; codes += 16;
                dot += ((int)(w & 15u)-8) * (int32_t)act[j];
                dot += ((int)((w >> 4) & 15u)-8) * (int32_t)act[j+1];
                dot += ((int)((w >> 8) & 15u)-8) * (int32_t)act[j+2];
                dot += ((int)(w >> 12)-8) * (int32_t)act[j+3];
            }
            unsigned scale = e_scale_q15(m, row, g);
            if (scale > 32767u) return false;
            int64_t p = (int64_t)dot * scale;
            if (m->scale_exp) p *= 2;
            total += p >= 0 ? p / 512 : -((-p + 511) / 512);
        }
        if (total < INT32_MIN || total > INT32_MAX) return false;
        out[row] = (int32_t)total;
    }
    return true;
}
