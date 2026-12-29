/* Host-only stress against the untouched control plus an independent
 * half oracle. One pass through every finite trailer, then three-slab
 * running sums using arbitrary valid HI/MD returns. */
static unsigned verify_value_fold(void)
{
    unsigned bad = 0, tested = 0;
    for (unsigned h = 0; h < 65536; ++h) {
        const uint8_t trailer[2] = { (uint8_t)h, h >> 8 };
        bad += bits(tb_pk_value_half(trailer)) != bits(scale_of(trailer));
        if ((h & 0x7c00) == 0x7c00) continue;
        bad += bits(tb_pk_value_half(trailer)) != bits(half_reference(h));
        ++tested;
    }
    uint32_t state = 42;
    for (unsigned row = 0; row < 512; ++row) {
        float a[8] = {0}, b[8] = {0};
        for (unsigned slab = 0; slab < 3; ++slab) {
            float scale[8];
            uint16_t words[128];
            uint8_t meta[128];
            for (unsigned i = 0; i < 64; ++i) {
                state = state * 1664525u + 1013904223u;
                const int32_t dot = (int32_t)(state % 16769025u) - 8384512;
                const unsigned w = i / 8 * 16 + i % 8;
                words[w] = (uint32_t)dot >> 8;
                words[w + 8] = (uint32_t)dot << 8;
                const uint16_t h = ((state >> 10) % 0x7c00) | (state & 0x8000);
                meta[2*i] = h;
                meta[2*i+1] = h >> 8;
                if (i < 8) scale[i] = (float)(state & 4095) / 2047.f;
            }
            fold_q8(scale, meta, words, a);
            tb_pk_value_fold(scale, meta, words, b);
            for (unsigned i = 0; i < 8; ++i)
                bad += bits(a[i]) != bits(b[i]);
        }
    }
    printf("TBVF,HOST,patterns=65536,finite=%u,folds=1536,partial_words=12288,bad=%u\n", tested, bad);
    return bad + (tested != 63488);
}
