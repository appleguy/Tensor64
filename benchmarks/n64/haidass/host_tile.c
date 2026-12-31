/* PC stand-in for the Q4 tile microcode's raw sums (the fold itself is in
 * q4_fold.c). Appended after q4_fold.c, built with TB_PK_HOST_TEST. */
void tb_pk_test_tile(const struct tb_pk_input *input, unsigned slab,
                     const uint8_t *packet, uint16_t *raw)
{
    const int16_t *act = input->act.q4[slab];
    int32_t a[256];
    for (unsigned j = 0; j < 256; j += 2) {
        const unsigned lane = 16 * (j / 16) + (j / 2) % 8;
        a[j + 1] = act[lane];
        a[j] = (act[lane + 8] + act[lane]) / 16;
    }
    for (unsigned k = 0; k < 8; ++k) {
        int64_t p = 0, n = 0;
        for (unsigned g = 0; g < 8; ++g) {
            int32_t dot = 0, sum = 0;
            for (unsigned j = 32 * g; j < 32 * g + 32; j += 2) {
                const unsigned byte = packet[4 * j + k];
                dot += (int32_t)(byte & 15) * a[j] + (int32_t)(byte >> 4) * a[j + 1];
                sum += a[j] + a[j + 1];
            }
            p += (int64_t)dot * packet[1024 + 8 * g + k];
            n += (int64_t)sum * packet[1088 + 8 * g + k];
        }
        if (p > INT32_MAX || p < INT32_MIN || n > INT32_MAX || n < INT32_MIN)
            __builtin_trap();
        raw[k] = (uint16_t)((uint32_t)p >> 16);
        raw[8 + k] = (uint16_t)p;
        raw[16 + k] = (uint16_t)((uint32_t)n >> 16);
        raw[24 + k] = (uint16_t)n;
    }
}
