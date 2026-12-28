static uint8_t carrier[CARRIER_END-CARRIER_AT];

static int write_carrier(void)
{
    for (unsigned r = 0; r < RANKS; ++r)
        for (unsigned is_gate = 0; is_gate < 2; ++is_gate) {
            const bool gate = is_gate != 0;
            const tile4 *packet = source_packet(gate, r);
            uint8_t *dest = carrier + (cart_addr(gate, r) - CARRIER_AT);
            for (unsigned i = 0; i < band_bytes(gate)/sizeof(tile4); ++i, dest += sizeof(tile4)) {
                memcpy(dest, packet[i].bytes, Q4_DMA);
                for (unsigned j = Q4_DMA/2; j < sizeof(tile4)/2; ++j) {
                    dest[2*j] = packet[i].halves[j] >> 8;
                    dest[2*j+1] = packet[i].halves[j];
                }
            }
        }
    return fwrite(carrier, 1, sizeof carrier, stdout) != sizeof carrier;
}

/* Compute the independent grouped dot directly from the packed nibbles. */
static int host_band(const tile4 *weight, const act4 *act, const float *scales,
                     unsigned n, const Dot *raw, const float *expected)
{
    float result[BAND_ROWS] = {0};
    for (unsigned i = 0; i < n; ++i) {
        const unsigned s = i / 8;
        const uint8_t *bytes = weight[i].bytes;
        slot out = {0};
        for (unsigned l = 0; l < LANES; ++l) {
            int32_t pos = 0, neg = 0;
            for (unsigned j = 0; j < K/2; ++j) {
                const unsigned k = (j/8)*16 + j%8;
                const int y = act[s].pair[k], x = (act[s].pair[k+8] + y) / 16;
                const unsigned q = bytes[8*j+l];
                const int w = bytes[1024+8*(j/16)+l];
                pos += w * ((int)(q&15)*x + (int)(q>>4)*y);
                neg += (int)bytes[1088+8*(j/16)+l] * (x+y);
            }
            if (pos != raw[i].raw[0][l] || neg != raw[i].raw[1][l])
                return 1;
            out.words[l] = (uint32_t)pos >> 16;
            out.words[l+8] = (uint16_t)pos;
            out.words[l+16] = (uint32_t)neg >> 16;
            out.words[l+24] = (uint16_t)neg;
        }
        reduce4(result+(i%8)*8, &out, weight[i].halves+Q4_DMA/2, scales[s]);
    }
    return memcmp(result, expected, sizeof result) != 0;
}

int main(int argc, char **argv)
{
    if (!geometry())
        return 1;
    prepare_fixture();
    if (argc == 2 && !strcmp(argv[1], "carrier"))
        return write_carrier();
    if (choose('d') != 180 || choose('c') != IDENTITY || choose('x') != IDENTITY)
        return 1;
    for (unsigned r = 0; r < RANKS; ++r) {
        if (host_band(fixture.gate_weights[r], fixture.activation[RANKS], fixture.scale[RANKS],
                      GATE_TILES, fixture.gate_raw[r], fixture.gates[r]))
            return 1;
        for (unsigned b = 0; b < BANDS; ++b)
            if (host_band(fixture.down_weights[r][b], fixture.activation[r], fixture.scale[r],
                          DOWN_TILES, fixture.down_raw[r][b], fixture.planes[r]+b*BAND_ROWS))
                return 1;
    }
    float out[WIDTH];
    for (unsigned i = 0; i < WIDTH; ++i)
        out[i] = residual_word(i);
    combine(out, fixture.planes);
    for (unsigned i = 0; i < WIDTH; ++i) {
        const float p0 = prob[0] * fixture.planes[0][i];
        const float p1 = prob[1] * fixture.planes[1][i];
        const float p2 = prob[2] * fixture.planes[2][i];
        const float p3 = prob[3] * fixture.planes[3][i];
        const float expect = residual_word(i) + ((((0.0f + p0) + p1) + p2) + p3);
        if (bits(out[i]) != bits(expect))
            return 1;
    }
    puts("V6RT,HOST,gates=4,down=48,raw=13824,planes=3072,mix=768,ok=1");
    return 0;
}
