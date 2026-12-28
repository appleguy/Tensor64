/* Generated synthetic ROM backing and off-clock byte oracle. */
static inline void be16(uint8_t *out, unsigned v)
{
    out[0] = (uint8_t)(v >> 8);
    out[1] = (uint8_t)v;
}

static void packet(uint8_t *out, enum format f, unsigned band, bool refine)
{
    unsigned at = 0;
    for (unsigned g = 0; g < 16; ++g) {
        unsigned k = g * 32;
        if (f == NATIVE) {
            for (unsigned row = 0; row < ROWS; ++row)
                for (unsigned j = 0; j < 32; ++j)
                    out[at++] = (uint8_t)weight(band, row, k + j);
            continue;
        }
        for (unsigned row = 0; row < ROWS; row += 8) {
            if (f == WIDE) {
                for (unsigned j = 0; j < 32; ++j)
                    for (unsigned lane = 0; lane < 8; ++lane)
                        out[at++] = (uint8_t)(weight(band, row + lane, k + j) + 128);
                continue;
            }
            for (unsigned half = 0; half < 2; ++half) {
                for (unsigned lane = 0; lane < 8; ++lane) {
                    for (unsigned j = 0; j < 4; ++j) {
                        unsigned cols = k + half * 16 + j * 4;
                        unsigned a = (unsigned)(weight(band,row+lane,cols) + 128) >> 2;
                        unsigned b = (unsigned)(weight(band,row+lane,cols+1) + 128) >> 2;
                        unsigned c = (unsigned)(weight(band,row+lane,cols+2) + 128) >> 2;
                        unsigned d = (unsigned)(weight(band,row+lane,cols+3) + 128) >> 2;
                        be16(out + at + j * 16 + lane * 2, a | (b << 6) | ((c & 15) << 12));
                        out[at + 64 + (j / 2) * 16 + lane * 2 + 1 - (j % 2)] =
                            (uint8_t)(d | ((c >> 4) << 6));
                    }
                }
                at += 96;
            }
        }
    }
    for (unsigned row = 0; row < ROWS; ++row) {
        uint32_t bits = scale_bits(band, row, refine);
        be16(out + at, bits >> 16);
        be16(out + at + 2, bits & 0xffffu);
        at += 4;
    }
}
