/* T-70 row-packed input boundary. Codes and Q15 scales are stored separately
 * within each row; this is deliberately not an e_mat tile. No I/O is done here. */
#ifndef T64_G3_INPUT_ROW_H
#define T64_G3_INPUT_ROW_H
#include <stddef.h>
#include <stdint.h>

#ifndef E_D_CFG
#define E_D_CFG 512 /* residual width; row = D/2 code bytes + D/64 BE16 scales */
#endif
enum { G3_INPUT_DIM = E_D_CFG, G3_INPUT_ROW_BYTES = E_D_CFG / 2 + E_D_CFG / 32 };

/* A 16-aligned ROM base and 272-byte rows keep every split destination
 * 16-aligned. The PI source must not cross a 64 KiB cartridge boundary. */
static inline unsigned g3_input_chunk(uint32_t source, unsigned done) {
    if (done >= G3_INPUT_ROW_BYTES) return 0;
    unsigned n = 65536u - ((source + done) & 65535u);
    unsigned left = G3_INPUT_ROW_BYTES - done;
    return n < left ? n : left;
}

/* SD layout (G3_INPUT_SD): the rows file is a raw extent at LBA G3_SD_ROWS_LBA, row r at byte r*272.
 * Returns the first sector, byte offset within it and sector count (1 or 2) covering row r. */
#ifndef G3_SD_ROWS_LBA
#define G3_SD_ROWS_LBA 1048576u
#endif
static inline unsigned g3_input_sd_span(uint32_t row, uint32_t base_lba, uint32_t *lba, unsigned *in) {
    uint32_t off = row * G3_INPUT_ROW_BYTES;
    *lba = base_lba + off / 512u; *in = off % 512u;
    return *in + G3_INPUT_ROW_BYTES > 512u ? 2u : 1u;
}

static inline int g3_input_code(const uint8_t *row, unsigned col) {
    unsigned byte = row[col / 2];
    return (int)((byte >> (4 * (col & 1))) & 15u) - 8;
}
static inline unsigned g3_input_scale(const uint8_t *row, unsigned group) {
    const uint8_t *p = row + G3_INPUT_DIM / 2 + group * 2;
    return ((unsigned)p[0] << 8) | p[1];
}
static inline void g3_input_decode(const uint8_t *row, float *out) {
    for (unsigned c = 0; c < G3_INPUT_DIM; ++c)
        out[c] = (float)g3_input_code(row, c) * ((float)g3_input_scale(row, c / 64) / 32768.0f);
}
#endif
