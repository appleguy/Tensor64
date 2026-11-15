/* Host test: SD input-row fetch (g3_rows.bin on microSD, 512 B sectors) is
 * byte-exact vs the in-cart path (PI chunks per g3_input_chunk), for all
 * 16384 rows, and decodes identically. Model of the proposed SD ABI: row r
 * lives at byte r*272 of the file; the guest reads the 1-2 covering sectors
 * and copies 272 B. Uses a synthetic 4,456,448 B rows file; no hardware. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "input_row.h"
enum { ROWS = 16384, SECT = 512 };
static uint8_t *img;                          /* "SD card": file at LBA 0 */
static void sd_read_sector(uint32_t lba, uint8_t *dst) { memcpy(dst, img + (size_t)lba * SECT, SECT); }
static void sd_fetch_row(uint32_t r, uint8_t *row) {
    uint32_t lba; unsigned in, n = g3_input_sd_span(r, 0, &lba, &in);   /* the guest's span helper (base LBA 0 = file start) */
    uint8_t s[2 * SECT];
    for (unsigned i = 0; i < n; i++) sd_read_sector(lba + i, s + i * SECT);
    memcpy(row, s + in, G3_INPUT_ROW_BYTES);
}
int main(void) {
    size_t bytes = (size_t)ROWS * G3_INPUT_ROW_BYTES;
    if (bytes != 4456448) return 2;
    img = calloc(bytes + SECT, 1);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < bytes; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; img[i] = (uint8_t)(x >> 24); }
    unsigned bad = 0, two_sector = 0, split64k = 0;
    for (uint32_t r = 0; r < ROWS; r++) {
        uint8_t a[G3_INPUT_ROW_BYTES], b[G3_INPUT_ROW_BYTES]; float fa[G3_INPUT_DIM], fb[G3_INPUT_DIM];
        sd_fetch_row(r, a);
        /* cart bases: 16-aligned, incl. one that forces 64 KiB splits */
        uint32_t bases[2] = {0x10001000u, 0x1000FFF0u};
        for (int k = 0; k < 2; k++) {
            uint32_t base = bases[k] & ~15u;
            /* img is the file; cart_fetch_row indexes by file offset, source address is base+offset */
            uint32_t src = base + r * G3_INPUT_ROW_BYTES; unsigned done = 0, n, chunks = 0;
            while ((n = g3_input_chunk(src, done))) { memcpy(b + done, img + (size_t)r * G3_INPUT_ROW_BYTES + done, n); done += n; chunks++; }
            if (done != G3_INPUT_ROW_BYTES || memcmp(a, b, G3_INPUT_ROW_BYTES)) bad++;
            if (k == 1 && chunks > 1) split64k++;
        }
        g3_input_decode(a, fa); g3_input_decode(b, fb);
        if (memcmp(fa, fb, sizeof fa)) bad++;
        if (memcmp(a, img + (size_t)r * G3_INPUT_ROW_BYTES, G3_INPUT_ROW_BYTES)) bad++;
        if ((r * G3_INPUT_ROW_BYTES) % SECT + G3_INPUT_ROW_BYTES > SECT) two_sector++;
    }
    /* guest ABI: rows at G3_SD_ROWS_LBA, last row's sectors stay inside the extent */
    uint32_t llba; unsigned lin, ln = g3_input_sd_span(ROWS - 1, G3_SD_ROWS_LBA, &llba, &lin);
    if (llba + ln > G3_SD_ROWS_LBA + (uint32_t)(bytes / SECT) + 1 || G3_SD_ROWS_LBA < 8192u + 838876u) bad++;
    printf("rows=%u bytes=%zu mismatches=%u two_sector_rows=%u split64k_rows=%u sectors_total=%zu\n",
           ROWS, bytes, bad, two_sector, split64k, bytes / SECT);
    return bad != 0;
}
