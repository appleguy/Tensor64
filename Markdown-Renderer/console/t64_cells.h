/* CPU-only text for a 640 x 240 RGBA5551 surface. Caller owns all storage.
 * One I4 byte selects a pair of pixels. No reads from the framebuffer, RSP or SD. */
#ifndef T64_CELLS_H
#define T64_CELLS_H

#include <math.h>
#include <stdint.h>
#include <string.h>

enum { T64_CELL_BYTES = 80, T64_PAGE_BYTES = 96 * T64_CELL_BYTES };
enum { T64_LARGE_COLS = 17, T64_LARGE_ROWS = 9 };
typedef struct { uint32_t pair[5][256]; } t64_ink;
typedef struct {
    uint32_t *fb;              /* 4-byte aligned framebuffer */
    unsigned pitch;            /* stride in 32-bit words, at least 320 */
    const uint8_t *page;       /* 96 consecutive 16 x 10 I4 cells, ASCII 32 first */
    const t64_ink *ink;
} t64_cells;

/* Colors are 0xRRGGBBAA in the same order as demo.c. The output is opaque. */
static inline uint16_t t64_shade(uint32_t bg, uint32_t fg, unsigned a)
{
    unsigned v = 0;
    for (int s = 24; s >= 8; s -= 8) {
        /* Approximate linear light with gamma 2 on the dark display. Setup only. */
        unsigned lo = (bg >> s) & 255, hi = (fg >> s) & 255;
        unsigned c = (unsigned)(sqrtf((lo*lo*(15-a) + hi*hi*a) / 15.f) + .5f);
        v = (v << 5) | (c >> 3);
    }
    return (uint16_t)((v << 1) | 1);
}

static inline void t64_palette(t64_ink *ink, uint32_t bg, const uint32_t fg[5])
{
    for (int c = 0; c < 5; ++c) {
        uint16_t ramp[16];
        for (int i = 0; i < 16; ++i) ramp[i] = t64_shade(bg, fg[c], i);
        for (int i = 0; i < 256; ++i) {
            uint16_t pix[2] = { ramp[i >> 4], ramp[i & 15] };
            memcpy(&ink->pair[c][i], pix, sizeof pix); /* same pixel order on host and N64 */
        }
    }
}

/* Opaque cells include their own leading, so changing a glyph erases its old ink. */
static inline void t64_cell(const t64_cells *d, unsigned row, unsigned col, unsigned ch, unsigned color)
{
    if (row >= 22 || col >= 35) return;
    if (ch < 32 || ch > 126) ch = '?';
    const uint8_t *src = d->page + (ch - 32) * T64_CELL_BYTES;
    const uint32_t *lut = d->ink->pair[color < 5 ? color : 0];
    uint32_t *out = d->fb + (12 + 10 * row) * d->pitch + 20 + 8 * col;
    for (int y = 0; y < 10; ++y) {
        for (int x = 0; x < 8; ++x) out[x] = lut[src[x]];
        src += 8;
        out += d->pitch;
    }
}

/* The reply reader doubles the selected face in both axes. Its first content
 * row is at y=32, below the two standard-size header rows. */
static inline void t64_cell_large(const t64_cells *d, unsigned row, unsigned col, unsigned ch, unsigned color)
{
    if (row >= T64_LARGE_ROWS || col >= T64_LARGE_COLS) return;
    if (ch < 32 || ch > 126) ch = '?';
    const uint8_t *src = d->page + (ch - 32) * T64_CELL_BYTES;
    const uint32_t *lut = d->ink->pair[color < 5 ? color : 0];
    uint32_t *out = d->fb + (32 + 20 * row) * d->pitch + 20 + 16 * col;
    for (int y = 0; y < 10; ++y) {
        for (int x = 0; x < 8; ++x) {
            uint16_t pixels[2];
            memcpy(pixels, &lut[src[x]], sizeof pixels);
            out[2 * x] = out[d->pitch + 2 * x] = pixels[0] * 0x00010001u;
            out[2 * x + 1] = out[d->pitch + 2 * x + 1] = pixels[1] * 0x00010001u;
        }
        src += 8;
        out += 2 * d->pitch;
    }
}

/* Occupies row 1 only. Each marker shows the relative row address within its own
 * bank. Active is 0, 1, 4 or 8. Gate is the first read's actual sigmoid. */
static inline void t64_meter(const t64_cells *d, const uint32_t rows[8],
                             const uint8_t bits[8], unsigned active, float gate)
{
    for (int c = 0; c < 4; ++c) {
        t64_cell(d, 1, c, "ROWS"[c], 1);
        t64_cell(d, 1, 25 + c, "GATE"[c], 1);
    }
    const uint32_t bg = d->ink->pair[0][0], line = d->ink->pair[1][0x22];
    uint32_t *out = d->fb + 22 * d->pitch + 20;
    for (int b = 0; b < 8; ++b) {
        /* Sixteen bins from the high bits, two adjacent pixel pairs per marker. */
        const int ok = (unsigned)b < active && bits[b] >= 4 && bits[b] <= 32;
        const int pos = ok ? (int)((rows[b] >> (bits[b] - 4)) & 15) : -1;
        const uint32_t color = d->ink->pair[b == 0 ? 2 : b < 4 ? 3 : 0][255];
        for (int y = 0; y < 10; ++y) {
            uint32_t *bank = out + y * d->pitch + 36 + 20 * b;
            for (int x = 0; x < 20; ++x)
                bank[x] = y >= 4 && y <= 6 && x < 17 ? line : bg;
            if (ok && y >= 2 && y <= 8) bank[pos] = bank[pos + 1] = color;
        }
    }
    const int count = !(gate > 0) ? 0 : gate >= 1 ? 44 : (int)(gate * 44 + .5f);
    for (int y = 0; y < 10; ++y) {
        uint32_t *line_start = out + y * d->pitch;
        for (int x = 0; x < 4; ++x)
            line_start[32+x] = line_start[196+x] = line_start[232+x] = bg;
        uint32_t *bar = line_start + 236;
        for (int x = 0; x < 44; ++x)
            bar[x] = y < 3 || y > 7 ? bg : x < count ? d->ink->pair[3][255] : line;
    }
}

#endif
