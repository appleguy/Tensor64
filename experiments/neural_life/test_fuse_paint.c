/* Host check: fused 4-pixel palette store writes byte-identical RGB5551
 * output to life_fine_paint_band's 480i unbudged fast path. */
#include <stdio.h>
#include <stdlib.h>
#define LIFE_FINE_WORLD 1
#define LIFE_FINE_WIDE 1
#define LIFE_VIDEO_480I 1
#define LIFE_PAINT_UNBADGED_FAST 1
#define LIFE_PAINT_FAST 1
#include "fine_world.h"

#define FW 512
#define FH 240
#define STRIDE 512
static uint16_t fb_a[FH * 2 * STRIDE];
static uint16_t fb_b[FH * 2 * STRIDE];
static uint8_t indices[FH * FW];
static uint16_t palette[256];

static void fused_store(uint16_t *fb, size_t stride, const uint8_t *src,
                        int first, int rows, const uint16_t *pal) {
    for (int y = first; y < first + rows; y++) {
        const uint8_t *row = src + (size_t)y * FW;
        uint16_t *even = fb + (size_t)(2 * y) * stride;
        uint16_t *odd = even + stride;
        uint32_t *e32 = (uint32_t *)(void *)even;
        uint32_t *o32 = (uint32_t *)(void *)odd;
        for (int x = 0; x < FW; x += 4) {
            uint32_t p0 = row[x], p1 = row[x + 1], p2 = row[x + 2], p3 = row[x + 3];
            uint16_t c0 = pal[p0], c1 = pal[p1], c2 = pal[p2], c3 = pal[p3];
            uint32_t a = ((uint32_t)c0 << 16) | (uint32_t)c1;
            uint32_t b = ((uint32_t)c2 << 16) | (uint32_t)c3;
            int k = x >> 1;
            e32[k] = LIFE_CPU_U16PAIR32(a);
            e32[k + 1] = LIFE_CPU_U16PAIR32(b);
            o32[k] = LIFE_CPU_U16PAIR32(a);
            o32[k + 1] = LIFE_CPU_U16PAIR32(b);
        }
    }
}

int main(void) {
    uint32_t s = 0x12345678u;
    for (int i = 0; i < 256; i++) {
        s = s * 1664525u + 1013904223u;
        palette[i] = (uint16_t)(s >> 16);
    }
    for (int trial = 0; trial < 20; trial++) {
        for (size_t i = 0; i < sizeof(indices); i++) {
            s = s * 1664525u + 1013904223u;
            indices[i] = (uint8_t)(s >> 24);
        }
        int first = (trial % 10) * 24;
        memset(fb_a, 0xA5, sizeof(fb_a));
        memset(fb_b, 0xA5, sizeof(fb_b));
        life_fine_paint_band(fb_a, STRIDE, indices, FW, palette, NULL, first, 24);
        fused_store(fb_b, STRIDE, indices, first, 24, palette);
        for (int y = 0; y < FH * 2; y++) {
            for (int x = 0; x < STRIDE; x++) {
                size_t k = (size_t)y * STRIDE + x;
                if (fb_a[k] != fb_b[k]) {
                    fprintf(stderr, "MISMATCH trial=%d y=%d x=%d old=%04x fused=%04x\n",
                            trial, y, x, fb_a[k], fb_b[k]);
                    return 1;
                }
            }
        }
    }
    puts("PASS fused store == life_fine_paint_band fast path (20 bands)");
    return 0;
}
