/* Render an opaque 640 x 240 cell test to standard PPM, aspect-corrected to
 * 640 x 480 by doubling the scanlines. Addresses come from "Once upon a
 * time there was a little". Gate value is illustrative. No model is run. */
#include "t64_cells.h"
#include <stdio.h>

static uint32_t frame[240 * 320];
static t64_ink ink;
static uint8_t page[T64_PAGE_BYTES];

static void line(const t64_cells *d, int r, int color, const char *s)
{
    for (int c = 0; *s; ++c) t64_cell(d, r, c, (unsigned char)*s++, color);
}

int main(void)
{
    static const uint32_t colors[5] = {
        0xffffffff, 0x9fb4d8ff, 0xffd75eff, 0x7ce38bff, 0xff7a6eff
    };
    static const uint8_t bits[8] = {22,20,20,20,18,18,18,18};
    static const uint32_t rows[8] = {529960,333386,1019860,439474,70265,203831,237815,171659};
    if (fread(page, 1, sizeof page, stdin) != sizeof page || getchar() != EOF || ferror(stdin))
        return 1;
    t64_palette(&ink, 0x0a0e1eff, colors);
    t64_cells d = {frame, 320, page, &ink};
    for (int y = 0; y < 240; ++y)
        for (int x = 0; x < 320; ++x) frame[320 * y + x] = ink.pair[0][0];
    line(&d, 0, 1, "                           Preview");
    line(&d, 0, 2, "TENSOR64");
    t64_meter(&d, rows, bits, 8, .65f);
    line(&d, 3, 0, "Once upon a time there was a little");
    line(&d, 4, 3, "boy named Timmy who lived in a");
    line(&d, 5, 3, "cozy little house on his favorite");
    line(&d, 6, 3, "park. One day, Timmy found himself");
    line(&d, 7, 3, "standing next to the river where");
    line(&d, 8, 3, "he stood, feeling like he was going");
    line(&d, 9, 3, "to fall down somewhere.");
    line(&d, 10, 3, "He couldn't believe it!");
    line(&d, 13, 1, "ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    line(&d, 14, 0, "abcdefghijklmnopqrstuvwxyz");
    line(&d, 15, 2, "0123456789  1lI 0oO 5S 8B rn m");
    line(&d, 16, 4, "!\"#$%&'()*+,-./:;<=>?@[\\]^_" "\x60" "{|}~");
    line(&d, 20, 1, "Host type sample     640 x 240");
    line(&d, 21, 1, "Gate value shown for layout only");
    puts("P6\n640 480\n255");
    for (int y = 0; y < 480; ++y) {
        uint16_t pixels[640];
        memcpy(pixels, frame + (y / 2) * 320, sizeof pixels);
        for (int x = 0; x < 640; ++x)
            for (int s = 11; s >= 1; s -= 5) {
                unsigned v = (pixels[x] >> s) & 31;
                putchar((int)(v * 255 + 15) / 31);
            }
    }
    return ferror(stdout) || fflush(stdout) != 0;
}
