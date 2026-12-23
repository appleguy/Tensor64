/* Exercise the console adapter without libdragon or model weights. */
#include "t64_cells.h"
#include <assert.h>
#include <stdio.h>
enum { STRIDE = 328 };
static uint32_t fb[240 * STRIDE];
static t64_ink ink;
static uint8_t page[T64_PAGE_BYTES];
static const uint32_t colors[] = {0xffffffff,0x9fb4d8ff,0xffd75eff,0x7ce38bff,0xff7a6eff};

static void only_rect(unsigned x0, unsigned y0, unsigned width, unsigned height)
{
    for (unsigned y = 0; y < 240; ++y)
        for (unsigned x = 0; x < STRIDE; ++x) {
            int in = x - x0 < width && y - y0 < height;
            assert(!!fb[y * STRIDE + x] == in);
        }
}

int main(void)
{
    const uint8_t bits[] = {22,20,20,20,18,18,18,18};
    const uint32_t rows[] = {0,0xfffff,0,0,0,0,0,0x3ffff};
    t64_cells d = {fb, STRIDE, page, &ink};
    assert(fread(page, 1, sizeof page, stdin) == sizeof page && getchar() == EOF);
    t64_palette(&ink, 0x0a0e1eff, colors);
    assert(sizeof ink == 5120 && sizeof page == 7680);
    assert(ink.pair[0][0] == 0x08470847 && ink.pair[0][255] == 0xffffffff);
    /* Half the area covered in white should look brighter than midpoint gray. */
    assert(((ink.pair[0][0x88] >> 11) & 31) > 20);
    uint16_t pix[2];
    memcpy(pix, &ink.pair[0][0xf0], 4);
    assert(pix[0] == 0xffff && pix[1] == 0x0847);
    t64_cell(&d, 22, 0, 'Q', 0);
    t64_cell(&d, 0, 35, 'Q', 1);
    t64_cell(&d, 21, 34, 0xff, 200);
    only_rect(20 + 34 * 8, 222, 8, 10);
    t64_cell(&d, 21, 34, ' ', 0);
    for (int y = 222; y < 232; ++y)
        for (int x = 292; x < 300; ++x) assert(fb[y*STRIDE+x] == ink.pair[0][0]);
    for (int i = 0; i < 95; ++i)
        for (int j = 0; j < i; ++j) assert(memcmp(page+i*80, page+j*80, 80));
    memset(fb, 0, sizeof fb);
    t64_meter(&d, rows, bits, 8, 1.f);
    only_rect(20,22,280,10);
    const uint32_t *r = fb + 27 * STRIDE + 20;
    assert(r[36] == ink.pair[2][255] && r[71] == ink.pair[3][255]);
    assert(r[192] == ink.pair[0][255] && r[279] == ink.pair[3][255]);
    t64_meter(&d, rows, bits, 1, .5f);
    assert(r[36] == ink.pair[2][255] && r[71] == ink.pair[1][0x22]);
    assert(r[257] == ink.pair[3][255] && r[258] == ink.pair[1][0x22]);
    t64_meter(&d, rows, bits, 0, 0.f);
    assert(r[36] == ink.pair[1][0x22] && r[236] == ink.pair[1][0x22]);
    puts("PASS");
}
