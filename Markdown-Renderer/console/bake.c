/* Build one on-card I4 page with FreeType. Host only. See README.md. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ft2build.h>
#include FT_FREETYPE_H

int main(int argc, char **argv)
{
    unsigned char page[96][80] = {{0}};
    FT_Library lib;
    FT_Face face;
    if (argc != 5) {
        fprintf(stderr, "Usage: %s face.ttf x_ppem y_ppem baseline > face.i4\n", argv[0]);
        return 1;
    }
    const int sx = atoi(argv[2]), sy = atoi(argv[3]), baseline = atoi(argv[4]);
    if (sx < 1 || sx > 64 || sy < 1 || sy > 32 || baseline < 1 || baseline > 10 ||
        FT_Init_FreeType(&lib) || FT_New_Face(lib, argv[1], 0, &face) ||
        FT_Set_Pixel_Sizes(face, (FT_UInt)sx, (FT_UInt)sy)) {
        fputs("Cannot load face or requested size\n", stderr);
        return 1;
    }
    for (int i = 1; i < 95; ++i) {
        const FT_ULong code = 32 + i;
        if (!FT_Get_Char_Index(face, code) ||
            FT_Load_Char(face, code, FT_LOAD_RENDER | FT_LOAD_TARGET_LIGHT)) return 1;
        FT_GlyphSlot g = face->glyph;
        const FT_Bitmap *b = &g->bitmap;
        if (b->pixel_mode != FT_PIXEL_MODE_GRAY || b->num_grays != 256) return 1;
        const int left = (16 - (int)(g->advance.x >> 6)) / 2 + g->bitmap_left;
        const int top = baseline - g->bitmap_top;
        for (int y = 0; y < (int)b->rows; ++y)
            for (int x = 0; x < (int)b->width; ++x) {
                const int alpha = (b->buffer[y * b->pitch + x] + 8) / 17;
                if (!alpha) continue;
                const int u = left + x, v = top + y;
                if (u < 0 || u >= 16 || v < 0 || v >= 10) {
                    fprintf(stderr, "Clipped '%c' at (%d,%d)\n", 32+i, u, v);
                    return 1;
                }
                page[i][v * 8 + u / 2] |= alpha << ((u & 1) ? 0 : 4);
            }
        for (int j = 0; j < i; ++j)
            if (!memcmp(page[i], page[j], sizeof page[i])) {
                fprintf(stderr, "Identical glyphs '%c' and '%c'\n", 32+i, 32+j);
                return 1;
            }
    }
    FT_Done_Face(face);
    FT_Done_FreeType(lib);
    /* Pad the 95 printable characters to an even 15 SD sectors. */
    memcpy(page[95], page['?' - 32], sizeof page[95]);
    return fwrite(page, 1, sizeof page, stdout) != sizeof page || fflush(stdout) != 0;
}
