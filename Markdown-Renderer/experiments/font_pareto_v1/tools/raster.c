/* HOST-only FreeType rasterization. No renderer or MCUFont source changes. */
#include <ft2build.h>
#include FT_FREETYPE_H
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

static void fail(const char *message) {
    fprintf(stderr, "raster: %s\n", message);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc != 4) fail("usage: raster FONT.ttf PIXEL_EM OUTPUT.raw");
    char *end;
    errno = 0;
    long size = strtol(argv[2], &end, 10);
    if (errno || *end || size < 4 || size > 64) fail("invalid pixel em");
    FT_Library library;
    FT_Face face;
    if (FT_Init_FreeType(&library)) fail("FT_Init_FreeType");
    if (FT_New_Face(library, argv[1], 0, &face)) fail("FT_New_Face");
    if (FT_Select_Charmap(face, FT_ENCODING_UNICODE)) fail("Unicode charmap");
    if (FT_Set_Pixel_Sizes(face, 0, (FT_UInt)size)) fail("FT_Set_Pixel_Sizes");
    unsigned cps[256], count = 0;
    for (unsigned cp = 32; cp <= 126; ++cp) cps[count++] = cp;
    for (unsigned cp = 0xA0; cp <= 0xBF; ++cp) cps[count++] = cp;
    for (unsigned cp = 0x2010; cp <= 0x2015; ++cp) cps[count++] = cp;
    for (unsigned cp = 0x2018; cp <= 0x201D; ++cp) cps[count++] = cp;
    const unsigned extras[] = {0x2022, 0x2026, 0x2190, 0x2191, 0x2192, 0x20AC, 0x2713};
    for (unsigned i = 0; i < sizeof extras / sizeof extras[0]; ++i) cps[count++] = extras[i];
    FILE *out = fopen(argv[3], "wb");
    if (!out) fail("open output");
    fprintf(out, "T64G1 %u %ld %ld\n", count,
            face->size->metrics.ascender / 64, face->size->metrics.descender / 64);
    for (unsigned i = 0; i < count; ++i) {
        unsigned index = FT_Get_Char_Index(face, cps[i]);
        if (!index) {
            fprintf(out, "%u 0 0 0 0 0 0\n\n", cps[i]);
            continue;
        }
        if (FT_Load_Glyph(face, index, FT_LOAD_DEFAULT | FT_LOAD_TARGET_NORMAL) ||
            FT_Render_Glyph(face->glyph, FT_RENDER_MODE_NORMAL)) fail("render glyph");
        FT_GlyphSlot g = face->glyph;
        FT_Bitmap *b = &g->bitmap;
        if (b->pixel_mode != FT_PIXEL_MODE_GRAY && b->width && b->rows) fail("non-gray bitmap");
        fprintf(out, "%u 1 %ld %d %d %u %u\n", cps[i],
                (g->advance.x + 32) / 64, g->bitmap_left, g->bitmap_top, b->width, b->rows);
        for (unsigned y = 0; y < b->rows; ++y) {
            const unsigned char *row = b->pitch >= 0 ? b->buffer + y * b->pitch
                : b->buffer + (b->rows - 1 - y) * (unsigned)(-b->pitch);
            if (fwrite(row, 1, b->width, out) != b->width) fail("write pixels");
        }
        fputc('\n', out);
    }
    if (fclose(out)) fail("close output");
    FT_Done_Face(face);
    FT_Done_FreeType(library);
    return 0;
}
