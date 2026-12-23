#ifndef T64_MARKDOWN_RENDERER_H
#define T64_MARKDOWN_RENDERER_H

#include <stddef.h>
#include <stdint.h>

/* Portable, CPU-only RGB888 draw target. The caller owns the pixel memory. */
typedef struct {
    uint8_t *rgb;
    int width, height, stride; /* stride in bytes, >= width * 3 */
    size_t glyphs, lines, clipped_runs;
} t64_canvas;

typedef enum {
    T64_FONT_BODY, T64_FONT_UI, T64_FONT_TITLE, T64_FONT_HEADING,
    T64_FONT_MONO, T64_FONT_BOLD, T64_FONT_ITALIC, T64_FONT_COUNT
} t64_font;

enum {
    T64_STYLE_STRONG = 1, T64_STYLE_EM = 2, T64_STYLE_CODE = 4,
    T64_STYLE_LINK = 8, T64_STYLE_STRIKE = 16, T64_TEXT_LITERAL = 32
};

typedef struct {
    uint16_t cp;
    uint8_t style;
} t64_unit;

typedef struct {
    int bottom;              /* last used document y */
    int overflows;           /* number of blocks extending below image */
    size_t lines, glyphs, clipped_runs;
} t64_report;

/* Inline tokenizer returns the number of units REQUIRED, even if output is short. */
size_t t64_inline_parse(const char *src, size_t len, t64_unit *out, size_t cap,
                        unsigned flags);
int t64_font_height(t64_font font);
int t64_font_advance(t64_font font, uint16_t cp);

void t64_fill_rect(t64_canvas *canvas, int x, int y, int w, int h, uint32_t color);
void t64_draw_rule(t64_canvas *canvas, int x, int y, int width, uint32_t color);

/* Returns next y. NULL canvas computes layout without writing pixels. */
int t64_draw_wrapped(t64_canvas *canvas, const char *src, size_t len,
                     int x, int y, int max_width, t64_font font,
                     uint32_t color, int line_extra, unsigned flags);

/* Layout hook used by Markdown paging. Return a canvas y or -1 to skip
   painting that line. The returned next y is always in document coordinates. */
typedef int (*t64_line_map)(void *context, int y, int advance);
int t64_layout_wrapped(t64_canvas *canvas, const char *src, size_t len,
                       int x, int y, int max_width, t64_font font,
                       uint32_t color, int line_extra, unsigned flags,
                       t64_line_map map, void *context);
int t64_render_markdown(t64_canvas *canvas, const char *markdown, size_t length,
                        t64_report *report);

/* Page indices are zero-based. Measure without allocating a canvas.
   A document that fits with its regular margins keeps the unpaged layout.
   On an out-of-range request, return -1 and provide the measured page count
   when pages is non-NULL. */
int t64_measure_markdown(const char *markdown, size_t length, int width,
                         int height, size_t *pages);
int t64_render_markdown_page(t64_canvas *canvas, const char *markdown,
                             size_t length, size_t page, t64_report *report,
                             size_t *pages);

#endif
