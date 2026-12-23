# Tensor64 Markdown-Renderer

Read English Markdown one page at a time on a host. The portable C renderer measures the document, lays out the requested page and reuses one RGB buffer. The [separate console display](console/README.md) draws 640 × 240 text and the eight memory tracks in 16-bit color. Only the cell display has been integrated in an optional emulator build. The full Markdown layout still runs on the host.

See [PROJECT_RULES.md](PROJECT_RULES.md) for the original host design brief. The [measurements](MEASUREMENTS.md) separate the December paging results from the November prototype.

![Rendered Markdown at 1920×1080, using hinted serif, sans and mono fonts](samples/reference-1920x1080.png)

## Build, test, preview

Start at the repository root on macOS with a C compiler, make, Python 3, pkg-config and libpng.

```sh
cd Markdown-Renderer
make test
make demo
./build/t64-md-preview --input samples/showcase.md \
    --output preview-1920x1080.png --width 1920 --height 1080
./build/t64-md-preview --input samples/memory.md --page 1 --output build/one.png
./build/t64-md-preview --input samples/memory.md --page 2 --output build/two.png
```

The CLI counts pages from **1**. [Eight reads for one token](samples/memory.md) fills two pages at 1920 × 1080. The log includes `page=1/2`, measurements and any clipping. A one-page document that fits the original margins keeps its original layout. With no output path, page 1 retains the historical name `preview-1920x1080.png`. Later pages get their own dimensions and page number in the filename.

Use `--width` and `--height` to change the viewport (360 × 240 through 8192 × 8192). With `--repeat 100`, timing covers measuring and drawing each time, excluding PNG writing. An invalid page exits with code 2 before writing a file. A rendered page with vertical overflow exits with code 3.

## Design in one diagram

```text
Markdown bytes
  └─ small streaming block scanner (markdown.c)
      ├─ English inline tokenizer (renderer.c)
      └─ greedy word wrapper + cached optical kerning
          └─ curated 7-face font selection
              └─ MCUFont RLE dictionary decoder
                  └─ clipped horizontal coverage spans
                      └─ RGB888 antialias compositor
                          └─ host-only libpng exporter
```

- **C99 runtime:** `renderer.c`, `renderer.h` and `markdown.c` plus the small vendored MCUFont decoder. No GUI toolkit, HarfBuzz, FreeType, font file IO, OS graphics service or PNG library in the runtime layer.
- **Fonts:** pre-hinted, 4-bit-coverage, RLE/dictionary compressed. Curated English glyph range: ASCII 32–126 and a small set of Latin punctuation, quote/dash/ellipsis/arrow/check characters. DejaVu Sans body 25px + bold/oblique, 19px UI; DejaVu Serif 48px title and 34px heading; IBM Plex Mono 23px for code.
- **Performance decisions:** variable-width advances, optical kerning (256-entry direct-mapped pair cache), word-wrap by spaces, glyph decode directly into the destination with alpha-run clipping. No full glyph bitmap cache and no second offscreen canvas.
- **Host-only:** `host/preview.c` uses libpng, reads a Markdown file and writes a PNG. It is excluded from any later embedded/console build.
- **Testing:** C checks for styles/UTF-8/escaping/links/word wrapping and a byte-guarded framebuffer; Python checks PNG metadata, 1080p content fit and invalid CLI cases.

## Public surface

```c
t64_canvas c = {
    .rgb = pixels, .width = 1920, .height = 1080,
    .stride = 1920 * 3
};
t64_report report;
int status = t64_render_markdown(&c, markdown, length, &report);
```

The original call above draws an unpaginated document. For a viewer, size the page count first or let the draw call return it. The C API counts from **0**.

```c
size_t pages;
if (t64_measure_markdown(markdown, length, c.width, c.height, &pages) == 0 && pages > 1) {
    status = t64_render_markdown_page(&c, markdown, length, 1, &report, &pages);
}
```

Colors are 0xRRGGBB. The caller owns the RGB888 framebuffer and Markdown bytes. A 1920 × 1080 frame occupies 6,220,800 bytes. Measurement needs no framebuffer. Each page request scans the source again, so navigation trades some CPU time for bounded layout memory. A page outside the document returns −1 with the page count in `pages`. Use a null page-count pointer when drawing if you already know the range.

## Supported Markdown subset

ATX headings, paragraphs/soft-line joining, emphasis, strong emphasis, strike, escaped punctuation, inline code, visual links (URL not fetched), blockquotes, unordered/ordered/check lists, horizontal rules, fenced code (language label displayed) and simple pipe tables. English smart quotes, common dash/ellipsis glyphs, symbols and basic XML entities display correctly.

It is **not a complete CommonMark parser**: no raw HTML execution, nested lists, raw image embedding, multi-line inline links, complex table alignment, footnotes, or generalized Markdown extension engine. For full CommonMark/GFM in a future product, consider putting a pinned [MD4C](https://github.com/mity/md4c) parser ahead of this rendering backend, then measure the code-size change.

Long lines are parsed before their visible glyphs are laid out in groups of at most 32,768 units. Long link destinations stay hidden. Very long paragraphs can break at the 32,768-byte join buffer or a glyph-group boundary. Table headings do not repeat on later pages. The renderer uses '?' for missing glyphs and supports neither complex text shaping nor right-to-left layout. Fonts are fixed sizes.

## Fonts, licenses, reproducibility

Generated C glyph assets are checked in so the **runtime build is offline**, needs no FreeType or font downloader, and never redistributes full TTF font files. `tools/rebuild_fonts.sh` rebuilds them using pinned upstream revisions and SHA-256-checked source fonts. It requires build tools, Internet access and FreeType and does not run during normal `make`.

- Vendored MCUFont decoder: MIT/public-domain grant; see `vendor/mcufont/LICENSE` and [mcufont/mcufont](https://github.com/mcufont/mcufont), pinned to commit `24de5e56389e38eb60a0e6cd31d639d4028129bf`.
- DejaVu Sans / Serif: Bitstream Vera + DejaVu license; see `fonts/DEJAVU_LICENSE.txt`. Regular/serif files from MCUFont's repository; bold/oblique font files from [dompdf](https://github.com/dompdf/dompdf) at `c41f2f4871f130386118575564f95cd12a7c6aae`.
- IBM Plex Mono: SIL OFL-1.1, see `fonts/IBM_PLEX_MONO_OFL.txt`, sourced from [google/fonts](https://github.com/google/fonts) at `2fe1e8c6b137fb13041a7cfca6fdcd8a910ea4dc`.

## Performance and accuracy

See [ENGINE_SELECTION.md](ENGINE_SELECTION.md) for alternatives and evidence levels, and [MEASUREMENTS.md](MEASUREMENTS.md) for measurements. MIPS cross-compilation of the **portable C object files** is a compile/size check only, **not a linked ROM, a renderer running on N64, or a physical-console benchmark**.

Use the [console build notes](console/README.md) for the smaller display. Its screen, font and token indicators share memory bandwidth with inference. Measure the combined cost on hardware before turning it on by default.

December paging and console additions · Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11
