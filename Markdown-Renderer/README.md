# Tensor64 Markdown-Renderer

A compact native-C Markdown layout and text rasterization prototype for **English text**. Host-validated at **1920 × 1080**. Designed for a future low-memory console backend but **not yet integrated with or measured on Nintendo 64**.

**Start with [PROJECT_RULES.md](PROJECT_RULES.md).** It specifies priorities, exclusions, quality gates and the owner tradeoff checkpoint.

![Rendered Markdown at 1920×1080, using hinted serif, sans and mono fonts](samples/reference-1920x1080.png)

## Build, test, preview

On macOS with a C compiler, make, Python 3, pkg-config and libpng:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/Markdown-Renderer
make test
make demo
./build/t64-md-preview --input samples/showcase.md \
    --output preview-1920x1080.png --width 1920 --height 1080
./build/t64-md-preview --input your-document.md \
    --output your-page.png --width 1920 --height 1440 --repeat 100
```

A PNG is written to the chosen path. The CLI prints actual host render time, image dimensions, glyph/line counts, clipping and whether the document overflows the chosen page. An overflow exits with status 3: text is **not silently declared to fit**. The maximum canvas is currently 8192 × 8192. A 1920×1080 RGB888 buffer is **6,220,800 bytes**; that is a host-demo choice.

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

Colors are 0xRRGGBB. The caller owns the framebuffer and Markdown bytes. `t64_draw_wrapped(NULL,...)` computes a paragraph's height without touching pixels. These interfaces are not yet frozen as an N64 ABI.

## Supported Markdown subset

ATX headings, paragraphs/soft-line joining, emphasis, strong emphasis, strike, escaped punctuation, inline code, visual links (URL not fetched), blockquotes, unordered/ordered/check lists, horizontal rules, fenced code (language label displayed) and simple pipe tables. English smart quotes, common dash/ellipsis glyphs, symbols and basic XML entities display correctly.

It is **not a complete CommonMark parser**: no raw HTML execution, nested lists, raw image embedding, multi-line inline links, complex table alignment, footnotes, or generalized Markdown extension engine. For full CommonMark/GFM in a future product, consider putting a pinned [MD4C](https://github.com/mity/md4c) parser ahead of this rendering backend, then measure the code-size change.

Other deliberate limits: no localization, Unicode shaping or RTL, fallback to '?' for unrepresented glyphs, no runtime outline scaling, no justification/hyphenation, and a 32,768-unit maximum per text-wrapping call. Longer documents work as multiple blocks; an individual enormous block is not fully supported.

## Fonts, licenses, reproducibility

Generated C glyph assets are checked in so the **runtime build is offline**, needs no FreeType or font downloader, and never redistributes full TTF font files. `tools/rebuild_fonts.sh` rebuilds them using pinned upstream revisions and SHA-256-checked source fonts. It requires build tools, Internet access and FreeType and does not run during normal `make`.

- Vendored MCUFont decoder: MIT/public-domain grant; see `vendor/mcufont/LICENSE` and [mcufont/mcufont](https://github.com/mcufont/mcufont), pinned to commit `24de5e56389e38eb60a0e6cd31d639d4028129bf`.
- DejaVu Sans / Serif: Bitstream Vera + DejaVu license; see `fonts/DEJAVU_LICENSE.txt`. Regular/serif files from MCUFont's repository; bold/oblique font files from [dompdf](https://github.com/dompdf/dompdf) at `c41f2f4871f130386118575564f95cd12a7c6aae`.
- IBM Plex Mono: SIL OFL-1.1, see `fonts/IBM_PLEX_MONO_OFL.txt`, sourced from [google/fonts](https://github.com/google/fonts) at `2fe1e8c6b137fb13041a7cfca6fdcd8a910ea4dc`.

## Performance and accuracy

See [ENGINE_SELECTION.md](ENGINE_SELECTION.md) for alternatives and evidence levels, and [MEASUREMENTS.md](MEASUREMENTS.md) for measurements. MIPS cross-compilation of the **portable C object files** is a compile/size check only, **not a linked ROM, a renderer running on N64, or a physical-console benchmark**.

Future N64 backend: use 16-bit or tiled output, choose VI resolution from measured scanout/contention, budget framebuffer/quantized-model memory together and test framebuffer placement before claiming feasible full-screen throughput.
