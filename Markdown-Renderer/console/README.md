# Tensor64 text at 640 × 240

A lightweight display for the 35-column, 22-row console demo. Each cell is 16 × 10 samples. The horizontal samples are narrow on a 4:3 TV. A 640 × 480 host preview repeats every scanline so the letters have the intended proportions. The larger [Markdown viewer](../README.md) and these cells serve different displays.

## Try it

From `Markdown-Renderer/`, build and run the standard tests. The preview pipe accepts one font file. The built-in PPM writer needs no image library.

```sh
make test build/t64-cell-preview
./build/t64-cell-preview < console/terminal.i4 > build/terminal.ppm
```

Try `body.i4` for a smooth face and `pixel.i4` for chunkier letters. The body sample comes from the project’s December 22 host story. For the monitor the eight positions come from the demo’s 10-piece opening ending in “little”. The preview alone uses an illustrative gate of 0.65. Never pass a preview value to the live screen.

## What the display shows

- **Rows.** Each tick represents the row within one memory bank, in sixteen bins. Yellow comes from the current pair of pieces. Green marks three banks using the last three pieces. White marks four banks using four. A line without a tick has too little history. The ticks describe addresses. They carry no estimate of memory use or retrieval confidence.
- **Gate.** The green bar represents the multiplier applied by the first learned memory read. A full bar means a large multiplier. Whether the value helped depends on the value and the question.
- Update once after a successful decoder step. The rows belong to the piece the model just consumed. Use the bank-local index, before adding its offset, and the deployed bank bit widths. Skip the monitor for cached prefixes and clear its row on exit. Old step data cannot stand in for a new read.

## Integration costs

The [libdragon progressive mode](https://github.com/DragonMinded/libdragon/blob/trunk/include/display.h) allows a single 640 × 240 RGBA5551 surface using 307,200 bytes, equal to two 320 × 240 surfaces. In a build that already uses only one low-resolution surface, this change would cost another 153,600 bytes. Keep the latter on the smaller display when that memory is unavailable.

Allocate the display and font storage before sizing the expert arena. Initialize the five colors once with `t64_palette`. It approximates [linear-light blending](https://freetype.org/freetype2/docs/reference/ft2-glyph_retrieval.html) with gamma 2 for legibility on dark backgrounds. One lookup produces two native-order RGBA5551 pixels. CPU drawing leaves the signal processor to the decoder. Only redraw changed cells. A full redraw from a single buffer can tear, and higher scanout bandwidth may affect model timing.

| Storage | Bytes |
|---|---:|
| One [I4](https://libdragon.dev/ref/surface_8h.html) page, 96 slots × 80 bytes | 7,680 |
| Five 256-entry color tables, shared by all faces | 5,120 |
| Eight live row indices, active count and gate | 40 |
| Optional second page for fallback when switching from SD | 7,680 |

Read an entire page at a menu change, with the cartridge read queue stopped. A missing or short page should leave the built-in face usable. The 15 sectors cover all printable ASCII and one extra slot. Each byte holds the high nibble first. The file has no pointers or headers. The display code never calls SD, DMA, the RSP or a font parser. The controller, cartridge schedule and build switch belong in the console driver.

The `sc64/n1` build enables this renderer with `T64_HIRES=1`. On its prompt menu, Z or R cycles the built-in CRT face and the available `t64n1/body.i4` and `t64n1/pixel.i4` faces on the SD card. The driver uses one reusable 7,680-byte SD page buffer. All faces fit the same 16 × 10 cells. Changing face leaves the layout size fixed.

Once a reply finishes, Up opens the reader. Up and Down turn pages. Left and Right toggle between Standard (35 columns × 18 rows) and Large (17 columns × 9 rows). Changing size keeps the current page's start visible. Z and R cycle the same faces, and A, B, or Start returns to the menu. Reply text scrolls as usual while the model writes.

The reader wraps the reply retained in the driver's existing 1,400-byte transcript. It styles headings, bullets, block quotes, fenced and inline code, and asterisk emphasis. Large text doubles the current face's pixels. Pages are laid out in RAM from the transcript, using the same framebuffer and font storage. The SD reads supply font pixels.

## Rebuild the pages

Only the offline baker uses FreeType. It calls FT_LOAD_TARGET_LIGHT with grayscale coverage, aligns each face on its baseline and rejects clipped or indistinguishable glyphs. The project’s [font study](../experiments/font_pareto_v1/RESULTS.md) supplied the two pixel faces. All three are SIL Open Font License 1.1. Keep their notices with copies of the assets.

| Page | Original face and terms | Horizontal × vertical ppem | Baseline |
|---|---|---:|---:|
| body | [IBM Plex Mono Regular](../fonts/IBM_PLEX_MONO_OFL.txt) | 23 × 10 | 8 |
| terminal | [VT323](../experiments/font_pareto_v1/fonts/vt323-OFL.txt) | 40 × 12 | 8 |
| pixel | [Press Start 2P](../experiments/font_pareto_v1/fonts/pressstart-OFL.txt) | 16 × 8 | 8 |

Run these commands from `Markdown-Renderer/`. Generated pages go into the build directory for comparison. The first path matches the pinned Google Fonts revision used by the existing offline font recipe.

```sh
make build/t64-cell-bake
curl -fsSL https://raw.githubusercontent.com/google/fonts/2fe1e8c6b137fb13041a7cfca6fdcd8a910ea4dc/ofl/ibmplexmono/IBMPlexMono-Regular.ttf -o build/mono.ttf
echo "6a3412f058c7d8dfd9170c41e85ade48e5156ecb89356110ca57a0a27734af46  build/mono.ttf" | shasum -a 256 -c -
./build/t64-cell-bake build/mono.ttf 23 10 8 > build/body.i4
./build/t64-cell-bake experiments/font_pareto_v1/fonts/VT323-Regular.ttf 40 12 8 > build/terminal.i4
./build/t64-cell-bake experiments/font_pareto_v1/fonts/PressStart2P-Regular.ttf 16 8 8 > build/pixel.i4
for face in body terminal pixel; do cmp "build/$face.i4" "console/$face.i4" || break; done
```

The Mac Pro build with FreeType 2.15.0 reproduced all three pages. Native sanitizer tests cover color order, boundaries, blank cells, meter resets, endpoints, and glyph collisions. A standalone wrapper around the header, built with mips64-elf-gcc 16.2 at `-Os -mabi=32 -march=vr4300`, measured 1,469 bytes of text and 20 of data before linking. It calls memcpy and sqrtf. This measurement excludes the driver, buffers, faces and external functions. Rendering speed and legibility on a TV still require a console measurement.

Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11
