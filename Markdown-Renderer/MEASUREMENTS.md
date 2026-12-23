# Tensor64 Markdown Renderer: measured footprint and host performance

## December 23, 2026 · paged Markdown on the Mac Pro

One 1920 × 1080 RGB888 framebuffer uses **6,220,800 bytes**. Increasing the number of pages does not allocate additional framebuffers. The CLI holds the source in memory and lays it out again on each request. Counts include the header and navigation.

| Sample | Page | Lines | Glyphs | Mean host time (ms) |
|---|---:|---:|---:|---:|
| [Showcase](samples/showcase.md) | 1 of 1 | 23 | 707 | 1.849 |
| [Answer fixture](samples/tensor64-answer.md) | 1 of 3 | 21 | 786 | 2.706 |
| Answer fixture | 2 of 3 | 34 | 552 | 2.669 |
| Answer fixture | 3 of 3 | 12 | 553 | 2.975 |

These are 100 repetitions per page on the Mac Pro, excluding PNG writing. No clipping or overflow was reported. The showcase PNG still matches [the original](samples/reference-1920x1080.png) byte for byte. The new [memory guide](samples/memory.md) took two pages, with 666 and 787 glyphs, at both 1920 × 1080 and 990 × 1160. The latter was a layout check.

```sh
make test demo
./build/t64-md-preview --input samples/tensor64-answer.md --page 2 \
    --output build/answer-2.png --repeat 100
cmp preview-1920x1080.png samples/reference-1920x1080.png
```

The native fixtures and 11 Python tests passed. The native code also passed AddressSanitizer and UndefinedBehaviorSanitizer. The stripped preview binary took 152,376 bytes on the host. Cross-compilation with GCC 16.2.0 for VR4300, o32, `-Os` produced 8,979 text bytes in markdown.o and 5,496 in renderer.o, excluding font data and the MCUFont decoder. None of these figures measures console Markdown speed.

The [640 × 240 console cells](console/README.md) have a different code path. A separate optional emulator build of the demo drew that screen and matched 635 of 635 reference pieces. Its framebuffer takes 307,200 bytes. Physical-console display timing and interaction are still open.

## Original measurements · November 2, 2026

The following results cover the original single-page host and cross-compiled objects.

## Verification

- Host C compiler: Apple clang with `-O2 -std=c99 -Wall -Wextra -Werror`. `make test`: native tests **PASS**, plus Python host integration suite **10/10 PASS** at commit `c4b82e2c`.
- AddressSanitizer + UndefinedBehaviorSanitizer: **PASS** for the native checks including 200 deterministic malformed-byte fuzz trials. Apple sanitizer does not support `detect_leaks=1` in this environment; re-ran with `ASAN_OPTIONS=detect_leaks=0`.
- Font build: pinned MCUFont encoder with FreeType; 7 faces generated from verified SHA256 TTFs. `tools/rebuild_fonts.sh` **PASS**, regenerated file digests identical to originals.
- Portable core: all five C99 translation units cross-compiled with `mips64-elf-gcc -Os -ffunction-sections -fdata-sections` with `-Wall -Wextra -Werror`. **This is not a final-linked binary-size result.**

## Size

| Metric | Local value | Interpretation |
| --- | ---: | --- |
| Portable engine + MCUFont decoder, C source | 1,092 lines | `renderer.c`, `markdown.c`, `mf_font.c`, `mf_rlefont.c`, `mf_kerning.c` |
| Cross-object .text total | **12,568 bytes** | Approximate decoder + layout + compositor code before final linking |
| Cross-object .rodata total | **86,107 bytes** | Compressed font glyphs, tables and small constants across all seven faces |
| Cross-object .bss total | **3,100 bytes** | Static data, largely 256-entry kerning cache |
| .text + .rodata | **98,675 bytes** | Cross-object sections, not a linked ROM resource budget |
| Host Mach-O preview executable | **142,000 bytes** | Contains font data + renderer + host PNG/file code, dynamically linked libpng |
| Tracked 1920×1080 reference PNG | **81,145 bytes** | PNG output artifact, not part of runtime |
| RGB888 1920×1080 framebuffer | **6,220,800 bytes** | Host display buffer, not feasible N64-mode planning |
| Per-document scratch | **32,769-byte paragraph buffer** + variable unit buffer | Unit buffer at most 32,769 × sizeof(t64_unit), currently 4 bytes |
| Glyph content | **7 baked faces** | FreeType-hinted 4-bit coverage glyphs, curated English charset |

Embedded integer footprint is not fully determined: linker GC, object format padding, relocation tables, RDRAM placement, framebuffer bit depth and N64 display mode are pending.

## Output quality and time

**Preview:** [reference-1920x1080.png](samples/reference-1920x1080.png), source [showcase.md](samples/showcase.md). Pixel-geometry audit, a second realistic answer fixture ([tensor64-answer.md](samples/tensor64-answer.md)) and open findings: [ACCEPTANCE.md](ACCEPTANCE.md).

- **1920 × 1080**, true RGB888 host output, real baked bold/italic, variable-width optical kerning, 4-bit coverage antialiasing, serif/sans/mono hierarchy.
- **23 rendered lines, 707 glyphs; clipped_runs=0; content_bottom=1043; overflows=0**.
- 200-pass repeated host render of the identical sample: **1.286 ms/render** initially; **1.838 ms/render** in another run while the machine was busy. Timing excludes PNG compression/file output and includes framebuffer clearing and layout. This is an anecdotal microbenchmark, **not a reliable latency distribution or target-device measurement**.
- Sample saved with full English punctuation and headings, links, code, simple pipe table and list.

## Remaining gaps

- No external reference-glyph pixel-difference comparison, no independent cross-browser Markdown baseline, no strict CommonMark fixture suite.
- No measured N64 VI/RDRAM/PI contention, glyph decode time or integrated inference coexistence.
- Multiple baked font sizes cost ROM data; arbitrary smooth zoom and subpixel LCD color filtering are intentionally absent.
- Kerning is MCUFont optical adjustment with a 256-entry direct-mapped cache, not a full OpenType GPOS implementation.
- Host prototype does not yet support pagination, scrolling or font-size switching beyond its preset styles.

## Reproduce

```sh
make test demo
./build/t64-md-preview --input samples/showcase.md \
   --output build/render-bench.png --repeat 200
```

The `-O2` and ARM measurements describe the host only.

December update · Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11
