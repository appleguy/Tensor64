# Tensor64 Markdown Renderer: rules and goals

Status: implementation prototype, 2026-11-02. Owner steering takes precedence over defaults here.

## Objective and priority order

Deliver **beautiful, legible, fast English-language Markdown text** using the **smallest practical target runtime**, while providing a **1920×1080 high-resolution software render now**. The Nintendo 64 is a later backend, **not** a dependency or claimed current result.

Optimize in this order:
1. Text quality: readable type, correct baselines, spacing, antialiasing, word boundaries, alignment, and unclipped glyphs.
2. Compact, portable **C99 rendering and layout** without FreeType, HarfBuzz, CoreText, SDL, libpng, or allocations for each glyph in the *runtime*.
3. Good performance on low-clock CPUs: linear block scanning, bounded memory, precomputed hinted outlines, compressed glyph data, cached pair kerning where useful, clipped horizontal-span writes.
4. Repeatable high-resolution screenshots and deterministic testing on the Mac Pro.
5. Portability to N64 later; profile hardware tradeoffs before choosing a VI mode or adding RDP/RSP work.

**Primary design choice:** offline rasterize TrueType/OpenType font faces with FreeType hinting into compressed, 4-bit coverage glyph sets. At runtime, decode and alpha-blend these precomputed glyphs. Runtime does not parse/scalably rasterize font outlines. MCUFont's small decoder is initially preferred over libschrift, stb_truetype, or a FreeType/HarfBuzz stack until a measured comparison reverses the decision.

## Strict scope

- English prose, ASCII syntax and Latin punctuation. UTF-8 input is accepted for a curated **English punctuation** subset (e.g., curly quotes, dashes, ellipsis, bullet and check); unsupported glyphs fall back visibly.
- **No localization, Unicode shaping, bidi, RTL, CJK fonts, emoji fonts, font fallback stacks, hyphenation dictionaries or internationalized line-breaking algorithms**.
- High-resolution RGB888 host output is required. The framebuffer memory is a host/demo decision, *not* an N64 memory commitment.
- Simple Markdown presentation only: headings, paragraphs, emphasis/strong, links (visual only), code spans/fences, quotes, lists, rules, and simple pipe tables. Rendering is deliberately **not HTML parsing, a CommonMark-certified parser, a browser, or a rich text editor**.
- Do not execute raw HTML, remote images, network resources or embedded code from Markdown.
- Word wrapping is greedy at English spaces with fallback character wrapping for long unbreakable words. No word justification or ligature shaping by default.
- No runtime font downloads, GPU service, model calls, SC64/physical-console time, or concurrent modification of Tensor64 scientific workloads.
- Font source must be appropriately licensed. Include original license notices alongside generated glyph data; do not commit system-proprietary fonts or unauthorized text.
- Keep all owned changes in **`Markdown-Renderer/`**, use current shared `main` without a new branch/worktree, stage only owned paths, and do not reset others' dirty changes.

## Acceptance evidence and performance gates

1. Clean host build with `clang -std=c99 -Wall -Wextra -Werror` and a high-resolution PNG demo from source Markdown.
2. Deterministic unit checks for Markdown inline tokenization, valid UTF-8 punctuation handling, line wrapping, multi-size fonts, and clipping/guard bytes; malformed inputs must fail safely.
3. Inspect the actual output, including small text, punctuation, code and lists, not only exit status.
4. Report **measured** source LOC, stripped host binary bytes, compressed glyph data bytes, peak image buffer estimate, and render time. Keep upstream self-reported numbers labeled as such.
5. Cleanly separate this host proof from unmeasured physical N64 performance. Before hardware port: confirm VI high-resolution modes, RDRAM cost, font storage, frame budgets and display/compute coexistence.
6. Favor small code and data over unneeded features. Do not introduce additional libraries for convenience in the embedded core. Host PNG exporting may depend on libpng because it is not part of the runtime.

## Owner tradeoff checkpoint

**Question requiring owner preference:** Should arbitrary-size smooth font zoom be a hard requirement? The tiny baked-font approach supports only pre-generated sizes; vector rasterization (e.g. libschrift) adds code/CPU but removes that limitation. Default until steered: *baked hinted fonts*, a carefully chosen set of sizes, and fixed crisp high-resolution layouts.

Other future tradeoffs to measure rather than assume: 4-bit vs 2-bit coverage; 1 vs 2 framebuffer copies; glyph-cache RAM vs repeated RLE decode; full CommonMark vs purpose-built display grammar; RGB565 vs RGB888 blending; more fonts vs ROM footprint.

## Provenance and non-goals

The first font backend is MCUFont (Petteri Aimonen, MIT decoder/public-domain grant, plus original license), from [mcufont/mcufont](https://github.com/mcufont/mcufont). Fonts derive from separately licensed DejaVu and IBM Plex Mono sources. All measurement logs remain **HOST** unless explicitly marked otherwise. The C UI is original, not a claim of pixel-identical browser Markdown layout.
