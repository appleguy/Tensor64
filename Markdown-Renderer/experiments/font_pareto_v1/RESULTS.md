# Font Pareto study v1

**Recommendation:** shortlist **VT323, 16 px em, 1 bpp** for a compact ASCII body/code experiment: **2,417 bytes**, including index and metrics. **Press Start 2P, 8 px em, 1 bpp** is the smaller distinct-ASCII option at **2,111 bytes**, with noticeably less geometric separation and an 8 px cell. Use **Press Start 2P, 16 px, 1 bpp** when larger text and greater separation justify **3,682 bytes**. These are candidates for review, not replacements for the current renderer fonts.

Seven OFL pixel fonts × five sizes × two coverage depths produced **70 measured assets**. Every source has 95/95 ASCII characters. Only VT323 and Press Start 2P have eligible configurations under this study's strict zero-collision rule. None of the seven covers the renderer's entire additional punctuation repertoire: the shortlisted fonts cover **42/51** and **46/51** extra codepoints respectively. Preserve existing punctuation/fallback support before any integration.

## Pareto front

An eligible candidate has all 95 ASCII characters, no blank non-space glyph after quantization and no exact raster collision. A candidate dominates another if it uses no more bytes and has at least as high a mean nearest-glyph margin, with one strict improvement. This is the global frontier across sizes and bit depths; [the generated tables](output/TABLES.md) also give a frontier at each fixed em size and list all exclusions.

<!-- BEGIN GENERATED PARETO -->

| Font | em px | bpp | Asset bytes | Payload bytes | Mean margin | Worst margin | Extended coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Press Start 2P | 8 | 1 | 2111 | 575 | 0.263509 | 0.067040 | 46/51 |
| VT323 | 16 | 1 | 2417 | 881 | 0.291338 | 0.128212 | 42/51 |
| Press Start 2P | 10 | 1 | 2921 | 1385 | 0.295550 | 0.101159 | 46/51 |
| VT323 | 24 | 1 | 3416 | 1880 | 0.343308 | 0.136931 | 42/51 |
| Press Start 2P | 16 | 1 | 3682 | 2146 | 0.352283 | 0.139077 | 46/51 |
| Press Start 2P | 24 | 1 | 6342 | 4806 | 0.381695 | 0.172946 | 46/51 |

<!-- END GENERATED PARETO -->

![Pareto plot](output/pareto.svg)

## Method and interpretation

- **Target sizes:** 8, 10, 12, 16 and 24 pixels per em are exploratory small-display sizes. The current renderer has a 1080p HOST profile and no selected N64 VI mode or N64 font-size specification. These are not physical-console or emulator measurements. Equal em does not mean equal cap height; actual maximum ink height is recorded in [metrics.csv](output/metrics.csv).
- **Rasterization:** installed FreeType, Unicode charmap, default regular face/variable-font instance, `FT_LOAD_DEFAULT | FT_LOAD_TARGET_NORMAL`, then grayscale rendering. No rescaling of a pre-rendered bitmap. Coverage is rounded to either 1 bit (threshold 128) or 4 bits (16 levels). No shaping, kerning, hinting override or synthetic bold/italic.
- **Glyph sets:** primary storage and confusion scores use ASCII U+0020–U+007E, 95 characters. Space occupies an index entry but is excluded from scoring. A separate coverage check probes the current rebuild tool's additional 51 codepoints: U+00A0–00BF, U+2010–2015, U+2018–201D, U+2022, U+2026, U+2190–2192, U+20AC, U+2713. Missing characters remain missing; they are never replaced by `.notdef` and counted as present.
- **Stored bytes:** actual `.t64f` files, each with a 16-byte header, 95 × 16-byte index/metric entries, then row-aligned coverage: `sum(height × ceil(width × bpp / 8))`. Header/index therefore cost **1,536 bytes** for every candidate. This is a simple uncompressed experimental ROM asset format, not MCUFont RLE, an object-section estimate or a linked N64 ROM. No outline font, source licence text, decoder `.text`, font lookup code, linker padding or framebuffer is included in the byte axis. **Do not compare these byte counts directly to the renderer's ~86 KB seven-face compressed baseline.**
- **Legibility proxy:** place each quantized glyph at its recorded bearing and baseline in a common cell. Apply a fixed separable `[1, 2, 1] / 4` blur horizontally and vertically. For each pair of non-space characters, compute `d(a,b) = sqrt(sum((a-b)^2) / (sum(a^2) + sum(b^2)))`, with both-blank distance zero. For each character take its nearest other character's distance; average those 94 minima. Higher means greater geometric separation after this particular blur. Blank glyphs receive zero. [nearest_confusions.csv](output/nearest_confusions.csv) contains every scored character's nearest rival and distance.
- **Limits:** this score is not OCR accuracy, a human reading score or a calibrated VI/analog-video model. It ignores words, character frequency, widths/advances as recognition cues, multi-character confusions such as `rn/m`, line wrapping, smoothness and typography. It can favor hard thresholding over attractive antialiasing. Different size, font width or filter choices can change the front. The strict zero-collision criterion is a study decision for distinct code characters, not an owner requirement; descriptive results for excluded faces remain in the CSV and plot.

## What the outputs show

At 16 px, VT323's 1-bit pack is **1,596 bytes smaller** than its 4-bit pack (2,417 vs 4,013). The proxy rises from 0.256907 to 0.291338, but that does not establish better human reading or justify discarding antialiasing. Press Start 2P at its native 8 px and integer-multiple 16 px sizes produces the same pixels at 1 and 4 bits; storing the 4-bit coverage wastes bytes in this format.

Exact collisions explain several exclusions rather than a missing-glyph bug: Silkscreen maps uppercase and lowercase to the same pixel shapes and also has `0/O`; Pixelify Sans has `0/O` and `l/|`; DotGothic16 has `0/O`; Micro 5 has `0/O`, `5/S` and `I/l`; Jersey 10 has `I/l` at 16 px. VT323 at 8 px and some other small thresholded sizes introduce additional collisions or blank punctuation. The complete exclusion table is generated, so these losses cannot make a smaller pack appear to win.

Specimens show the same glyphs at native resolution and a nearest-neighbor 2× enlargement. The labels use VT323 solely for annotation. Every glyph rectangle is checked against the image bounds during generation. Native specimens support visual inspection but are not an independent readability study.

## Reproduce and inspect

On the recorded Apple M2 Ultra Mac Pro with Go, Clang, pkg-config and FreeType already installed:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/Markdown-Renderer/experiments/font_pareto_v1
bash run.sh --download    # first acquisition only; font/licence downloads only
bash verify.sh           # offline rebuild, narrow checks and repeatability comparison
```

`bash run.sh` is offline once the fonts are cached. It verifies every source hash, regenerates all assets, CSVs, SVG, fixed-size tables and the marked table in this report. `--lock-downloads` was used only for initial acquisition; normal reproduction must not use it. Builds are CPU-only, use Go's standard library and the installed FreeType C API, and never load a font rasterizer in the target runtime. Build flags are recorded in [ENVIRONMENT.md](ENVIRONMENT.md); no new package downloads are needed.

Binary results live under `/Volumes/NVM/Tensor64-Private/Markdown-Renderer/font_pareto_v1/`: `raw/` contains **35** lossless host raster inputs; `packed/` contains **70** measured assets; `specimen-{8,10,12,16,24}.png` contains five contact sheets. [binary_assets.csv](output/binary_assets.csv) records each relative path, size and SHA-256. This group is reproducible output, retained on NVM; it is not runtime-installed. The earlier unreviewed contact sheets are retained in `initial-unverified/` and excluded from the final manifest.

## Integration boundary

This completes the isolated pixel-font study requested by the burst issue. It does not complete the broader SCO-497 typography work: the 3/4/5/7-face MCUFont comparison, true STRONG/EM/CODE styles, compressed decoder/codebook cost, line-break changes, complete punctuation handling and host renderer speed remain for that lane after its prerequisite. No shared renderer file was edited or rebuilt here, and no GPU, WRX80, SC64 or N64 action occurred. The current high-resolution font selection remains the production choice pending actual integration/readability evidence.
