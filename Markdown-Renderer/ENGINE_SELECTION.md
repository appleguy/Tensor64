# Engine selection: optimize for tiny code and beautiful English

## Decision

Choose **offline hinted bitmap rasterization + MCUFont compressed 4-bit C decoder**, with a minimal original Markdown block/inline layout layer. Defer TrueType parsing to asset preparation and retain a separate host PNG exporter.

This is a **design tradeoff**, not a universal winner. The dominant requirement is *small target executable code*, not a high-level text API. English-only glyph selection and fixed display profiles make expensive general font features unnecessary.

| Candidate | Key evidence | Fit and tradeoff |
| --- | --- | --- |
| **MCUFont** | [Official README](https://github.com/mcufont/mcufont): C decoder, 1–5 KB runtime claim, 16-level alpha, offline FreeType hinting, compressed fonts, kerning and wrap. | **Selected.** Extremely small font decoder and high visual quality at baked sizes. No arbitrary scaling; target must store glyphs for selected sizes. |
| [mcu-renderer](https://github.com/Gissio/mcu-renderer) | Official source claims 1–4 bpp glyphs, low-memory RGB565 text, and smaller 2-bpp font assets; also includes general display abstractions. | Good next experiment for 2-bit coverage/ROM savings, but the broader graphics API is unnecessary for this minimal renderer. **Not directly benchmarked here.** |
| [libschrift](https://github.com/tomolt/libschrift) | Official README: approximately 1,500 C99 LoC, runtime TrueType, no dependencies and **no hinting**. | Best compact *scalable vector* fallback if arbitrary zoom becomes mandatory; larger parsing/raster work at runtime. |
| [stb_truetype](https://github.com/nothings/stb) | Single-header TrueType rasterizer, kerning and subpixel positioning; see [header](https://github.com/nothings/stb/blob/master/stb_truetype.h). | Flexible but includes a runtime outline parser and needs a glyph cache for best throughput. |
| [FreeType](https://freetype.org/) | Excellent outline rasterizer and hinting; broad supported faces. | Excellent **offline encoder**, but a larger target runtime dependency than a compressed fixed-size glyph decoder. |
| [MD4C](https://github.com/mity/md4c) | Independent, CommonMark-compliant event parser; C and no dependencies. | A potential future *front-end* to the layout engine, not a rasterizer. Add only if strict CommonMark/GFM compatibility outweighs parser-size cost. |

## Target boundaries

- **Code size:** few KB for glyph decoder; tens of KB acceptable for the whole Markdown/layout/color compositor while quality remains good.
- **Assets:** 7 baked font faces/sizes currently chosen to visibly cover body, true italic/bold, headings, UI and code. Each extra face increases flash/ROM data but adds almost no decoder code.
- **Quality:** crisp 4-bit antialiasing, FreeType hinted small glyphs, kerning, mixed inline styles, consistent baselines and unclipped English punctuation.
- **Speed:** decode compressed runs directly into RGB888 host framebuffer, avoid full glyph atlases and per-glyph heap allocations. Profile cache and coverage precision before further optimization.
- **N64:** no viability or latency claims until a real backend and physical measurements exist.

## Owner choice still open

Arbitrary font scaling is the central unresolved preference. If required, evaluate libschrift versus a hybrid of baked primary sizes plus a minimal vector path, with a fixed benchmark corpus, identical pixels-per-em, and measured binary size/glyph quality/raster CPU cost. Do not conflate a high-res host PNG with an N64 VI mode.

## Evidence quality

Upstream README sizes are supplier claims, not Tensor64 results. The source/object/build/timing numbers in MEASUREMENTS.md are locally measured on the Mac Pro and a MIPS cross-compiler and have **HOST/CROSS** labels. No raw *physical N64* font benchmark exists for this directory.
